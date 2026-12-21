from __future__ import annotations

import base64
import difflib
import http.client
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from uuid import UUID

from stem_pipeline.config import Settings
from stem_pipeline.db.repository import QuestionBankRepository
from stem_pipeline.models import (
    ExtractedAsset,
    ExtractedQuestion,
    QuestionStatus,
    QuestionValidationResult,
)
from stem_pipeline.pipeline.validator import check_confidence_and_tables, validate_latex_in_text
from stem_pipeline.storage.object_store import ObjectStore

STRICT_ARTIFACT_CUE_RE = re.compile(
    r"[\u4e00-\u9fff\u0900-\u097f\ue000-\uf8ff\ufffd]|(?:^|\s)V\d|Tr\s*2|\b(?:sec|cosec|sin|cos|tan|cot)\s*0\b"
)
RULE_ARTIFACT_CUE_RE = re.compile(
    r"[\u4e00-\u9fff\u0900-\u097f\ue000-\uf8ff\ufffd?]|(?:^|\s)V\d|Tr\s*2|\b(?:sec|cosec|sin|cos|tan|cot)\s*0\b"
)
MATH_REPLACEMENT_CUE_RE = re.compile(r"[\$\\α-ωΑ-Ω√°±×÷≤≥≠∠△]")
CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
JSON_ESCAPE_TOKEN_RE = re.compile(r'\\(?:\\|["/bfnrt]|u[0-9a-fA-F]{4})|\\')
ASSET_TOKEN_RE = re.compile(r"\[\[(?:IMG|TBL):[^\]]+\]\]")

# Models observed returning empty text from /v1beta/interactions switch directly to :generateContent
_PREFER_GENERATE_CONTENT_MODELS: set[str] = set()


@dataclass(frozen=True)
class LearnedRule:
    pattern: str
    replacement: str
    reason: str
    source_question_id: str
    created_at: str


def load_learned_rules(rules_path: Path) -> list[LearnedRule]:
    if not rules_path.exists():
        return []
    try:
        raw = json.loads(rules_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return []
        out: list[LearnedRule] = []
        for item in raw:
            if isinstance(item, dict) and item.get("pattern") and "replacement" in item:
                out.append(
                    LearnedRule(
                        pattern=str(item["pattern"]),
                        replacement=str(item["replacement"]),
                        reason=str(item.get("reason", "learned_from_hitl")),
                        source_question_id=str(item.get("source_question_id", "")),
                        created_at=str(item.get("created_at", "")),
                    )
                )
        return out
    except Exception:
        return []


def save_learned_rules(rules_path: Path, rules: list[LearnedRule]) -> None:
    rules_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "pattern": r.pattern,
            "replacement": r.replacement,
            "reason": r.reason,
            "source_question_id": r.source_question_id,
            "created_at": r.created_at,
        }
        for r in rules
    ]
    rules_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def apply_learned_rules(text: str, rules_path: Path) -> str:
    """Apply safe deterministic rules learned from prior remediations."""
    rules = load_learned_rules(rules_path)
    if not rules or not text:
        return text
    out = text
    for rule in rules:
        if rule.pattern and rule.pattern in out:
            out = out.replace(rule.pattern, rule.replacement)
    return out


def _is_safe_artifact_rule(before_span: str, after_span: str) -> bool:
    if not RULE_ARTIFACT_CUE_RE.search(before_span):
        return False
    # Only allow '?' as an artifact cue when it actually repairs a math/LaTeX symbol,
    # never normal English punctuation shifted across lines (e.g. "she pay ?" -> "OR").
    if "?" in before_span and not STRICT_ARTIFACT_CUE_RE.search(before_span):
        return bool(MATH_REPLACEMENT_CUE_RE.search(after_span))
    return True


def extract_candidate_rules(
    before_text: str,
    after_text: str,
    question_id: str,
) -> list[LearnedRule]:
    """
    Synthesize safe deterministic replacement rules from a verified correction.
    Only generalizes localized OCR-artifact -> clean-token pairs (never generic digits/prose).
    """
    before_lines = [ln.strip() for ln in before_text.splitlines() if ln.strip()]
    after_lines = [ln.strip() for ln in after_text.splitlines() if ln.strip()]
    now_iso = datetime.now(timezone.utc).isoformat()
    learned: list[LearnedRule] = []
    seen_patterns: set[str] = set()

    def token_core(token: str) -> str:
        without_commands = re.sub(r"\\[A-Za-z]+", "", token)
        return "".join(char.lower() for char in without_commands if char.isalnum())

    for bl, al in zip(before_lines, after_lines):
        if bl == al or "[[" in bl or "[[" in al:
            continue
        b_toks = bl.split()
        a_toks = al.split()
        sm = difflib.SequenceMatcher(None, b_toks, a_toks)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag != "replace":
                continue
            b_span = " ".join(b_toks[i1:i2]).strip()
            a_span = " ".join(a_toks[j1:j2]).strip()
            if not b_span or not a_span or b_span == a_span:
                continue
            if len(b_span) > 28 or len(a_span) > 40:
                continue
            if len(b_span) < 2 or b_span.isdigit():
                continue
            if not _is_safe_artifact_rule(b_span, a_span):
                continue
            if b_span in seen_patterns:
                continue
            seen_patterns.add(b_span)
            learned.append(
                LearnedRule(
                    pattern=b_span,
                    replacement=a_span,
                    reason=f"Auto-learned from Q.{question_id}: {b_span!r} -> {a_span!r}",
                    source_question_id=question_id,
                    created_at=now_iso,
                )
            )
            target_cores = [(token, token_core(token)) for token in a_toks[j1:j2]]
            for source_token in b_toks[i1:i2]:
                source_core = token_core(source_token)
                if (
                    len(source_token) < 2
                    or source_token.isdigit()
                    or len(source_core) < 3
                    or source_token in seen_patterns
                ):
                    continue
                target_token = next(
                    (
                        token
                        for token, core in target_cores
                        if source_core in core and token != source_token
                    ),
                    None,
                )
                if target_token is None or not _is_safe_artifact_rule(source_token, target_token):
                    continue
                replacement = target_token
                if replacement.startswith("$") and not replacement.endswith("$"):
                    replacement += "$"
                seen_patterns.add(source_token)
                learned.append(
                    LearnedRule(
                        pattern=source_token,
                        replacement=replacement,
                        reason=(
                            f"Auto-learned token correction from Q.{question_id}: "
                            f"{source_token!r} -> {replacement!r}"
                        ),
                        source_question_id=question_id,
                        created_at=now_iso,
                    )
                )
    return learned


def _repair_latex_control_chars(text: str) -> str:
    """Restore LaTeX macros if single-escaped JSON turned \\frac/\\theta/\\beta/\\right into control chars."""
    text = re.sub(r"\x0c(rac\b)", r"\\f\1", text)
    text = re.sub(r"\t(heta\b|an\b|ext\b|imes\b|o\b|riangle\b)", r"\\t\1", text)
    text = re.sub(r"\x08(eta\b|inom\b|ar\b)", r"\\b\1", text)
    text = re.sub(r"\r(ho\b|ight\b)", r"\\r\1", text)
    return text


def _sanitize_corrected_text(corrected: str, original_body_text: str) -> str:
    """Strip hallucinated asset placeholders and normalize unsupported LaTeX macros."""
    allowed_tokens = set(ASSET_TOKEN_RE.findall(original_body_text))

    def _keep_allowed(match: re.Match[str]) -> str:
        tok = match.group(0)
        return tok if tok in allowed_tokens else ""

    cleaned = ASSET_TOKEN_RE.sub(_keep_allowed, corrected)
    # Normalize macros rejected by strict KaTeX/OMML allowlists
    cleaned = re.sub(r"\\(?:mathrm|mathbf|operatorname)\s*\{", r"\\text{", cleaned)
    cleaned = re.sub(r"\\(?:l|c|v|d)?dots\b", "...", cleaned)
    cleaned = re.sub(r"\\widehat\s*\{\\text\{([^{}]+)\}\}", r"\\angle \1", cleaned)
    cleaned = re.sub(r"\\widehat\s*\{([^{}]+)\}", r"\\angle \1", cleaned)
    cleaned = re.sub(r"\\widetilde\s*\{([^{}]+)\}", r"\1", cleaned)
    lines = [ln.rstrip() for ln in cleaned.splitlines()]
    return "\n".join(ln for ln in lines if ln.strip()).strip()


def _parse_gemini_json_response(raw_text: str) -> str:
    cleaned = CODE_FENCE_RE.sub("", raw_text.strip()).strip()
    candidate = cleaned
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        candidate = cleaned[start : end + 1]

    parsed: dict[str, Any]
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        repaired = JSON_ESCAPE_TOKEN_RE.sub(
            lambda m: m.group(0) if len(m.group(0)) > 1 else r"\\",
            candidate,
        )
        parsed = json.loads(repaired)

    if not isinstance(parsed, dict):
        raise RuntimeError("Gemini API JSON response was not an object")

    corrected = _repair_latex_control_chars(str(parsed.get("corrected_body_text", "")).strip())
    if not corrected:
        raise RuntimeError("Gemini API returned empty corrected_body_text")
    return corrected


def _extract_gemini_text(data: Any) -> str:
    """Extract text from Gemini Interactions API or generateContent payloads."""
    if not isinstance(data, dict):
        return ""

    direct = data.get("output_text")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()

    text_parts: list[str] = []

    def _collect(node: Any) -> None:
        if isinstance(node, str):
            if node.strip():
                text_parts.append(node)
            return
        if isinstance(node, list):
            for item in node:
                _collect(item)
            return
        if not isinstance(node, dict):
            return

        if node.get("thought") is True:
            return
        ptype = str(node.get("type") or "").lower()
        if "thought" in ptype or "reasoning" in ptype:
            return

        for key in ("text", "output_text", "value"):
            val = node.get(key)
            if isinstance(val, str) and val.strip():
                text_parts.append(val)
                break

        for nested_key in ("content", "parts", "outputs", "output", "message"):
            nested = node.get(nested_key)
            if nested is not None:
                _collect(nested)

    for container_key in ("outputs", "output", "result", "response"):
        container = data.get(container_key)
        if container is not None:
            _collect(container)

    if not text_parts:
        for cand in data.get("candidates") or []:
            if isinstance(cand, dict):
                _collect(cand.get("content"))

    return "\n".join(p.strip() for p in text_parts if p and p.strip()).strip()


def _post_json_with_retries(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    max_retries: int,
    timeout_sec: int,
) -> dict[str, Any]:
    body_bytes = json.dumps(payload).encode("utf-8")
    last_exc: Exception | None = None

    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=body_bytes, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            last_exc = RuntimeError(f"Gemini API HTTP {exc.code}: {err_body}")
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = (
                    float(retry_after)
                    if (retry_after and retry_after.isdigit())
                    else min(30.0, 2.5 * (2**attempt))
                )
                time.sleep(wait_s)
                continue
            raise last_exc from exc
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            last_exc = RuntimeError(f"Gemini API network/timeout error: {exc}")
            if attempt < max_retries:
                time.sleep(min(20.0, 2.0 * (2**attempt)))
                continue
            raise last_exc from exc

    assert last_exc is not None
    raise last_exc


def _call_gemini_generate_content(
    prompt: str,
    image_b64: str,
    api_key: str,
    model: str,
    max_retries: int,
    timeout_sec: int,
) -> dict[str, Any]:
    clean_model = model.removeprefix("models/")
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{urllib.parse.quote(clean_model, safe='')}:generateContent"
    )
    payload = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/png", "data": image_b64}},
                ],
            }
        ],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
        },
    }
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    return _post_json_with_retries(
        url=url,
        payload=payload,
        headers=headers,
        max_retries=max_retries,
        timeout_sec=timeout_sec,
    )


def _build_remediation_prompt(body_text: str, failure_reasons: list[str]) -> str:
    return (
        "You are auditing an English STEM exam question against its 300 DPI ground-truth image.\n"
        "Fix ONLY OCR, math symbol, fraction, exponent, and wording mistakes by reading the image.\n"
        "STRICT RULES:\n"
        "1. Preserve ONLY the exact [[IMG:<uuid>]] and [[TBL:<uuid>]] tokens already present in Current extracted text on their own lines; NEVER invent new [[IMG:...]] or [[TBL:...]] tags.\n"
        "2. Use ONLY basic KaTeX LaTeX ($...$ / $$...$$): \\frac, \\sqrt, \\theta, \\pi, \\alpha, \\beta, \\sin, \\cos, \\tan, \\cot, \\sec, \\angle, \\triangle, \\circ, \\times, \\pm, \\leq, \\geq, \\neq, \\text. NEVER use \\dots, \\ldots, \\cdots, \\widehat, \\widetilde, \\mathrm, \\mathbf, or \\operatorname (use plain '...' for ellipses and '\\angle' for angles).\n"
        "3. Omit CBSE page footers/chrome (P.T.O., Q.P. Code, Page X of Y) and do NOT add a leading question number if Current extracted text does not start with one.\n"
        "4. Return ONLY valid JSON with properly escaped backslashes: {\"corrected_body_text\": \"...\"}\n\n"
        f"Quarantine failure reasons: {json.dumps(failure_reasons)}\n"
        f"Current extracted text:\n{body_text}"
    )


def _call_openai_compatible_vision(
    image_bytes: bytes,
    body_text: str,
    failure_reasons: list[str],
    base_url: str,
    api_key: str,
    model: str = "deepseek-ocr",
    max_retries: int = 3,
    timeout_sec: int = 120,
) -> str:
    """Call an OpenAI-compatible /v1/chat/completions vision endpoint (e.g. Ollama, vLLM DeepSeek-OCR, LM Studio)."""
    prompt = _build_remediation_prompt(body_text, failure_reasons)
    image_b64 = base64.b64encode(image_bytes).decode("ascii")
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                    },
                ],
            }
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    data = _post_json_with_retries(
        url=endpoint,
        payload=payload,
        headers=headers,
        max_retries=max_retries,
        timeout_sec=timeout_sec,
    )
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"OpenAI-compatible vision endpoint returned no choices: {json.dumps(data)[:250]}")
    msg_content = ((choices[0].get("message") or {}).get("content")) or ""
    if isinstance(msg_content, list):
        raw_text = "\n".join(str(p.get("text", "")) for p in msg_content if isinstance(p, dict)).strip()
    else:
        raw_text = str(msg_content).strip()
    if not raw_text:
        raise RuntimeError("OpenAI-compatible vision endpoint returned empty content")

    try:
        parsed = _parse_gemini_json_response(raw_text)
    except Exception:
        # Allow local OCR endpoints that return plain text/markdown directly instead of JSON
        parsed = _repair_latex_control_chars(CODE_FENCE_RE.sub("", raw_text).strip())
    return _sanitize_corrected_text(parsed, body_text)


def _call_gemini_vision(
    image_bytes: bytes,
    body_text: str,
    failure_reasons: list[str],
    api_key: str,
    model: str = "gemini-3.5-flash-lite",
    max_retries: int = 3,
    timeout_sec: int = 60,
) -> str:
    """Ask Gemini Vision to transcribe ONLY OCR/math errors visible in the 300 DPI crop."""
    prompt = _build_remediation_prompt(body_text, failure_reasons)

    image_b64 = base64.b64encode(image_bytes).decode("ascii")
    data: dict[str, Any] = {}
    raw_text = ""
    interactions_err: Exception | None = None

    if model not in _PREFER_GENERATE_CONTENT_MODELS:
        interactions_payload = {
            "model": model,
            "input": [
                {"type": "text", "text": prompt},
                {
                    "type": "image",
                    "mime_type": "image/png",
                    "data": image_b64,
                },
            ],
            "generation_config": {"temperature": 0.0},
        }
        interactions_headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
            "Api-Revision": "2026-05-20",
        }
        try:
            data = _post_json_with_retries(
                url="https://generativelanguage.googleapis.com/v1beta/interactions",
                payload=interactions_payload,
                headers=interactions_headers,
                max_retries=0,
                timeout_sec=min(timeout_sec, 25),
            )
            if data.get("error"):
                interactions_err = RuntimeError(f"Gemini Interactions API error: {data['error']}")
            elif str(data.get("status") or "").lower() == "failed":
                interactions_err = RuntimeError(
                    f"Gemini Interactions API status=failed: {json.dumps(data)[:300]}"
                )
            else:
                raw_text = _extract_gemini_text(data)
        except Exception as exc:
            interactions_err = exc

    if not raw_text:
        try:
            gc_data = _call_gemini_generate_content(
                prompt=prompt,
                image_b64=image_b64,
                api_key=api_key,
                model=model,
                max_retries=max_retries,
                timeout_sec=timeout_sec,
            )
            raw_text = _extract_gemini_text(gc_data)
            if not raw_text:
                keys_info = list(gc_data.keys()) if isinstance(gc_data, dict) else type(gc_data).__name__
                raise RuntimeError(
                    f"Gemini generateContent returned no text output (keys={keys_info}, sample={json.dumps(gc_data)[:250]})"
                )
            _PREFER_GENERATE_CONTENT_MODELS.add(model)
        except Exception as gc_exc:
            if interactions_err is not None:
                raise RuntimeError(
                    f"Interactions API failed ({interactions_err}); generateContent fallback failed ({gc_exc})"
                ) from gc_exc
            keys_info = list(data.keys()) if isinstance(data, dict) else type(data).__name__
            raise RuntimeError(
                f"Gemini Interactions API returned no text output (keys={keys_info}); generateContent fallback failed ({gc_exc})"
            ) from gc_exc

    parsed = _parse_gemini_json_response(raw_text)
    return _sanitize_corrected_text(parsed, body_text)


def _format_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    mins, rem = divmod(sec, 60)
    return f"{mins}m {rem:02d}s" if mins else f"{rem}s"


def remediate_quarantined_questions(
    repo: QuestionBankRepository,
    store: ObjectStore,
    settings: Settings,
    api_key: str = "",
    doc_id: UUID | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    vision_fn: Any | None = None,
    auto_approve: bool | None = None,
    learn_rules: bool | None = None,
    progress_fn: Callable[[dict[str, Any]], None] | None = None,
    backend: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """
    Correct quarantined questions using Vision OCR (Gemini API or OpenAI-compatible DeepSeek-OCR/Ollama/vLLM)
    on 300 DPI ground-truth crops, re-validate via the Sanctity Gate, persist verified rows, and learn future rules.
    """
    active_backend = (backend or getattr(settings, "remediator_backend", "gemini")).strip().lower()
    if active_backend not in ("gemini", "openai_compatible"):
        raise ValueError(f"Unsupported remediator_backend: {active_backend}")
    if active_backend == "gemini" and not api_key and vision_fn is None:
        raise ValueError("Gemini API key is required (set GEMINI_API_KEY or pass --api-key)")

    active_model = model or (
        getattr(settings, "vision_model", "deepseek-ocr")
        if active_backend == "openai_compatible"
        else settings.gemini_model
    )
    active_base_url = base_url or getattr(settings, "vision_api_base_url", "http://127.0.0.1:11434/v1")
    active_key = api_key or (
        getattr(settings, "vision_api_key", "") if active_backend == "openai_compatible" else ""
    )

    should_approve = getattr(settings, "gemini_auto_approve", True) if auto_approve is None else auto_approve
    should_learn = getattr(settings, "gemini_learn_rules", True) if learn_rules is None else learn_rules
    delay_sec = float(getattr(settings, "gemini_request_delay_sec", 0.0) or 0.0)
    max_retries = int(getattr(settings, "gemini_max_retries", 3))
    timeout_sec = int(getattr(settings, "gemini_timeout_sec", 60))
    live_cli_log = vision_fn is None

    full_queue = repo.list_quarantine_queue(doc_id=doc_id)
    skipped_perimeter = 0
    remediable_queue = []
    for item in full_queue:
        if any("has ink touching perimeter" in r.lower() for r in (item.failure_reasons or [])):
            skipped_perimeter += 1
            continue
        remediable_queue.append(item)

    queue = remediable_queue[:limit] if (limit is not None and limit > 0) else remediable_queue

    total = len(queue)
    batch_start = time.monotonic()
    if live_cli_log:
        print(
            f"[Remediator] Queue: {len(full_queue)} total | {skipped_perimeter} skipped (image perimeter -> /review) | "
            f"{len(remediable_queue)} text/math remediable | processing {total} "
            f"(backend={active_backend}, model={active_model}, dry_run={dry_run}, auto_approve={should_approve})",
            flush=True,
        )

    existing_rules = load_learned_rules(settings.learned_rules_path)
    existing_patterns = {r.pattern for r in existing_rules}
    newly_learned: list[LearnedRule] = []
    results: list[dict[str, Any]] = []
    fixed_count = 0
    failed_count = 0

    try:
        for idx_item, item in enumerate(queue):
            item_start = time.monotonic()
            short_id = str(item.question_id)[:8]
            if live_cli_log:
                print(
                    f"[{idx_item + 1:02d}/{total:02d}] Q.{item.question_no} ({short_id}) -> calling Gemini...",
                    end=" ",
                    flush=True,
                )
            if idx_item > 0 and vision_fn is None and delay_sec > 0:
                time.sleep(delay_sec)
            try:
                crop_bytes = store.get_bytes(item.source_crop_url)
                if vision_fn is not None:
                    corrected_text = vision_fn(
                        image_bytes=crop_bytes,
                        body_text=item.body_text,
                        failure_reasons=item.failure_reasons,
                        api_key=active_key,
                        model=active_model,
                    )
                elif active_backend == "openai_compatible":
                    corrected_text = _call_openai_compatible_vision(
                        image_bytes=crop_bytes,
                        body_text=item.body_text,
                        failure_reasons=item.failure_reasons,
                        base_url=active_base_url,
                        api_key=active_key,
                        model=active_model,
                        max_retries=max_retries,
                        timeout_sec=max(timeout_sec, 120),
                    )
                else:
                    corrected_text = _call_gemini_vision(
                        image_bytes=crop_bytes,
                        body_text=item.body_text,
                        failure_reasons=item.failure_reasons,
                        api_key=active_key,
                        model=active_model,
                        max_retries=max_retries,
                        timeout_sec=timeout_sec,
                    )

                latex_chk = validate_latex_in_text(corrected_text, settings.katex_cli_path)
                if not latex_chk.passed:
                    failed_count += 1
                    reason = f"LaTeX check failed: {latex_chk.reason}"
                    results.append(
                        {
                            "question_id": str(item.question_id),
                            "question_no": item.question_no,
                            "status": "rejected",
                            "reason": reason,
                        }
                    )
                    if live_cli_log:
                        elapsed = time.monotonic() - batch_start
                        eta = (elapsed / (idx_item + 1)) * (total - idx_item - 1)
                        print(
                            f"REJECTED ({time.monotonic() - item_start:.1f}s): {reason[:80]} | "
                            f"ok={fixed_count} fail={failed_count} | ETA {_format_duration(eta)}",
                            flush=True,
                        )
                    continue

                candidate = ExtractedQuestion(
                    question_id=item.question_id,
                    doc_id=item.doc_id,
                    question_no=item.question_no,
                    question_order=item.question_order,
                    body_text=corrected_text,
                    source_pages=item.source_pages,
                    source_crop_url=item.source_crop_url,
                    content_sha256="pending",
                    min_confidence=1.0,
                    assets=[
                        ExtractedAsset(
                            asset_id=a.asset_id,
                            asset_type=a.asset_type,
                            position_index=idx,
                            image_url=a.image_url,
                            table_html=a.table_html,
                            table_json=a.table_json,
                            anchor_line_before=None,
                            anchor_line_after=None,
                            bbox=a.bbox,
                            confidence=1.0,
                        )
                        for idx, a in enumerate(item.assets)
                    ],
                )
                struct_chk = check_confidence_and_tables(candidate, settings)
                if not struct_chk.passed:
                    failed_count += 1
                    reason = f"Sanctity check failed: {struct_chk.reason}"
                    results.append(
                        {
                            "question_id": str(item.question_id),
                            "question_no": item.question_no,
                            "status": "rejected",
                            "reason": reason,
                        }
                    )
                    if live_cli_log:
                        elapsed = time.monotonic() - batch_start
                        eta = (elapsed / (idx_item + 1)) * (total - idx_item - 1)
                        print(
                            f"REJECTED ({time.monotonic() - item_start:.1f}s): {reason[:80]} | "
                            f"ok={fixed_count} fail={failed_count} | ETA {_format_duration(eta)}",
                            flush=True,
                        )
                    continue

                added_for_q: list[LearnedRule] = []
                if should_learn:
                    candidate_rules = extract_candidate_rules(
                        item.body_text, corrected_text, str(item.question_id)
                    )
                    added_for_q = [r for r in candidate_rules if r.pattern not in existing_patterns]
                    for r in added_for_q:
                        existing_patterns.add(r.pattern)
                        existing_rules.append(r)
                        newly_learned.append(r)

                if not dry_run and should_approve:
                    reval = QuestionValidationResult(
                        question_id=item.question_id,
                        question_no=item.question_no,
                        passed=True,
                        checks=[latex_chk, struct_chk],
                        failure_reasons=[],
                    )
                    repo.approve_question(
                        question_id=item.question_id,
                        updated_body_text=corrected_text,
                        reviewer=f"{active_backend}:{active_model}",
                        revalidation=reval,
                    )

                fixed_count += 1
                status_label = (
                    "dry_run_ok"
                    if dry_run
                    else (QuestionStatus.VERIFIED.value if should_approve else "suggested_pending_review")
                )
                results.append(
                    {
                        "question_id": str(item.question_id),
                        "question_no": item.question_no,
                        "status": status_label,
                        "corrected_body_text": corrected_text if (dry_run or not should_approve) else None,
                        "rules_learned": [f"{r.pattern} -> {r.replacement}" for r in added_for_q],
                    }
                )
                if live_cli_log:
                    elapsed = time.monotonic() - batch_start
                    eta = (elapsed / (idx_item + 1)) * (total - idx_item - 1)
                    print(
                        f"{status_label.upper()} ({time.monotonic() - item_start:.1f}s) | "
                        f"ok={fixed_count} fail={failed_count} rules=+{len(newly_learned)} | "
                        f"ETA {_format_duration(eta)}",
                        flush=True,
                    )
            except Exception as exc:
                failed_count += 1
                results.append(
                    {
                        "question_id": str(item.question_id),
                        "question_no": item.question_no,
                        "status": "error",
                        "reason": str(exc),
                    }
                )
                if live_cli_log:
                    elapsed = time.monotonic() - batch_start
                    eta = (elapsed / (idx_item + 1)) * (total - idx_item - 1)
                    print(
                        f"ERROR ({time.monotonic() - item_start:.1f}s): {str(exc)[:85]} | "
                        f"ok={fixed_count} fail={failed_count} | ETA {_format_duration(eta)}",
                        flush=True,
                    )

            if progress_fn is not None:
                progress_fn(
                    {
                        "index": idx_item + 1,
                        "total": total,
                        "question_id": str(item.question_id),
                        "question_no": item.question_no,
                        "verified": fixed_count if should_approve else 0,
                        "failed": failed_count,
                    }
                )
    except KeyboardInterrupt:
        if live_cli_log:
            print(
                f"\n[Remediator] Interrupted by user after {len(results)}/{total} items "
                f"(already saved to DB: {fixed_count if should_approve else 0}).",
                flush=True,
            )
    finally:
        if newly_learned and not dry_run and should_learn:
            save_learned_rules(settings.learned_rules_path, existing_rules)

    return {
        "processed": len(results),
        "skipped_perimeter": skipped_perimeter,
        "verified": fixed_count if should_approve else 0,
        "suggested": fixed_count if not should_approve else 0,
        "failed": failed_count,
        "new_rules_count": len(newly_learned),
        "learned_rules_path": str(settings.learned_rules_path),
        "new_rules": [
            {"pattern": r.pattern, "replacement": r.replacement, "reason": r.reason}
            for r in newly_learned
        ],
        "results": results,
    }