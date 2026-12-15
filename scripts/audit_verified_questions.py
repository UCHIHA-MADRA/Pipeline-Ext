from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
import pathlib
import random
import re
import sqlite3
from typing import Any
from uuid import uuid4

from stem_pipeline.config import get_settings
from stem_pipeline.pipeline.gemini_remediator import (
    _call_gemini_generate_content,
    _extract_gemini_text,
)
from stem_pipeline.pipeline.validator import validate_latex_in_text
from stem_pipeline.storage.object_store import ObjectStore, create_object_store

ASSET_TOKEN_RE = re.compile(r"\[\[(IMG|TBL):([0-9a-fA-F-]+)\]\]")
OPT_LINE_RE = re.compile(r"(?:^|\n|\s{2,})\(([a-dA-D])\)(?:\s|$)")
CHROME_RE = re.compile(
    r"(?:P\.T\.O\.|Q\.P\.\s*Code|Question\s+numbers?\s+\d+\s+to\s+\d+|Page\s+\d+\s+of\s+\d+|\bSECTION\s*[-–:]?\s*[A-E]\b|(?:^|\n)\s*(?:30|430)/\d/\d\b)",
    re.IGNORECASE,
)
AR_DIRECTIONS_RE = re.compile(
    r"(?:Directions\s*:|In\s+question\s+numbers?\s+19\s+and\s+20|statement\s+of\s+Assertion\s*\(A\)\s+is\s+followed\s+by\s+a\s+statement\s+of\s+Reason\s*\(R\))",
    re.IGNORECASE,
)
OCR_MATH_BUG_RE = re.compile(
    r"\b(?:sin|cos|tan|cot|sec|cosec)\s*0\b|(?:^|\s)V\d|\bTr\s*2\b|[\u0900-\u097f\u4e00-\u9fff\ue000-\uf8ff\ufffd]"
)
EMBEDDED_QNO_RE = re.compile(r"\n\s*(\d{1,2})\.\s+[A-Z]")


def _load_api_key(settings: Any) -> str:
    key = (getattr(settings, "gemini_api_key", "") or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not key and pathlib.Path(".env").exists():
        for line in pathlib.Path(".env").read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("GEMINI_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    return key


def audit_deterministic(
    q: dict[str, Any],
    asset_ids: set[str],
    katex_cli_path: Any,
) -> list[str]:
    issues: list[str] = []
    body = (q["body_text"] or "").strip()
    q_int = int(q["question_no"]) if str(q["question_no"]).isdigit() else None

    if len(body) < 25 and not asset_ids:
        issues.append(f"TOO_SHORT ({len(body)} chars)")

    stripped = body.replace(r"\$", "").replace("$$", "")
    if stripped.count("$") % 2 != 0:
        issues.append("UNBALANCED_LATEX_DOLLAR")

    latex_chk = validate_latex_in_text(body, katex_cli_path)
    if not latex_chk.passed:
        issues.append(f"LATEX_INVALID: {latex_chk.reason}")

    m_ocr = OCR_MATH_BUG_RE.search(body)
    if m_ocr:
        issues.append(f"OCR_ARTIFACT: {m_ocr.group(0)!r}")

    m_chrome = CHROME_RE.search(body)
    if m_chrome:
        issues.append(f"LEAKED_CHROME: {m_chrome.group(0)!r}")

    body_for_mcq = body
    m_ar = AR_DIRECTIONS_RE.search(body)
    if m_ar:
        body_for_mcq = body[: m_ar.start()]
        if q_int is not None and q_int not in (19, 20):
            issues.append("LEAKED_AR_DIRECTIONS (Q.19-20 preamble attached)")

    opts = [m.lower() for m in OPT_LINE_RE.findall(body_for_mcq)]
    if opts.count("c") >= 2 or opts.count("d") >= 2 or len(opts) >= 6:
        issues.append(f"POSSIBLE_MERGED_MCQ (options={opts})")
    elif set(opts) and len(set(opts)) in (2, 3) and ("c" in opts or "d" in opts):
        missing = sorted({"a", "b", "c", "d"} - set(opts))
        if missing:
            issues.append(f"INCOMPLETE_MCQ_OPTIONS (missing={missing})")

    for m_qno in EMBEDDED_QNO_RE.finditer(body_for_mcq):
        found_no = int(m_qno.group(1))
        if q_int is not None and found_no == q_int + 1:
            issues.append(f"EMBEDDED_NEXT_QNO (found '{found_no}.' inside Q.{q_int})")
            break

    tokens = {aid for _, aid in ASSET_TOKEN_RE.findall(body)}
    missing_tokens = asset_ids - tokens
    dangling_tokens = tokens - asset_ids
    if missing_tokens:
        issues.append(f"MISSING_ASSET_ANCHOR ({len(missing_tokens)})")
    if dangling_tokens:
        issues.append(f"DANGLING_ASSET_ANCHOR ({len(dangling_tokens)})")

    return issues


def vision_audit_question(
    q: dict[str, Any],
    store: ObjectStore,
    api_key: str,
    model: str,
) -> dict[str, Any]:
    crop_url = q.get("source_crop_url") or ""
    if not crop_url:
        return {"verdict": "SKIP", "errors": ["No source_crop_url stored"]}
    try:
        crop_bytes = store.get_bytes(crop_url)
    except Exception as exc:
        return {"verdict": "SKIP", "errors": [f"Crop unavailable: {exc}"]}

    prompt = (
        "You are a strict STEM exam QA auditor. Compare STORED TEXT against the 300 DPI ground-truth image.\n"
        "Ignore minor whitespace or valid LaTeX formatting differences, and ignore [[IMG:...]]/[[TBL:...]] tokens.\n"
        "Set verdict='FAIL' ONLY for real factual, mathematical, or structural errors:\n"
        "- wrong number, sign, variable, exponent, fraction, trig function, or unit\n"
        "- missing sentence, missing sub-part, missing/corrupted MCQ option, or two questions merged together\n"
        "- leaked Hindi/Devanagari or CBSE page footer (P.T.O., Q.P. Code, Section header)\n"
        "Set verdict='MINOR' for harmless typos/punctuation, or 'PASS' if mathematically exact.\n"
        'Return ONLY JSON: {"verdict": "PASS|MINOR|FAIL", "errors": ["..."]}\n\n'
        f"Question No: {q['question_no']}\n"
        f"STORED TEXT:\n{q['body_text']}"
    )
    img_b64 = base64.b64encode(crop_bytes).decode("ascii")
    resp = _call_gemini_generate_content(prompt, img_b64, api_key, model, max_retries=3, timeout_sec=60)
    raw = _extract_gemini_text(resp).strip()
    start, end = raw.find("{"), raw.rfind("}")
    parsed = json.loads(raw[start : end + 1] if start >= 0 and end > start else raw)
    return {
        "verdict": str(parsed.get("verdict", "FAIL")).upper(),
        "errors": [str(e) for e in (parsed.get("errors") or [])],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit VERIFIED questions for silent defects.")
    parser.add_argument("--db-path", type=pathlib.Path, default=pathlib.Path(r"data\stem_qbank.db"))
    parser.add_argument("--vision-flagged", action="store_true", help="Run Gemini Vision audit on deterministic flags.")
    parser.add_argument("--vision-sample", type=int, default=0, help="Randomly vision-audit N clean VERIFIED questions.")
    parser.add_argument("--demote-failed", action="store_true", help="Demote vision-FAIL questions back to pending_review.")
    parser.add_argument("--output", type=pathlib.Path, default=pathlib.Path("verified_audit_report.json"))
    args = parser.parse_args()

    settings = get_settings()
    store = create_object_store(settings)
    conn = sqlite3.connect(str(args.db_path))
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()

    docs = {r["doc_id"]: r["filename"] for r in cur.execute("SELECT doc_id, filename FROM documents")}
    assets_by_q: dict[str, set[str]] = defaultdict(set)
    for r in cur.execute("SELECT question_id, asset_id FROM question_assets"):
        assets_by_q[str(r["question_id"])].add(str(r["asset_id"]))

    verified_rows = [
        dict(r)
        for r in cur.execute(
            "SELECT * FROM questions WHERE UPPER(status) = 'VERIFIED' ORDER BY doc_id, question_order"
        ).fetchall()
    ]

    all_qnos_by_doc: dict[str, set[int]] = defaultdict(set)
    for r in cur.execute("SELECT doc_id, question_no FROM questions"):
        if str(r["question_no"]).isdigit():
            all_qnos_by_doc[str(r["doc_id"])].add(int(r["question_no"]))

    seq_gaps: dict[str, list[int]] = {}
    for did, qnos in all_qnos_by_doc.items():
        if not qnos:
            continue
        missing = sorted(set(range(1, max(qnos) + 1)) - qnos)
        if missing:
            seq_gaps[docs.get(did, did)] = missing

    flagged: list[dict[str, Any]] = []
    clean: list[dict[str, Any]] = []
    for q in verified_rows:
        issues = audit_deterministic(q, assets_by_q[str(q["question_id"])], settings.katex_cli_path)
        if issues:
            flagged.append(
                {
                    "question_id": str(q["question_id"]),
                    "doc_id": str(q["doc_id"]),
                    "filename": docs.get(q["doc_id"], ""),
                    "question_no": q["question_no"],
                    "issues": issues,
                }
            )
        else:
            clean.append(q)

    print(f"=== DETERMINISTIC AUDIT OF {len(verified_rows)} VERIFIED QUESTIONS ===")
    print(f"  Clean:   {len(clean)}")
    print(f"  Flagged: {len(flagged)}")
    print(f"  Docs with missing Q-numbers: {len(seq_gaps)}")
    for item in flagged[:25]:
        print(f"    [FLAG] {item['filename']} Q.{item['question_no']} ({item['question_id'][:8]}): {item['issues']}")

    vision_results: list[dict[str, Any]] = []
    demoted_ids: list[str] = []

    if args.vision_flagged or args.vision_sample > 0:
        api_key = _load_api_key(settings)
        model = getattr(settings, "gemini_model", "gemini-3.5-flash-lite")
        by_id = {str(q["question_id"]): q for q in verified_rows}

        targets: list[tuple[str, dict[str, Any]]] = []
        if args.vision_flagged:
            targets.extend(("flagged", by_id[f["question_id"]]) for f in flagged)
        if args.vision_sample > 0 and clean:
            rng = random.Random(42)
            sample = rng.sample(clean, min(args.vision_sample, len(clean)))
            targets.extend(("random_clean", q) for q in sample)

        print(f"\n=== GEMINI VISION GROUND-TRUTH AUDIT ({len(targets)} questions via ObjectStore) ===", flush=True)
        pass_cnt = minor_cnt = fail_cnt = err_cnt = 0
        try:
            for idx, (bucket, q) in enumerate(targets, start=1):
                try:
                    res = vision_audit_question(q, store, api_key, model)
                except Exception as exc:
                    res = {"verdict": "ERROR", "errors": [str(exc)[:180]]}

                verdict = res["verdict"]
                if verdict == "PASS":
                    pass_cnt += 1
                elif verdict == "MINOR":
                    minor_cnt += 1
                elif verdict == "FAIL":
                    fail_cnt += 1
                else:
                    err_cnt += 1

                print(
                    f"  [{idx:02d}/{len(targets):02d}] ({bucket}) {docs.get(q['doc_id'], '')} "
                    f"Q.{q['question_no']} -> {verdict}"
                    + (f": {res['errors']}" if res["errors"] else ""),
                    flush=True,
                )
                vision_results.append(
                    {
                        "bucket": bucket,
                        "question_id": str(q["question_id"]),
                        "filename": docs.get(q["doc_id"], ""),
                        "question_no": q["question_no"],
                        **res,
                    }
                )
                if args.demote_failed and verdict == "FAIL":
                    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                    reasons = res["errors"] or ["Failed Gemini Vision ground-truth audit"]
                    cur.execute(
                        "UPDATE questions SET status = 'pending_review' WHERE question_id = ?",
                        (str(q["question_id"]),),
                    )
                    cur.execute(
                        """
                        INSERT INTO validation_reports
                            (report_id, doc_id, question_id, passed, checks_json, failure_reasons, reviewed_by, reviewed_at, created_at)
                        VALUES (?, ?, ?, 0, ?, ?, ?, NULL, ?)
                        """,
                        (
                            str(uuid4()),
                            str(q["doc_id"]),
                            str(q["question_id"]),
                            json.dumps([{"name": f"vision_audit:{model}", "passed": False, "reason": "; ".join(reasons)}]),
                            json.dumps(reasons, ensure_ascii=False),
                            f"vision_audit:{model}",
                            now_str,
                        ),
                    )
                    conn.commit()
                    demoted_ids.append(str(q["question_id"]))
        except KeyboardInterrupt:
            print("\nInterrupted by user — saving partial report.", flush=True)

        audited_total = pass_cnt + minor_cnt + fail_cnt
        if audited_total:
            prec = 100.0 * (pass_cnt + minor_cnt) / audited_total
            print(
                f"Vision Audit Summary: PASS={pass_cnt}, MINOR={minor_cnt}, FAIL={fail_cnt}, ERROR={err_cnt} "
                f"(Non-fail precision: {prec:.1f}%)"
            )

    conn.close()
    report = {
        "total_verified": len(verified_rows),
        "deterministic_clean": len(clean),
        "deterministic_flagged": len(flagged),
        "sequence_gaps_by_doc": seq_gaps,
        "flagged_items": flagged,
        "vision_results": vision_results,
        "demoted_ids": demoted_ids,
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved full audit report to {args.output}")


if __name__ == "__main__":
    main()