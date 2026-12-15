from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from uuid import UUID

import numpy as np
from PIL import Image

from stem_pipeline.config import Settings
from stem_pipeline.models import (
    AssetType,
    BlockType,
    ExtractedQuestion,
    LayoutBlock,
    PageArtifact,
    QuestionValidationResult,
    ValidationCheckResult,
)
from stem_pipeline.storage.object_store import LocalObjectStore

MATH_SEGMENT_RE = re.compile(r"\$\$([\s\S]*?)\$\$|\$([^$\n]+)\$")
BEGIN_ENV_RE = re.compile(r"\\begin\{([a-zA-Z*]+)\}")
END_ENV_RE = re.compile(r"\\end\{([a-zA-Z*]+)\}")
COMMAND_RE = re.compile(r"\\([a-zA-Z]+)")

# Standard KaTeX / LaTeX STEM macros accepted by the deterministic syntax checker
KNOWN_LATEX_MACROS: set[str] = {
    "frac", "dfrac", "tfrac", "sqrt", "sum", "prod", "int", "iint", "iiint", "oint",
    "lim", "limsup", "liminf", "sup", "inf", "max", "min", "arg", "det", "dim",
    "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan",
    "sinh", "cosh", "tanh", "log", "ln", "exp", "deg", "gcd",
    "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "zeta", "eta",
    "theta", "vartheta", "iota", "kappa", "lambda", "mu", "nu", "xi", "pi", "varpi",
    "rho", "sigma", "tau", "upsilon", "phi", "varphi", "chi", "psi", "omega",
    "Gamma", "Delta", "Theta", "Lambda", "Xi", "Pi", "Sigma", "Upsilon", "Phi", "Psi", "Omega",
    "left", "right", "big", "Big", "bigg", "Bigg", "cdot", "cdots", "ldots", "vdots", "ddots",
    "times", "div", "pm", "mp", "le", "leq", "ge", "geq", "ne", "neq", "approx", "equiv",
    "propto", "sim", "simeq", "cong", "infty", "partial", "nabla", "forall", "exists",
    "in", "notin", "subset", "subseteq", "supset", "supseteq", "cup", "cap", "setminus",
    "emptyset", "varnothing", "to", "rightarrow", "leftarrow", "Rightarrow", "Leftarrow",
    "leftrightarrow", "Leftrightarrow", "mapsto", "vec", "hat", "bar", "tilde", "overline",
    "underline", "dot", "ddot", "text", "mathrm", "mathbf", "mathit", "mathbb", "mathcal",
    "boldsymbol", "begin", "end", "quad", "qquad", "circ", "angle", "triangle", "perp",
    "parallel", "degree", "prime", "binom", "choose", "over", "atop",
    "overrightarrow", "overleftarrow", "therefore", "because", "measuredangle",
    "implies", "iff", "operatorname", "bmod", "pmod", "not", "phantom",
    "displaystyle", "textstyle", "scriptstyle", "space", "enspace", "thinspace",
}


def _strip_escaped_dollars(text: str) -> str:
    return text.replace(r"\$", "")


def _check_latex_expression(expr: str, katex_path: str | None) -> tuple[bool, str | None]:
    stripped = expr.strip()
    if not stripped:
        return False, "Empty LaTeX math block"

    # 1. Balanced curly braces (ignoring escaped \{ and \})
    depth = 0
    i = 0
    while i < len(stripped):
        ch = stripped[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False, f"Unmatched closing brace '}}' in: {stripped}"
        i += 1
    if depth != 0:
        return False, f"Unclosed brace '{{' in: {stripped}"

    # 2. Balanced \left and \right
    left_count = len(re.findall(r"\\left(?![a-zA-Z])", stripped))
    right_count = len(re.findall(r"\\right(?![a-zA-Z])", stripped))
    if left_count != right_count:
        return False, f"Unbalanced \\left ({left_count}) vs \\right ({right_count}) in: {stripped}"

    # 3. Balanced \begin{env} and \end{env}
    env_stack: list[str] = []
    for token in re.finditer(r"\\(begin|end)\{([a-zA-Z*]+)\}", stripped):
        kind, name = token.group(1), token.group(2)
        if kind == "begin":
            env_stack.append(name)
        else:
            if not env_stack or env_stack[-1] != name:
                return False, f"Mismatched \\end{{{name}}} in: {stripped}"
            env_stack.pop()
    if env_stack:
        return False, f"Unclosed LaTeX environment {env_stack[-1]} in: {stripped}"

    # 4. Macro sanity check (reject hallucinated/corrupted macros)
    for m in COMMAND_RE.finditer(stripped):
        macro = m.group(1)
        if macro not in KNOWN_LATEX_MACROS:
            return False, f"Unknown or unsupported LaTeX macro '\\{macro}' in: {stripped}"

    # 4b. Structural arity & double-exponent checks (catches malformed \frac{1} or x^2^3 offline)
    if re.search(r"\\(?:d|t)?frac\s*(?!\{)", stripped):
        return False, f"Malformed \\frac missing braced numerator in: {stripped}"
    for m in re.finditer(r"\\(?:d|t)?frac\b", stripped):
        pos = m.end()
        arg_count = 0
        while arg_count < 2:
            while pos < len(stripped) and stripped[pos].isspace():
                pos += 1
            if pos >= len(stripped) or stripped[pos] != "{":
                return False, f"\\frac missing argument #{arg_count + 1} in: {stripped}"
            d = 0
            while pos < len(stripped):
                if stripped[pos] == "\\":
                    pos += 2
                    continue
                if stripped[pos] == "{":
                    d += 1
                elif stripped[pos] == "}":
                    d -= 1
                    if d == 0:
                        pos += 1
                        break
                pos += 1
            arg_count += 1
    if re.search(r"\^(?:\{[^{}]*\}|[A-Za-z0-9])\s*\^", stripped):
        return False, f"Double superscript in LaTeX: {stripped}"

    # 5. Optional KaTeX CLI execution if installed
    if katex_path:
        try:
            proc = subprocess.run(
                [katex_path, "--display-mode"],
                input=stripped,
                text=True,
                capture_output=True,
                timeout=5,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or "KaTeX parse error").strip()
                return False, f"KaTeX error: {err}"
        except Exception as exc:
            return False, f"KaTeX invocation failed: {exc}"

    return True, None


def validate_latex_in_text(body_text: str, katex_cli_path: str = "katex") -> ValidationCheckResult:
    """Validate delimiter parity and every inline/display LaTeX block."""
    cleaned = _strip_escaped_dollars(body_text)
    without_display = re.sub(r"\$\$[\s\S]*?\$\$", "", cleaned)
    without_inline = re.sub(r"\$[^$\n]+\$", "", without_display)
    if "$" in without_inline:
        return ValidationCheckResult(
            check_name="latex_compile",
            passed=False,
            reason="Unmatched '$' math delimiter in question body",
            details={"stray_dollar": True},
        )

    katex_bin = shutil.which(katex_cli_path)
    exprs: list[str] = []
    for m in MATH_SEGMENT_RE.finditer(body_text):
        expr = m.group(1) if m.group(1) is not None else m.group(2)
        if expr is not None:
            exprs.append(expr)

    errors: list[str] = []
    for expr in exprs:
        ok, reason = _check_latex_expression(expr, katex_bin)
        if not ok and reason:
            errors.append(reason)

    return ValidationCheckResult(
        check_name="latex_compile",
        passed=len(errors) == 0,
        reason="; ".join(errors) if errors else None,
        details={
            "math_block_count": len(exprs),
            "katex_cli_used": katex_bin is not None,
            "errors": errors,
        },
    )


def audit_page_pixel_coverage(
    page_artifacts: dict[int, PageArtifact],
    all_blocks: list[LayoutBlock],
    settings: Settings,
) -> dict[int, ValidationCheckResult]:
    """Verify no non-whitespace ink regions inside page body were dropped by layout detector."""
    results: dict[int, ValidationCheckResult] = {}
    blocks_by_page: dict[int, list[LayoutBlock]] = {}
    for b in all_blocks:
        blocks_by_page.setdefault(b.page, []).append(b)

    for page_num, art in page_artifacts.items():
        img = Image.open(art.render_local_path).convert("L")
        arr = np.array(img)
        img.close()
        h_px, w_px = arr.shape

        top_cut = int(h_px * settings.header_footer_margin_ratio)
        bot_cut = int(h_px * (1.0 - settings.header_footer_margin_ratio))

        from stem_pipeline.pipeline.layout import find_horizontal_separator_row_bands

        body_ink = arr[top_cut:bot_cut, :] < 210
        for sy0, sy1 in find_horizontal_separator_row_bands(arr[top_cut:bot_cut, :] < 190, dpi=art.render_dpi):
            body_ink[max(0, sy0 - 1) : min(body_ink.shape[0], sy1 + 2), :] = False
        total_body_ink = int(body_ink.sum())
        total_body_pixels = max(1, (bot_cut - top_cut) * w_px)

        covered = np.zeros_like(body_ink, dtype=bool)
        pad = 4
        for blk in blocks_by_page.get(page_num, []):
            x0, y0, x1, y1 = blk.bbox.to_pixel_box(dpi=art.render_dpi)
            cy0 = max(0, y0 - pad - top_cut)
            cy1 = min(bot_cut - top_cut, y1 + pad - top_cut)
            cx0 = max(0, x0 - pad)
            cx1 = min(w_px, x1 + pad)
            if cy1 > cy0 and cx1 > cx0:
                covered[cy0:cy1, cx0:cx1] = True

        uncovered_ink = int((body_ink & (~covered)).sum())
        uncovered_area_ratio = uncovered_ink / float(total_body_pixels)
        uncovered_ink_fraction = (
            uncovered_ink / float(total_body_ink) if total_body_ink > 0 else 0.0
        )

        passed = (
            uncovered_area_ratio <= settings.max_uncovered_ink_ratio
            and uncovered_ink_fraction <= 0.08
        )
        results[page_num] = ValidationCheckResult(
            check_name="pixel_coverage",
            passed=passed,
            reason=(
                None
                if passed
                else (
                    f"Page {page_num} has uncovered ink region "
                    f"(ink_fraction={uncovered_ink_fraction:.3f}, area_ratio={uncovered_area_ratio:.4f})"
                )
            ),
            details={
                "page": page_num,
                "total_body_ink_px": total_body_ink,
                "uncovered_ink_px": uncovered_ink,
                "uncovered_ink_fraction": round(uncovered_ink_fraction, 4),
                "uncovered_area_ratio": round(uncovered_area_ratio, 5),
            },
        )
    return results


def _base_question_int(question_no: str) -> int | None:
    m = re.match(r"^(\d+)", question_no.strip())
    return int(m.group(1)) if m else None


def check_sequence_integrity(
    questions: list[ExtractedQuestion],
) -> dict[UUID, ValidationCheckResult]:
    """Verify monotonic question numbers (1, 2, 3...) with zero skipped or duplicate numbers."""
    def _canonical_qno(qno: str) -> str:
        return re.sub(r"#dup\d+$", "", qno)

    seen_counts: dict[str, int] = {}
    for q in questions:
        c_no = _canonical_qno(q.question_no)
        seen_counts[c_no] = seen_counts.get(c_no, 0) + 1

    results: dict[UUID, ValidationCheckResult] = {}
    prev_base: int | None = None

    for idx, q in enumerate(questions):
        reasons: list[str] = []
        canon_no = _canonical_qno(q.question_no)
        base = _base_question_int(canon_no)

        if canon_no == "0":
            reasons.append("Unanchored preamble/orphan content assigned question_no='0'")

        if "#dup" in q.question_no or seen_counts.get(canon_no, 0) > 1:
            reasons.append(f"Duplicate question_no '{canon_no}'")

        if base is None:
            reasons.append(f"Non-numeric question_no '{q.question_no}'")
        else:
            if idx == 0 and base != 1 and base != 0:
                reasons.append(f"Sequence starts at {base} instead of 1")
            elif prev_base is not None:
                if base < prev_base:
                    reasons.append(
                        f"Non-monotonic question number {q.question_no} after {prev_base}"
                    )
                elif base - prev_base > 1:
                    reasons.append(
                        f"Skipped question number(s) between {prev_base} and {q.question_no}"
                    )
            prev_base = base

        results[q.question_id] = ValidationCheckResult(
            check_name="sequence_integrity",
            passed=len(reasons) == 0,
            reason="; ".join(reasons) if reasons else None,
            details={"question_no": q.question_no, "question_order": q.question_order},
        )

    return results


def _check_crop_edge_clipping(image_path: Path, border_px: int = 2) -> bool:
    """Return True if dark ink touches the outer perimeter (clipped vertex label or border)."""
    if not image_path.exists():
        return False
    try:
        with Image.open(image_path) as img:
            arr = np.asarray(img.convert("L"))
    except Exception:
        return False
    if arr.shape[0] < border_px * 3 or arr.shape[1] < border_px * 3:
        return False
    ink = arr < 120
    top_hits = int(ink[:border_px, :].sum())
    bot_hits = int(ink[-border_px:, :].sum())
    left_hits = int(ink[:, :border_px].sum())
    right_hits = int(ink[:, -border_px:].sum())
    return max(top_hits, bot_hits, left_hits, right_hits) > 4


def check_confidence_and_tables(
    question: ExtractedQuestion, settings: Settings
) -> ValidationCheckResult:
    """Flag low-confidence OCR/math tokens, unresolved placeholders, or malformed tables."""
    reasons: list[str] = []

    if "[OCR_REQUIRED]" in question.body_text:
        reasons.append("Scanned text requires OCR or HITL transcription")
    if "[MATH_OCR_REQUIRED]" in question.body_text:
        reasons.append("Math block requires formula OCR or HITL transcription")

    if question.min_confidence < settings.min_ocr_confidence:
        reasons.append(
            f"Low extraction confidence {question.min_confidence:.2f} < {settings.min_ocr_confidence:.2f}"
        )

    # Reject Hindi/Devanagari, CJK hallucinations, Unicode replacement chars, or legacy-font PUA codepoints
    cjk_or_bad = re.findall(r"[\u0900-\u097f\u4e00-\u9fff\ufffd\ue000-\uf8ff]", question.body_text)
    if cjk_or_bad:
        reasons.append(
            f"Unexpected non-English/CJK, Hindi, PUA, or replacement character(s) in text: {''.join(cjk_or_bad[:4])}"
        )

    if re.search(
        r"\bP\.?\s*T\.?\s*O\.?\b|\bQ\.?\s*P\.?\s*Code\b|\b\d+\s*\|\s*P\s*a\s*g\s*e\b",
        question.body_text,
        re.IGNORECASE,
    ):
        reasons.append("Unstripped CBSE page chrome (P.T.O. / Q.P. Code / Page) leaked into question body")

    if re.search(r"(?:^|\s)`\s*\d", question.body_text):
        reasons.append("Unconverted Rupee Foradian backtick (`) before amount")

    # Reject remaining OCR digit/letter confusions & broken math tokens so they don't slip past >= 0.85 confidence
    if re.search(r"(?<![A-Za-z])\d[\d,]*[oO]+\d*(?![A-Za-z])", question.body_text):
        reasons.append("Suspicious 'o'/'O' letter inside numeric token (possible '0' or '°' misread)")
    if re.search(r"\\frac\{\.\d|\\frac\{[^}]*\}\{[.,]\}|\\frac\{[^}]*\bT\s*r\b", question.body_text):
        reasons.append("Broken or incomplete fraction numerator/denominator glyph")
    if re.search(r"\b(?:cm|mm|km|cosec|sec|sin|cos|tan|cot)\?", question.body_text) or re.search(
        r"(?<=[a-zA-Z])\s+\?\s+\d", question.body_text
    ):
        reasons.append("Suspicious '?' placeholder from missing superscript/currency symbol")
    if re.search(r'\b\d+"(?=\s|$|[a-z])', question.body_text):
        reasons.append("Suspicious quote '\"' attached to number (possible corrupted exponent)")
    if re.search(r"\b\d+\s*(?:cm|mm|km)[23]\b", question.body_text) or re.search(
        r"\b(?:sin|cos|tan|cot|sec|cosec|csc)[23]\b", question.body_text
    ):
        reasons.append("Unformatted power digit attached to unit or trig function (e.g. cm2 / tan2)")
    if re.search(r"[αβγθΑ-Ω]\?|\?[αβγθΑ-Ω]", question.body_text):
        reasons.append("Suspicious '?' placeholder next to Greek math symbol (possible corrupted exponent)")
    if re.search(r"(?:^|\s)V\d+(?:\s*[+\-=]|$)", question.body_text):
        reasons.append("Suspicious 'V' + digits token (possible broken square-root symbol)")
    if re.search(r"(?:^|\s)Z\s+[A-Z]{1,3}\b", question.body_text):
        reasons.append("Suspicious 'Z' before geometry vertex (possible missed '∠' angle symbol)")
    for raw_ln in question.body_text.splitlines():
        if re.search(r"\b[abc][12][xyz]?\b", raw_ln) and re.search(r"\b[abc][iIl][xyz]\b", raw_ln):
            reasons.append("Suspicious 'i'/'l' letter inside subscripted algebraic term (e.g. biy -> b1y)")
            break

    # Check MCQ option degree consistency, blank options, & leading-dot numeric OCR corruption
    all_upper_opts = re.findall(r"(?m)^\(([A-D])\)(.*)$", question.body_text)
    if len(all_upper_opts) >= 2:
        for lbl, tail in all_upper_opts:
            if not tail.strip():
                reasons.append(f"Empty MCQ option ({lbl}) with missing value")
            elif re.match(r"^[.,:;·•]{2,}", tail.strip()):
                reasons.append(f"Corrupted punctuation '{tail.strip()}' in option ({lbl})")

    opt_matches = re.findall(r"(?m)^\(([A-Da-d])\)\s+(.+)$", question.body_text)
    if len(opt_matches) >= 3:
        deg_opts = [val for _, val in opt_matches if "°" in val or r"\circ" in val]
        if len(deg_opts) >= 2:
            for lbl, val in opt_matches:
                if "°" not in val and r"\circ" not in val and re.search(r"\d", val):
                    reasons.append(
                        f"Option ({lbl}) '{val.strip()}' missing degree symbol present in sibling options"
                    )
        for lbl, val in opt_matches:
            if re.match(r"^\.\d+$", val.strip()):
                reasons.append(
                    f"Suspicious leading-dot numeric OCR token '{val.strip()}' in option ({lbl})"
                )

    local_store: LocalObjectStore | None = None
    if settings.storage_backend == "local":
        local_store = LocalObjectStore(settings.local_storage_dir, settings.s3_bucket)

    for asset in question.assets:
        if asset.confidence < settings.min_math_confidence:
            reasons.append(
                f"Low asset confidence ({asset.asset_type.value} {asset.asset_id}): {asset.confidence:.2f}"
            )
        if not asset.image_url:
            reasons.append(f"Missing 300 DPI crop image_url for asset {asset.asset_id}")

        token = (
            f"[[TBL:{asset.asset_id}]]"
            if asset.asset_type == AssetType.TABLE
            else f"[[IMG:{asset.asset_id}]]"
        )
        tok_pos = question.body_text.find(token)
        if tok_pos < 0:
            reasons.append(f"Missing inline anchor token {token} in body_text")
        else:
            before_seg = re.sub(
                r"(?:\s*\[\[(?:IMG|TBL):[^\]]+\]\]\s*)+$",
                "",
                question.body_text[:tok_pos],
            ).strip()
            after_seg = re.sub(
                r"^(?:\s*\[\[(?:IMG|TBL):[^\]]+\]\]\s*)+",
                "",
                question.body_text[tok_pos + len(token) :],
            ).strip()
            norm_before = re.sub(r"(?:\s*\$\$)+$", "", " ".join(before_seg.split()))
            norm_after = re.sub(r"^(?:\$\$\s*)+", "", " ".join(after_seg.split()))
            if asset.anchor_line_before is not None:
                exp_b = " ".join(asset.anchor_line_before.split())
                if not exp_b or not norm_before.endswith(exp_b):
                    reasons.append(
                        f"Anchor line before mismatch for {asset.asset_id}: stored={asset.anchor_line_before!r}"
                    )
            if asset.anchor_line_after is not None:
                exp_a = " ".join(asset.anchor_line_after.split())
                if not exp_a or not norm_after.startswith(exp_a):
                    reasons.append(
                        f"Anchor line after mismatch for {asset.asset_id}: stored={asset.anchor_line_after!r}"
                    )

        if local_store is not None and asset.image_url.startswith("local://"):
            try:
                crop_path = local_store._resolve_path(asset.image_url)
                if _check_crop_edge_clipping(crop_path):
                    reasons.append(
                        f"Cropped {asset.asset_type.value} {asset.asset_id} has ink touching perimeter (possible clipped label/border)"
                    )
            except Exception:
                pass

        if asset.asset_type == AssetType.TABLE:
            has_markup = bool((asset.table_html or "").strip()) or bool(asset.table_json)
            if has_markup:
                rows = (
                    asset.table_json.get("rows", [])
                    if isinstance(asset.table_json, dict)
                    else []
                )
                html_rows = len(
                    re.findall(r"<tr[^>]*>", asset.table_html or "", flags=re.IGNORECASE)
                )
                if not rows or html_rows == 0:
                    reasons.append(f"Empty table structure extracted for table {asset.asset_id}")
                elif len(rows) != html_rows:
                    reasons.append(
                        f"Table row mismatch for {asset.asset_id}: JSON={len(rows)} vs HTML={html_rows}"
                    )

    return ValidationCheckResult(
        check_name="confidence_threshold",
        passed=len(reasons) == 0,
        reason="; ".join(reasons) if reasons else None,
        details={
            "min_confidence": question.min_confidence,
            "asset_count": len(question.assets),
        },
    )


def run_sanctity_gate(
    questions: list[ExtractedQuestion],
    page_artifacts: dict[int, PageArtifact],
    all_blocks: list[LayoutBlock],
    settings: Settings,
) -> dict[UUID, QuestionValidationResult]:
    """Run all automated validators; any failure quarantines the question to pending_review."""
    seq_results = check_sequence_integrity(questions)
    coverage_by_page = audit_page_pixel_coverage(page_artifacts, all_blocks, settings)

    validations: dict[UUID, QuestionValidationResult] = {}
    for q in questions:
        seq_chk = seq_results[q.question_id]
        latex_chk = validate_latex_in_text(q.body_text, settings.katex_cli_path)
        conf_chk = check_confidence_and_tables(q, settings)

        # Page pixel coverage audit across every page this question touches
        page_chks = [coverage_by_page[p] for p in q.source_pages if p in coverage_by_page]
        cov_passed = all(c.passed for c in page_chks) if page_chks else True
        cov_reasons = [c.reason for c in page_chks if not c.passed and c.reason]
        cov_chk = ValidationCheckResult(
            check_name="pixel_coverage",
            passed=cov_passed,
            reason="; ".join(cov_reasons) if cov_reasons else None,
            details={"pages": [c.details for c in page_chks]},
        )

        checks = [seq_chk, latex_chk, cov_chk, conf_chk]
        failure_reasons = [c.reason for c in checks if not c.passed and c.reason]
        validations[q.question_id] = QuestionValidationResult(
            question_id=q.question_id,
            question_no=q.question_no,
            passed=len(failure_reasons) == 0,
            checks=checks,
            failure_reasons=failure_reasons,
        )

    return validations