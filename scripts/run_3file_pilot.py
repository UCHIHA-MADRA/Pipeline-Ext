"""Run a live HTTP 3-file CBSE Maths cohort pilot against the local FastAPI server."""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from pathlib import Path

PILOT_FILES = [
    "30-1-1P-Maths (Std)_X.pdf",
    "430-1-1_Mathematics Basic.pdf",
    "1171-1_30-4-1  (Mathematics Standard).pdf",
]

EMPTY_OPT_RE = re.compile(r"(?m)^\(([A-D])\)\s*$")
ANY_MATH_RE = re.compile(r"\$\$[\s\S]+?\$\$|\$[^$\n]+\$")


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def _load_pilot_pdfs(source: Path, only_patterns: list[str] | None = None) -> list[tuple[str, bytes]]:
    needles = [p.lower() for p in (only_patterns or []) if p.strip()]
    found: dict[str, bytes] = {}

    def _want(name: str) -> bool:
        if needles:
            low = name.lower()
            return any(n in low for n in needles)
        return name in PILOT_FILES

    if source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source, "r") as zf:
            for info in sorted(zf.infolist(), key=lambda i: i.filename):
                if not info.filename.lower().endswith(".pdf") or info.is_dir():
                    continue
                base = Path(info.filename).name
                if _want(base):
                    found[base] = zf.read(info.filename)
    elif source.is_dir():
        for pdf in sorted(source.rglob("*.pdf")):
            if _want(pdf.name):
                found[pdf.name] = pdf.read_bytes()
    else:
        raise FileNotFoundError(f"Source path not found: {source}")

    if needles:
        if not found:
            raise FileNotFoundError(f"No PDFs matched --only {only_patterns} in {source}")
        return sorted(found.items(), key=lambda kv: kv[0])

    missing = [name for name in PILOT_FILES if name not in found]
    if missing:
        raise FileNotFoundError(f"Missing pilot PDF(s) in {source}: {missing}")
    return [(name, found[name]) for name in PILOT_FILES]


def _http_json(url: str, method: str = "GET", payload: dict | None = None, timeout: int = 300) -> dict | list:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} on {method} {url}: {body}") from exc


def _http_bytes(url: str, payload: dict, timeout: int = 120) -> bytes:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} on POST {url}: {body}") from exc


def _post_multipart_pdf(
    base_url: str,
    filename: str,
    pdf_bytes: bytes,
    exam_year: int | None,
    standard: str = "10",
    force_reingest: bool = True,
) -> dict:
    boundary = f"----StemPilot{uuid.uuid4().hex}"
    parts: list[bytes] = []

    def _add_field(name: str, value: str) -> None:
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode("utf-8")
        )

    if exam_year is not None:
        _add_field("exam_year", str(exam_year))
    if standard:
        _add_field("standard", standard)

    parts.append(
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: application/pdf\r\n\r\n".encode("utf-8")
        + pdf_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)

    qs = urllib.parse.urlencode(
        {"english_only": "true", "force_reingest": "true" if force_reingest else "false"}
    )
    url = f"{base_url.rstrip('/')}/documents/ingest?{qs}"
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=900) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} ingesting {filename}: {err_body}") from exc


def _check_docx_export(
    base_url: str,
    samples: list[dict],
    out_path: Path,
) -> tuple[str, bool]:
    question_ids = [q["question_id"] for q in samples]
    docx_bytes = _http_bytes(
        f"{base_url.rstrip('/')}/questions/export-docx",
        {
            "question_ids": question_ids,
            "title": "CBSE Pilot Export Test",
            "include_marks": True,
        },
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(docx_bytes)
    with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as zf:
        xml_text = zf.read("word/document.xml").decode("utf-8", errors="replace")
        media_files = [n for n in zf.namelist() if n.startswith("word/media/")]
    omml_count = xml_text.count(":oMath")
    math_samples = sum(1 for q in samples if ANY_MATH_RE.search(q.get("body_text", "")))
    asset_samples = sum(1 for q in samples if q.get("assets"))
    omml_warning = math_samples > 0 and omml_count == 0
    summary = (
        f"saved={out_path.name} bytes={len(docx_bytes)} "
        f"omml_nodes={omml_count} (math_samples={math_samples}) "
        f"embedded_imgs={len(media_files)} (asset_samples={asset_samples})"
    )
    return summary, omml_warning


def main() -> int:
    _configure_stdio()
    parser = argparse.ArgumentParser(description="Run 3-file CBSE Maths pilot audit against local API.")
    parser.add_argument("source", type=Path, help="Path to Mathematics_Standard.zip or extracted folder")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--year", type=int, default=None, help="Optional exam year override (e.g. 2024)")
    parser.add_argument("--only", nargs="+", default=None, help="Optional filename substrings to override default 3 files")
    parser.add_argument("--no-force", action="store_true", help="Do not pass force_reingest=true")
    parser.add_argument("--output-docx", type=Path, default=Path("pilot_export_test.docx"))
    parser.add_argument("--copy-clipboard", action="store_true", help="Write 1 verified sample to Win11 clipboard")
    args = parser.parse_args()

    base = args.base_url.rstrip("/")
    health = _http_json(f"{base}/health")
    print(f"[HEALTH] {health}\n")

    pilot_pdfs = _load_pilot_pdfs(args.source, only_patterns=args.only)
    sample_verified_for_export: list[dict] = []
    integrity_failed = False

    for filename, pdf_bytes in pilot_pdfs:
        print("=" * 90)
        print(f"[INGEST] {filename} ({len(pdf_bytes) / (1024 * 1024):.2f} MB)")
        res = _post_multipart_pdf(
            base,
            filename,
            pdf_bytes,
            exam_year=args.year,
            force_reingest=not args.no_force,
        )
        doc_id = res["doc_id"]
        questions = res.get("questions", [])
        qnos = [q["question_no"] for q in questions]
        int_qnos = sorted({int(m.group(1)) for qn in qnos if (m := re.match(r"^(\d+)", qn))})
        expected = list(range(1, max(int_qnos, default=38) + 1))
        missing_qnos = [n for n in expected if n not in int_qnos]
        dup_qnos = [qn for qn in qnos if "#dup" in qn]

        empty_opts = [
            q["question_no"] for q in questions if EMPTY_OPT_RE.search(q.get("body_text", ""))
        ]
        vi_captured = [q["question_no"] for q in questions if q.get("vi_alternative_text")]
        with_marks = sum(1 for q in questions if q.get("marks_text"))
        with_assets = sum(1 for q in questions if q.get("assets"))
        with_or = sum(1 for q in questions if q.get("has_internal_or"))

        print(
            f"  meta: qp_code={res.get('qp_code')} subj={res.get('subject_code')} "
            f"set={res.get('set_no')} type={res.get('exam_type')} "
            f"year={res.get('exam_year')} std={res.get('standard')}"
        )
        print(
            f"  stats: pages={res.get('total_pages')} total_q={len(questions)} "
            f"verified={res.get('verified_count')} quarantined={res.get('quarantined_count')} "
            f"with_assets={with_assets} with_marks={with_marks} with_or={with_or}"
        )
        print(
            f"  sequence: min={min(int_qnos, default=0)} max={max(int_qnos, default=0)} "
            f"missing={missing_qnos} dups={dup_qnos}"
        )
        print(f"  guards: empty_mcq_opts={empty_opts} vi_isolated={vi_captured}")

        quarantine = _http_json(f"{base}/quarantine?doc_id={doc_id}")
        if quarantine:
            print(f"  quarantine_items ({len(quarantine)}):")
            for item in quarantine:
                preview = " ".join(item["body_text"].splitlines())[:110]
                print(f"    - Q.{item['question_no']}: {item['failure_reasons']}")
                print(f"      preview: {preview}")
        else:
            print("  quarantine_items: NONE (100% passed)")

        ver = [q for q in questions if q["status"] == "verified"]
        ranked = sorted(
            ver,
            key=lambda q: (bool(q.get("assets")), bool(ANY_MATH_RE.search(q.get("body_text", "")))),
            reverse=True,
        )
        if ranked:
            pick = ranked[0]
            try:
                chk = _http_json(f"{base}/questions/{pick['question_id']}/verify-integrity")
                ok = bool(chk.get("valid", chk.get("passed", chk.get("ok", False)))) if isinstance(chk, dict) else False
                print(f"  integrity: Q.{pick['question_no']} ok={ok} details={chk}")
                if not ok:
                    integrity_failed = True
            except Exception as exc:
                print(f"  integrity: Q.{pick['question_no']} CHECK_ERROR={exc}")
                integrity_failed = True
            sample_verified_for_export.append(pick)

    print("\n" + "=" * 90)
    if not sample_verified_for_export:
        print("[EXPORT] Skipped: no verified questions found across pilot files.")
        return 1 if integrity_failed else 0

    first_q = sample_verified_for_export[0]
    copy_qs = urllib.parse.urlencode(
        {"include_marks": "true", "write_clipboard": "true" if args.copy_clipboard else "false"}
    )
    copy_res = _http_json(
        f"{base}/questions/{first_q['question_id']}/copy-word?{copy_qs}",
        method="POST",
    )
    html_frag = str(copy_res.get("html_fragment", ""))
    print(
        f"[COPY-WORD] Q.{first_q['question_no']} copied={copy_res.get('copied')} "
        f"has_mathml={'<math' in html_frag} has_img={'<img' in html_frag}"
    )

    out_docx = args.output_docx.resolve()
    docx_report, omml_warning = _check_docx_export(base, sample_verified_for_export, out_docx)
    print(f"[EXPORT-DOCX] {docx_report}")
    if omml_warning:
        print("  WARNING: omml_nodes=0 despite LaTeX math in exported sample(s) — check MML2OMML.XSL / lxml OMML builder.")

    return 1 if integrity_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())