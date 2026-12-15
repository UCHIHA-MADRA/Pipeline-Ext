"""Run an isolated, read-only-input ingestion pilot over PDF files, folders, or ZIP archives."""
from __future__ import annotations

import argparse
import io
import json
import re
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT / "src", PROJECT_ROOT):
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from stem_pipeline.config import Settings
from stem_pipeline.db.repository import QuestionBankRepository
from stem_pipeline.db.schema import create_db_engine, create_session_factory, init_db
from stem_pipeline.exporter.word_export import (
    build_cbse_word_fragment,
    copy_html_to_windows_clipboard,
    export_questions_to_docx,
)
from stem_pipeline.models import QuestionRetrievalResponse, QuestionStatus
from stem_pipeline.pipeline.orchestrator import PipelineOrchestrator
from stem_pipeline.storage.object_store import LocalObjectStore

EMPTY_OPT_RE = re.compile(r"(?m)^\(([A-D])\)\s*$")
ANY_MATH_RE = re.compile(r"\$\$[\s\S]+?\$\$|\$[^$\n]+\$")


def _read_pdfs(inputs: list[Path], only_patterns: list[str] | None = None) -> Iterator[tuple[str, bytes]]:
    needles = [p.lower() for p in (only_patterns or []) if p.strip()]

    def _matches(name: str) -> bool:
        if not needles:
            return True
        low = name.lower()
        return any(n in low for n in needles)

    for path in inputs:
        if not path.exists():
            raise FileNotFoundError(f"Pilot input does not exist: {path}")
        if path.is_dir():
            for pdf in sorted(path.rglob("*.pdf")):
                if _matches(pdf.name):
                    yield pdf.name, pdf.read_bytes()
        elif path.suffix.lower() == ".pdf":
            if _matches(path.name):
                yield path.name, path.read_bytes()
        elif path.suffix.lower() == ".zip":
            with zipfile.ZipFile(path) as archive:
                for item in sorted(archive.infolist(), key=lambda entry: entry.filename):
                    if item.filename.lower().endswith(".pdf") and not item.is_dir():
                        base = Path(item.filename).name
                        if _matches(base):
                            yield base, archive.read(item)
        else:
            raise ValueError(f"Pilot input must be a .pdf, .zip, or directory: {path}")


def _check_integrity_compat(
    repo: QuestionBankRepository, question_id, store: LocalObjectStore
) -> tuple[bool, list[str]]:
    if not hasattr(repo, "verify_question_integrity"):
        return True, []
    res = repo.verify_question_integrity(question_id, store)
    if isinstance(res, tuple):
        return bool(res[0]), [str(e) for e in res[1]]
    if isinstance(res, dict):
        ok = bool(res.get("valid", res.get("passed", res.get("ok", False))))
        errs = res.get("errors", res.get("reasons", []))
        return ok, [str(e) for e in errs]
    ok = bool(getattr(res, "valid", getattr(res, "passed", False)))
    errs = getattr(res, "errors", getattr(res, "reasons", []))
    return ok, [str(e) for e in errs]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path, help="PDF files, directories, and/or ZIP archives")
    parser.add_argument(
        "--ocr-backend",
        choices=("none", "auto", "paddleocr", "rapidocr", "surya"),
        default="none",
        help="OCR backend for scanned pages (default: none; no model downloads)",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Optional filename substrings to filter (e.g. --only 30-1-1P 430-1-1 30-4-1)",
    )
    parser.add_argument(
        "--year",
        type=int,
        default=None,
        help="Optional exam_year override passed to ingest_pdf (e.g. 2024)",
    )
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Include CBSE metadata, sequence/MCQ checks, and Quarantine failure reasons in output",
    )
    parser.add_argument(
        "--export-docx-check",
        type=Path,
        default=None,
        help="Export 1 verified sample question per paper to this .docx path and verify OMML + PNG nodes",
    )
    parser.add_argument(
        "--copy-clipboard",
        action="store_true",
        help="Copy the first verified sample question to the Windows clipboard via CF_HTML",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="stem_cbse_pilot_") as tmp:
        temp_root = Path(tmp)
        settings = Settings(
            database_url=f"sqlite:///{(temp_root / 'pilot.db').as_posix()}",
            storage_backend="local",
            local_storage_dir=temp_root / "objects",
            layout_backend="pymupdf",
            ocr_backend=args.ocr_backend,
            math_backend="native",
            table_backend="native",
        )
        engine = create_db_engine(settings.database_url)
        init_db(engine)
        sessions = create_session_factory(engine)
        store = LocalObjectStore(settings.local_storage_dir, bucket=settings.s3_bucket)

        results: list[dict[str, object]] = []
        export_samples: list[QuestionRetrievalResponse] = []
        integrity_failures: list[dict[str, object]] = []

        try:
            for filename, pdf_bytes in _read_pdfs(args.inputs, only_patterns=args.only):
                with sessions() as session:
                    repo = QuestionBankRepository(session)
                    response = PipelineOrchestrator(
                        settings=settings,
                        store=store,
                        repo=repo,
                    ).ingest_pdf(
                        filename=filename,
                        pdf_bytes=pdf_bytes,
                        exam_year=args.year,
                    )

                    row: dict[str, object] = {
                        "filename": filename,
                        "pages": response.total_pages,
                        "questions": len(response.questions),
                        "verified": response.verified_count,
                        "quarantined": response.quarantined_count,
                    }

                    if args.diagnostics:
                        qnos = [q.question_no for q in response.questions]
                        int_qnos = sorted(
                            {int(m.group(1)) for qn in qnos if (m := re.match(r"^(\d+)", qn))}
                        )
                        expected = list(range(1, max(int_qnos, default=0) + 1))
                        missing_qnos = [n for n in expected if n not in int_qnos]
                        dup_qnos = [qn for qn in qnos if "#dup" in qn]
                        empty_opts = [
                            q.question_no
                            for q in response.questions
                            if EMPTY_OPT_RE.search(q.body_text or "")
                        ]
                        vi_isolated = [
                            q.question_no
                            for q in response.questions
                            if getattr(q, "vi_alternative_text", None)
                        ]
                        quarantine_items = repo.list_quarantine_queue(doc_id=response.doc_id)
                        row["diagnostics"] = {
                            "qp_code": response.qp_code,
                            "subject_code": response.subject_code,
                            "set_no": response.set_no,
                            "exam_type": response.exam_type,
                            "exam_year": response.exam_year,
                            "standard": response.standard,
                            "with_assets": sum(1 for q in response.questions if q.assets),
                            "with_marks": sum(1 for q in response.questions if getattr(q, "marks_text", None)),
                            "with_internal_or": sum(1 for q in response.questions if getattr(q, "has_internal_or", False)),
                            "missing_qnos": missing_qnos,
                            "duplicate_qnos": dup_qnos,
                            "empty_mcq_opts": empty_opts,
                            "vi_isolated": vi_isolated,
                            "quarantine_reasons": [
                                {
                                    "question_no": item.question_no,
                                    "reasons": item.failure_reasons,
                                    "preview": " ".join(item.body_text.splitlines())[:110],
                                }
                                for item in quarantine_items
                            ],
                        }

                    if args.export_docx_check or args.copy_clipboard:
                        verified_qs = [
                            q for q in response.questions if q.status == QuestionStatus.VERIFIED
                        ]
                        ranked = sorted(
                            verified_qs,
                            key=lambda q: (bool(q.assets), bool(ANY_MATH_RE.search(q.body_text or ""))),
                            reverse=True,
                        )
                        if ranked:
                            pick = ranked[0]
                            ok, errs = _check_integrity_compat(repo, pick.question_id, store)
                            if not ok:
                                integrity_failures.append(
                                    {"filename": filename, "question_no": pick.question_no, "errors": errs}
                                )
                            export_samples.append(pick)

                    results.append(row)

            export_check_report: dict[str, object] | None = None
            if args.export_docx_check or args.copy_clipboard:
                export_check_report = {
                    "sample_count": len(export_samples),
                    "integrity_failures": integrity_failures,
                }
                if export_samples:
                    first_q = export_samples[0]
                    frag = build_cbse_word_fragment(first_q, store, include_marks=True)

                    if args.export_docx_check:
                        docx_bytes = export_questions_to_docx(
                            export_samples,
                            store,
                            title="CBSE Maths Pilot Export Check",
                            include_marks=True,
                        )
                        out_path = args.export_docx_check.resolve()
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        out_path.write_bytes(docx_bytes)
                        with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as zf:
                            xml_text = zf.read("word/document.xml").decode("utf-8", errors="replace")
                            media_files = [n for n in zf.namelist() if n.startswith("word/media/")]
                        omml_nodes = xml_text.count(":oMath")
                        math_samples = sum(
                            1 for q in export_samples if ANY_MATH_RE.search(q.body_text or "")
                        )
                        asset_samples = sum(1 for q in export_samples if q.assets)
                        export_check_report["docx"] = {
                            "output_path": str(out_path),
                            "bytes": len(docx_bytes),
                            "omml_nodes": omml_nodes,
                            "samples_with_math": math_samples,
                            "embedded_imgs": len(media_files),
                            "samples_with_assets": asset_samples,
                            "omml_warning": math_samples > 0 and omml_nodes == 0,
                        }

                    copied = False
                    clipboard_error: str | None = None
                    if args.copy_clipboard:
                        try:
                            copy_html_to_windows_clipboard(
                                frag, f"Q.{first_q.question_no}. {first_q.body_text}"
                            )
                            copied = True
                        except Exception as exc:
                            clipboard_error = str(exc)

                    export_check_report["copy_word"] = {
                        "question_no": first_q.question_no,
                        "copied_to_clipboard": copied,
                        "clipboard_error": clipboard_error,
                        "has_mathml": "<math" in frag,
                        "has_img": "<img" in frag,
                    }
                    if args.export_docx_check:
                        docx_bytes = export_questions_to_docx(
                            export_samples,
                            store,
                            title="CBSE Maths Pilot Export Check",
                            include_marks=True,
                        )
                        out_path = args.export_docx_check.resolve()
                        out_path.parent.mkdir(parents=True, exist_ok=True)
                        out_path.write_bytes(docx_bytes)
                        with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as zf:
                            xml_text = zf.read("word/document.xml").decode("utf-8", errors="replace")
                            media_files = [n for n in zf.namelist() if n.startswith("word/media/")]
                        omml_nodes = xml_text.count(":oMath")
                        math_samples = sum(
                            1 for q in export_samples if ANY_MATH_RE.search(q.body_text or "")
                        )
                        asset_samples = sum(1 for q in export_samples if q.assets)
                        export_check_report["docx"] = {
                            "output_path": str(out_path),
                            "bytes": len(docx_bytes),
                            "omml_nodes": omml_nodes,
                            "samples_with_math": math_samples,
                            "embedded_imgs": len(media_files),
                            "samples_with_assets": asset_samples,
                            "omml_warning": math_samples > 0 and omml_nodes == 0,
                        }
        finally:
            engine.dispose()

    if not results:
        parser.error("No PDF files found in the supplied inputs")

    payload: dict[str, object] = {
        "mode": "isolated_pilot",
        "ocr_backend": args.ocr_backend,
        "files": len(results),
        "totals": {
            "pages": sum(int(row["pages"]) for row in results),
            "questions": sum(int(row["questions"]) for row in results),
            "verified": sum(int(row["verified"]) for row in results),
            "quarantined": sum(int(row["quarantined"]) for row in results),
        },
        "results": results,
    }
    if export_check_report is not None:
        payload["word_export_check"] = export_check_report

    print(json.dumps(payload, indent=2))
    return 1 if integrity_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())