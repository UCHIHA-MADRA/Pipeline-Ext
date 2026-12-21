from __future__ import annotations

import base64
from collections import defaultdict
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import random
import re
import threading
import time
from typing import Any, Generator
from uuid import UUID, uuid4
import zipfile

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.orm import Session

from stem_pipeline.config import Settings, get_settings
from stem_pipeline.db.repository import QuestionBankRepository
from stem_pipeline.db.schema import create_db_engine, create_session_factory, init_db
from stem_pipeline.exporter import (
    build_cbse_word_fragment,
    copy_html_to_windows_clipboard,
    export_questions_to_docx,
)
from stem_pipeline.models import (
    ApproveQuestionRequest,
    BatchQuestionsRequest,
    BatchQuestionsResponse,
    DatabaseOverviewResponse,
    DocumentIngestionResponse,
    DocumentSummary,
    ExportDocxRequest,
    ExtractedAsset,
    ExtractedQuestion,
    QuarantineItem,
    QuestionRetrievalResponse,
    QuestionSearchResult,
    QuestionStatus,
    QuestionValidationResult,
    RemediateQuarantineRequest,
    ResetDatabaseRequest,
    UpdateDocumentRequest,
)
from stem_pipeline.pipeline.extractors import MathOCRCallable, OCRCallable
from stem_pipeline.pipeline.layout import LayoutDetector
from stem_pipeline.pipeline.orchestrator import PipelineOrchestrator
from stem_pipeline.pipeline.validator import check_confidence_and_tables, validate_latex_in_text
from stem_pipeline.storage.object_store import ObjectStore, create_object_store

STATIC_DIR = Path(__file__).parent / "static"

AUDIT_ASSET_TOKEN_RE = re.compile(r"\[\[(IMG|TBL):([0-9a-fA-F-]+)\]\]")
AUDIT_OPT_LINE_RE = re.compile(r"(?:^|\n|\s{2,})\(([a-dA-D])\)(?:\s|$)")
AUDIT_CHROME_RE = re.compile(
    r"(?:P\.T\.O\.|Q\.P\.\s*Code|Question\s+numbers?\s+\d+\s+to\s+\d+|Page\s+\d+\s+of\s+\d+|\bSECTION\s*[-–:]?\s*[A-E]\b|(?:^|\n)\s*(?:30|430)/\d/\d\b)",
    re.IGNORECASE,
)
AUDIT_AR_DIRECTIONS_RE = re.compile(
    r"(?:Directions\s*:|In\s+question\s+numbers?\s+19\s+and\s+20|statement\s+of\s+Assertion\s*\(A\)\s+is\s+followed\s+by\s+a\s+statement\s+of\s+Reason\s*\(R\))",
    re.IGNORECASE,
)
AUDIT_OCR_MATH_BUG_RE = re.compile(
    r"\b(?:sin|cos|tan|cot|sec|cosec)\s*0\b|(?:^|\s)V\d|\bTr\s*2\b|[\u0900-\u097f\u4e00-\u9fff\ue000-\uf8ff\ufffd]"
)
AUDIT_EMBEDDED_QNO_RE = re.compile(r"\n\s*(\d{1,2})\.\s+[A-Z]")


class SingleGeminiFixRequest(BaseModel):
    api_key: str | None = None
    auto_approve: bool = False
    body_text_override: str | None = None


class BatchRemediateJobRequest(BaseModel):
    doc_id: UUID | None = None
    limit: int | None = None
    dry_run: bool = False
    api_key: str | None = None
    backend: Literal["gemini", "openai_compatible"] | None = None
    base_url: str | None = None
    model: str | None = None


class AuditVerifiedRequest(BaseModel):
    doc_id: UUID | None = None
    vision_flagged: bool = False
    vision_sample: int = Field(default=0, ge=0, le=200)
    demote_failed: bool = False
    demote_deterministic_ids: list[UUID] | None = None
    api_key: str | None = None


def _resolve_gemini_api_key(cfg: Settings, override_key: str | None = None) -> str:
    return (
        override_key
        or getattr(cfg, "gemini_api_key", "")
        or os.environ.get("GEMINI_API_KEY")
        or ""
    ).strip()


def _expand_question_nos(raw_items: list[str] | None) -> list[str] | None:
    if raw_items is None:
        return None
    out: list[str] = []
    for item in raw_items:
        for part in item.split(","):
            tok = part.strip().lower()
            if not tok:
                continue
            if "-" in tok:
                pieces = tok.split("-", 1)
                if pieces[0].isdigit() and pieces[1].isdigit():
                    start, end = int(pieces[0]), int(pieces[1])
                    if start <= end and (end - start) <= 200:
                        out.extend(str(n) for n in range(start, end + 1))
                        continue
            out.append(tok)
    return out


def _audit_question_deterministic(
    q: dict[str, Any],
    asset_ids: set[str],
    cfg: Settings,
    repo: QuestionBankRepository,
    object_store: ObjectStore,
) -> list[str]:
    issues: list[str] = []
    body = (q["body_text"] or "").strip()
    q_int = int(q["question_no"]) if str(q["question_no"]).isdigit() else None

    if len(body) < 25 and not asset_ids:
        issues.append(f"TOO_SHORT ({len(body)} chars)")

    stripped_dollars = body.replace(r"\$", "").replace("$$", "")
    if stripped_dollars.count("$") % 2 != 0:
        issues.append("UNBALANCED_LATEX_DOLLAR")

    latex_chk = validate_latex_in_text(body, cfg.katex_cli_path)
    if not latex_chk.passed:
        issues.append(f"LATEX_INVALID: {latex_chk.reason}")

    m_ocr = AUDIT_OCR_MATH_BUG_RE.search(body)
    if m_ocr:
        issues.append(f"OCR_ARTIFACT: {m_ocr.group(0)!r}")

    m_chrome = AUDIT_CHROME_RE.search(body)
    if m_chrome:
        issues.append(f"LEAKED_CHROME: {m_chrome.group(0)!r}")

    # Separate leaked Assertion-Reason directions from true merged-MCQ detection
    body_for_mcq = body
    m_ar = AUDIT_AR_DIRECTIONS_RE.search(body)
    if m_ar:
        body_for_mcq = body[: m_ar.start()]
        if q_int is not None and q_int not in (19, 20):
            issues.append("LEAKED_AR_DIRECTIONS (Q.19-20 preamble attached)")

    opts = [m.lower() for m in AUDIT_OPT_LINE_RE.findall(body_for_mcq)]
    if opts.count("c") >= 2 or opts.count("d") >= 2 or len(opts) >= 6:
        issues.append(f"POSSIBLE_MERGED_MCQ (options={opts})")
    elif set(opts) and len(set(opts)) in (2, 3) and ("c" in opts or "d" in opts):
        missing = sorted({"a", "b", "c", "d"} - set(opts))
        if missing:
            issues.append(f"INCOMPLETE_MCQ_OPTIONS (missing={missing})")

    for m_qno in AUDIT_EMBEDDED_QNO_RE.finditer(body_for_mcq):
        found_no = int(m_qno.group(1))
        if q_int is not None and found_no == q_int + 1:
            issues.append(f"EMBEDDED_NEXT_QNO (found '{found_no}.' inside Q.{q_int})")
            break

    tokens = {aid for _, aid in AUDIT_ASSET_TOKEN_RE.findall(body)}
    missing_tokens = asset_ids - tokens
    dangling_tokens = tokens - asset_ids
    if missing_tokens:
        issues.append(f"MISSING_ASSET_ANCHOR ({len(missing_tokens)})")
    if dangling_tokens:
        issues.append(f"DANGLING_ASSET_ANCHOR ({len(dangling_tokens)})")

    try:
        ok, integrity_errs = repo.verify_question_integrity(UUID(str(q["question_id"])), object_store)
        if not ok and integrity_errs:
            issues.append(f"INTEGRITY_FAIL: {'; '.join(integrity_errs)}")
    except Exception as exc:
        issues.append(f"INTEGRITY_ERROR: {exc}")

    return issues


def _demote_question_to_quarantine(
    db: Session,
    question_id: str,
    doc_id: str,
    reasons: list[str],
    reviewer: str = "verified_audit",
) -> None:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    db.execute(
        text("UPDATE questions SET status = 'pending_review' WHERE question_id = :qid"),
        {"qid": question_id},
    )
    checks_payload = json.dumps(
    [{"check_name": reviewer, "passed": False, "reason": "; ".join(reasons)}],
    ensure_ascii=False,
)
    reasons_payload = json.dumps(reasons, ensure_ascii=False)
    db.execute(
        text(
            """
            INSERT INTO validation_reports
                (report_id, doc_id, question_id, passed, checks_json, failure_reasons, reviewed_by, reviewed_at, created_at)
            VALUES
                (:rid, :did, :qid, :passed, :checks, :reasons, :rby, NULL, :cat)
            """
        ),
        {
            "rid": str(uuid4()),
            "did": doc_id,
            "qid": question_id,
            "passed": False,
            "checks": checks_payload,
            "reasons": reasons_payload,
            "rby": reviewer,
            "cat": now_str,
        },
    )


def _vision_audit_single(
    q: dict[str, Any],
    object_store: ObjectStore,
    api_key: str,
    model: str,
) -> dict[str, Any]:
    from stem_pipeline.pipeline.gemini_remediator import (
        _call_gemini_generate_content,
        _extract_gemini_text,
    )

    crop_url = q.get("source_crop_url") or ""
    if not crop_url:
        return {"verdict": "SKIP", "errors": ["No source_crop_url stored"]}
    try:
        crop_bytes = object_store.get_bytes(crop_url)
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
    candidate = raw[start : end + 1] if start >= 0 and end > start else raw
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        repaired = re.sub(
            r'\\(?:\\|["/bfnrt]|u[0-9a-fA-F]{4})|\\',
            lambda m: m.group(0) if len(m.group(0)) > 1 else r"\\",
            candidate,
        )
        try:
            parsed = json.loads(repaired)
        except json.JSONDecodeError:
            m_v = re.search(r'"verdict"\s*:\s*"(PASS|MINOR|FAIL)"', candidate, re.IGNORECASE)
            if not m_v:
                raise
            parsed = {"verdict": m_v.group(1).upper(), "errors": [candidate[:300]]}
    return {
        "verdict": str(parsed.get("verdict", "FAIL")).upper(),
        "errors": [str(e) for e in (parsed.get("errors") or [])],
    }


def create_app(
    settings: Settings | None = None,
    store: ObjectStore | None = None,
    layout_detector: LayoutDetector | None = None,
    ocr_fn: OCRCallable | None = None,
    math_ocr_fn: MathOCRCallable | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    engine = create_db_engine(cfg.database_url)
    init_db(engine)
    session_factory = create_session_factory(engine)
    object_store = store or create_object_store(cfg)

    app = FastAPI(
        title="STEM PDF Extraction & Verification Pipeline",
        version="0.1.0",
        description="Deterministic English STEM PDF ingestion, LaTeX math extraction, positional asset linking, and HITL sanctity gate.",
    )
    app.state.settings = cfg
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.object_store = object_store
    app.state.jobs = {}
    app.state.jobs_lock = threading.Lock()

    def get_db() -> Generator[Session, None, None]:
        db = session_factory()
        try:
            yield db
        finally:
            db.close()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/", response_class=HTMLResponse)
    @app.get("/review", response_class=HTMLResponse)
    def hitl_review_ui() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "hitl.html",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"},
        )

    @app.get("/documents", response_model=list[DocumentSummary])
    def list_documents(
        year: int | None = Query(default=None),
        standard: str | None = Query(default=None),
        subject_code: str | None = Query(default=None),
        qp_code: str | None = Query(default=None),
        exam_type: str | None = Query(default=None),
        search: str | None = Query(default=None),
        db: Session = Depends(get_db),
    ) -> list[DocumentSummary]:
        repo = QuestionBankRepository(db)
        return repo.list_documents(
            year=year,
            standard=standard,
            search=search,
            subject_code=subject_code,
            qp_code=qp_code,
            exam_type=exam_type,
        )

    @app.patch("/documents/{doc_id}", response_model=DocumentSummary)
    def update_document_metadata(
        doc_id: UUID,
        payload: UpdateDocumentRequest,
        db: Session = Depends(get_db),
    ) -> DocumentSummary:
        repo = QuestionBankRepository(db)
        updated = repo.update_document_metadata(
            doc_id=doc_id,
            exam_year=payload.exam_year,
            standard=payload.standard,
            subject_code=payload.subject_code,
            exam_type=payload.exam_type,
            qp_code=payload.qp_code,
            set_no=payload.set_no,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
        return updated

    @app.post("/documents/ingest", response_model=DocumentIngestionResponse)
    def ingest_document(
        file: UploadFile = File(...),
        english_only: bool = Query(default=True),
        force_reingest: bool = Query(default=False),
        exam_year: int | None = Form(default=None),
        standard: str | None = Form(default=None),
        db: Session = Depends(get_db),
    ) -> DocumentIngestionResponse:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only .pdf files are supported")
        pdf_bytes = file.file.read()
        if not pdf_bytes:
            raise HTTPException(status_code=400, detail="Uploaded PDF is empty")

        repo = QuestionBankRepository(db)
        orchestrator = PipelineOrchestrator(
            settings=cfg,
            store=object_store,
            repo=repo,
            layout_detector=layout_detector,
            ocr_fn=ocr_fn,
            math_ocr_fn=math_ocr_fn,
        )
        return orchestrator.ingest_pdf(
            filename=file.filename,
            pdf_bytes=pdf_bytes,
            english_only=english_only,
            exam_year=exam_year,
            standard=standard,
            force_reingest=force_reingest,
        )

    @app.post("/documents/ingest-batch")
    def ingest_documents_batch(
        files: list[UploadFile] = File(...),
        english_only: bool = Query(default=True),
        force_reingest: bool = Query(default=False),
        exam_year: int | None = Form(default=None),
        standard: str | None = Form(default=None),
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        """Ingest multiple .pdf files and/or .zip archives containing PDFs."""
        pdf_entries: list[tuple[str, bytes]] = []
        for up in files:
            fname = up.filename or ""
            raw = up.file.read()
            if not raw:
                continue
            lower = fname.lower()
            if lower.endswith(".pdf"):
                pdf_entries.append((Path(fname).name, raw))
            elif lower.endswith(".zip"):
                try:
                    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                        for member in sorted(zf.namelist()):
                            if member.lower().endswith(".pdf") and not Path(member).name.startswith("._"):
                                pdf_entries.append((Path(member).name, zf.read(member)))
                except zipfile.BadZipFile as exc:
                    raise HTTPException(status_code=400, detail=f"Invalid ZIP archive '{fname}': {exc}") from exc
            else:
                raise HTTPException(status_code=400, detail=f"Unsupported file '{fname}'. Upload .pdf or .zip files.")

        if not pdf_entries:
            raise HTTPException(status_code=400, detail="No valid .pdf files found in upload")

        repo = QuestionBankRepository(db)
        orchestrator = PipelineOrchestrator(
            settings=cfg,
            store=object_store,
            repo=repo,
            layout_detector=layout_detector,
            ocr_fn=ocr_fn,
            math_ocr_fn=math_ocr_fn,
        )

        results: list[dict[str, Any]] = []
        total_verified = 0
        total_quarantined = 0
        errors_count = 0

        for pdf_name, pdf_bytes in pdf_entries:
            try:
                res = orchestrator.ingest_pdf(
                    filename=pdf_name,
                    pdf_bytes=pdf_bytes,
                    english_only=english_only,
                    exam_year=exam_year,
                    standard=standard,
                    force_reingest=force_reingest,
                )
                total_verified += res.verified_count
                total_quarantined += res.quarantined_count
                results.append(
                    {
                        "status": "ok",
                        "doc_id": str(res.doc_id),
                        "filename": res.filename,
                        "duplicate": res.duplicate,
                        "total_pages": res.total_pages,
                        "verified_count": res.verified_count,
                        "quarantined_count": res.quarantined_count,
                    }
                )
            except Exception as exc:
                errors_count += 1
                results.append({"status": "error", "filename": pdf_name, "error": str(exc)})

        return {
            "files_processed": len(pdf_entries),
            "succeeded": len(pdf_entries) - errors_count,
            "errors": errors_count,
            "total_verified": total_verified,
            "total_quarantined": total_quarantined,
            "results": results,
        }

    @app.get("/questions/search", response_model=list[QuestionSearchResult])
    def search_questions(
        doc_id: UUID | None = Query(default=None),
        doc_ids: list[str] | None = Query(
            default=None,
            description="Filter across multiple doc_ids (comma-separated or repeated query params)",
        ),
        year: int | None = Query(default=None),
        standard: str | None = Query(default=None),
        subject_code: str | None = Query(default=None),
        qp_code: str | None = Query(default=None),
        exam_type: str | None = Query(default=None),
        question_nos: list[str] | None = Query(default=None),
        q: str | None = Query(default=None, description="Keyword search inside body_text"),
        status: QuestionStatus | None = Query(default=None),
        has_assets: bool | None = Query(default=None),
        db: Session = Depends(get_db),
    ) -> list[QuestionSearchResult]:
        parsed_doc_ids: list[UUID] | None = None
        if doc_ids is not None:
            parsed_doc_ids = []
            for item in doc_ids:
                for raw_tok in item.split(","):
                    tok = raw_tok.strip()
                    if not tok:
                        continue
                    try:
                        parsed_doc_ids.append(UUID(tok))
                    except ValueError as exc:
                        raise HTTPException(
                            status_code=422,
                            detail=f"Invalid UUID in doc_ids: {tok}",
                        ) from exc
            if not parsed_doc_ids:
                parsed_doc_ids = None

        repo = QuestionBankRepository(db)
        expanded_nos = _expand_question_nos(question_nos)
        return repo.search_questions(
            doc_id=doc_id,
            doc_ids=parsed_doc_ids,
            year=year,
            standard=standard,
            question_nos=expanded_nos,
            query_text=q,
            status=status,
            has_assets=has_assets,
            subject_code=subject_code,
            qp_code=qp_code,
            exam_type=exam_type,
        )

    @app.get("/database/overview", response_model=DatabaseOverviewResponse)
    def database_overview(db: Session = Depends(get_db)) -> DatabaseOverviewResponse:
        repo = QuestionBankRepository(db)
        db_target = cfg.database_url.split("@")[-1] if "@" in cfg.database_url else cfg.database_url
        return repo.get_database_overview(database_target=db_target)

    @app.post("/database/reset")
    def reset_database(
        payload: ResetDatabaseRequest,
        db: Session = Depends(get_db),
    ) -> dict[str, object]:
        if payload.confirm.strip() != "RESET":
            raise HTTPException(
                status_code=400,
                detail="Confirmation token must be exact string 'RESET'",
            )
        repo = QuestionBankRepository(db)
        counts = repo.reset_database()
        removed_files = object_store.delete_prefix("documents/")
        return {
            "reset": True,
            "counts": counts,
            "removed_asset_files": removed_files,
        }

    @app.get(
        "/documents/{doc_id}/questions/{question_no}",
        response_model=QuestionRetrievalResponse,
    )
    def get_question_by_number(
        doc_id: UUID,
        question_no: str,
        db: Session = Depends(get_db),
    ) -> QuestionRetrievalResponse:
        repo = QuestionBankRepository(db)
        q = repo.get_question(doc_id=doc_id, question_no=question_no)
        if q is None:
            raise HTTPException(
                status_code=404,
                detail=f"Question '{question_no}' not found in document '{doc_id}'",
            )
        return q

    @app.get(
        "/documents/{doc_id}/questions",
        response_model=list[QuestionRetrievalResponse],
    )
    def list_document_questions(
        doc_id: UUID,
        question_nos: list[str] | None = Query(
            default=None,
            description="Filter to specific question numbers (comma-separated or repeated query param)",
        ),
        status: QuestionStatus | None = Query(default=None),
        db: Session = Depends(get_db),
    ) -> list[QuestionRetrievalResponse]:
        repo = QuestionBankRepository(db)
        doc = repo.get_document_by_id(doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
        expanded_nos = _expand_question_nos(question_nos)
        return repo.list_document_questions(
            doc_id=doc_id,
            question_nos=expanded_nos,
            status=status,
        )

    @app.post(
        "/documents/{doc_id}/questions/batch",
        response_model=BatchQuestionsResponse,
    )
    def batch_get_questions(
        doc_id: UUID,
        payload: BatchQuestionsRequest,
        db: Session = Depends(get_db),
    ) -> BatchQuestionsResponse:
        repo = QuestionBankRepository(db)
        doc = repo.get_document_by_id(doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
        requested = [q.strip().lower() for q in payload.question_nos if q.strip()]
        status_filter = QuestionStatus.VERIFIED if payload.verified_only else None
        found = repo.list_document_questions(
            doc_id=doc_id,
            question_nos=requested,
            status=status_filter,
        )
        found_nos = {q.question_no.lower() for q in found}
        missing = [q_no for q_no in requested if q_no not in found_nos]
        return BatchQuestionsResponse(
            doc_id=doc_id,
            questions=found,
            missing_question_nos=missing,
        )

    @app.get("/quarantine", response_model=list[QuarantineItem])
    def list_quarantine(
        doc_id: UUID | None = Query(default=None),
        db: Session = Depends(get_db),
    ) -> list[QuarantineItem]:
        repo = QuestionBankRepository(db)
        return repo.list_quarantine_queue(doc_id=doc_id)

    @app.post("/quarantine/remediate")
    def remediate_quarantine_endpoint(
        payload: RemediateQuarantineRequest | None = None,
        db: Session = Depends(get_db),
    ) -> dict[str, object]:
        from stem_pipeline.pipeline.gemini_remediator import remediate_quarantined_questions

        req = payload or RemediateQuarantineRequest()
        active_backend = (req.backend or getattr(cfg, "remediator_backend", "gemini")).strip().lower()
        key = (
            _resolve_gemini_api_key(cfg, req.api_key)
            if active_backend == "gemini"
            else (req.api_key or getattr(cfg, "vision_api_key", "") or "").strip()
        )
        if active_backend == "gemini" and not key:
            raise HTTPException(
                status_code=400,
                detail="Gemini API key required (pass api_key or set GEMINI_API_KEY)",
            )
        repo = QuestionBankRepository(db)
        return remediate_quarantined_questions(
            repo=repo,
            store=object_store,
            settings=cfg,
            api_key=key,
            doc_id=req.doc_id,
            limit=req.limit,
            dry_run=req.dry_run,
            backend=active_backend,
            base_url=req.base_url,
            model=req.model,
        )

    @app.post("/quarantine/remediate/start")
    def start_remediate_quarantine_job(
        payload: BatchRemediateJobRequest | None = None,
    ) -> dict[str, Any]:
        """Start background Gemini Vision batch remediation with live progress tracking."""
        from stem_pipeline.pipeline.gemini_remediator import remediate_quarantined_questions

        req = payload or BatchRemediateJobRequest()
        active_backend = (req.backend or getattr(cfg, "remediator_backend", "gemini")).strip().lower()
        key = (
            _resolve_gemini_api_key(cfg, req.api_key)
            if active_backend == "gemini"
            else (req.api_key or getattr(cfg, "vision_api_key", "") or "").strip()
        )
        if active_backend == "gemini" and not key:
            raise HTTPException(
                status_code=400,
                detail="Gemini API key required (set GEMINI_API_KEY in .env or environment)",
            )

        job_id = str(uuid4())
        with app.state.jobs_lock:
            app.state.jobs[job_id] = {
                "job_id": job_id,
                "type": "remediate",
                "status": "running",
                "index": 0,
                "total": 0,
                "verified": 0,
                "failed": 0,
                "current_question_no": None,
                "started_at": time.time(),
                "result": None,
                "error": None,
            }

        def _worker() -> None:
            bg_db = session_factory()
            try:
                repo = QuestionBankRepository(bg_db)

                def _on_progress(p: dict[str, Any]) -> None:
                    with app.state.jobs_lock:
                        st = app.state.jobs[job_id]
                        st["index"] = p.get("index", st["index"])
                        st["total"] = p.get("total", st["total"])
                        st["verified"] = p.get("verified", st["verified"])
                        st["failed"] = p.get("failed", st["failed"])
                        st["current_question_no"] = p.get("question_no")

                report = remediate_quarantined_questions(
                    repo=repo,
                    store=object_store,
                    settings=cfg,
                    api_key=key,
                    doc_id=req.doc_id,
                    limit=req.limit,
                    dry_run=req.dry_run,
                    progress_fn=_on_progress,
                    backend=active_backend,
                    base_url=req.base_url,
                    model=req.model,
                )
                with app.state.jobs_lock:
                    st = app.state.jobs[job_id]
                    st["status"] = "completed"
                    st["result"] = report
                    st["verified"] = report.get("verified", st["verified"])
                    st["failed"] = report.get("failed", st["failed"])
                    st["index"] = report.get("processed", st["index"])
                    st["total"] = max(st["total"], report.get("processed", 0))
            except Exception as exc:
                with app.state.jobs_lock:
                    app.state.jobs[job_id]["status"] = "error"
                    app.state.jobs[job_id]["error"] = str(exc)
            finally:
                bg_db.close()

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id, "status": "running"}

    @app.get("/quarantine/remediate/status/{job_id}")
    def get_remediate_job_status(job_id: str) -> dict[str, Any]:
        with app.state.jobs_lock:
            st = app.state.jobs.get(job_id)
            if not st:
                raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
            return dict(st)

    @app.post("/quarantine/{question_id}/gemini-fix")
    def gemini_fix_single_question(
        question_id: UUID,
        payload: SingleGeminiFixRequest | None = None,
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        """Run Gemini Vision on a single question's 300 DPI crop and return/save the verified fix."""
        from stem_pipeline.pipeline.gemini_remediator import _call_gemini_vision

        req = payload or SingleGeminiFixRequest()
        key = _resolve_gemini_api_key(cfg, req.api_key)
        if not key:
            raise HTTPException(
                status_code=400,
                detail="Gemini API key required (set GEMINI_API_KEY in .env or environment)",
            )

        repo = QuestionBankRepository(db)
        existing = repo.get_question_by_id(question_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Question '{question_id}' not found")

        q_items = repo.list_quarantine_queue(doc_id=existing.doc_id)
        q_match = next((x for x in q_items if x.question_id == question_id), None)
        failure_reasons = (
            list(q_match.failure_reasons)
            if q_match and q_match.failure_reasons
            else ["Verify and correct OCR, LaTeX math, missing options, and formatting against the 300 DPI crop."]
        )

        try:
            crop_bytes = object_store.get_bytes(existing.source_crop_url)
        except Exception as exc:
            raise HTTPException(status_code=404, detail=f"Source crop not found: {exc}") from exc

        base_text = req.body_text_override if req.body_text_override is not None else existing.body_text
        try:
            corrected_text = _call_gemini_vision(
                image_bytes=crop_bytes,
                body_text=base_text,
                failure_reasons=failure_reasons,
                api_key=key,
                model=cfg.gemini_model,
                max_retries=int(getattr(cfg, "gemini_max_retries", 3)),
                timeout_sec=int(getattr(cfg, "gemini_timeout_sec", 60)),
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Gemini Vision call failed: {exc}") from exc

        latex_chk = validate_latex_in_text(corrected_text, cfg.katex_cli_path)
        candidate = ExtractedQuestion(
            question_id=existing.question_id,
            doc_id=existing.doc_id,
            question_no=existing.question_no,
            question_order=existing.question_order,
            body_text=corrected_text,
            source_pages=existing.source_pages,
            source_crop_url=existing.source_crop_url,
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
                for idx, a in enumerate(existing.assets)
            ],
        )
        struct_chk = check_confidence_and_tables(candidate, cfg)
        checks_passed = bool(latex_chk.passed and struct_chk.passed)
        warnings: list[str] = []
        if not latex_chk.passed and latex_chk.reason:
            warnings.append(f"LaTeX: {latex_chk.reason}")
        if not struct_chk.passed and struct_chk.reason:
            warnings.append(f"Sanctity: {struct_chk.reason}")

        approved = False
        if req.auto_approve and checks_passed:
            reval = QuestionValidationResult(
                question_id=question_id,
                question_no=existing.question_no,
                passed=True,
                checks=[latex_chk, struct_chk],
                failure_reasons=[],
            )
            repo.approve_question(
                question_id=question_id,
                updated_body_text=corrected_text,
                reviewer=f"gemini:{cfg.gemini_model}",
                revalidation=reval,
            )
            approved = True

        return {
            "question_id": str(question_id),
            "question_no": existing.question_no,
            "corrected_body_text": corrected_text,
            "checks_passed": checks_passed,
            "warnings": warnings,
            "approved": approved,
        }

    @app.post(
        "/quarantine/{question_id}/approve",
        response_model=QuestionRetrievalResponse,
    )
    def approve_quarantined_question(
        question_id: UUID,
        payload: ApproveQuestionRequest | None = None,
        db: Session = Depends(get_db),
    ) -> QuestionRetrievalResponse:
        req = payload or ApproveQuestionRequest()
        repo = QuestionBankRepository(db)
        existing = repo.get_question_by_id(question_id)
        if existing is None:
            raise HTTPException(status_code=404, detail=f"Question '{question_id}' not found")

        target_text = req.body_text if req.body_text is not None else existing.body_text

        latex_chk = validate_latex_in_text(target_text, cfg.katex_cli_path)
        if not latex_chk.passed:
            raise HTTPException(
                status_code=422,
                detail=f"LaTeX validation failed: {latex_chk.reason}",
            )

        candidate = ExtractedQuestion(
            question_id=existing.question_id,
            doc_id=existing.doc_id,
            question_no=existing.question_no,
            question_order=existing.question_order,
            body_text=target_text,
            source_pages=existing.source_pages,
            source_crop_url=existing.source_crop_url,
            content_sha256=existing.content_sha256,
            min_confidence=1.0,
            assets=[
                ExtractedAsset(
                    asset_id=a.asset_id,
                    asset_type=a.asset_type,
                    position_index=idx,
                    image_url=a.image_url,
                    table_html=a.table_html,
                    table_json=a.table_json,
                    anchor_line_before=None if req.body_text is not None else a.anchor_line_before,
                    anchor_line_after=None if req.body_text is not None else a.anchor_line_after,
                    bbox=a.bbox,
                    confidence=1.0,
                )
                for idx, a in enumerate(existing.assets)
            ],
        )
        struct_chk = check_confidence_and_tables(candidate, cfg)
        if not struct_chk.passed and not req.force_override:
            raise HTTPException(
                status_code=422,
                detail=f"Sanctity validation failed: {struct_chk.reason}",
            )

        revalidation = QuestionValidationResult(
            question_id=question_id,
            question_no=existing.question_no,
            passed=True,
            checks=[latex_chk, struct_chk],
            failure_reasons=[],
        )

        try:
            updated = repo.approve_question(
                question_id=question_id,
                updated_body_text=req.body_text,
                reviewer=req.reviewer,
                revalidation=revalidation,
                force_override=req.force_override,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Question '{question_id}' not found")
        return updated

    def _run_verified_audit(
        db: Session,
        req: AuditVerifiedRequest,
        progress_cb: Any | None = None,
    ) -> dict[str, Any]:
        repo = QuestionBankRepository(db)
        docs = {
            str(r[0]): str(r[1])
            for r in db.execute(text("SELECT doc_id, filename FROM documents")).fetchall()
        }
        assets_by_q: dict[str, set[str]] = defaultdict(set)
        for r in db.execute(text("SELECT question_id, asset_id FROM question_assets")).fetchall():
            assets_by_q[str(r[0])].add(str(r[1]))

        if req.doc_id is not None:
            rows = db.execute(
                text(
                    "SELECT question_id, doc_id, question_no, question_order, body_text, source_crop_url, status "
                    "FROM questions WHERE doc_id = :did ORDER BY question_order"
                ),
                {"did": str(req.doc_id)},
            ).mappings().all()
        else:
            rows = db.execute(
                text(
                    "SELECT question_id, doc_id, question_no, question_order, body_text, source_crop_url, status "
                    "FROM questions ORDER BY doc_id, question_order"
                )
            ).mappings().all()

        all_qs = [dict(r) for r in rows]
        verified_qs = [q for q in all_qs if str(q["status"]).upper() == "VERIFIED"]

        # Sequence gaps across all questions per paper
        qnos_by_doc: dict[str, set[int]] = defaultdict(set)
        for q in all_qs:
            if str(q["question_no"]).isdigit():
                qnos_by_doc[str(q["doc_id"])].add(int(q["question_no"]))
        seq_gaps: dict[str, list[int]] = {}
        for did, qnos in qnos_by_doc.items():
            if not qnos:
                continue
            missing = sorted(set(range(1, max(qnos) + 1)) - qnos)
            if missing:
                seq_gaps[docs.get(did, did)] = missing

        flagged: list[dict[str, Any]] = []
        clean: list[dict[str, Any]] = []
        for q in verified_qs:
            issues = _audit_question_deterministic(q, assets_by_q[str(q["question_id"])], cfg, repo, object_store)
            if issues:
                flagged.append(
                    {
                        "question_id": str(q["question_id"]),
                        "doc_id": str(q["doc_id"]),
                        "filename": docs.get(str(q["doc_id"]), ""),
                        "question_no": str(q["question_no"]),
                        "issues": issues,
                    }
                )
            else:
                clean.append(q)

        demoted_ids: list[str] = []
        if req.demote_deterministic_ids:
            flagged_map = {f["question_id"]: f for f in flagged}
            for qid_obj in req.demote_deterministic_ids:
                qid_s = str(qid_obj)
                if qid_s in flagged_map:
                    _demote_question_to_quarantine(
                        db,
                        qid_s,
                        flagged_map[qid_s]["doc_id"],
                        flagged_map[qid_s]["issues"],
                        reviewer="deterministic_audit",
                    )
                    demoted_ids.append(qid_s)
            if demoted_ids:
                db.commit()

        vision_results: list[dict[str, Any]] = []
        pass_cnt = minor_cnt = fail_cnt = err_cnt = 0

        if req.vision_flagged or req.vision_sample > 0:
            key = _resolve_gemini_api_key(cfg, req.api_key)
            if not key:
                raise ValueError("Gemini API key required for Vision audit")
            by_id = {str(q["question_id"]): q for q in verified_qs}
            targets: list[tuple[str, dict[str, Any]]] = []
            if req.vision_flagged:
                targets.extend(("flagged", by_id[f["question_id"]]) for f in flagged if f["question_id"] in by_id)
            if req.vision_sample > 0 and clean:
                rng = random.Random(42)
                sample = rng.sample(clean, min(req.vision_sample, len(clean)))
                targets.extend(("random_clean", q) for q in sample)

            total_t = len(targets)
            for idx, (bucket, q) in enumerate(targets, start=1):
                try:
                    res = _vision_audit_single(q, object_store, key, cfg.gemini_model)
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

                vision_results.append(
                    {
                        "bucket": bucket,
                        "question_id": str(q["question_id"]),
                        "doc_id": str(q["doc_id"]),
                        "filename": docs.get(str(q["doc_id"]), ""),
                        "question_no": str(q["question_no"]),
                        **res,
                    }
                )
                if req.demote_failed and verdict == "FAIL":
                    _demote_question_to_quarantine(
                        db,
                        str(q["question_id"]),
                        str(q["doc_id"]),
                        res["errors"] or ["Failed Gemini Vision ground-truth audit"],
                        reviewer=f"vision_audit:{cfg.gemini_model}",
                    )
                    db.commit()
                    demoted_ids.append(str(q["question_id"]))

                if progress_cb is not None:
                    progress_cb(
                        {
                            "index": idx,
                            "total": total_t,
                            "pass": pass_cnt,
                            "minor": minor_cnt,
                            "fail": fail_cnt,
                            "errors": err_cnt,
                            "demoted": len(demoted_ids),
                            "current": f"{docs.get(str(q['doc_id']), '')} Q.{q['question_no']}",
                        }
                    )

        audited_total = pass_cnt + minor_cnt + fail_cnt
        precision_pct = round(100.0 * (pass_cnt + minor_cnt) / audited_total, 1) if audited_total else None

        return {
            "total_verified": len(verified_qs),
            "deterministic_clean": len(clean),
            "deterministic_flagged": len(flagged),
            "sequence_gaps_by_doc": seq_gaps,
            "flagged_items": flagged,
            "vision_summary": {
                "audited": audited_total,
                "pass": pass_cnt,
                "minor": minor_cnt,
                "fail": fail_cnt,
                "errors": err_cnt,
                "non_fail_precision_pct": precision_pct,
            },
            "vision_results": vision_results,
            "demoted_count": len(demoted_ids),
            "demoted_ids": demoted_ids,
        }

    @app.post("/questions/audit-verified")
    def audit_verified_questions_endpoint(
        payload: AuditVerifiedRequest | None = None,
        db: Session = Depends(get_db),
    ) -> dict[str, Any]:
        req = payload or AuditVerifiedRequest()
        try:
            return _run_verified_audit(db, req)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/questions/audit-verified/start")
    def start_audit_verified_job(
        payload: AuditVerifiedRequest | None = None,
    ) -> dict[str, Any]:
        req = payload or AuditVerifiedRequest(vision_flagged=True, vision_sample=20)
        if (req.vision_flagged or req.vision_sample > 0) and not _resolve_gemini_api_key(cfg, req.api_key):
            raise HTTPException(status_code=400, detail="Gemini API key required for Vision audit")

        job_id = str(uuid4())
        with app.state.jobs_lock:
            app.state.jobs[job_id] = {
                "job_id": job_id,
                "type": "audit",
                "status": "running",
                "index": 0,
                "total": 0,
                "pass": 0,
                "minor": 0,
                "fail": 0,
                "errors": 0,
                "demoted": 0,
                "current": "Running deterministic sweep...",
                "result": None,
                "error": None,
            }

        def _worker() -> None:
            bg_db = session_factory()
            try:
                def _on_progress(p: dict[str, Any]) -> None:
                    with app.state.jobs_lock:
                        app.state.jobs[job_id].update(p)

                report = _run_verified_audit(bg_db, req, progress_cb=_on_progress)
                with app.state.jobs_lock:
                    st = app.state.jobs[job_id]
                    st["status"] = "completed"
                    st["result"] = report
            except Exception as exc:
                with app.state.jobs_lock:
                    app.state.jobs[job_id]["status"] = "error"
                    app.state.jobs[job_id]["error"] = str(exc)
            finally:
                bg_db.close()

        threading.Thread(target=_worker, daemon=True).start()
        return {"job_id": job_id, "status": "running"}

    @app.get("/questions/audit-verified/status/{job_id}")
    def get_audit_job_status(job_id: str) -> dict[str, Any]:
        with app.state.jobs_lock:
            st = app.state.jobs.get(job_id)
            if not st:
                raise HTTPException(status_code=404, detail=f"Audit job '{job_id}' not found")
            return dict(st)

    @app.get("/questions/{question_id}/verify-integrity")
    def verify_question_integrity_endpoint(
        question_id: UUID,
        db: Session = Depends(get_db),
    ) -> dict[str, object]:
        repo = QuestionBankRepository(db)
        ok, errors = repo.verify_question_integrity(question_id, object_store)
        if not ok and errors == ["Question not found"]:
            raise HTTPException(status_code=404, detail=f"Question '{question_id}' not found")
        return {
            "question_id": str(question_id),
            "verified": ok,
            "errors": errors,
        }

    @app.post("/questions/{question_id}/copy-word")
    def copy_question_for_word(
        question_id: UUID,
        include_marks: bool = Query(default=False),
        write_clipboard: bool = Query(default=True),
        allow_unverified: bool = Query(default=False),
        db: Session = Depends(get_db),
    ) -> dict[str, object]:
        repo = QuestionBankRepository(db)
        q = repo.get_question_by_id(question_id)
        if q is None:
            raise HTTPException(status_code=404, detail=f"Question '{question_id}' not found")
        if not allow_unverified and q.status != QuestionStatus.VERIFIED:
            raise HTTPException(
                status_code=409,
                detail=f"Question {q.question_no} is '{q.status.value}'; verify it in Quarantine before copying",
            )
        ok, errs = repo.verify_question_integrity(question_id, object_store)
        if not ok:
            raise HTTPException(
                status_code=409,
                detail=f"Integrity check failed for Q.{q.question_no}: {'; '.join(errs)}",
            )
        html_fragment = build_cbse_word_fragment(q, object_store, include_marks=include_marks)
        plain = f"Q.{q.question_no}. {q.body_text}"
        copied = False
        if write_clipboard:
            try:
                copy_html_to_windows_clipboard(html_fragment, plain)
                copied = True
            except Exception as exc:
                raise HTTPException(status_code=500, detail=f"Clipboard write failed: {exc}") from exc
        return {
            "copied": copied,
            "question_id": str(question_id),
            "question_no": q.question_no,
            "html_fragment": html_fragment,
        }

    @app.post("/questions/export-docx")
    def export_questions_docx_endpoint(
        payload: ExportDocxRequest,
        db: Session = Depends(get_db),
    ) -> Response:
        repo = QuestionBankRepository(db)
        selected = []
        if payload.question_ids:
            for qid in payload.question_ids:
                item = repo.get_question_by_id(qid)
                if item is not None:
                    selected.append(item)
        elif payload.doc_id is not None:
            expanded = _expand_question_nos(payload.question_nos)
            selected = repo.list_document_questions(doc_id=payload.doc_id, question_nos=expanded)
        if not selected:
            raise HTTPException(status_code=404, detail="No matching questions found to export")
        for item in selected:
            if not payload.allow_unverified and item.status != QuestionStatus.VERIFIED:
                raise HTTPException(
                    status_code=409,
                    detail=f"Question {item.question_no} is '{item.status.value}'; verify it in Quarantine before exporting",
                )
            ok, errs = repo.verify_question_integrity(item.question_id, object_store)
            if not ok:
                raise HTTPException(
                    status_code=409,
                    detail=f"Integrity check failed for Q.{item.question_no}: {'; '.join(errs)}",
                )
        docx_bytes = export_questions_to_docx(
            selected,
            object_store,
            title=payload.title,
            include_marks=payload.include_marks,
        )
        return Response(
            content=docx_bytes,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": 'attachment; filename="stem_questions_export.docx"'},
        )

    @app.get("/assets/{uri_or_key:path}")
    def get_asset(uri_or_key: str) -> Response:
        try:
            data = object_store.get_bytes(uri_or_key)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Asset not found: {uri_or_key}")
        return Response(content=data, media_type="image/png")

    return app


_default_app: FastAPI | None = None


def __getattr__(name: str) -> FastAPI:
    global _default_app
    if name == "app":
        if _default_app is None:
            _default_app = create_app()
        return _default_app
    raise AttributeError(name)