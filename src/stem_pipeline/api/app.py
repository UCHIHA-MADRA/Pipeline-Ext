from __future__ import annotations

from pathlib import Path
import os
from typing import Generator
from uuid import UUID

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from sqlalchemy.orm import Session

from stem_pipeline.config import Settings, get_settings
from stem_pipeline.db.repository import QuestionBankRepository
from stem_pipeline.db.schema import create_db_engine, create_session_factory, init_db
from stem_pipeline.models import (
    ApproveQuestionRequest,
    BatchQuestionsRequest,
    BatchQuestionsResponse,
    DatabaseOverviewResponse,
    DocumentIngestionResponse,
    DocumentSummary,
    ExportDocxRequest,
    QuarantineItem,
    QuestionRetrievalResponse,
    QuestionSearchResult,
    QuestionStatus,
    QuestionValidationResult,
    RemediateQuarantineRequest,
    ResetDatabaseRequest,
    UpdateDocumentRequest,
)
from stem_pipeline.exporter import (
    build_cbse_word_fragment,
    copy_html_to_windows_clipboard,
    export_questions_to_docx,
)
from stem_pipeline.pipeline.extractors import MathOCRCallable, OCRCallable
from stem_pipeline.pipeline.layout import LayoutDetector
from stem_pipeline.pipeline.orchestrator import PipelineOrchestrator
from stem_pipeline.pipeline.validator import check_confidence_and_tables, validate_latex_in_text
from stem_pipeline.storage.object_store import ObjectStore, create_object_store

STATIC_DIR = Path(__file__).parent / "static"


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
        key = (req.api_key or cfg.gemini_api_key or os.environ.get("GEMINI_API_KEY") or "").strip()
        if not key:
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
        )

    @app.post(
        "/quarantine/{question_id}/approve",
        response_model=QuestionRetrievalResponse,
    )
    def approve_quarantined_question(
        question_id: UUID,
        payload: ApproveQuestionRequest | None = None,
        db: Session = Depends(get_db),
    ) -> QuestionRetrievalResponse:
        from stem_pipeline.models import ExtractedAsset, ExtractedQuestion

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
