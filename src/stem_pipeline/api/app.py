from __future__ import annotations

from pathlib import Path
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
    QuarantineItem,
    QuestionRetrievalResponse,
    QuestionSearchResult,
    QuestionStatus,
    QuestionValidationResult,
    UpdateDocumentRequest,
)
from stem_pipeline.pipeline.extractors import MathOCRCallable, OCRCallable
from stem_pipeline.pipeline.layout import LayoutDetector
from stem_pipeline.pipeline.orchestrator import PipelineOrchestrator
from stem_pipeline.pipeline.validator import validate_latex_in_text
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
        search: str | None = Query(default=None),
        db: Session = Depends(get_db),
    ) -> list[DocumentSummary]:
        repo = QuestionBankRepository(db)
        return repo.list_documents(year=year, standard=standard, search=search)

    @app.patch("/documents/{doc_id}", response_model=DocumentSummary)
    def update_document_metadata(
        doc_id: UUID,
        payload: UpdateDocumentRequest,
        db: Session = Depends(get_db),
    ) -> DocumentSummary:
        repo = QuestionBankRepository(db)
        updated = repo.update_document_metadata(
            doc_id=doc_id, exam_year=payload.exam_year, standard=payload.standard
        )
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
        return updated

    @app.post("/documents/ingest", response_model=DocumentIngestionResponse)
    async def ingest_document(
        file: UploadFile = File(...),
        english_only: bool = Query(default=True),
        exam_year: int | None = Form(default=None),
        standard: str | None = Form(default=None),
        db: Session = Depends(get_db),
    ) -> DocumentIngestionResponse:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only .pdf files are supported")
        pdf_bytes = await file.read()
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
        )

    @app.get("/database/overview", response_model=DatabaseOverviewResponse)
    def database_overview(db: Session = Depends(get_db)) -> DatabaseOverviewResponse:
        repo = QuestionBankRepository(db)
        db_target = cfg.database_url.split("@")[-1] if "@" in cfg.database_url else cfg.database_url
        return repo.get_database_overview(database_target=db_target)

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
        q = repo.get_question(doc_id=doc_id, question_no=question_no.lower())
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
        revalidation: QuestionValidationResult | None = None

        if req.body_text is not None:
            latex_chk = validate_latex_in_text(req.body_text, cfg.katex_cli_path)
            if not latex_chk.passed:
                raise HTTPException(
                    status_code=422,
                    detail=f"LaTeX validation failed: {latex_chk.reason}",
                )
            revalidation = QuestionValidationResult(
                question_id=question_id,
                question_no="",
                passed=True,
                checks=[latex_chk],
                failure_reasons=[],
            )

        updated = repo.approve_question(
            question_id=question_id,
            updated_body_text=req.body_text,
            reviewer=req.reviewer,
            revalidation=revalidation,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Question '{question_id}' not found")
        return updated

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
