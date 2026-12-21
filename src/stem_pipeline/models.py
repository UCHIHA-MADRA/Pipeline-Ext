from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator


class PageType(str, Enum):
    BORN_DIGITAL = "born_digital"
    SCANNED = "scanned"
    MIXED = "mixed"


class BlockType(str, Enum):
    QUESTION_HEADER = "question_header"
    BODY_TEXT = "body_text"
    MATH_BLOCK = "math_block"
    TABLE = "table"
    FIGURE = "figure"
    HEADER_FOOTER = "header_footer"


class QuestionStatus(str, Enum):
    PENDING_REVIEW = "pending_review"
    VERIFIED = "verified"


class AssetType(str, Enum):
    IMAGE = "image"
    TABLE = "table"


class BBox(BaseModel):
    """Bounding box in PDF point coordinates (72 DPI origin at top-left)."""

    page: int
    x0: float
    y0: float
    x1: float
    y1: float

    def width(self) -> float:
        return max(0.0, self.x1 - self.x0)

    def height(self) -> float:
        return max(0.0, self.y1 - self.y0)

    def area(self) -> float:
        return self.width() * self.height()

    def to_pixel_box(self, dpi: int = 300) -> tuple[int, int, int, int]:
        scale = dpi / 72.0
        px0 = max(0, int(round(self.x0 * scale)))
        py0 = max(0, int(round(self.y0 * scale)))
        px1 = max(px0 + 1, int(round(self.x1 * scale)))
        py1 = max(py0 + 1, int(round(self.y1 * scale)))
        return (px0, py0, px1, py1)


class TextLine(BaseModel):
    """Single extracted text line with layout cues for anchor parsing."""

    text: str
    bbox: BBox
    font_size: float = 11.0
    is_bold: bool = False
    is_math: bool = False
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class LayoutBlock(BaseModel):
    """Typed region produced by layout segmentation in strict linear reading order."""

    block_id: str
    page: int
    block_type: BlockType
    bbox: BBox
    reading_order: int = 0
    lines: list[TextLine] = Field(default_factory=list)
    text: str = ""
    latex: str | None = None
    table_html: str | None = None
    table_json: dict[str, Any] | list[Any] | None = None
    crop_url: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class PageArtifact(BaseModel):
    """Rendered ground-truth page image and classification metadata."""

    page_number: int
    width_pt: float
    height_pt: float
    render_dpi: int
    render_url: str
    render_local_path: str
    page_type: PageType
    native_char_count: int
    broken_glyph_ratio: float
    image_coverage_ratio: float


class ExtractedAsset(BaseModel):
    """Image or table linked to a specific question slot."""

    asset_id: UUID
    asset_type: AssetType
    position_index: int
    image_url: str
    table_html: str | None = None
    table_json: dict[str, Any] | list[Any] | None = None
    anchor_line_before: str | None = None
    anchor_line_after: str | None = None
    bbox: BBox
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    image_sha256: str = ""
    pixel_width: int = 0
    pixel_height: int = 0
    width_ratio: float = 0.65
    placement: str = "block_center"


class ExtractedQuestion(BaseModel):
    """Parsed question prior to or after sanctity validation."""

    question_id: UUID
    doc_id: UUID
    question_no: str
    question_order: int
    body_text: str
    source_pages: list[int]
    source_crop_url: str
    content_sha256: str
    status: QuestionStatus = QuestionStatus.PENDING_REVIEW
    assets: list[ExtractedAsset] = Field(default_factory=list)
    min_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    latex_blocks: list[str] = Field(default_factory=list)
    marks_text: str | None = None
    has_internal_or: bool = False
    vi_alternative_text: str | None = None


class ValidationCheckResult(BaseModel):
    check_name: str
    passed: bool
    details: dict[str, Any] = Field(default_factory=dict)
    reason: str | None = None


class QuestionValidationResult(BaseModel):
    question_id: UUID
    question_no: str
    passed: bool
    checks: list[ValidationCheckResult]
    failure_reasons: list[str] = Field(default_factory=list)


class AssetResponse(BaseModel):
    asset_id: UUID
    asset_type: AssetType
    image_url: str
    image_sha256: str = ""
    table_html: str | None = None
    table_json: dict[str, Any] | list[Any] | None = None
    anchor_line_before: str | None = None
    anchor_line_after: str | None = None
    bbox: BBox
    width_ratio: float = 0.65
    placement: str = "block_center"
    pixel_width: int = 0
    pixel_height: int = 0


class QuestionRetrievalResponse(BaseModel):
    doc_id: UUID
    question_id: UUID
    question_no: str
    question_order: int
    status: QuestionStatus
    body_text: str
    assets: list[AssetResponse]
    source_pages: list[int]
    source_crop_url: str
    content_sha256: str
    marks_text: str | None = None
    has_internal_or: bool = False
    vi_alternative_text: str | None = None


class QuestionIntegrityResponse(BaseModel):
    question_id: UUID
    question_no: str = ""
    valid: bool
    errors: list[str] = Field(default_factory=list)
    content_sha256: str = ""


class DocumentIngestionResponse(BaseModel):
    doc_id: UUID
    filename: str
    file_sha256: str
    total_pages: int
    exam_year: int | None = None
    standard: str | None = None
    subject_code: str | None = None
    exam_type: str | None = None
    qp_code: str | None = None
    set_no: str | None = None
    verified_count: int
    quarantined_count: int
    duplicate: bool = False
    pages: list[PageArtifact] = Field(default_factory=list)
    questions: list[QuestionRetrievalResponse] = Field(default_factory=list)


class QuarantineItem(BaseModel):
    question_id: UUID
    doc_id: UUID
    filename: str
    question_no: str
    question_order: int
    body_text: str
    source_pages: list[int]
    source_crop_url: str
    assets: list[AssetResponse]
    failure_reasons: list[str]
    checks: list[ValidationCheckResult]
    created_at: datetime | None = None
    marks_text: str | None = None
    has_internal_or: bool = False
    vi_alternative_text: str | None = None


class ApproveQuestionRequest(BaseModel):
    body_text: str | None = None
    reviewer: str = "hitl_reviewer"
    force_override: bool = False

    @field_validator("reviewer", mode="before")
    @classmethod
    def _clean_reviewer(cls, value: str | None) -> str:
        cleaned = (value or "").strip()
        return cleaned or "hitl_reviewer"


class BatchQuestionsRequest(BaseModel):
    question_nos: list[str]
    verified_only: bool = False


class BatchQuestionsResponse(BaseModel):
    doc_id: UUID
    questions: list[QuestionRetrievalResponse]
    missing_question_nos: list[str] = Field(default_factory=list)


class DocumentSummary(BaseModel):
    doc_id: UUID
    filename: str
    file_sha256: str
    total_pages: int
    exam_year: int | None = None
    standard: str | None = None
    subject_code: str | None = None
    exam_type: str | None = None
    qp_code: str | None = None
    set_no: str | None = None
    total_questions: int
    verified_count: int
    quarantined_count: int
    ingested_at: datetime


class UpdateDocumentRequest(BaseModel):
    exam_year: int | None = Field(default=None, ge=1980, le=2099)
    standard: str | None = None
    subject_code: str | None = None
    exam_type: str | None = None
    qp_code: str | None = None
    set_no: str | None = None

    @field_validator("standard", "subject_code", "qp_code", "set_no", mode="before")
    @classmethod
    def _strip_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned or None

    @field_validator("exam_type", mode="before")
    @classmethod
    def _normalize_exam_type(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip().upper()
        return cleaned or None


class QuestionSearchResult(QuestionRetrievalResponse):
    filename: str = ""
    exam_year: int | None = None
    standard: str | None = None
    subject_code: str | None = None
    exam_type: str | None = None
    qp_code: str | None = None
    set_no: str | None = None


class ExportDocxRequest(BaseModel):
    question_ids: list[UUID] = Field(default_factory=list)
    doc_id: UUID | None = None
    question_nos: list[str] | None = None
    title: str = "STEM Question Bank Export"
    include_marks: bool = False
    allow_unverified: bool = False


class ResetDatabaseRequest(BaseModel):
    confirm: str


class RemediateQuarantineRequest(BaseModel):
    api_key: str | None = Field(default=None, repr=False)
    backend: Literal["gemini", "openai_compatible"] | None = None
    base_url: str | None = None
    model: str | None = None
    doc_id: UUID | None = None
    limit: int | None = Field(default=None, ge=1)
    dry_run: bool = False
    auto_approve: bool = True
    learn_rules: bool = True

    @field_validator("api_key", "base_url", "model", mode="before")
    @classmethod
    def _strip_optional_secret(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = str(value).strip()
        return cleaned or None


class DatabaseOverviewResponse(BaseModel):
    dialect: str
    database_target: str
    counts: dict[str, int]
    documents: list[DocumentSummary]
    questions: list[dict[str, Any]]
    assets: list[dict[str, Any]]
    validation_reports: list[dict[str, Any]]