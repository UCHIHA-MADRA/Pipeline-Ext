from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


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
        return (
            max(0, int(round(self.x0 * scale))),
            max(0, int(round(self.y0 * scale))),
            max(1, int(round(self.x1 * scale))),
            max(1, int(round(self.y1 * scale))),
        )


class TextLine(BaseModel):
    """Single extracted text line with layout cues for anchor parsing."""

    text: str
    bbox: BBox
    font_size: float = 11.0
    is_bold: bool = False
    is_math: bool = False
    confidence: float = 1.0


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
    confidence: float = 1.0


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
    confidence: float = 1.0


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
    min_confidence: float = 1.0
    latex_blocks: list[str] = Field(default_factory=list)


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
    table_html: str | None = None
    table_json: dict[str, Any] | list[Any] | None = None
    anchor_line_before: str | None = None
    anchor_line_after: str | None = None
    bbox: BBox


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


class DocumentIngestionResponse(BaseModel):
    doc_id: UUID
    filename: str
    file_sha256: str
    total_pages: int
    exam_year: int | None = None
    standard: str | None = None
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


class ApproveQuestionRequest(BaseModel):
    body_text: str | None = None
    reviewer: str = "hitl_reviewer"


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
    total_questions: int
    verified_count: int
    quarantined_count: int
    ingested_at: datetime


class UpdateDocumentRequest(BaseModel):
    exam_year: int | None = None
    standard: str | None = None


class QuestionSearchResult(QuestionRetrievalResponse):
    filename: str = ""
    exam_year: int | None = None
    standard: str | None = None


class DatabaseOverviewResponse(BaseModel):
    dialect: str
    database_target: str
    counts: dict[str, int]
    documents: list[DocumentSummary]
    questions: list[dict[str, Any]]
    assets: list[dict[str, Any]]
    validation_reports: list[dict[str, Any]]
