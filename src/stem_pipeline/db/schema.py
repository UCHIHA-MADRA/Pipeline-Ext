from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    inspect,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY as PG_ARRAY
from sqlalchemy.dialects.postgresql import JSONB as PG_JSONB
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker
from sqlalchemy.types import CHAR, TypeDecorator


class GUID(TypeDecorator):
    """Platform-independent UUID type: uses PostgreSQL UUID or CHAR(36) elsewhere."""

    impl = CHAR(36)
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(PG_UUID(as_uuid=True))
        return dialect.type_descriptor(CHAR(36))

    def process_bind_param(self, value, dialect):
        if value is None:
            return None
        if isinstance(value, uuid.UUID):
            return value if dialect.name == "postgresql" else str(value)
        parsed = uuid.UUID(str(value))
        return parsed if dialect.name == "postgresql" else str(parsed)

    def process_result_value(self, value, dialect):
        if value is None:
            return None
        return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))


class IntArray(TypeDecorator):
    """Platform-independent integer array: uses PostgreSQL INT[] or JSON list."""

    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(PG_ARRAY(Integer))
        return dialect.type_descriptor(JSON())


class PortableJSONB(TypeDecorator):
    """Platform-independent JSONB: uses PostgreSQL JSONB or JSON elsewhere."""

    impl = JSON
    cache_ok = True

    def load_dialect_impl(self, dialect):
        if dialect.name == "postgresql":
            return dialect.type_descriptor(PG_JSONB())
        return dialect.type_descriptor(JSON())


class Base(DeclarativeBase):
    pass


class DocumentRow(Base):
    __tablename__ = "documents"

    doc_id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    filename: Mapped[str] = mapped_column(Text, nullable=False)
    file_sha256: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    total_pages: Mapped[int] = mapped_column(Integer, nullable=False)
    exam_year: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    standard: Mapped[str | None] = mapped_column(Text, nullable=True, index=True)
    board: Mapped[str | None] = mapped_column(Text, nullable=True, default="CBSE")
    subject_code: Mapped[str | None] = mapped_column(Text, nullable=True)
    exam_type: Mapped[str | None] = mapped_column(Text, nullable=True)
    qp_code: Mapped[str | None] = mapped_column(Text, nullable=True, index=True)
    set_no: Mapped[str | None] = mapped_column(Text, nullable=True)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    questions: Mapped[list["QuestionRow"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )


class QuestionRow(Base):
    __tablename__ = "questions"
    __table_args__ = (
        UniqueConstraint("doc_id", "question_no", name="uq_questions_doc_no"),
        CheckConstraint("status IN ('pending_review', 'verified')", name="ck_questions_status"),
        Index("idx_questions_lookup", "doc_id", "question_no"),
        Index("idx_questions_status", "status", "doc_id", "question_order"),
    )

    question_id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    doc_id: Mapped[uuid.UUID] = mapped_column(
        GUID(), ForeignKey("documents.doc_id", ondelete="CASCADE"), nullable=False
    )
    question_no: Mapped[str] = mapped_column(Text, nullable=False)
    question_order: Mapped[int] = mapped_column(Integer, nullable=False)
    body_text: Mapped[str] = mapped_column(Text, nullable=False)
    source_pages: Mapped[list[int]] = mapped_column(IntArray(), nullable=False)
    source_crop_url: Mapped[str] = mapped_column(Text, nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(Text, nullable=False, default="pending_review")
    section_name: Mapped[str | None] = mapped_column(Text, nullable=True)
    marks_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    has_internal_or: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    option_grid_json: Mapped[Any | None] = mapped_column(PortableJSONB(), nullable=True)
    vi_alternative_text: Mapped[str | None] = mapped_column(Text, nullable=True)

    document: Mapped["DocumentRow"] = relationship(back_populates="questions")
    assets: Mapped[list["QuestionAssetRow"]] = relationship(
        back_populates="question",
        cascade="all, delete-orphan",
        order_by="QuestionAssetRow.position_index",
    )
    validation_reports: Mapped[list["ValidationReportRow"]] = relationship(
        back_populates="question", cascade="all, delete-orphan"
    )


class QuestionAssetRow(Base):
    __tablename__ = "question_assets"
    __table_args__ = (
        CheckConstraint("asset_type IN ('image', 'table')", name="ck_assets_type"),
        Index("idx_assets_question", "question_id", "position_index"),
    )

    asset_id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    question_id: Mapped[uuid.UUID] = mapped_column(
        GUID(), ForeignKey("questions.question_id", ondelete="CASCADE"), nullable=False
    )
    asset_type: Mapped[str] = mapped_column(Text, nullable=False)
    position_index: Mapped[int] = mapped_column(Integer, nullable=False)
    image_url: Mapped[str] = mapped_column(Text, nullable=False)
    table_html: Mapped[str | None] = mapped_column(Text, nullable=True)
    table_json: Mapped[Any | None] = mapped_column(PortableJSONB(), nullable=True)
    anchor_line_before: Mapped[str | None] = mapped_column(Text, nullable=True)
    anchor_line_after: Mapped[str | None] = mapped_column(Text, nullable=True)
    bbox: Mapped[dict[str, Any]] = mapped_column(PortableJSONB(), nullable=False)
    image_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    pixel_width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    pixel_height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    width_ratio: Mapped[float | None] = mapped_column(nullable=True, default=0.65)
    placement: Mapped[str | None] = mapped_column(Text, nullable=True, default="block_center")

    question: Mapped["QuestionRow"] = relationship(back_populates="assets")


class ValidationReportRow(Base):
    __tablename__ = "validation_reports"
    __table_args__ = (Index("idx_validation_question", "question_id"),)

    report_id: Mapped[uuid.UUID] = mapped_column(GUID(), primary_key=True, default=uuid.uuid4)
    doc_id: Mapped[uuid.UUID] = mapped_column(
        GUID(), ForeignKey("documents.doc_id", ondelete="CASCADE"), nullable=False
    )
    question_id: Mapped[uuid.UUID | None] = mapped_column(
        GUID(), ForeignKey("questions.question_id", ondelete="CASCADE"), nullable=True
    )
    passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    checks_json: Mapped[list[dict[str, Any]]] = mapped_column(PortableJSONB(), nullable=False)
    failure_reasons: Mapped[list[str]] = mapped_column(PortableJSONB(), nullable=False, default=list)
    reviewed_by: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    question: Mapped["QuestionRow | None"] = relationship(back_populates="validation_reports")


def create_db_engine(database_url: str) -> Engine:
    connect_args = {}
    if database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
        if database_url.startswith("sqlite:///") and not database_url.startswith("sqlite:///:memory:"):
            from pathlib import Path

            db_file = database_url.removeprefix("sqlite:///")
            Path(db_file).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(database_url, connect_args=connect_args, future=True)
    if database_url.startswith("sqlite"):
        is_memory = ":memory:" in database_url

        @event.listens_for(engine, "connect")
        def _enable_sqlite_pragmas(dbapi_conn, _conn_record):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            if not is_memory:
                cur.execute("PRAGMA journal_mode=WAL")
                cur.execute("PRAGMA synchronous=FULL")
                cur.execute("PRAGMA busy_timeout=10000")
            cur.close()

    return engine


def init_db(engine: Engine) -> None:
    Base.metadata.create_all(bind=engine)
    # Safe non-destructive additive column upgrade for existing SQLite / PostgreSQL databases
    insp = inspect(engine)
    tables = set(insp.get_table_names())
    additive_columns: dict[str, list[tuple[str, str]]] = {
        "documents": [
            ("exam_year", "INTEGER"),
            ("standard", "TEXT"),
            ("board", "TEXT"),
            ("subject_code", "TEXT"),
            ("exam_type", "TEXT"),
            ("qp_code", "TEXT"),
            ("set_no", "TEXT"),
        ],
        "questions": [
            ("section_name", "TEXT"),
            ("marks_text", "TEXT"),
            ("has_internal_or", "BOOLEAN DEFAULT 0"),
            ("option_grid_json", "TEXT"),
            ("vi_alternative_text", "TEXT"),
        ],
        "question_assets": [
            ("image_sha256", "TEXT"),
            ("pixel_width", "INTEGER"),
            ("pixel_height", "INTEGER"),
            ("width_ratio", "REAL"),
            ("placement", "TEXT"),
        ],
    }
    for tbl, col_specs in additive_columns.items():
        if tbl not in tables:
            continue
        existing = {c["name"] for c in insp.get_columns(tbl)}
        for col_name, col_sql in col_specs:
            if col_name not in existing:
                with engine.begin() as conn:
                    conn.execute(text(f"ALTER TABLE {tbl} ADD COLUMN {col_name} {col_sql}"))


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)
