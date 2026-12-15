from __future__ import annotations

import hashlib
import re
from datetime import datetime, timezone
from uuid import UUID, uuid4

from sqlalchemy import delete, func, select, text
from sqlalchemy.orm import Session, joinedload

from stem_pipeline.db.schema import (
    DocumentRow,
    QuestionAssetRow,
    QuestionRow,
    ValidationReportRow,
)
from stem_pipeline.models import (
    AssetResponse,
    AssetType,
    BBox,
    DatabaseOverviewResponse,
    DocumentSummary,
    ExtractedQuestion,
    QuarantineItem,
    QuestionRetrievalResponse,
    QuestionSearchResult,
    QuestionStatus,
    QuestionValidationResult,
    ValidationCheckResult,
)


def compute_content_sha256(
    body_text: str,
    assets_meta: list[dict] | None = None,
    marks_text: str | None = None,
    vi_alternative_text: str | None = None,
) -> str:
    header = f"marks={marks_text or ''}\nvi={vi_alternative_text or ''}\n"
    payload = f"{header}{body_text}"
    if assets_meta:
        parts = [
            (
                f"{a.get('asset_id')}:{a.get('position_index')}:"
                f"{a.get('image_sha256', '')}:"
                f"{a.get('anchor_line_before')}:{a.get('anchor_line_after')}"
            )
            for a in sorted(assets_meta, key=lambda x: int(x.get("position_index", 0)))
        ]
        payload = f"{payload}\n--\n" + "\n".join(parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class QuestionBankRepository:
    """Data-access layer for documents, questions, linked assets, and validation reports."""

    def __init__(self, session: Session) -> None:
        self.session = session

    def _checkpoint_sqlite(self) -> None:
        """Flush SQLite WAL frames into the main .db file immediately after writes."""
        try:
            bind = self.session.get_bind()
            if bind is not None and bind.dialect.name == "sqlite":
                self.session.execute(text("PRAGMA wal_checkpoint(TRUNCATE)"))
                self.session.commit()
        except Exception:
            pass

    def get_document_by_sha256(self, file_sha256: str) -> DocumentRow | None:
        return self.session.scalar(
            select(DocumentRow).where(DocumentRow.file_sha256 == file_sha256)
        )

    def get_document_by_id(self, doc_id: UUID) -> DocumentRow | None:
        return self.session.scalar(select(DocumentRow).where(DocumentRow.doc_id == doc_id))

    def list_documents(
        self,
        year: int | None = None,
        standard: str | None = None,
        search: str | None = None,
        subject_code: str | None = None,
        qp_code: str | None = None,
        exam_type: str | None = None,
    ) -> list[DocumentSummary]:
        stmt = (
            select(DocumentRow)
            .options(joinedload(DocumentRow.questions))
            .order_by(DocumentRow.ingested_at.desc())
        )
        if year is not None:
            stmt = stmt.where(DocumentRow.exam_year == year)
        if standard:
            stmt = stmt.where(DocumentRow.standard == standard.strip())
        if subject_code:
            stmt = stmt.where(DocumentRow.subject_code == subject_code.strip())
        if qp_code:
            stmt = stmt.where(DocumentRow.qp_code == qp_code.strip())
        if exam_type:
            stmt = stmt.where(DocumentRow.exam_type == exam_type.strip().upper())
        if search:
            stmt = stmt.where(DocumentRow.filename.ilike(f"%{search.strip()}%"))

        docs = self.session.scalars(stmt).unique().all()
        summaries: list[DocumentSummary] = []
        for d in docs:
            total_q = len(d.questions)
            verified = sum(1 for q in d.questions if q.status == QuestionStatus.VERIFIED.value)
            summaries.append(
                DocumentSummary(
                    doc_id=d.doc_id,
                    filename=d.filename,
                    file_sha256=d.file_sha256,
                    total_pages=d.total_pages,
                    exam_year=d.exam_year,
                    standard=d.standard,
                    subject_code=d.subject_code,
                    exam_type=d.exam_type,
                    qp_code=d.qp_code,
                    set_no=d.set_no,
                    total_questions=total_q,
                    verified_count=verified,
                    quarantined_count=total_q - verified,
                    ingested_at=d.ingested_at,
                )
            )
        return summaries

    def update_document_metadata(
        self,
        doc_id: UUID,
        exam_year: int | None,
        standard: str | None,
        subject_code: str | None = None,
        exam_type: str | None = None,
        qp_code: str | None = None,
        set_no: str | None = None,
    ) -> DocumentSummary | None:
        doc = self.session.scalar(
            select(DocumentRow)
            .options(joinedload(DocumentRow.questions))
            .where(DocumentRow.doc_id == doc_id)
        )
        if doc is None:
            return None
        doc.exam_year = exam_year
        doc.standard = standard.strip() if standard else None
        if subject_code is not None:
            doc.subject_code = subject_code.strip() or None
        if exam_type is not None:
            doc.exam_type = exam_type.strip().upper() or None
        if qp_code is not None:
            doc.qp_code = qp_code.strip() or None
        if set_no is not None:
            doc.set_no = set_no.strip() or None
        self.session.commit()
        self._checkpoint_sqlite()
        self.session.refresh(doc)
        total_q = len(doc.questions)
        verified = sum(1 for q in doc.questions if q.status == QuestionStatus.VERIFIED.value)
        return DocumentSummary(
            doc_id=doc.doc_id,
            filename=doc.filename,
            file_sha256=doc.file_sha256,
            total_pages=doc.total_pages,
            exam_year=doc.exam_year,
            standard=doc.standard,
            subject_code=doc.subject_code,
            exam_type=doc.exam_type,
            qp_code=doc.qp_code,
            set_no=doc.set_no,
            total_questions=total_q,
            verified_count=verified,
            quarantined_count=total_q - verified,
            ingested_at=doc.ingested_at,
        )

    def delete_document(self, doc_id: UUID) -> bool:
        doc = self.session.scalar(select(DocumentRow).where(DocumentRow.doc_id == doc_id))
        if doc is None:
            return False
        self.session.delete(doc)
        self.session.commit()
        self._checkpoint_sqlite()
        return True

    def reset_database(self) -> dict[str, int]:
        """Explicitly wipe all database tables (only triggered by explicit user Reset action)."""
        self.session.execute(delete(ValidationReportRow))
        self.session.execute(delete(QuestionAssetRow))
        self.session.execute(delete(QuestionRow))
        self.session.execute(delete(DocumentRow))
        self.session.commit()
        self._checkpoint_sqlite()
        return {
            "documents": 0,
            "questions": 0,
            "question_assets": 0,
            "validation_reports": 0,
        }

    def save_ingestion(
        self,
        doc_id: UUID,
        filename: str,
        file_sha256: str,
        total_pages: int,
        questions: list[ExtractedQuestion],
        validations: dict[UUID, QuestionValidationResult],
        exam_year: int | None = None,
        standard: str | None = None,
        replace_doc_id: UUID | None = None,
        subject_code: str | None = None,
        exam_type: str | None = None,
        qp_code: str | None = None,
        set_no: str | None = None,
    ) -> DocumentRow:
        if replace_doc_id is not None:
            old_doc = self.session.scalar(
                select(DocumentRow).where(DocumentRow.doc_id == replace_doc_id)
            )
            if old_doc is not None:
                self.session.delete(old_doc)
                self.session.flush()

        doc_row = DocumentRow(
            doc_id=doc_id,
            filename=filename,
            file_sha256=file_sha256,
            total_pages=total_pages,
            exam_year=exam_year,
            standard=standard,
            subject_code=subject_code,
            exam_type=exam_type,
            qp_code=qp_code,
            set_no=set_no,
        )
        self.session.add(doc_row)

        for q in questions:
            val = validations.get(q.question_id)
            status = (
                QuestionStatus.VERIFIED.value
                if (val is not None and val.passed)
                else QuestionStatus.PENDING_REVIEW.value
            )
            q_row = QuestionRow(
                question_id=q.question_id,
                doc_id=doc_id,
                question_no=q.question_no,
                question_order=q.question_order,
                body_text=q.body_text,
                source_pages=q.source_pages,
                source_crop_url=q.source_crop_url,
                content_sha256=q.content_sha256,
                status=status,
                marks_text=q.marks_text,
                has_internal_or=q.has_internal_or,
                vi_alternative_text=q.vi_alternative_text,
            )
            self.session.add(q_row)

            for asset in q.assets:
                a_row = QuestionAssetRow(
                    asset_id=asset.asset_id,
                    question_id=q.question_id,
                    asset_type=asset.asset_type.value,
                    position_index=asset.position_index,
                    image_url=asset.image_url,
                    table_html=asset.table_html,
                    table_json=asset.table_json,
                    anchor_line_before=asset.anchor_line_before,
                    anchor_line_after=asset.anchor_line_after,
                    bbox=asset.bbox.model_dump(),
                    image_sha256=asset.image_sha256,
                    pixel_width=asset.pixel_width,
                    pixel_height=asset.pixel_height,
                    width_ratio=asset.width_ratio,
                    placement=asset.placement,
                )
                self.session.add(a_row)

            if val is not None:
                report_row = ValidationReportRow(
                    report_id=uuid4(),
                    doc_id=doc_id,
                    question_id=q.question_id,
                    passed=val.passed,
                    checks_json=[c.model_dump() for c in val.checks],
                    failure_reasons=val.failure_reasons,
                )
                self.session.add(report_row)

        self.session.commit()
        self._checkpoint_sqlite()
        return doc_row

    def get_question(self, doc_id: UUID, question_no: str) -> QuestionRetrievalResponse | None:
        stmt = (
            select(QuestionRow)
            .options(joinedload(QuestionRow.assets))
            .where(
                QuestionRow.doc_id == doc_id,
                func.lower(QuestionRow.question_no) == question_no.strip().lower(),
            )
        )
        row = self.session.scalar(stmt)
        if row is None:
            return None
        return self._to_question_response(row)

    def get_question_by_id(self, question_id: UUID) -> QuestionSearchResult | None:
        stmt = (
            select(QuestionRow)
            .options(joinedload(QuestionRow.assets), joinedload(QuestionRow.document))
            .where(QuestionRow.question_id == question_id)
        )
        row = self.session.scalar(stmt)
        if row is None:
            return None
        base = self._to_question_response(row)
        return QuestionSearchResult(
            **base.model_dump(),
            filename=row.document.filename if row.document else "",
            exam_year=row.document.exam_year if row.document else None,
            standard=row.document.standard if row.document else None,
            subject_code=row.document.subject_code if row.document else None,
            exam_type=row.document.exam_type if row.document else None,
            qp_code=row.document.qp_code if row.document else None,
            set_no=row.document.set_no if row.document else None,
        )

    def list_document_questions(
        self,
        doc_id: UUID,
        question_nos: list[str] | None = None,
        status: QuestionStatus | None = None,
    ) -> list[QuestionRetrievalResponse]:
        stmt = (
            select(QuestionRow)
            .options(joinedload(QuestionRow.assets))
            .where(QuestionRow.doc_id == doc_id)
        )
        if question_nos is not None:
            normalized = [q.strip().lower() for q in question_nos if q.strip()]
            if not normalized:
                return []
            stmt = stmt.where(func.lower(QuestionRow.question_no).in_(normalized))
        if status is not None:
            stmt = stmt.where(QuestionRow.status == status.value)

        stmt = stmt.order_by(QuestionRow.question_order.asc())
        rows = self.session.scalars(stmt).unique().all()
        return [self._to_question_response(r) for r in rows]

    def search_questions(
        self,
        doc_id: UUID | None = None,
        doc_ids: list[UUID] | None = None,
        year: int | None = None,
        standard: str | None = None,
        question_nos: list[str] | None = None,
        query_text: str | None = None,
        status: QuestionStatus | None = None,
        has_assets: bool | None = None,
        subject_code: str | None = None,
        qp_code: str | None = None,
        exam_type: str | None = None,
    ) -> list[QuestionSearchResult]:
        stmt = (
            select(QuestionRow)
            .join(DocumentRow, QuestionRow.doc_id == DocumentRow.doc_id)
            .options(joinedload(QuestionRow.assets), joinedload(QuestionRow.document))
        )
        if doc_id is not None:
            stmt = stmt.where(QuestionRow.doc_id == doc_id)
        if doc_ids:
            stmt = stmt.where(QuestionRow.doc_id.in_(doc_ids))
        if year is not None:
            stmt = stmt.where(DocumentRow.exam_year == year)
        if standard:
            stmt = stmt.where(DocumentRow.standard == standard.strip())
        if subject_code:
            stmt = stmt.where(DocumentRow.subject_code == subject_code.strip())
        if qp_code:
            stmt = stmt.where(DocumentRow.qp_code == qp_code.strip())
        if exam_type:
            stmt = stmt.where(DocumentRow.exam_type == exam_type.strip().upper())
        if question_nos is not None:
            normalized = [q.strip().lower() for q in question_nos if q.strip()]
            if not normalized:
                return []
            stmt = stmt.where(func.lower(QuestionRow.question_no).in_(normalized))
        if query_text and query_text.strip():
            stmt = stmt.where(QuestionRow.body_text.ilike(f"%{query_text.strip()}%"))
        if status is not None:
            stmt = stmt.where(QuestionRow.status == status.value)

        stmt = stmt.order_by(
            DocumentRow.exam_year.desc().nullslast(),
            DocumentRow.qp_code.asc().nullslast(),
            QuestionRow.question_order.asc(),
        )
        rows = self.session.scalars(stmt).unique().all()
        out: list[QuestionSearchResult] = []
        for r in rows:
            if has_assets is True and not r.assets:
                continue
            if has_assets is False and r.assets:
                continue
            base = self._to_question_response(r)
            out.append(
                QuestionSearchResult(
                    **base.model_dump(),
                    filename=r.document.filename if r.document else "",
                    exam_year=r.document.exam_year if r.document else None,
                    standard=r.document.standard if r.document else None,
                    subject_code=r.document.subject_code if r.document else None,
                    exam_type=r.document.exam_type if r.document else None,
                    qp_code=r.document.qp_code if r.document else None,
                    set_no=r.document.set_no if r.document else None,
                )
            )
        return out

    def get_database_overview(self, database_target: str) -> DatabaseOverviewResponse:
        dialect = self.session.bind.dialect.name if self.session.bind else "unknown"
        counts = {
            "documents": int(self.session.scalar(select(func.count(DocumentRow.doc_id))) or 0),
            "questions": int(self.session.scalar(select(func.count(QuestionRow.question_id))) or 0),
            "question_assets": int(
                self.session.scalar(select(func.count(QuestionAssetRow.asset_id))) or 0
            ),
            "validation_reports": int(
                self.session.scalar(select(func.count(ValidationReportRow.report_id))) or 0
            ),
        }
        docs = self.list_documents()
        q_rows = self.session.scalars(
            select(QuestionRow)
            .options(joinedload(QuestionRow.document), joinedload(QuestionRow.assets))
            .order_by(QuestionRow.question_order.asc())
            .limit(200)
        ).unique().all()
        questions = [
            {
                "question_id": str(q.question_id),
                "doc_id": str(q.doc_id),
                "filename": q.document.filename if q.document else "",
                "exam_year": q.document.exam_year if q.document else None,
                "standard": q.document.standard if q.document else None,
                "question_no": q.question_no,
                "question_order": q.question_order,
                "status": q.status,
                "source_pages": list(q.source_pages),
                "assets_count": len(q.assets),
                "body_preview": q.body_text[:120],
                "content_sha256": q.content_sha256[:16] + "...",
            }
            for q in q_rows
        ]
        a_rows = self.session.scalars(
            select(QuestionAssetRow)
            .options(joinedload(QuestionAssetRow.question))
            .limit(200)
        ).all()
        assets = [
            {
                "asset_id": str(a.asset_id),
                "question_id": str(a.question_id),
                "question_no": a.question.question_no if a.question else "",
                "asset_type": a.asset_type,
                "position_index": a.position_index,
                "image_url": a.image_url,
                "anchor_line_before": a.anchor_line_before,
                "anchor_line_after": a.anchor_line_after,
            }
            for a in a_rows
        ]
        v_rows = self.session.scalars(
            select(ValidationReportRow)
            .options(joinedload(ValidationReportRow.question))
            .order_by(ValidationReportRow.created_at.desc())
            .limit(200)
        ).all()
        reports = [
            {
                "report_id": str(v.report_id),
                "doc_id": str(v.doc_id),
                "question_no": v.question.question_no if v.question else "",
                "passed": v.passed,
                "failure_reasons": list(v.failure_reasons or []),
                "reviewed_by": v.reviewed_by,
                "created_at": v.created_at.isoformat() if v.created_at else None,
            }
            for v in v_rows
        ]
        return DatabaseOverviewResponse(
            dialect=dialect,
            database_target=database_target,
            counts=counts,
            documents=docs,
            questions=questions,
            assets=assets,
            validation_reports=reports,
        )

    def list_quarantine_queue(self, doc_id: UUID | None = None) -> list[QuarantineItem]:
        stmt = (
            select(QuestionRow)
            .options(
                joinedload(QuestionRow.assets),
                joinedload(QuestionRow.document),
                joinedload(QuestionRow.validation_reports),
            )
            .where(QuestionRow.status == QuestionStatus.PENDING_REVIEW.value)
            .order_by(QuestionRow.doc_id.asc(), QuestionRow.question_order.asc())
        )
        if doc_id is not None:
            stmt = stmt.where(QuestionRow.doc_id == doc_id)

        rows = self.session.scalars(stmt).unique().all()
        items: list[QuarantineItem] = []
        for row in rows:
            latest_report = (
                sorted(row.validation_reports, key=lambda r: r.created_at)[-1]
                if row.validation_reports
                else None
            )
            checks = (
                [ValidationCheckResult(**c) for c in latest_report.checks_json]
                if latest_report
                else []
            )
            failure_reasons = latest_report.failure_reasons if latest_report else []
            items.append(
                QuarantineItem(
                    question_id=row.question_id,
                    doc_id=row.doc_id,
                    filename=row.document.filename if row.document else "",
                    question_no=row.question_no,
                    question_order=row.question_order,
                    body_text=row.body_text,
                    source_pages=list(row.source_pages),
                    source_crop_url=row.source_crop_url,
                    assets=[self._to_asset_response(a) for a in row.assets],
                    failure_reasons=list(failure_reasons),
                    checks=checks,
                    created_at=latest_report.created_at if latest_report else None,
                )
            )
        return items

    @staticmethod
    def _sync_asset_anchors_from_body(body_text: str, assets: list[QuestionAssetRow]) -> None:
        """Keep anchor_line_before and anchor_line_after strictly synchronized after HITL edits."""
        raw_lines = [ln.strip() for ln in body_text.splitlines() if ln.strip()]
        asset_tok_re = re.compile(r"^\[\[(?:IMG|TBL):[^\]]+\]\]$")
        for a in assets:
            prefix = "TBL" if a.asset_type == AssetType.TABLE.value else "IMG"
            token = f"[[{prefix}:{a.asset_id}]]"
            idx = next((i for i, ln in enumerate(raw_lines) if token in ln), None)
            if idx is None:
                continue
            before_text = [ln for ln in raw_lines[:idx] if not asset_tok_re.match(ln)]
            after_text = [ln for ln in raw_lines[idx + 1 :] if not asset_tok_re.match(ln)]
            a.anchor_line_before = before_text[-1] if before_text else None
            a.anchor_line_after = after_text[0] if after_text else None

    def approve_question(
        self,
        question_id: UUID,
        updated_body_text: str | None = None,
        reviewer: str = "hitl_reviewer",
        revalidation: QuestionValidationResult | None = None,
        force_override: bool = False,
    ) -> QuestionRetrievalResponse | None:
        stmt = (
            select(QuestionRow)
            .options(joinedload(QuestionRow.assets), joinedload(QuestionRow.validation_reports))
            .where(QuestionRow.question_id == question_id)
        )
        row = self.session.scalar(stmt)
        if row is None:
            return None

        if updated_body_text is not None:
            row.body_text = updated_body_text
            self._sync_asset_anchors_from_body(updated_body_text, list(row.assets))

        assets_meta = [
            {
                "asset_id": str(a.asset_id),
                "position_index": a.position_index,
                "image_sha256": a.image_sha256 or "",
                "anchor_line_before": a.anchor_line_before,
                "anchor_line_after": a.anchor_line_after,
            }
            for a in row.assets
        ]
        row.content_sha256 = compute_content_sha256(
            row.body_text,
            assets_meta,
            marks_text=row.marks_text,
            vi_alternative_text=row.vi_alternative_text,
        )

        passed = True if revalidation is None else bool(revalidation.passed)
        reasons = [] if revalidation is None else list(revalidation.failure_reasons)
        if not passed and not force_override:
            row.status = QuestionStatus.PENDING_REVIEW.value
            self.session.add(
                ValidationReportRow(
                    report_id=uuid4(),
                    doc_id=row.doc_id,
                    question_id=row.question_id,
                    passed=False,
                    checks_json=[c.model_dump() for c in revalidation.checks] if revalidation else [],
                    failure_reasons=reasons,
                    reviewed_by=reviewer,
                    reviewed_at=datetime.now(timezone.utc),
                )
            )
            self.session.commit()
            self._checkpoint_sqlite()
            raise ValueError(f"Re-validation failed; cannot verify question: {'; '.join(reasons)}")

        row.status = QuestionStatus.VERIFIED.value

        if revalidation is not None:
            self.session.add(
                ValidationReportRow(
                    report_id=uuid4(),
                    doc_id=row.doc_id,
                    question_id=row.question_id,
                    passed=passed,
                    checks_json=[c.model_dump() for c in revalidation.checks],
                    failure_reasons=reasons,
                    reviewed_by=reviewer,
                    reviewed_at=datetime.now(timezone.utc),
                )
            )
        elif row.validation_reports:
            latest = sorted(row.validation_reports, key=lambda r: r.created_at)[-1]
            latest.reviewed_by = reviewer
            latest.reviewed_at = datetime.now(timezone.utc)

        self.session.commit()
        self._checkpoint_sqlite()
        self.session.refresh(row)
        return self._to_question_response(row)

    def verify_question_integrity(self, question_id: UUID, store) -> tuple[bool, list[str]]:
        """Recompute content_sha256 and check on-disk PNG hashes before serving or exporting."""
        row = self.session.scalar(
            select(QuestionRow)
            .options(joinedload(QuestionRow.assets))
            .where(QuestionRow.question_id == question_id)
        )
        if row is None:
            return False, ["Question not found"]

        errors: list[str] = []
        assets_meta = []
        for a in row.assets:
            disk_sha = ""
            try:
                raw = store.get_bytes(a.image_url)
                disk_sha = hashlib.sha256(raw).hexdigest()
                if a.image_sha256 and disk_sha != a.image_sha256:
                    errors.append(f"Asset {a.asset_id} PNG hash mismatch on disk")
            except Exception:
                errors.append(f"Asset {a.asset_id} missing from object store: {a.image_url}")
            assets_meta.append(
                {
                    "asset_id": str(a.asset_id),
                    "position_index": a.position_index,
                    "image_sha256": a.image_sha256 or disk_sha,
                    "anchor_line_before": a.anchor_line_before,
                    "anchor_line_after": a.anchor_line_after,
                }
            )

        expected = compute_content_sha256(
            row.body_text,
            assets_meta,
            marks_text=row.marks_text,
            vi_alternative_text=row.vi_alternative_text,
        )
        if row.content_sha256 and expected != row.content_sha256:
            errors.append("Question content_sha256 mismatch (text or asset metadata modified)")
        return len(errors) == 0, errors

    def _to_asset_response(self, a: QuestionAssetRow) -> AssetResponse:
        return AssetResponse(
            asset_id=a.asset_id,
            asset_type=AssetType(a.asset_type),
            image_url=a.image_url,
            table_html=a.table_html,
            table_json=a.table_json,
            anchor_line_before=a.anchor_line_before,
            anchor_line_after=a.anchor_line_after,
            bbox=BBox(**a.bbox),
            width_ratio=a.width_ratio if a.width_ratio is not None else 0.65,
            placement=a.placement or "block_center",
            pixel_width=a.pixel_width or 0,
            pixel_height=a.pixel_height or 0,
        )

    def _to_question_response(self, row: QuestionRow) -> QuestionRetrievalResponse:
        return QuestionRetrievalResponse(
            doc_id=row.doc_id,
            question_id=row.question_id,
            question_no=row.question_no,
            question_order=row.question_order,
            status=QuestionStatus(row.status),
            body_text=row.body_text,
            assets=[self._to_asset_response(a) for a in row.assets],
            source_pages=list(row.source_pages),
            source_crop_url=row.source_crop_url,
            content_sha256=row.content_sha256,
            marks_text=row.marks_text,
            has_internal_or=bool(row.has_internal_or),
            vi_alternative_text=row.vi_alternative_text,
        )
