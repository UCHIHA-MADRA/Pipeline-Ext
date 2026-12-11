from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import numpy as np
from PIL import Image

from stem_pipeline.config import Settings
from stem_pipeline.db.repository import QuestionBankRepository
from stem_pipeline.models import (
    BlockType,
    DocumentIngestionResponse,
    LayoutBlock,
    PageArtifact,
    PageType,
    QuestionStatus,
)
from stem_pipeline.pipeline.extractors import (
    BoxedOCRCallable,
    MathOCRCallable,
    OCRCallable,
    SpecializedExtractorSuite,
    _get_rapid_ocr_engine,
)
from stem_pipeline.pipeline.ingestion import compute_file_sha256, ingest_and_render_pdf
from stem_pipeline.pipeline.layout import (
    LayoutDetector,
    create_layout_detector,
    crop_visual_assets,
    resolve_reading_order,
)
from stem_pipeline.pipeline.question_parser import segment_questions_and_link_assets
from stem_pipeline.pipeline.validator import run_sanctity_gate
from stem_pipeline.storage.object_store import ObjectStore

ENGLISH_ANCHOR_WORDS: set[str] = {
    "the", "is", "of", "and", "in", "to", "for", "are", "if", "find",
    "a", "an", "by", "with", "from", "on", "that", "this", "what", "which",
    "not", "as", "or", "given", "value", "equation", "figure", "question",
    "section", "instructions", "each", "two", "number", "following", "then",
}

STANDARD_RE = re.compile(
    r"(?:class|std\.?|cl\.?|grade)[\s._-]*?(10|11|12|XII|XI|X)(?:$|[^0-9A-Za-z])|(?:^|[^0-9A-Za-z])(10|11|12)(?:th)?[\s_-]+(?:class|std|board)(?:$|[^0-9A-Za-z])",
    re.IGNORECASE,
)
ROMAN_TO_STD = {"X": "10", "XI": "11", "XII": "12"}


def _infer_standard(filename: str, sample_text: str = "") -> str | None:
    for src in (filename, sample_text):
        if not src:
            continue
        m = STANDARD_RE.search(src)
        if m:
            raw = (m.group(1) or m.group(2) or "").strip().upper()
            return ROMAN_TO_STD.get(raw, raw)
    return None


def _infer_exam_year(
    filename: str, sample_text: str = "", pdf_metadata: dict[str, Any] | None = None
) -> int | None:
    for src in (filename, sample_text):
        if not src:
            continue
        ym = re.search(r"(?:^|[^0-9])((?:19|20)\d{2})(?:$|[^0-9])", src)
        if ym:
            yr = int(ym.group(1))
            if 1980 <= yr <= 2099:
                return yr
    if pdf_metadata:
        for key in ("creationDate", "modDate"):
            val = str(pdf_metadata.get(key) or "")
            dm = re.search(r"D:((?:19|20)\d{2})", val)
            if dm:
                return int(dm.group(1))
    return None


def _is_english_text(joined: str) -> bool:
    if not joined.strip():
        return True
    cjk_or_devanagari = sum(
        1
        for ch in joined
        if ("\u4e00" <= ch <= "\u9fff") or ("\u0900" <= ch <= "\u097f")
    )
    if cjk_or_devanagari >= 2:
        return False
    words = re.findall(r"[a-z]{2,}", joined.lower())
    if not words:
        return False
    hits = sum(1 for w in words if w in ENGLISH_ANCHOR_WORDS)
    return hits >= 3 and (hits / len(words)) >= 0.10


def _is_english_page(page_blocks: list[LayoutBlock], page_type: PageType) -> bool:
    """Filter out non-English (e.g. Hindi Devanagari) pages in bilingual exam papers."""
    if page_type == PageType.BORN_DIGITAL:
        return True
    texts = [
        b.text
        for b in page_blocks
        if b.block_type in (BlockType.BODY_TEXT, BlockType.QUESTION_HEADER)
        and b.text
        and "[OCR_REQUIRED]" not in b.text
    ]
    if not texts:
        return True
    return _is_english_text(" ".join(texts))


def _quick_probe_is_english_page(page_art: PageArtifact) -> bool:
    """Fast ~0.35s OCR probe on top 38% of a scanned page to skip Hindi pages before full OCR."""
    try:
        engine = _get_rapid_ocr_engine()
        with Image.open(page_art.render_local_path) as im:
            w, h = im.size
            strip = im.crop((0, int(h * 0.06), w, int(h * 0.44)))
            sw, sh = strip.size
            max_dim = 960
            if max(sw, sh) > max_dim:
                r = max_dim / float(max(sw, sh))
                probe_img = strip.resize((int(sw * r), int(sh * r)), Image.Resampling.BILINEAR)
                strip.close()
            else:
                probe_img = strip
            res, _ = engine(np.array(probe_img))
            probe_img.close()
        if not res:
            return True
        joined = " ".join(str(item[1]) for item in res if item and len(item) >= 2)
        cjk_or_devanagari = sum(
            1
            for ch in joined
            if ("\u4e00" <= ch <= "\u9fff") or ("\u0900" <= ch <= "\u097f")
        )
        if cjk_or_devanagari >= 2:
            return False
        words = re.findall(r"[a-z]{2,}", joined.lower())
        if len(words) >= 5:
            hits = sum(1 for w in words if w in ENGLISH_ANCHOR_WORDS)
            if hits < 2:
                return False
        return True
    except Exception:
        return True


class PipelineOrchestrator:
    """Coordinates end-to-end deterministic ingestion, extraction, linking, and verification."""

    def __init__(
        self,
        settings: Settings,
        store: ObjectStore,
        repo: QuestionBankRepository,
        layout_detector: LayoutDetector | None = None,
        ocr_fn: OCRCallable | None = None,
        math_ocr_fn: MathOCRCallable | None = None,
        boxed_ocr_fn: BoxedOCRCallable | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.repo = repo
        self.layout_detector = layout_detector or create_layout_detector(settings)
        self.extractors = SpecializedExtractorSuite(
            settings=settings,
            ocr_fn=ocr_fn,
            math_ocr_fn=math_ocr_fn,
            boxed_ocr_fn=boxed_ocr_fn,
        )

    def ingest_pdf(
        self,
        filename: str,
        pdf_bytes: bytes,
        english_only: bool = True,
        exam_year: int | None = None,
        standard: str | None = None,
    ) -> DocumentIngestionResponse:
        file_sha256 = compute_file_sha256(pdf_bytes)

        # Deduplicate by SHA-256
        existing = self.repo.get_document_by_sha256(file_sha256)
        if existing is not None:
            questions = self.repo.list_document_questions(existing.doc_id)
            verified_count = sum(1 for q in questions if q.status == QuestionStatus.VERIFIED)
            return DocumentIngestionResponse(
                doc_id=existing.doc_id,
                filename=existing.filename,
                file_sha256=existing.file_sha256,
                total_pages=existing.total_pages,
                exam_year=existing.exam_year,
                standard=existing.standard,
                verified_count=verified_count,
                quarantined_count=len(questions) - verified_count,
                duplicate=True,
                questions=questions,
            )

        doc_id: UUID = uuid4()
        with tempfile.TemporaryDirectory(prefix=f"stem_{doc_id}_") as tmp_dir:
            work_dir = Path(tmp_dir)
            pdf_doc, page_artifacts_list = ingest_and_render_pdf(
                pdf_bytes=pdf_bytes,
                doc_id=doc_id,
                store=self.store,
                settings=self.settings,
                work_dir=work_dir,
            )
            try:
                pdf_meta = dict(pdf_doc.metadata or {})
                page_map: dict[int, PageArtifact] = {
                    p.page_number: p for p in page_artifacts_list
                }

                # Fast bilingual pre-filter so non-English scanned pages skip heavy layout/OCR
                can_fast_probe = (
                    english_only
                    and self.settings.ocr_backend != "none"
                    and self.extractors.boxed_ocr_fn is not None
                    and self.extractors.ocr_fn is None
                )
                active_page_map: dict[int, PageArtifact] = {}
                for p_art in page_artifacts_list:
                    if can_fast_probe and p_art.page_type == PageType.SCANNED:
                        if not _quick_probe_is_english_page(p_art):
                            continue
                    active_page_map[p_art.page_number] = p_art

                if not active_page_map:
                    active_page_map = dict(page_map)

                ordered_blocks: list[LayoutBlock] = []
                global_order = 0

                for page_art in page_artifacts_list:
                    if page_art.page_number not in active_page_map:
                        continue
                    raw_blocks = self.layout_detector.segment_page(pdf_doc, page_art)
                    page_ordered = resolve_reading_order(
                        raw_blocks, page_art.width_pt, page_art.height_pt
                    )
                    for blk in page_ordered:
                        blk.reading_order = global_order
                        global_order += 1
                    ordered_blocks.extend(page_ordered)

                # Immediately crop detected figures & tables from 300 DPI renders
                crop_visual_assets(
                    blocks=ordered_blocks,
                    page_artifacts=active_page_map,
                    doc_id=doc_id,
                    store=self.store,
                    dpi=self.settings.render_dpi,
                )

                # Run specialized English / LaTeX / Table extractors
                self.extractors.enrich_blocks(ordered_blocks, active_page_map, pdf_doc=pdf_doc)

                # Post-OCR safety filter for non-English pages
                if english_only:
                    by_page: dict[int, list[LayoutBlock]] = {}
                    for b in ordered_blocks:
                        by_page.setdefault(b.page, []).append(b)
                    english_pages = {
                        p_num
                        for p_num, art in active_page_map.items()
                        if _is_english_page(by_page.get(p_num, []), art.page_type)
                    }
                    if english_pages and len(english_pages) < len(active_page_map):
                        ordered_blocks = [b for b in ordered_blocks if b.page in english_pages]
                        active_page_map = {
                            p: art for p, art in active_page_map.items() if p in english_pages
                        }

                # Infer exam_year and standard from filename, early extracted text, and PDF metadata
                sample_text = "\n".join(b.text for b in ordered_blocks[:12] if b.text)
                if standard is None:
                    standard = _infer_standard(filename, sample_text)
                else:
                    standard = _infer_standard(standard) or standard.strip()
                if exam_year is None:
                    exam_year = _infer_exam_year(filename, sample_text, pdf_meta)

                # Segment into questions + positional asset linking + stitched audit crop
                questions = segment_questions_and_link_assets(
                    ordered_blocks=ordered_blocks,
                    page_artifacts=active_page_map,
                    doc_id=doc_id,
                    store=self.store,
                    dpi=self.settings.render_dpi,
                )

                # 100% Sanctity Verification Gate
                validations = run_sanctity_gate(
                    questions=questions,
                    page_artifacts=active_page_map,
                    all_blocks=ordered_blocks,
                    settings=self.settings,
                )
            finally:
                pdf_doc.close()

        self.repo.save_ingestion(
            doc_id=doc_id,
            filename=filename,
            file_sha256=file_sha256,
            total_pages=len(page_artifacts_list),
            questions=questions,
            validations=validations,
            exam_year=exam_year,
            standard=standard,
        )

        saved_questions = self.repo.list_document_questions(doc_id)
        verified_count = sum(1 for q in saved_questions if q.status == QuestionStatus.VERIFIED)
        return DocumentIngestionResponse(
            doc_id=doc_id,
            filename=filename,
            file_sha256=file_sha256,
            total_pages=len(page_artifacts_list),
            exam_year=exam_year,
            standard=standard,
            verified_count=verified_count,
            quarantined_count=len(saved_questions) - verified_count,
            duplicate=False,
            pages=page_artifacts_list,
            questions=saved_questions,
        )
