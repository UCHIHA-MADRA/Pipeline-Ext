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
from stem_pipeline.neural.inference import NeuralLayoutPruner
from stem_pipeline.pipeline.question_parser import segment_questions_and_link_assets
from stem_pipeline.pipeline.validator import run_sanctity_gate
from stem_pipeline.storage.object_store import ObjectStore

ENGLISH_ANCHOR_WORDS: set[str] = {
    "the", "is", "of", "and", "in", "to", "for", "are", "if", "find",
    "a", "an", "by", "with", "from", "on", "that", "this", "what", "which",
    "not", "as", "or", "given", "value", "equation", "figure", "question",
    "section", "instructions", "each", "two", "number", "following", "then",
    "prove", "show", "solve", "hence", "area", "angle", "triangle", "circle",
    "line", "point", "points", "sum", "terms", "ratio", "radius", "height",
    "length", "volume", "mean", "median", "mode", "probability", "quadratic",
    "polynomial", "roots", "zeroes", "zeros", "tangent", "marks", "equal",
    "shown", "below", "above", "whose", "where", "total", "drawn", "assertion",
    "reason", "case", "study", "based", "answer", "option", "correct",
    "candidates", "paper", "write", "time", "allowed", "maximum",
}

DEVANAGARI_RE = re.compile(r"[\u0900-\u097f]")
PUA_HINDI_RE = re.compile(r"[\ue000-\uefff]")
CJK_RE = re.compile(r"[\u4e00-\u9fff]")
# Strictly English-only exam cues (never match bare (A)-(D), OR, or Q.1 which also appear on Hindi pages)
ENGLISH_EXAM_CUE_RE = re.compile(
    r"\b(?:Section\s*[-–:]?\s*[A-E]|Assertion\s*\(A\)|Reason\s*\(R\)|General\s+Instructions|Case\s+Study|Maximum\s+Marks|Time\s+allowed)\b",
    re.IGNORECASE,
)
PRE_OCR_CHROME_RE = re.compile(
    r"(?:\bPage\s+\d+\s+of\s+\d+\b|\b\d+\s*\|\s*P\s*a\s*g\s*e\b|\bQ\.?\s*P\.?\s*Code\b|\bP\.?\s*T\.?\s*O\.?\b|\b\d+/\d+/\d+\b|\b\d{3,5}-\d+\b|\{\s*\}|#)",
    re.IGNORECASE,
)
CONTEXT_YEAR_RE = re.compile(
    r"(?:cbse|board|exam(?:ination)?|march|february|april|may|session|year|sqp|series)[^0-9]{0,18}(20\d{2})\b",
    re.IGNORECASE,
)
SESSION_YEAR_RE = re.compile(r"\b(20\d{2})\s*[-–/]\s*(\d{2})\b")

STANDARD_RE = re.compile(
    r"(?:class|std\.?|cl\.?|grade)[\s._-]*?(10|11|12|XII|XI|X)(?:$|[^0-9A-Za-z])|(?:^|[^0-9A-Za-z])(10|11|12)(?:th)?[\s_-]+(?:class|std|board)(?:$|[^0-9A-Za-z])",
    re.IGNORECASE,
)
CBSE_MATHS_FILENAME_RE = re.compile(
    r"(?:^\d+(?:-\d+)?_)?(?P<prefix>430|30)(?:(?P<vi>\(B\))|[-_](?P<series>\d)[-_](?P<set>\d)P?)",
    re.IGNORECASE,
)
ROMAN_TO_STD = {"X": "10", "XI": "11", "XII": "12"}


def parse_cbse_maths_filename(filename: str) -> dict[str, str | None]:
    """Deterministically parse CBSE QP code, subject_code, series, set_no, and exam_type from filenames."""
    m = CBSE_MATHS_FILENAME_RE.search(filename)
    if not m:
        return {}
    prefix = m.group("prefix")
    is_basic = prefix == "430"
    subject_code = "241" if is_basic else "041"
    if m.group("vi"):
        return {
            "qp_code": f"{prefix}(B)",
            "standard": "10",
            "subject_code": subject_code,
            "set_no": None,
            "exam_type": "VI",
        }
    series, set_no = m.group("series"), m.group("set")
    return {
        "qp_code": f"{prefix}/{series}/{set_no}",
        "standard": "10",
        "subject_code": subject_code,
        "set_no": f"Set-{set_no}",
        "exam_type": "MAIN",
    }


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
    ym = re.search(r"(?:^|[^0-9])(20\d{2})(?:$|[^0-9])", filename)
    if ym and 2000 <= int(ym.group(1)) <= 2099:
        return int(ym.group(1))

    if sample_text:
        m_ctx = CONTEXT_YEAR_RE.search(sample_text)
        if m_ctx:
            yr = int(m_ctx.group(1))
            if 2000 <= yr <= 2099:
                return yr
        m_sess = SESSION_YEAR_RE.search(sample_text)
        if m_sess:
            start_yr = int(m_sess.group(1))
            end_two = int(m_sess.group(2))
            if (start_yr + 1) % 100 == end_two:
                return start_yr + 1

    if pdf_metadata:
        for key in ("creationDate", "modDate"):
            val = str(pdf_metadata.get(key) or "")
            dm = re.search(r"D:(20\d{2})", val)
            if dm and 2000 <= int(dm.group(1)) <= 2099:
                return int(dm.group(1))
    return None


def _should_skip_page_pre_ocr(
    page: Any,
    page_art: PageArtifact,
    total_pages: int,
) -> bool:
    """
    Zero-millisecond pre-OCR filter using native PyMuPDF text & drawing counts.
    Drops PUA-encoded Hindi pages (U+E000..U+EFFF), vector-outlined Hindi pages (high drawing count +
    no English prose), and blank CBSE back-cover pages before layout/OCR touches them.
    """
    raw_text = page.get_text("text") or ""
    stripped = raw_text.strip()
    if not stripped:
        return False

    non_chrome = PRE_OCR_CHROME_RE.sub(" ", stripped)
    non_chrome_compact = re.sub(r"\s+", " ", non_chrome).strip()
    words = re.findall(r"[a-z]{2,}", non_chrome_compact.lower())
    eng_hits = sum(1 for w in words if w in ENGLISH_ANCHOR_WORDS)
    has_eng_cue = bool(ENGLISH_EXAM_CUE_RE.search(non_chrome_compact))

    # 1. Native Devanagari Hindi page
    dev_count = len(DEVANAGARI_RE.findall(non_chrome_compact))
    latin_count = len(re.findall(r"[A-Za-z]", non_chrome_compact))
    if dev_count >= 12 and dev_count > latin_count * 0.25 and eng_hits < 6:
        return True

    # 2. PUA-encoded CBSE Hindi page (0xE000..0xEFFF; excludes Adobe Symbol 0xF000..0xF0FF math glyphs)
    pua_hindi_count = len(PUA_HINDI_RE.findall(non_chrome_compact))
    if pua_hindi_count >= 25 and eng_hits < 6 and not has_eng_cue:
        return True

    if total_pages < 4:
        return False

    drawings_count = len(page.get_drawings())

    # 3. Blank / back-cover page (only CBSE page chrome + booklet code left)
    if (
        len(non_chrome_compact) < 15
        and page_art.image_coverage_ratio < 0.15
        and drawings_count <= 15
    ):
        return True

    # 4. Vector-outlined Hindi page (e.g. 430-1-1 even pages: 130-850 vector Hindi paths + bare English math/options)
    if drawings_count >= 80 and eng_hits < 4 and not has_eng_cue:
        return True

    return False


def _is_non_english_script_soup(joined: str) -> bool:
    """
    Detect true Hindi/non-English pages (both Devanagari and scanned Hindi misread as CJK soup by RapidOCR),
    while preserving English pages with 1-2 stray CJK OCR glitches (e.g. ₹/≠ misread as 天/于/去).
    """
    dev_count = len(DEVANAGARI_RE.findall(joined))
    cjk_count = len(CJK_RE.findall(joined))
    latin_count = len(re.findall(r"[A-Za-z]", joined))
    words = re.findall(r"[a-z]{2,}", joined.lower())
    anchor_hits = sum(1 for w in words if w in ENGLISH_ANCHOR_WORDS)

    if dev_count >= 6 and dev_count > latin_count * 0.25:
        return True
    if cjk_count >= 4 and (anchor_hits < 4 or (anchor_hits / max(1, len(words))) < 0.12):
        return True
    if cjk_count >= 2 and anchor_hits < 2 and len(words) >= 6:
        return True
    if cjk_count >= 10 and (cjk_count >= latin_count * 0.25 or anchor_hits < 3):
        return True
    return False


def _is_english_text(joined: str) -> bool:
    if not joined.strip():
        return True
    if _is_non_english_script_soup(joined):
        return False
    dev_count = len(DEVANAGARI_RE.findall(joined))
    cjk_count = len(CJK_RE.findall(joined))
    words = re.findall(r"[a-z]{2,}", joined.lower())
    hits = sum(1 for w in words if w in ENGLISH_ANCHOR_WORDS)
    if len(words) < 10:
        if dev_count >= 4 or (cjk_count >= 2 and hits < 2):
            return False
        if ENGLISH_EXAM_CUE_RE.search(joined) or hits >= 1:
            return True
        return False
    return (hits >= 3 and (hits / len(words)) >= 0.10) or (
        hits >= 2 and bool(ENGLISH_EXAM_CUE_RE.search(joined)) and cjk_count < 4
    )


def _is_english_page(page_blocks: list[LayoutBlock], page_type: PageType, total_pages: int = 1) -> bool:
    """Filter out non-English (Hindi Devanagari or vector-Hindi sparse math) pages in bilingual exam papers."""
    texts = [
        b.text
        for b in page_blocks
        if b.block_type in (BlockType.BODY_TEXT, BlockType.QUESTION_HEADER)
        and b.text
        and "[OCR_REQUIRED]" not in b.text
    ]
    if not texts:
        return True
    joined = " ".join(texts)
    if page_type == PageType.BORN_DIGITAL and total_pages < 4:
        return True
    return _is_english_text(joined)


def _quick_probe_is_english_page(page_art: PageArtifact) -> bool:
    """Fast ~0.35s OCR probe on page body band to skip Hindi scans without dropping English pages."""
    try:
        engine = _get_rapid_ocr_engine()
        with Image.open(page_art.render_local_path) as im:
            w, h = im.size
            strip = im.crop((0, int(h * 0.10), w, int(h * 0.82)))
            sw, sh = strip.size
            max_dim = 1024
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
        if _is_non_english_script_soup(joined):
            return False
        cjk_count = len(CJK_RE.findall(joined))
        if ENGLISH_EXAM_CUE_RE.search(joined) and cjk_count < 4:
            return True
        words = re.findall(r"[a-z]{2,}", joined.lower())
        hits = sum(1 for w in words if w in ENGLISH_ANCHOR_WORDS)
        if len(words) >= 10 and (hits < 3 or (hits / len(words)) < 0.10):
            return False
        if len(words) >= 6 and hits == 0 and cjk_count >= 1:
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
        self.neural_pruner = NeuralLayoutPruner(
            checkpoint_path=getattr(settings, 'neural_pruner_ckpt', None),
            keep_threshold=float(getattr(settings, 'neural_pruner_threshold', 0.35)),
        )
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
        force_reingest: bool = False,
    ) -> DocumentIngestionResponse:
        file_sha256 = compute_file_sha256(pdf_bytes)

        existing = self.repo.get_document_by_sha256(file_sha256)
        replace_doc_id: UUID | None = None
        if existing is not None:
            if force_reingest:
                replace_doc_id = existing.doc_id
            else:
                questions = self.repo.list_document_questions(existing.doc_id)
                verified_count = sum(1 for q in questions if q.status == QuestionStatus.VERIFIED)
                return DocumentIngestionResponse(
                    doc_id=existing.doc_id,
                    filename=existing.filename,
                    file_sha256=existing.file_sha256,
                    total_pages=existing.total_pages,
                    exam_year=existing.exam_year,
                    standard=existing.standard,
                    subject_code=existing.subject_code,
                    exam_type=existing.exam_type,
                    qp_code=existing.qp_code,
                    set_no=existing.set_no,
                    verified_count=verified_count,
                    quarantined_count=len(questions) - verified_count,
                    duplicate=True,
                    questions=questions,
                )

        doc_id: UUID = uuid4()
        try:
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
                    total_pages = len(page_artifacts_list)

                    can_fast_probe = (
                        english_only
                        and self.settings.ocr_backend != "none"
                        and self.extractors.boxed_ocr_fn is not None
                        and self.extractors.ocr_fn is None
                    )
                    active_page_map: dict[int, PageArtifact] = {}
                    for p_art in page_artifacts_list:
                        page_obj = pdf_doc[p_art.page_number - 1]
                        if english_only and _should_skip_page_pre_ocr(page_obj, p_art, total_pages):
                            continue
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

                    crop_visual_assets(
                        blocks=ordered_blocks,
                        page_artifacts=active_page_map,
                        doc_id=doc_id,
                        store=self.store,
                        dpi=self.settings.render_dpi,
                    )

                    self.extractors.enrich_blocks(ordered_blocks, active_page_map, pdf_doc=pdf_doc)

                    if self.neural_pruner.enabled:
                        self.neural_pruner.prune_and_score_blocks(
                            ordered_blocks=ordered_blocks,
                            page_artifacts=active_page_map,
                            pdf_doc=pdf_doc,
                        )

                    if english_only:
                        by_page: dict[int, list[LayoutBlock]] = {}
                        for b in ordered_blocks:
                            by_page.setdefault(b.page, []).append(b)
                        english_pages = {
                            p_num
                            for p_num, art in active_page_map.items()
                            if _is_english_page(
                                by_page.get(p_num, []),
                                art.page_type,
                                total_pages=total_pages,
                            )
                        }
                        if english_pages and len(english_pages) < len(active_page_map):
                            ordered_blocks = [b for b in ordered_blocks if b.page in english_pages]
                            active_page_map = {
                                p: art for p, art in active_page_map.items() if p in english_pages
                            }

                    cbse_meta = parse_cbse_maths_filename(filename)
                    first_page_num = min(active_page_map.keys()) if active_page_map else 1
                    cover_blocks = [b for b in ordered_blocks if b.page == first_page_num and b.text]
                    sample_text = "\n".join(b.text for b in (cover_blocks or ordered_blocks[:12]) if b.text)
                    if standard is None:
                        standard = cbse_meta.get("standard") or _infer_standard(filename, sample_text)
                    else:
                        standard = _infer_standard(standard) or standard.strip()
                    if exam_year is None:
                        exam_year = _infer_exam_year(filename, sample_text, pdf_meta)

                    questions = segment_questions_and_link_assets(
                        ordered_blocks=ordered_blocks,
                        page_artifacts=active_page_map,
                        doc_id=doc_id,
                        store=self.store,
                        dpi=self.settings.render_dpi,
                    )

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
                replace_doc_id=replace_doc_id,
                subject_code=cbse_meta.get("subject_code"),
                exam_type=cbse_meta.get("exam_type"),
                qp_code=cbse_meta.get("qp_code"),
                set_no=cbse_meta.get("set_no"),
            )
        except Exception:
            self.store.delete_prefix(f"documents/{doc_id}/")
            raise

        if replace_doc_id is not None and replace_doc_id != doc_id:
            self.store.delete_prefix(f"documents/{replace_doc_id}/")

        saved_questions = self.repo.list_document_questions(doc_id)
        verified_count = sum(1 for q in saved_questions if q.status == QuestionStatus.VERIFIED)
        return DocumentIngestionResponse(
            doc_id=doc_id,
            filename=filename,
            file_sha256=file_sha256,
            total_pages=len(page_artifacts_list),
            exam_year=exam_year,
            standard=standard,
            subject_code=cbse_meta.get("subject_code"),
            exam_type=cbse_meta.get("exam_type"),
            qp_code=cbse_meta.get("qp_code"),
            set_no=cbse_meta.get("set_no"),
            verified_count=verified_count,
            quarantined_count=len(saved_questions) - verified_count,
            duplicate=False,
            pages=page_artifacts_list,
            questions=saved_questions,
        )