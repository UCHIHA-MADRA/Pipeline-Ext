from __future__ import annotations

import hashlib
import re
from pathlib import Path
from uuid import UUID

import pymupdf as fitz  # PyMuPDF

from stem_pipeline.config import Settings
from stem_pipeline.models import PageArtifact, PageType
from stem_pipeline.storage.object_store import ObjectStore

CID_ARTIFACT_RE = re.compile(r"\(cid:\d+\)")


def compute_file_sha256(pdf_bytes: bytes) -> str:
    """Compute immutable SHA-256 fingerprint of an uploaded PDF."""
    return hashlib.sha256(pdf_bytes).hexdigest()


def _measure_broken_glyph_ratio(text: str) -> tuple[int, float]:
    if not text:
        return 0, 0.0
    non_ws = [ch for ch in text if not ch.isspace()]
    total = len(non_ws)
    if total == 0:
        return 0, 0.0

    broken = 0
    for ch in non_ws:
        code = ord(ch)
        if ch == "\ufffd" or (0xE000 <= code <= 0xF8FF) or (code < 32):
            broken += 1

    cid_matches = sum(len(m.group(0)) for m in CID_ARTIFACT_RE.finditer(text))
    broken += cid_matches
    return total, min(1.0, broken / max(1, total))


def _compute_image_coverage_ratio(page: fitz.Page) -> float:
    page_area = max(1.0, float(page.rect.width * page.rect.height))
    covered = 0.0
    for info in page.get_image_info(xrefs=False):
        bbox = info.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        w = max(0.0, float(bbox[2]) - float(bbox[0]))
        h = max(0.0, float(bbox[3]) - float(bbox[1]))
        covered += w * h
    return min(1.0, covered / page_area)


def classify_page(page: fitz.Page, settings: Settings) -> tuple[PageType, int, float, float]:
    """Inspect a PyMuPDF page and route to born_digital, scanned, or mixed."""
    text = page.get_text("text") or ""
    char_count, broken_ratio = _measure_broken_glyph_ratio(text)
    image_coverage = _compute_image_coverage_ratio(page)

    has_valid_native_text = (
        char_count >= settings.min_native_chars_per_page
        and broken_ratio <= settings.max_broken_glyph_ratio
    )

    if has_valid_native_text:
        if image_coverage > settings.max_scanned_image_coverage:
            return PageType.MIXED, char_count, broken_ratio, image_coverage
        return PageType.BORN_DIGITAL, char_count, broken_ratio, image_coverage

    if char_count > 0 and broken_ratio <= settings.max_broken_glyph_ratio:
        return PageType.MIXED, char_count, broken_ratio, image_coverage

    return PageType.SCANNED, char_count, broken_ratio, image_coverage


def ingest_and_render_pdf(
    pdf_bytes: bytes,
    doc_id: UUID,
    store: ObjectStore,
    settings: Settings,
    work_dir: Path,
) -> tuple[fitz.Document, list[PageArtifact]]:
    """Render every PDF page at 300 DPI lossless PNG and classify each page."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    renders_dir = work_dir / "pages"
    renders_dir.mkdir(parents=True, exist_ok=True)

    artifacts: list[PageArtifact] = []
    for idx in range(len(doc)):
        page = doc[idx]
        page_num = idx + 1
        page_type, char_count, broken_ratio, img_cov = classify_page(page, settings)

        pix = page.get_pixmap(dpi=settings.render_dpi, alpha=False)
        png_bytes = pix.tobytes("png")

        local_png = renders_dir / f"page_{page_num:04d}.png"
        local_png.write_bytes(png_bytes)

        key = f"documents/{doc_id}/pages/page_{page_num:04d}.png"
        render_url = store.put_bytes(key, png_bytes, content_type="image/png")

        artifacts.append(
            PageArtifact(
                page_number=page_num,
                width_pt=float(page.rect.width),
                height_pt=float(page.rect.height),
                render_dpi=settings.render_dpi,
                render_url=render_url,
                render_local_path=str(local_png),
                page_type=page_type,
                native_char_count=char_count,
                broken_glyph_ratio=round(broken_ratio, 4),
                image_coverage_ratio=round(img_cov, 4),
            )
        )

    return doc, artifacts
