from __future__ import annotations

import hashlib
import re
from pathlib import Path
from uuid import UUID

import numpy as np
import pymupdf as fitz  # PyMuPDF

from stem_pipeline.config import Settings
from stem_pipeline.models import PageArtifact, PageType
from stem_pipeline.storage.object_store import ObjectStore

CID_ARTIFACT_RE = re.compile(r"\(cid:\d+\)")

# Adobe Symbol PUA codepoints decoded deterministically by layout.py (_render_spans_with_math).
# Excluding these prevents clean born-digital maths pages from being misclassified as SCANNED.
DECODABLE_SYMBOL_PUA: frozenset[str] = frozenset(
    {
        "\uf020", "\uf02b", "\uf02d", "\uf03d", "\uf040",
        "\uf044", "\uf061", "\uf062", "\uf070", "\uf071",
        "\uf0a3", "\uf0b0", "\uf0b1", "\uf0b3", "\uf0b4",
        "\uf0b8", "\uf0b9", "\uf0d0", "\uf0d6", "\uf0d7",
    }
)

VECTOR_OUTLINED_DRAWING_THRESHOLD = 250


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
        is_unmapped_pua = (0xE000 <= code <= 0xF8FF) and (ch not in DECODABLE_SYMBOL_PUA)
        if ch == "\ufffd" or is_unmapped_pua or (code < 32):
            broken += 1

    cid_matches = sum(len(m.group(0)) for m in CID_ARTIFACT_RE.finditer(text))
    broken += cid_matches
    return total, min(1.0, broken / max(1, total))


def _compute_image_coverage_ratio(page: fitz.Page) -> float:
    """Compute clipped, de-overlapped raster image coverage ratio across page.rect."""
    page_rect = page.rect
    page_w = float(page_rect.width)
    page_h = float(page_rect.height)
    if page_w <= 0.0 or page_h <= 0.0:
        return 0.0

    infos = page.get_image_info(xrefs=False)
    if not infos:
        return 0.0

    grid_size = 100
    grid = np.zeros((grid_size, grid_size), dtype=bool)
    has_any = False

    for info in infos:
        bbox = info.get("bbox")
        if not bbox or len(bbox) != 4:
            continue
        clipped = fitz.Rect(
            float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        ) & page_rect
        if clipped.is_empty or clipped.width <= 0.0 or clipped.height <= 0.0:
            continue

        x0 = max(0, min(grid_size, int(((clipped.x0 - page_rect.x0) / page_w) * grid_size)))
        x1 = max(0, min(grid_size, int(np.ceil(((clipped.x1 - page_rect.x0) / page_w) * grid_size))))
        y0 = max(0, min(grid_size, int(((clipped.y0 - page_rect.y0) / page_h) * grid_size)))
        y1 = max(0, min(grid_size, int(np.ceil(((clipped.y1 - page_rect.y0) / page_h) * grid_size))))
        if x1 > x0 and y1 > y0:
            grid[y0:y1, x0:x1] = True
            has_any = True

    return float(grid.mean()) if has_any else 0.0


def _looks_like_vector_outlined_page(page: fitz.Page) -> bool:
    """Detect CBSE pages whose prose/maths are stored as outlined vector paths instead of text."""
    try:
        return len(page.get_drawings()) >= VECTOR_OUTLINED_DRAWING_THRESHOLD
    except Exception:
        return False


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
        # Scanned or vector-outlined CBSE pages with only a tiny header/footer (e.g. "30/1/1", "P.T.O.")
        # must route to SCANNED so _segment_scanned_page + full-page OCR run.
        if (
            image_coverage > settings.max_scanned_image_coverage
            or _looks_like_vector_outlined_page(page)
        ):
            return PageType.SCANNED, char_count, broken_ratio, image_coverage
        return PageType.MIXED, char_count, broken_ratio, image_coverage

    return PageType.SCANNED, char_count, broken_ratio, image_coverage


def ingest_and_render_pdf(
    pdf_bytes: bytes,
    doc_id: UUID,
    store: ObjectStore,
    settings: Settings,
    work_dir: Path,
) -> tuple[fitz.Document, list[PageArtifact]]:
    """Render every PDF page at configured DPI (lossless RGB PNG) and classify each page."""
    if not pdf_bytes:
        raise ValueError("PDF payload is empty")

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        if doc.is_encrypted and not doc.authenticate(""):
            raise ValueError("Encrypted PDF cannot be opened without a password")
        if len(doc) == 0:
            raise ValueError("PDF contains zero pages")

        renders_dir = work_dir / "pages"
        renders_dir.mkdir(parents=True, exist_ok=True)

        artifacts: list[PageArtifact] = []
        for idx in range(len(doc)):
            page = doc[idx]
            page_num = idx + 1
            page_type, char_count, broken_ratio, img_cov = classify_page(page, settings)

            pix = page.get_pixmap(
                dpi=settings.render_dpi,
                colorspace=fitz.csRGB,
                alpha=False,
            )
            png_bytes = pix.tobytes("png")
            del pix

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
    except Exception:
        doc.close()
        raise