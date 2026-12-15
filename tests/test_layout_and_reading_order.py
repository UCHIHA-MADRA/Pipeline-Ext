from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from stem_pipeline.config import Settings
from stem_pipeline.models import BBox, BlockType, LayoutBlock
from stem_pipeline.pipeline.ingestion import ingest_and_render_pdf
from stem_pipeline.pipeline.layout import (
    PyMuPDFLayoutDetector,
    crop_visual_assets,
    resolve_reading_order,
)
from stem_pipeline.storage.object_store import LocalObjectStore
from tests.conftest import build_born_digital_stem_pdf


def test_two_column_reading_order_xy_cut():
    # Banner spanning full width at top, then 2 columns below
    blocks = [
        LayoutBlock(
            block_id="right_1",
            page=1,
            block_type=BlockType.BODY_TEXT,
            bbox=BBox(page=1, x0=330, y0=120, x1=560, y1=180),
            text="Q3 right top",
        ),
        LayoutBlock(
            block_id="left_2",
            page=1,
            block_type=BlockType.BODY_TEXT,
            bbox=BBox(page=1, x0=45, y0=200, x1=260, y1=260),
            text="Q2 left bottom",
        ),
        LayoutBlock(
            block_id="banner",
            page=1,
            block_type=BlockType.BODY_TEXT,
            bbox=BBox(page=1, x0=45, y0=40, x1=560, y1=80),
            text="Section A",
        ),
        LayoutBlock(
            block_id="left_1",
            page=1,
            block_type=BlockType.BODY_TEXT,
            bbox=BBox(page=1, x0=45, y0=115, x1=260, y1=170),
            text="Q1 left top",
        ),
        LayoutBlock(
            block_id="right_2",
            page=1,
            block_type=BlockType.BODY_TEXT,
            bbox=BBox(page=1, x0=330, y0=210, x1=560, y1=270),
            text="Q4 right bottom",
        ),
    ]

    ordered = resolve_reading_order(blocks, page_width=612.0, page_height=792.0)
    assert [b.block_id for b in ordered] == [
        "banner",
        "left_1",
        "left_2",
        "right_1",
        "right_2",
    ]


def test_layout_crops_figures_and_tables_at_300_dpi(
    local_settings: Settings, local_store: LocalObjectStore, tmp_path: Path
):
    pdf_bytes = build_born_digital_stem_pdf()
    doc_id = uuid4()
    doc, artifacts = ingest_and_render_pdf(pdf_bytes, doc_id, local_store, local_settings, tmp_path)
    detector = PyMuPDFLayoutDetector(local_settings)
    page_map = {a.page_number: a for a in artifacts}

    all_blocks: list[LayoutBlock] = []
    for art in artifacts:
        blocks = detector.segment_page(doc, art)
        all_blocks.extend(resolve_reading_order(blocks, art.width_pt, art.height_pt))
    doc.close()

    crop_visual_assets(all_blocks, page_map, doc_id, local_store, dpi=300)

    tables = [b for b in all_blocks if b.block_type == BlockType.TABLE]
    figures = [b for b in all_blocks if b.block_type == BlockType.FIGURE]
    assert len(tables) >= 2
    assert len(figures) >= 1
    assert all(t.crop_url and local_store.exists(t.crop_url) for t in tables)
    assert all(f.crop_url and local_store.exists(f.crop_url) for f in figures)


def test_ignores_dashed_and_solid_horizontal_divider_lines():
    import numpy as np
    from stem_pipeline.pipeline.layout import find_horizontal_separator_row_bands

    # Synthetic 300 DPI page band with normal text row + dashed divider line underneath
    ink = np.zeros((300, 1200), dtype=bool)
    # Normal text block (tall, low horizontal fill)
    ink[80:120, 120:420:8] = True
    # Dashed horizontal divider across 85% width (thin 6px band, ~60% fill)
    for x in range(80, 1100, 20):
        ink[160:166, x : x + 12] = True

    dividers = find_horizontal_separator_row_bands(ink, dpi=300)
    assert dividers == [(160, 165)]


def test_excludes_full_width_horizontal_rule_and_qr_code(tmp_path: Path):
    import pymupdf as fitz
    from PIL import Image, ImageDraw
    from stem_pipeline.models import BBox
    from stem_pipeline.pipeline.layout import _cluster_vector_drawings, _is_qr_code_bbox

    # 1. Full-width horizontal vector rule (> 45% page width, height <= 4pt) must NOT form a FIGURE cluster
    doc = fitz.open()
    page = doc.new_page(width=600, height=800)
    page.draw_line((40, 200), (540, 200), color=(0, 0, 0), width=1.5)
    assert _cluster_vector_drawings(page, 1, []) == []
    doc.close()

    # 2. Synthetic square QR code (3 finder squares + alternating modules) is detected and excluded
    qr_img = Image.new("RGB", (300, 300), (255, 255, 255))
    draw = ImageDraw.Draw(qr_img)
    mod = 8
    ox, oy = 40, 40

    def _finder(cx: int, cy: int) -> None:
        draw.rectangle([ox + cx * mod, oy + cy * mod, ox + (cx + 7) * mod - 1, oy + (cy + 7) * mod - 1], fill=(0, 0, 0))
        draw.rectangle([ox + (cx + 1) * mod, oy + (cy + 1) * mod, ox + (cx + 6) * mod - 1, oy + (cy + 6) * mod - 1], fill=(255, 255, 255))
        draw.rectangle([ox + (cx + 2) * mod, oy + (cy + 2) * mod, ox + (cx + 5) * mod - 1, oy + (cy + 5) * mod - 1], fill=(0, 0, 0))

    _finder(0, 0)
    _finder(14, 0)
    _finder(0, 14)
    for i in range(8, 14):
        if i % 2 == 0:
            draw.rectangle([ox + i * mod, oy + 6 * mod, ox + (i + 1) * mod - 1, oy + 7 * mod - 1], fill=(0, 0, 0))
            draw.rectangle([ox + 6 * mod, oy + i * mod, ox + 7 * mod - 1, oy + (i + 1) * mod - 1], fill=(0, 0, 0))
    for r in range(8, 21):
        for c in range(8, 21):
            if (r * 3 + c * 5) % 2 == 0:
                draw.rectangle([ox + c * mod, oy + r * mod, ox + (c + 1) * mod - 1, oy + (r + 1) * mod - 1], fill=(0, 0, 0))

    scale = 72.0 / 300.0
    qr_bbox = BBox(page=1, x0=ox * scale, y0=oy * scale, x1=(ox + 21 * mod) * scale, y1=(oy + 21 * mod) * scale)
    assert _is_qr_code_bbox(qr_img, qr_bbox, dpi=300) is True
