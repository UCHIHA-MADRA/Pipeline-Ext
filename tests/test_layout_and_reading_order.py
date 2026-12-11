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
