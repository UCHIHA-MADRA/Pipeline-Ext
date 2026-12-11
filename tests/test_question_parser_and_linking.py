from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from stem_pipeline.config import Settings
from stem_pipeline.models import AssetType, BlockType, LayoutBlock
from stem_pipeline.pipeline.extractors import SpecializedExtractorSuite
from stem_pipeline.pipeline.ingestion import ingest_and_render_pdf
from stem_pipeline.pipeline.layout import (
    PyMuPDFLayoutDetector,
    crop_visual_assets,
    resolve_reading_order,
)
from stem_pipeline.pipeline.question_parser import segment_questions_and_link_assets
from stem_pipeline.storage.object_store import LocalObjectStore
from tests.conftest import build_born_digital_stem_pdf


def test_question_segmentation_and_positional_anchors(
    local_settings: Settings, local_store: LocalObjectStore, tmp_path: Path
):
    pdf_bytes = build_born_digital_stem_pdf()
    doc_id = uuid4()
    doc, artifacts = ingest_and_render_pdf(pdf_bytes, doc_id, local_store, local_settings, tmp_path)
    page_map = {a.page_number: a for a in artifacts}
    detector = PyMuPDFLayoutDetector(local_settings)

    ordered: list[LayoutBlock] = []
    for art in artifacts:
        ordered.extend(resolve_reading_order(detector.segment_page(doc, art), art.width_pt, art.height_pt))
    doc.close()

    crop_visual_assets(ordered, page_map, doc_id, local_store, dpi=300)
    SpecializedExtractorSuite(local_settings).enrich_blocks(ordered, page_map)
    questions = segment_questions_and_link_assets(ordered, page_map, doc_id, local_store, dpi=300)

    assert [q.question_no for q in questions] == ["1", "2", "3", "4"]
    assert [q.question_order for q in questions] == [1, 2, 3, 4]

    # Verify Question 4 has 1 image + 1 table with exact before/after line anchors
    q4 = questions[3]
    assert len(q4.assets) == 2
    img_asset, tbl_asset = q4.assets[0], q4.assets[1]

    assert img_asset.asset_type == AssetType.IMAGE
    assert f"[[IMG:{img_asset.asset_id}]]" in q4.body_text
    assert img_asset.anchor_line_before == "Consider the circuit shown below."
    assert img_asset.anchor_line_after is not None
    assert "Find the current $I_0$" in img_asset.anchor_line_after

    assert tbl_asset.asset_type == AssetType.TABLE
    assert f"[[TBL:{tbl_asset.asset_id}]]" in q4.body_text
    assert tbl_asset.anchor_line_before == img_asset.anchor_line_after
    assert tbl_asset.anchor_line_after == "Use the values above to compute total power dissipated."
    assert tbl_asset.table_html and "<table>" in tbl_asset.table_html
    assert tbl_asset.table_json and len(tbl_asset.table_json["rows"]) == 2

    # Stitched audit crop saved in object storage
    assert q4.source_crop_url and local_store.exists(q4.source_crop_url)


def test_standalone_question_number_rescues_same_row_line(
    local_store: LocalObjectStore, tmp_path: Path
):
    from stem_pipeline.models import PageArtifact, PageType, TextLine
    from stem_pipeline.models import BBox

    # Create a dummy 300 DPI page image
    from PIL import Image

    png_path = tmp_path / "p1.png"
    Image.new("RGB", (2550, 3300), color=(255, 255, 255)).save(png_path)
    art = PageArtifact(
        page_number=1,
        width_pt=612.0,
        height_pt=792.0,
        render_dpi=300,
        render_url="local://qbank/p1.png",
        render_local_path=str(png_path),
        page_type=PageType.SCANNED,
        native_char_count=0,
        broken_glyph_ratio=0.0,
        image_coverage_ratio=0.0,
    )
    blk = LayoutBlock(
        block_id="b1",
        page=1,
        block_type=BlockType.BODY_TEXT,
        bbox=BBox(page=1, x0=30, y0=40, x1=400, y1=180),
        lines=[
            TextLine(text="9. First question.", bbox=BBox(page=1, x0=34, y0=40, x1=200, y1=55)),
            TextLine(text="If cos A = 4", bbox=BBox(page=1, x0=74, y0=75, x1=150, y1=92)),
            TextLine(text="10.", bbox=BBox(page=1, x0=34, y0=79, x1=52, y1=93)),
            TextLine(text="then tan A is:", bbox=BBox(page=1, x0=155, y0=79, x1=280, y1=93)),
        ],
    )
    qs = segment_questions_and_link_assets([blk], {1: art}, uuid4(), local_store, dpi=300)
    assert [q.question_no for q in qs] == ["9", "10"]
    assert qs[0].body_text == "First question."
    assert qs[1].body_text.startswith("If cos A = 4")


def test_geometric_fraction_and_minus_reconstruction():
    from stem_pipeline.models import BBox
    from stem_pipeline.pipeline.extractors import _merge_ocr_detections_to_lines

    # Simulate OCR boxes for "(A)  -  2 / 3" where 2 is above bar and 3 is below bar
    # At 72 DPI (dpi_x=72.0):
    detections = [
        ([[74, 587], [97, 587], [97, 604], [74, 604]], "(A)", 1.0),
        ([[130, 580], [141, 580], [141, 594], [130, 594]], "2", 1.0),
        ([[130, 599], [140, 599], [140, 613], [130, 613]], "3", 1.0),
    ]
    h_bars = [
        (117.4, 597.4, 125.0, 598.2),  # minus bar
        (131.2, 597.2, 140.1, 597.2),  # fraction bar
    ]
    lines, min_conf = _merge_ocr_detections_to_lines(
        detections, BBox(page=1, x0=0, y0=0, x1=612, y1=792), dpi_x=72.0, h_bars=h_bars
    )
    assert min_conf == 1.0
    assert len(lines) == 1
    assert lines[0].text == r"(A) $-\frac{2}{3}$"


def test_compact_subpart_and_fullwidth_dot_anchoring(
    local_store: LocalObjectStore, tmp_path: Path
):
    from PIL import Image
    from stem_pipeline.models import BBox, PageArtifact, PageType, TextLine

    png_path = tmp_path / "p_fw.png"
    Image.new("RGB", (2550, 3300), color=(255, 255, 255)).save(png_path)
    art = PageArtifact(
        page_number=1,
        width_pt=612.0,
        height_pt=792.0,
        render_dpi=300,
        render_url="local://qbank/p_fw.png",
        render_local_path=str(png_path),
        page_type=PageType.SCANNED,
        native_char_count=0,
        broken_glyph_ratio=0.0,
        image_coverage_ratio=0.0,
    )
    blk = LayoutBlock(
        block_id="b_fw",
        page=1,
        block_type=BlockType.BODY_TEXT,
        bbox=BBox(page=1, x0=30, y0=40, x1=400, y1=180),
        lines=[
            TextLine(text="27. Simple question.", bbox=BBox(page=1, x0=34, y0=40, x1=200, y1=55)),
            TextLine(text="28.(a) Prove that:", bbox=BBox(page=1, x0=34, y0=75, x1=200, y1=90)),
            TextLine(text="29. Next question.", bbox=BBox(page=1, x0=34, y0=110, x1=200, y1=125)),
        ],
    )
    qs = segment_questions_and_link_assets([blk], {1: art}, uuid4(), local_store, dpi=300)
    assert [q.question_no for q in qs] == ["27", "28", "29"]
    assert qs[1].body_text.startswith("(a) Prove that:")
