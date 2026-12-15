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


def test_strips_exam_marks_and_section_banners(local_store: LocalObjectStore, tmp_path: Path):
    from PIL import Image
    from stem_pipeline.models import BBox, PageArtifact, PageType, TextLine

    png_path = tmp_path / "p_marks.png"
    Image.new("RGB", (2550, 3300), color=(255, 255, 255)).save(png_path)
    art = PageArtifact(
        page_number=1,
        width_pt=600.0,
        height_pt=800.0,
        render_dpi=300,
        render_url="local://qbank/p_marks.png",
        render_local_path=str(png_path),
        page_type=PageType.SCANNED,
        native_char_count=0,
        broken_glyph_ratio=0.0,
        image_coverage_ratio=0.0,
    )
    blk = LayoutBlock(
        block_id="b_marks",
        page=1,
        block_type=BlockType.BODY_TEXT,
        bbox=BBox(page=1, x0=30, y0=40, x1=560, y1=260),
        lines=[
            TextLine(text="37. Find the height of the building:", bbox=BBox(page=1, x0=40, y0=40, x1=320, y1=55)),
            TextLine(text="(i) What is the height of the building ?", bbox=BBox(page=1, x0=60, y0=65, x1=340, y1=80)),
            TextLine(text="1", bbox=BBox(page=1, x0=510, y0=65, x1=522, y1=80)),  # right-margin mark
            TextLine(text="(ii) Find the volume if edge is 7 cm. 2", bbox=BBox(page=1, x0=60, y0=95, x1=525, y1=110)),
            TextLine(text="[3 marks]", bbox=BBox(page=1, x0=480, y0=120, x1=540, y1=135)),
            TextLine(text="SECTION E", bbox=BBox(page=1, x0=240, y0=150, x1=340, y1=165)),
            TextLine(text="3x4=12", bbox=BBox(page=1, x0=490, y0=170, x1=540, y1=185)),
            TextLine(text="Case Study - 1", bbox=BBox(page=1, x0=40, y0=190, x1=160, y1=205)),
        ],
    )
    qs = segment_questions_and_link_assets([blk], {1: art}, uuid4(), local_store, dpi=300)
    assert len(qs) == 1
    assert qs[0].body_text == (
        "Find the height of the building:\n"
        "(i) What is the height of the building ?\n"
        "(ii) Find the volume if edge is 7 cm."
    )


def test_geometric_superscript_recovery_and_power_formatting():
    from PIL import Image, ImageDraw
    from stem_pipeline.models import BBox
    from stem_pipeline.pipeline.extractors import (
        _format_inline_powers,
        _recover_superscripts_on_raw_items,
    )

    # Synthetic 300 DPI line image: base glyph ("5") at x=[40..65], y=[45..80]; superscript ("n") raised at x=[75..98], y=[16..40]
    img = Image.new("RGB", (300, 120), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([40, 45, 65, 80], fill=(0, 0, 0))
    draw.rectangle([75, 16, 98, 40], fill=(0, 0, 0))

    # Subscript below baseline at x=[210..232], y=[65..92] right after base at x=[180..202], y=[45..80] -> must NOT trigger
    draw.rectangle([180, 45, 202, 80], fill=(0, 0, 0))
    draw.rectangle([210, 65, 232, 92], fill=(0, 0, 0))

    def _mock_ocr(arr):
        h = arr.shape[0]
        return [([[0, 0], [10, 0], [10, 10], [0, 10]], "n" if h < 135 else "5", 0.96)], None

    scale = 72.0 / 300.0
    raw = [
        [20 * scale, 25 * scale, 120 * scale, 90 * scale, '5"', 0.91],
        [20 * scale, 25 * scale, 120 * scale, 90 * scale, "5²", 0.91],
        [170 * scale, 25 * scale, 250 * scale, 95 * scale, "a1", 0.95],
    ]
    out = _recover_superscripts_on_raw_items(
        raw, page_img=img, dpi=300, ocr_engine=_mock_ocr, origin_bbox=BBox(page=1, x0=0, y0=0, x1=72, y1=29)
    )
    assert out[0][4] == "5^n"
    assert out[1][4] == "5^n"
    assert out[2][4] == "a1"

    assert _format_inline_powers("5^n ends with cm^3 and 160 cm^2 plus tan^2 + cosec^3") == (
        r"$5^n$ ends with cm³ and 160 cm² plus $\tan^2$ + $\text{cosec}^3$"
    )


def test_cjk_second_opinion_and_neq_not_swallowed_by_fraction():
    from PIL import Image
    from stem_pipeline.models import BBox
    from stem_pipeline.pipeline.extractors import (
        _reconstruct_fractions_and_operators,
        _refine_cjk_and_low_conf_items,
    )

    img = Image.new("RGB", (1000, 1200), (255, 255, 255))

    class _MockV6Res:
        txts = ("≠",)
        scores = (0.997,)

    raw = [
        [156.0, 209.0, 173.0, 227.0, "b1", 0.98],
        [152.0, 228.0, 177.0, 249.0, "b2", 0.98],
        [179.5, 222.0, 190.5, 232.0, "去", 0.73],
        [194.0, 212.0, 210.0, 228.0, "c1", 0.98],
        [193.0, 233.0, 211.0, 249.0, "c2", 0.98],
    ]
    refined = _refine_cjk_and_low_conf_items(
        raw, page_img=img, dpi=300, fallback_engine=lambda _arr: _MockV6Res()
    )
    assert refined[2][4] == "≠"
    assert refined[2][5] == 0.997

    h_bars = [
        (152.0, 228.0, 177.0, 228.5),
        (193.0, 230.0, 211.0, 230.5),
    ]
    combined = _reconstruct_fractions_and_operators(refined, h_bars, img, dpi=300)
    texts = [it[4] for it in sorted(combined, key=lambda x: x[0])]
    assert texts == [r"$\frac{b_1}{b_2}$", "≠", r"$\frac{c_1}{c_2}$"]


def test_comma_in_gap_radical_bar_suppression_and_dense_powers():
    from PIL import Image, ImageDraw
    from stem_pipeline.models import BBox
    from stem_pipeline.pipeline.extractors import (
        _clean_math_token,
        _detect_comma_in_gap,
        _merge_ocr_detections_to_lines,
        _reconstruct_fractions_and_operators,
        _recover_superscripts_on_raw_items,
    )

    # 1. Comma recovery in gap right after a fraction
    img = Image.new("RGB", (600, 200), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    # Draw comma in lower half of baseline at x=[200..210], y=[130..146] at 300 DPI (gap x=47..52pt, y=10..40pt)
    draw.rectangle([200, 128, 208, 144], fill=(0, 0, 0))
    scale = 72.0 / 300.0
    assert _detect_comma_in_gap(img, 195 * scale, 50 * scale, 215 * scale, 150 * scale, dpi=300) is True

    # 2. Inner √ vinculum bar suppressed by wider fraction bar
    raw = [
        [361.0, 305.0, 370.5, 317.0, "4", 0.99],
        [353.0, 318.0, 377.0, 341.0, "√3", 0.95],
    ]
    h_bars = [
        (366.1, 323.6, 373.9, 323.6),  # inner √ overbar (w=7.8) listed first
        (356.5, 321.1, 374.5, 321.1),  # outer fraction bar (w=18.0)
    ]
    combined = _reconstruct_fractions_and_operators(raw, h_bars, None, dpi=300)
    assert [it[4] for it in combined] == [r"$\frac{4}{\sqrt{3}}$"]

    # 3. Clean duplicate ^2 2 and '0' -> \theta in trig identity (without double-escaping \)
    assert _clean_math_token(r"\sec^2 2 0-1") == r"\sec^2 \theta-1"
    assert _clean_math_token("sec^2 2 0-1") == r"\sec^2 \theta-1"

    # 4. Dense superscript list ("1²,32,52, 7²") recovers all 4 powers + normalizes trailing ",.." ellipsis
    dense_img = Image.new("RGB", (400, 120), (255, 255, 255))
    ddraw = ImageDraw.Draw(dense_img)
    # 4 base + raised superscript pairs across width
    positions = [(20, 46), (110, 136), (200, 226), (290, 316)]
    for bx, sx in positions:
        ddraw.rectangle([bx, 42, bx + 20, 82], fill=(0, 0, 0))
        ddraw.rectangle([sx, 14, sx + 18, 42], fill=(0, 0, 0))

    def _mock_dense(arr):
        return [([[0, 0], [10, 0], [10, 10], [0, 10]], "2", 0.95)], None

    detections = [([[10, 10], [340, 10], [340, 95], [10, 95]], "1²,32,52, 7², .", 0.90)]
    lines, _ = _merge_ocr_detections_to_lines(
        detections,
        BBox(page=1, x0=0, y0=0, x1=400 * scale, y1=120 * scale),
        dpi_x=300.0,
        page_img=dense_img,
        render_dpi=300,
        ocr_engine=_mock_dense,
    )
    assert lines[0].text == r"$1^2$,$3^2$,$5^2$, $7^2$, ..."

    # 5. Multi-fraction merged OCR boxes ("PQ _ 7", "XQ3") are consumed and each disjoint bar recovers separately
    m_img = Image.new("RGB", (600, 200), (255, 255, 255))
    raw_multi = [
        [266.0, 53.0, 324.0, 68.0, "PQ _ 7", 0.86],
        [266.0, 71.0, 322.0, 87.0, "XQ3", 0.99],
    ]
    bars_multi = [
        (267.0, 69.5, 289.5, 69.5),
        (311.0, 69.3, 320.0, 69.3),
    ]

    def _mock_multi(arr):
        return [([[2, 2], [20, 2], [20, 20], [2, 20]], "val", 0.97)], None

    comb_multi = _reconstruct_fractions_and_operators(raw_multi, bars_multi, m_img, dpi=72, ocr_engine=_mock_multi)
    assert [it[4] for it in comb_multi] == [r"$\frac{val}{val}$", r"$\frac{val}{val}$"]

    # 6. Inline minus bars and √ overbars inside straddling lines are NEVER consumed as fractions
    raw_inline = [
        [115.0, 393.0, 281.0, 409.0, "-1.2, -3.2, -5.2", 0.91],
        [117.0, 420.0, 220.0, 439.0, "√2 , √8 , √18 ,..", 0.79],
        [268.0, 469.0, 360.0, 483.0, "= sec θ - tan θ", 0.88],
    ]
    bars_inline = [
        (117.4, 402.0, 125.5, 402.8),
        (155.6, 402.0, 163.6, 402.8),
        (128.4, 422.2, 136.6, 422.2),
        (158.2, 421.7, 166.7, 421.7),
        (186.7, 421.7, 201.4, 421.7),
        (315.7, 476.8, 323.7, 477.6),
    ]
    comb_inline = _reconstruct_fractions_and_operators(raw_inline, bars_inline, m_img, dpi=72)
    assert [it[4] for it in comb_inline] == ["-1.2, -3.2, -5.2", "√2 , √8 , √18 ,..", "= sec θ - tan θ"]


def test_rupee_angle_zero_o_repair_and_weighted_confidence():
    import numpy as np
    from PIL import Image, ImageDraw

    from stem_pipeline.models import BBox
    from stem_pipeline.pipeline.extractors import _merge_ocr_detections_to_lines

    scale = 72.0 / 300.0
    img = Image.new("RGB", (900, 300), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # Draw a synthetic Rupee '₹' glyph at x=240..270, y=30..70 (2 top bars + upper stem + lower-right diagonal leg)
    draw.rectangle([240, 32, 270, 36], fill=(0, 0, 0))
    draw.rectangle([240, 42, 270, 46], fill=(0, 0, 0))
    draw.rectangle([252, 32, 256, 52], fill=(0, 0, 0))
    draw.line([(252, 52), (268, 68)], fill=(0, 0, 0), width=4)

    # Draw a synthetic Angle '∠' glyph at x=130..168, y=130..165 (right-leaning top ray + bottom base bar)
    draw.line([(132, 162), (166, 132)], fill=(0, 0, 0), width=4)
    draw.rectangle([132, 160, 166, 164], fill=(0, 0, 0))

    detections = [
        # Currency line with dropped ₹ + '7o.' + H2O preservation + trig '60o' degree preservation
        ([[20, 24], [520, 24], [520, 76], [20, 76]], "expenses by  7o. H2O sin 60o", 0.98),
        # Angle line with dropped ∠ before vertex APB
        ([[20, 124], [460, 124], [460, 172], [20, 172]], "then  APB equals", 0.97),
        # Multi-box line: high-conf text + single 1-char symbol at 0.72 -> weighted conf remains >= 0.85
        ([[20, 210], [260, 210], [260, 248], [20, 248]], "Volume of sphere", 0.99),
        ([[275, 210], [295, 210], [295, 248], [275, 248]], "π", 0.72),
    ]
    lines, _ = _merge_ocr_detections_to_lines(
        detections,
        BBox(page=1, x0=0, y0=0, x1=900 * scale, y1=300 * scale),
        dpi_x=300.0,
        page_img=img,
        render_dpi=300,
    )
    assert lines[0].text == "expenses by ₹ 70. H2O sin 60°"
    assert lines[1].text == "then ∠ APB equals"
    assert lines[2].confidence >= 0.90

    # A corrupted multi-char span (>=4 chars) must still keep the low floor so sanctity gate catches it
    bad_lines, bad_min = _merge_ocr_detections_to_lines(
        [
            ([[20, 20], [180, 20], [180, 50], [20, 50]], "Question text", 0.99),
            ([[195, 20], [380, 20], [380, 50], [195, 50]], "pqnos", 0.52),
        ],
        BBox(page=1, x0=0, y0=0, x1=500 * scale, y1=100 * scale),
        dpi_x=300.0,
    )
    assert bad_lines[0].confidence == 0.52
    assert bad_min == 0.52

    # Verify subscript repair (biy -> b1y) and trig zero guard (= 0 stays 0, sin 0 -> sin \theta when θ present)
    eq_lines, _ = _merge_ocr_detections_to_lines(
        [
            ([[20, 20], [420, 20], [420, 50], [20, 50]], "a1x + biy + c1 = 0", 0.96),
            ([[20, 80], [420, 80], [420, 110], [20, 110]], "If sin θ = 0, find cos 0", 0.96),
        ],
        BBox(page=1, x0=0, y0=0, x1=500 * scale, y1=150 * scale),
        dpi_x=300.0,
    )
    assert eq_lines[0].text == "a1x + b1y + c1 = 0"
    assert eq_lines[1].text == r"If sin θ = 0, find cos \theta"

    # Reject italic L / F in _is_angle_glyph and _is_rupee_glyph
    from stem_pipeline.pipeline.extractors import _is_angle_glyph, _is_rupee_glyph

    l_img = Image.new("RGB", (40, 44), (255, 255, 255))
    ldraw = ImageDraw.Draw(l_img)
    ldraw.rectangle([4, 4, 8, 40], fill=(0, 0, 0))
    ldraw.rectangle([4, 36, 36, 40], fill=(0, 0, 0))
    assert _is_angle_glyph(np.array(l_img.convert("L")) < 180, scale=300.0 / 72.0) is False

    e_img = Image.new("RGB", (32, 42), (255, 255, 255))
    edraw = ImageDraw.Draw(e_img)
    edraw.rectangle([4, 4, 28, 8], fill=(0, 0, 0))
    edraw.rectangle([4, 16, 28, 20], fill=(0, 0, 0))
    edraw.rectangle([4, 36, 28, 40], fill=(0, 0, 0))
    edraw.rectangle([4, 4, 8, 40], fill=(0, 0, 0))
    assert _is_rupee_glyph(np.array(e_img.convert("L")) < 180, scale=300.0 / 72.0) is False


def test_math_line_strict_confidence_skeleton_and_no_exponent_inflation(tmp_path: Path):
    from PIL import Image, ImageDraw

    from stem_pipeline.config import Settings
    from stem_pipeline.models import BBox, BlockType, LayoutBlock, PageArtifact, PageType, TextLine
    from stem_pipeline.pipeline.extractors import (
        SpecializedExtractorSuite,
        _extract_math_skeleton,
        _recover_superscripts_on_raw_items,
    )

    # 1. Skeleton catches digit flips ('90°' vs 'o06') and sign flips while ignoring '₹'
    assert _extract_math_skeleton("(D) 90°") == "90"
    assert _extract_math_skeleton("(D) o06") == "06"
    assert _extract_math_skeleton("a + b = 5") != _extract_math_skeleton("a - b = 5")
    assert _extract_math_skeleton("expenses by ₹ 4,200") == _extract_math_skeleton("expenses by 4,200")

    # 2. Uncertain < 0.85 heuristic exponent recovery stays <= 0.84 (never auto-inflated to 0.90)
    sup_img = Image.new("RGB", (300, 120), (255, 255, 255))
    sdraw = ImageDraw.Draw(sup_img)
    sdraw.rectangle([40, 45, 65, 80], fill=(0, 0, 0))
    sdraw.rectangle([75, 16, 98, 40], fill=(0, 0, 0))
    scale = 72.0 / 300.0
    raw = [[20 * scale, 25 * scale, 120 * scale, 90 * scale, '5"', 0.79]]
    _recover_superscripts_on_raw_items(
        raw,
        sup_img,
        dpi=300,
        ocr_engine=lambda _arr: ([([[0, 0], [10, 0], [10, 10], [0, 10]], "2", 0.95)], None),
        origin_bbox=BBox(page=1, x0=0.0, y0=0.0, x1=72.0, y1=29.0),
    )
    assert raw[0][4] == "5^2"
    assert float(raw[0][5]) <= 0.84

    # 3. enrich_blocks never exempts inline math ($) lines from strict minimum confidence
    page_img_path = tmp_path / "scan_p1.png"
    Image.new("RGB", (800, 1000), (255, 255, 255)).save(page_img_path)
    p_art = PageArtifact(
        page_number=1,
        width_pt=192.0,
        height_pt=240.0,
        render_dpi=300,
        render_url="local://qbank/scan_p1.png",
        render_local_path=str(page_img_path),
        page_type=PageType.SCANNED,
        native_char_count=0,
        broken_glyph_ratio=0.0,
        image_coverage_ratio=1.0,
    )
    blk = LayoutBlock(
        block_id="p1_b1",
        page=1,
        block_type=BlockType.BODY_TEXT,
        bbox=BBox(page=1, x0=10.0, y0=10.0, x1=180.0, y1=100.0),
    )
    mock_lines = [
        TextLine(text="Read carefully and find the exact value below:", bbox=BBox(page=1, x0=12, y0=15, x1=175, y1=32), confidence=0.98),
        TextLine(text="Solve $x^2 + 3 = 0$", bbox=BBox(page=1, x0=12, y0=40, x1=140, y1=58), confidence=0.78),
    ]
    extractor = SpecializedExtractorSuite(
        Settings(database_url=f"sqlite:///{(tmp_path / 'e.db').as_posix()}"),
        boxed_ocr_fn=lambda *_args, **_kwargs: (mock_lines, 0.78),
    )
    extractor.enrich_blocks([blk], {1: p_art}, pdf_doc=None)
    assert blk.confidence == 0.78


def test_mcq_margin_option_protection_and_section_instruction_filter(local_store: LocalObjectStore, tmp_path: Path):
    from PIL import Image
    from stem_pipeline.models import BBox, PageArtifact, PageType, TextLine
    from stem_pipeline.pipeline.question_parser import _strip_trailing_margin_mark

    assert (
        _strip_trailing_margin_mark(
            "(B) 4",
            TextLine(text="(B) 4", bbox=BBox(page=1, x0=500, y0=10, x1=600, y1=20)),
            612.0,
        )
        == "(B) 4"
    )

    png_path = tmp_path / "p_sec.png"
    Image.new("RGB", (2550, 3300), color=(255, 255, 255)).save(png_path)
    art = PageArtifact(
        page_number=1,
        width_pt=612.0,
        height_pt=792.0,
        render_dpi=300,
        render_url="local://qbank/p_sec.png",
        render_local_path=str(png_path),
        page_type=PageType.SCANNED,
        native_char_count=0,
        broken_glyph_ratio=0.0,
        image_coverage_ratio=0.0,
    )
    blk = LayoutBlock(
        block_id="b_sec",
        page=1,
        block_type=BlockType.BODY_TEXT,
        bbox=BBox(page=1, x0=30, y0=40, x1=560, y1=260),
        lines=[
            TextLine(text="20. Find the roots of x^2 - 1 = 0.", bbox=BBox(page=1, x0=40, y0=40, x1=320, y1=55)),
            TextLine(text="SECTION B", bbox=BBox(page=1, x0=240, y0=80, x1=340, y1=95)),
            TextLine(text="This section consists of 5 questions", bbox=BBox(page=1, x0=40, y0=100, x1=420, y1=115)),
            TextLine(text="of 2 marks each.", bbox=BBox(page=1, x0=40, y0=118, x1=200, y1=132)),
            TextLine(text="21. Prove that sqrt(2) is irrational.", bbox=BBox(page=1, x0=40, y0=150, x1=320, y1=165)),
        ],
    )
    qs = segment_questions_and_link_assets([blk], {1: art}, uuid4(), local_store, dpi=300)
    assert [q.question_no for q in qs] == ["20", "21"]
    assert "SECTION B" not in qs[0].body_text
    assert "5 questions" not in qs[0].body_text
    assert "2 marks each" not in qs[0].body_text


def test_strips_cbse_footer_chrome_and_merges_split_mcq_label(local_store: LocalObjectStore, tmp_path: Path):
    from PIL import Image
    from stem_pipeline.models import BBox, PageArtifact, PageType, TextLine

    png_path = tmp_path / "p_chrome.png"
    Image.new("RGB", (2550, 3300), color=(255, 255, 255)).save(png_path)
    art = PageArtifact(
        page_number=1,
        width_pt=612.0,
        height_pt=792.0,
        render_dpi=300,
        render_url="local://qbank/p_chrome.png",
        render_local_path=str(png_path),
        page_type=PageType.BORN_DIGITAL,
        native_char_count=100,
        broken_glyph_ratio=0.0,
        image_coverage_ratio=0.0,
    )
    blk = LayoutBlock(
        block_id="b_chr",
        page=1,
        block_type=BlockType.BODY_TEXT,
        bbox=BBox(page=1, x0=30, y0=40, x1=560, y1=260),
        lines=[
            TextLine(text="10. Distance is:", bbox=BBox(page=1, x0=40, y0=40, x1=200, y1=55)),
            TextLine(text="(A)", bbox=BBox(page=1, x0=60, y0=70, x1=82, y1=85)),
            TextLine(text="13 units", bbox=BBox(page=1, x0=95, y0=70, x1=160, y1=85)),
            TextLine(text="430/4/1 { } Page 15 of 24 P.T.O.", bbox=BBox(page=1, x0=40, y0=740, x1=540, y1=755)),
        ],
    )
    qs = segment_questions_and_link_assets([blk], {1: art}, uuid4(), local_store, dpi=300)
    assert len(qs) == 1
    assert "(A) 13 units" in qs[0].body_text
    assert "P.T.O." not in qs[0].body_text
    assert "Page 15 of 24" not in qs[0].body_text


def test_low_conf_english_reocr_and_trig_calculus_normalization():
    from PIL import Image
    from stem_pipeline.models import BBox
    from stem_pipeline.pipeline.extractors import (
        _merge_ocr_detections_to_lines,
        _refine_cjk_and_low_conf_items,
        normalize_inline_math_unicode,
    )

    # 1. Low-confidence (< 0.78) garbled English prose is re-OCR'd via fallback engine
    img = Image.new("RGB", (800, 120), (255, 255, 255))

    class _MockEngRes:
        txts = ("toys displayed and you wanted them to buy",)
        scores = (0.96,)

    raw = [[20.0, 20.0, 500.0, 50.0, "p qno s e nq o pm on pu pas so", 0.53]]
    refined = _refine_cjk_and_low_conf_items(
        raw, page_img=img, dpi=300, fallback_engine=lambda _arr: _MockEngRes()
    )
    assert refined[0][4] == "toys displayed and you wanted them to buy"
    assert float(refined[0][5]) == 0.96

    # 2. Trig powers, sec 0.cosec 0, r2 sin 60°, and calculus Unicode -> LaTeX
    origin = BBox(page=1, x0=0.0, y0=0.0, x1=612.0, y1=792.0)
    lines, _ = _merge_ocr_detections_to_lines(
        [
            ([[20, 20], [450, 20], [450, 45], [20, 45]], "sec3 θ - sec 0.cosec 0 (sec 0+ cosec θ)", 0.95),
            ([[20, 60], [320, 60], [320, 85], [20, 85]], "- r2 sin 60°", 0.95),
        ],
        origin,
        dpi_x=300.0,
    )
    assert r"$\sec^3$" in lines[0].text
    assert r"sec \theta.cosec \theta" in lines[0].text
    assert r"$-r^2$" in lines[1].text or r"$r^2$" in lines[1].text

    calc = normalize_inline_math_unicode(r"Evaluate $\lim_{x → ∞} ∫ x^2 dx$ and $∂f/∂x$")
    assert r"\to" in calc
    assert r"\infty" in calc
    assert r"\int" in calc
    assert r"\partial" in calc


def test_clean_math_token_pi_and_radius_powers():
    from stem_pipeline.pipeline.extractors import _clean_math_token

    assert _clean_math_token("Tr 2") == r"\pi r^2"
    assert _clean_math_token("2Tr") == r"2\pi r"
    assert _clean_math_token("πr2") == r"\pi r^2"
    assert _clean_math_token("π r 2") == r"\pi r^2"
    assert _clean_math_token("a1 + b2") == "a_1 + b_2"
