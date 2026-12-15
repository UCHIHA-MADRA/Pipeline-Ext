from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from PIL import Image, ImageDraw

from stem_pipeline.config import Settings
from stem_pipeline.models import (
    AssetType,
    BBox,
    BlockType,
    ExtractedAsset,
    ExtractedQuestion,
    LayoutBlock,
    PageArtifact,
    PageType,
)
from stem_pipeline.pipeline.validator import (
    audit_page_pixel_coverage,
    check_confidence_and_tables,
    check_sequence_integrity,
    validate_latex_in_text,
)


def _dummy_q(q_no: str, order: int, body: str, conf: float = 1.0) -> ExtractedQuestion:
    return ExtractedQuestion(
        question_id=uuid4(),
        doc_id=uuid4(),
        question_no=q_no,
        question_order=order,
        body_text=body,
        source_pages=[1],
        source_crop_url="local://qbank/crop.png",
        content_sha256="0" * 64,
        min_confidence=conf,
    )


def test_latex_validator_catches_broken_syntax():
    ok = validate_latex_in_text(r"Find $I_0$ when $\theta = \frac{\pi}{3}$ and $$E = mc^2$$.")
    assert ok.passed

    bad_brace = validate_latex_in_text(r"Find $\frac{\pi}{3$")
    assert not bad_brace.passed
    assert "Unclosed brace" in (bad_brace.reason or "")

    bad_dollar = validate_latex_in_text(r"Find $x + 1 = 2")
    assert not bad_dollar.passed

    bad_macro = validate_latex_in_text(r"Evaluate $\bogusmacro{x}$")
    assert not bad_macro.passed


def test_sequence_integrity_catches_skipped_and_duplicate():
    q1 = _dummy_q("1", 1, "Q1")
    q3 = _dummy_q("3", 2, "Q3")
    res = check_sequence_integrity([q1, q3])
    assert res[q1.question_id].passed
    assert not res[q3.question_id].passed
    assert "Skipped" in (res[q3.question_id].reason or "")

    dup1 = _dummy_q("1", 1, "Q1")
    dup2 = _dummy_q("1", 2, "Q1 duplicate")
    res_dup = check_sequence_integrity([dup1, dup2])
    assert not res_dup[dup1.question_id].passed
    assert not res_dup[dup2.question_id].passed


def test_confidence_and_table_mismatch_quarantine(local_settings: Settings):
    aid = uuid4()
    q_low = _dummy_q("1", 1, f"Table below:\n[[TBL:{aid}]]", conf=0.55)
    q_low.assets.append(
        ExtractedAsset(
            asset_id=aid,
            asset_type=AssetType.TABLE,
            position_index=0,
            image_url="local://qbank/t.png",
            table_html="<table><tr><td>1</td></tr></table>",
            table_json={"rows": [["1"], ["2"]]},  # mismatch: 2 vs 1
            bbox=BBox(page=1, x0=0, y0=0, x1=100, y1=50),
            confidence=0.95,
        )
    )
    chk = check_confidence_and_tables(q_low, local_settings)
    assert not chk.passed
    assert "Low extraction confidence" in (chk.reason or "")
    assert "Table row mismatch" in (chk.reason or "")


def test_mcq_degree_consistency_and_dot_artifact_quarantine(local_settings: Settings):
    q_bad = _dummy_q(
        "14",
        1,
        "Find angle APB:\n(A) 130°\n(B) 50°\n(C) 120°\n(D) .06",
        conf=0.95,
    )
    chk = check_confidence_and_tables(q_bad, local_settings)
    assert not chk.passed
    assert "missing degree symbol" in (chk.reason or "")
    assert "Suspicious leading-dot" in (chk.reason or "")


def test_pixel_coverage_audit_detects_dropped_ink(local_settings: Settings, tmp_path: Path):
    img_path = tmp_path / "page1.png"
    img = Image.new("L", (1000, 1400), color=255)
    draw = ImageDraw.Draw(img)
    # Draw large dark ink region inside body that is NOT covered by any layout block
    draw.rectangle([100, 300, 500, 600], fill=0)
    img.save(img_path)

    art = PageArtifact(
        page_number=1,
        width_pt=240.0,
        height_pt=336.0,
        render_dpi=300,
        render_url="local://qbank/p1.png",
        render_local_path=str(img_path),
        page_type=PageType.BORN_DIGITAL,
        native_char_count=100,
        broken_glyph_ratio=0.0,
        image_coverage_ratio=0.0,
    )
    res_fail = audit_page_pixel_coverage({1: art}, [], local_settings)
    assert not res_fail[1].passed

    # Covering that region passes pixel coverage audit
    cover_block = LayoutBlock(
        block_id="blk_1",
        page=1,
        block_type=BlockType.FIGURE,
        bbox=BBox(page=1, x0=20.0, y0=70.0, x1=125.0, y1=150.0),
    )
    res_pass = audit_page_pixel_coverage({1: art}, [cover_block], local_settings)
    assert res_pass[1].passed


def test_cjk_empty_option_and_option_dot_cleanup(local_settings: Settings):
    from stem_pipeline.pipeline.extractors import _merge_ocr_detections_to_lines

    # Post-OCR normalizer cleans "(D)..15" and fullwidth comma "3，"
    origin = BBox(page=1, x0=0.0, y0=0.0, x1=612.0, y1=792.0)
    detections = [
        ([[50, 100], [180, 100], [180, 120], [50, 120]], "(D)..15", 0.92),
        ([[50, 140], [180, 140], [180, 160], [50, 160]], "2, 3\uff0c 4", 0.94),
        ([[50, 180], [140, 180], [140, 200], [50, 200]], "(D)15", 0.91),
    ]
    lines, _ = _merge_ocr_detections_to_lines(detections, origin, dpi_x=300.0)
    assert lines[0].text == "(D) 15"
    assert lines[1].text == "2, 3, 4"
    assert lines[2].text == "(D) 15"

    # Validator catches CJK hallucinations, empty MCQ options, and corrupted option punctuation
    q_cjk = _dummy_q("6", 1, r"$\frac{a_1}{a_2}$ 去 $\frac{b_1}{b_2}$", conf=0.95)
    chk_cjk = check_confidence_and_tables(q_cjk, local_settings)
    assert not chk_cjk.passed
    assert "non-English/CJK" in (chk_cjk.reason or "")

    q_empty = _dummy_q("12", 1, "Height is:\n(A)\n(B)\n(C) 60\n(D) 30", conf=0.95)
    chk_empty = check_confidence_and_tables(q_empty, local_settings)
    assert not chk_empty.passed
    assert "Empty MCQ option (A)" in (chk_empty.reason or "")
    assert "Empty MCQ option (B)" in (chk_empty.reason or "")


def test_numeric_o_currency_unit_cleanup_and_ocr_artifact_quarantine(local_settings: Settings):
    from stem_pipeline.pipeline.extractors import _merge_ocr_detections_to_lines

    origin = BBox(page=1, x0=0.0, y0=0.0, x1=612.0, y1=792.0)
    detections = [
        ([[50, 100], [450, 100], [450, 120], [50, 120]], "A loan of ? 1,18,0oo by ? 1o0 for 1oo days at 3:6 m in 3oth", 0.94),
    ]
    lines, _ = _merge_ocr_detections_to_lines(detections, origin, dpi_x=300.0)
    assert lines[0].text == "A loan of ₹ 1,18,000 by ₹ 100 for 100 days at 3.6 m in 30th"

    # Ambiguous OCR corruptions are caught by validator even at high OCR confidence
    q_bad = _dummy_q(
        "3",
        1,
        'For natural n, 5" ends with digit and expenses 7o in 160 cm2 cm? tan2 α?β and V1 + x.',
        conf=0.95,
    )
    chk = check_confidence_and_tables(q_bad, local_settings)
    assert not chk.passed
    assert "'o'/'O' letter inside numeric token" in (chk.reason or "")
    assert "quote" in (chk.reason or "")
    assert "'?' placeholder" in (chk.reason or "")
    assert "'V' + digits" in (chk.reason or "")
    assert "Unformatted power digit" in (chk.reason or "")
    assert "Greek math symbol" in (chk.reason or "")


def test_hardened_latex_arity_language_chrome_anchors_and_image_tables(tmp_path: Path):
    from stem_pipeline.storage.object_store import LocalObjectStore

    # 1. Offline LaTeX structural arity + CBSE macros
    bad_frac = validate_latex_in_text(r"Compute $\frac{1}$ now")
    assert not bad_frac.passed
    assert "missing argument" in (bad_frac.reason or "")

    bad_pow = validate_latex_in_text(r"Simplify $x^2^3$")
    assert not bad_pow.passed
    assert "Double superscript" in (bad_pow.reason or "")

    good_cbse = validate_latex_in_text(r"$\overrightarrow{AB} \therefore a \implies b$")
    assert good_cbse.passed

    # 2. Image-first table, anchor invariant, chrome, Devanagari, and edge-clipping check
    store_root = tmp_path / "obj"
    store = LocalObjectStore(store_root, bucket="qbank")
    clean_img = Image.new("RGB", (120, 80), (255, 255, 255))
    ImageDraw.Draw(clean_img).rectangle([20, 20, 100, 60], outline=(0, 0, 0), width=2)
    buf = __import__("io").BytesIO()
    clean_img.save(buf, format="PNG")
    clean_uri = store.put_bytes("clean_tbl.png", buf.getvalue(), content_type="image/png")

    clipped_img = Image.new("RGB", (120, 80), (255, 255, 255))
    ImageDraw.Draw(clipped_img).rectangle([0, 0, 119, 4], fill=(0, 0, 0))
    buf2 = __import__("io").BytesIO()
    clipped_img.save(buf2, format="PNG")
    clipped_uri = store.put_bytes("clipped_fig.png", buf2.getvalue(), content_type="image/png")

    cfg = Settings(
        database_url=f"sqlite:///{(tmp_path / 's.db').as_posix()}",
        storage_backend="local",
        local_storage_dir=store_root,
        s3_bucket="qbank",
    )

    tid = uuid4()
    q_img_tbl = _dummy_q("5", 1, f"Study table below:\n[[TBL:{tid}]]\nFind median.", conf=0.95)
    q_img_tbl.assets.append(
        ExtractedAsset(
            asset_id=tid,
            asset_type=AssetType.TABLE,
            position_index=0,
            image_url=clean_uri,
            table_html=None,
            table_json=None,
            anchor_line_before="Study table below:",
            anchor_line_after="Find median.",
            bbox=BBox(page=1, x0=0, y0=0, x1=100, y1=60),
            confidence=0.95,
        )
    )
    assert check_confidence_and_tables(q_img_tbl, cfg).passed

    # Mismatched anchor, Devanagari, chrome, and edge clipping fail quarantine
    fid = uuid4()
    q_bad = _dummy_q("6", 1, f"प्रश्न Q.P. Code P.T.O.\nLine A\n[[IMG:{fid}]]\nLine B", conf=0.95)
    q_bad.assets.append(
        ExtractedAsset(
            asset_id=fid,
            asset_type=AssetType.IMAGE,
            position_index=0,
            image_url=clipped_uri,
            anchor_line_before="Wrong anchor line",
            anchor_line_after="Line B",
            bbox=BBox(page=1, x0=0, y0=0, x1=100, y1=60),
            confidence=0.95,
        )
    )
    chk_bad = check_confidence_and_tables(q_bad, cfg)
    assert not chk_bad.passed
    msg = chk_bad.reason or ""
    assert "Hindi" in msg
    assert "CBSE page chrome" in msg
    assert "Anchor line before mismatch" in msg
    assert "ink touching perimeter" in msg
