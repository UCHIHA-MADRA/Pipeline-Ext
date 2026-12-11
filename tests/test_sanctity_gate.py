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
