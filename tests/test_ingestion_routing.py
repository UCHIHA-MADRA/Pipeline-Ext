from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pymupdf as fitz

from stem_pipeline.config import Settings
from stem_pipeline.models import PageType
from stem_pipeline.pipeline.ingestion import (
    _measure_broken_glyph_ratio,
    classify_page,
    compute_file_sha256,
    ingest_and_render_pdf,
)
from stem_pipeline.storage.object_store import LocalObjectStore
from tests.conftest import build_born_digital_stem_pdf, build_scanned_pdf


def test_born_digital_vs_scanned_routing(local_settings: Settings, local_store: LocalObjectStore, tmp_path: Path):
    bd_bytes = build_born_digital_stem_pdf()
    doc_id = uuid4()
    doc, artifacts = ingest_and_render_pdf(bd_bytes, doc_id, local_store, local_settings, tmp_path / "bd")
    doc.close()

    assert len(artifacts) == 2
    assert all(a.page_type == PageType.BORN_DIGITAL for a in artifacts)
    assert all(a.render_dpi == 300 for a in artifacts)
    assert all(local_store.exists(a.render_url) for a in artifacts)

    # Verify lossless 300 DPI dimensions: 612pt * (300/72) = 2550px
    from PIL import Image

    with Image.open(artifacts[0].render_local_path) as im:
        assert im.size == (2550, 3300)

    # Scanned PDF should route to SCANNED
    scan_bytes = build_scanned_pdf()
    doc_s, scan_arts = ingest_and_render_pdf(
        scan_bytes, uuid4(), local_store, local_settings, tmp_path / "sc"
    )
    doc_s.close()
    assert len(scan_arts) == 1
    assert scan_arts[0].page_type == PageType.SCANNED


def test_broken_font_encoding_routes_to_scanned(local_settings: Settings):
    total, ratio = _measure_broken_glyph_ratio("Hello \ufffd\ufffd\ufffd\ufffd world (cid:42)")
    assert total > 0
    assert ratio > local_settings.max_broken_glyph_ratio

    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 80), "(cid:12)(cid:13)(cid:14) " * 10, fontsize=11)
    ptype, _, broken_ratio, _ = classify_page(page, local_settings)
    doc.close()
    assert broken_ratio > 0.5
    assert ptype == PageType.SCANNED


def test_sha256_deterministic():
    data = b"sample-pdf-payload"
    assert compute_file_sha256(data) == compute_file_sha256(data)
    assert len(compute_file_sha256(data)) == 64


def test_is_english_text_tolerates_cjk_glitches_and_rejects_devanagari():
    from stem_pipeline.pipeline.orchestrator import _is_english_text

    assert _is_english_text("Find the cost of 5 pens for 天 70 where a 去 b.") is True
    assert _is_english_text("निम्नलिखित समीकरण को हल कीजिए और मान ज्ञात कीजिए") is False
