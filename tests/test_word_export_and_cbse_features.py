from __future__ import annotations

import io
from pathlib import Path

from docx import Document
from fastapi.testclient import TestClient

from stem_pipeline.api.app import create_app
from stem_pipeline.config import Settings
from stem_pipeline.exporter import (
    build_cbse_word_fragment,
    export_questions_to_docx,
    latex_to_word_mathml_html,
)
from stem_pipeline.exporter.word_export import pack_cf_html
from stem_pipeline.models import BBox, BlockType, LayoutBlock, PageArtifact, PageType, TextLine
from stem_pipeline.pipeline.layout import PyMuPDFLayoutDetector
from stem_pipeline.pipeline.orchestrator import _is_english_page
from stem_pipeline.pipeline.question_parser import segment_questions_and_link_assets
from stem_pipeline.storage.object_store import LocalObjectStore


def test_word_mathml_cf_html_and_docx_export(tmp_path):
    store = LocalObjectStore(tmp_path / "store", bucket="qbank")
    cfg = Settings(
        database_url=f"sqlite:///{(tmp_path / 'word.db').as_posix()}",
        storage_backend="local",
        local_storage_dir=tmp_path / "store",
        ocr_backend="none",
    )

    import pymupdf as fitz

    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((50, 80), "1. Solve x + 5 = 12 and find angle 60°.", fontsize=11)
    pdf_bytes = doc.tobytes()

    app = create_app(settings=cfg, store=store)
    client = TestClient(app)
    res = client.post(
        "/documents/ingest",
        files={"file": ("430-1-1_Mathematics Basic.pdf", pdf_bytes, "application/pdf")},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["subject_code"] == "241"
    assert data["qp_code"] == "430/1/1"
    assert data["set_no"] == "Set-1"
    assert data["exam_type"] == "MAIN"

    # CBSE filter endpoint separates Standard (041) from Basic (241)
    assert len(client.get("/questions/search?subject_code=241").json()) == 1
    assert len(client.get("/questions/search?subject_code=041").json()) == 0

    qid = data["questions"][0]["question_id"]
    # Copy for Word endpoint (headless test skips Win32 OpenClipboard, verifies MathML + borderless HTML)
    cw = client.post(f"/questions/{qid}/copy-word?write_clipboard=false")
    assert cw.status_code == 200
    assert "<table" in cw.json()["html_fragment"]
    assert "x + 5 = 12" in cw.json()["html_fragment"]

    # Direct latex_to_word_mathml_html & CF_HTML header offset validity
    mml = latex_to_word_mathml_html(r"Value is $\frac{1}{2}$ and ₹ 100")
    assert "<math" in mml
    assert "₹ 100" in mml
    cf = pack_cf_html(mml).decode("utf-8")
    assert "StartHTML:" in cf and "EndFragment:" in cf

    # Export .docx produces valid Word ZIP archive readable by python-docx
    dx = client.post("/questions/export-docx", json={"question_ids": [qid], "title": "CBSE Basic"})
    assert dx.status_code == 200
    parsed = Document(io.BytesIO(dx.content))
    table_texts = [p.text for tbl in parsed.tables for r in tbl.rows for c in r.cells for p in c.paragraphs]
    full_doc_text = "\n".join([p.text for p in parsed.paragraphs] + table_texts)
    assert "CBSE Basic" in full_doc_text
    assert "Q.1." in full_doc_text
    app.state.engine.dispose()


def test_pua_symbol_map_vi_isolation_and_vector_hindi_skip(tmp_path):
    # 1. Adobe Symbol PUA codepoints convert cleanly to canonical UTF-8
    rendered = PyMuPDFLayoutDetector._render_spans_with_math(
        [{"text": "Prove \uf044OAP \uf040 \uf044OBP, \uf0d0A = 90\uf0b0, a \uf0b9 b"}]
    )
    assert rendered == "Prove ΔOAP ≅ ΔOBP, ∠A = 90°, a ≠ b"

    # 2. Vector-Hindi born-digital page in multi-page PDF without English prose is filtered out
    hindi_sparse_blk = LayoutBlock(
        block_id="p4_txt_0",
        page=4,
        block_type=BlockType.BODY_TEXT,
        bbox=BBox(page=4, x0=50, y0=100, x1=300, y1=160),
        text="4. x + = 3 (x 0) ax2 + bx + c = 0",
    )
    assert _is_english_page([hindi_sparse_blk], PageType.BORN_DIGITAL, total_pages=27) is False

    # 3. Visually Impaired alternative note is isolated into vi_alternative_text and marks into marks_text
    store = LocalObjectStore(tmp_path / "vi_store")
    from PIL import Image

    p_img = tmp_path / "p1.png"
    Image.new("RGB", (2480, 3508), (255, 255, 255)).save(p_img)
    p_art = PageArtifact(
        page_number=1,
        width_pt=595.0,
        height_pt=842.0,
        render_dpi=300,
        render_url="local://qbank/p1.png",
        render_local_path=str(p_img),
        page_type=PageType.BORN_DIGITAL,
        native_char_count=200,
        broken_glyph_ratio=0.0,
        image_coverage_ratio=0.0,
    )
    blocks = [
        LayoutBlock(
            block_id="p1_q1",
            page=1,
            block_type=BlockType.QUESTION_HEADER,
            bbox=BBox(page=1, x0=40, y0=100, x1=540, y1=180),
            lines=[
                TextLine(text="14. Find angle AOB in the given figure. 2", bbox=BBox(page=1, x0=40, y0=100, x1=520, y1=116)),
                TextLine(text="OR", bbox=BBox(page=1, x0=240, y0=120, x1=280, y1=136)),
                TextLine(text="Find OP.", bbox=BBox(page=1, x0=60, y0=140, x1=150, y1=156)),
                TextLine(text="For Visually Impaired Candidates only in lieu of Q. No. 14", bbox=BBox(page=1, x0=40, y0=160, x1=420, y1=174)),
                TextLine(text="State Pythagoras theorem.", bbox=BBox(page=1, x0=60, y0=176, x1=260, y1=190)),
            ],
        )
    ]
    from uuid import uuid4

    qs = segment_questions_and_link_assets(blocks, {1: p_art}, uuid4(), store, dpi=300)
    assert len(qs) == 1
    assert qs[0].marks_text == "2"
    assert qs[0].has_internal_or is True
    assert "Visually Impaired" not in qs[0].body_text
    assert "State Pythagoras theorem." in (qs[0].vi_alternative_text or "")


def test_docx_native_omml_equations_and_protected_hitl_approve(tmp_path):
    import zipfile
    from uuid import uuid4

    from PIL import Image
    from stem_pipeline.models import (
        AssetResponse,
        AssetType,
        PageType,
        QuestionRetrievalResponse,
        QuestionStatus,
    )

    store = LocalObjectStore(tmp_path / "docx_store", bucket="qbank")
    img_buf = io.BytesIO()
    Image.new("RGB", (120, 80), (240, 240, 240)).save(img_buf, format="PNG")
    img_uri = store.put_bytes("q9_fig.png", img_buf.getvalue(), content_type="image/png")

    aid = uuid4()
    q_resp = QuestionRetrievalResponse(
        doc_id=uuid4(),
        question_id=uuid4(),
        question_no="9",
        question_order=9,
        status=QuestionStatus.VERIFIED,
        body_text=f"Find $\\frac{{5}}{{2}} + \\sqrt{{3}} + x^2$:\n[[IMG:{aid}]]\nVerify result.",
        assets=[
            AssetResponse(
                asset_id=aid,
                asset_type=AssetType.IMAGE,
                image_url=img_uri,
                bbox=BBox(page=1, x0=10, y0=10, x1=130, y1=90),
            )
        ],
        source_pages=[1],
        source_crop_url="local://qbank/crop.png",
        content_sha256="a" * 64,
    )
    docx_bytes = export_questions_to_docx([q_resp], store, title="OMML Verification")
    with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as zf:
        doc_xml = zf.read("word/document.xml").decode("utf-8")
    assert "oMath" in doc_xml
    assert "<m:f>" in doc_xml
    assert "<m:rad>" in doc_xml
    assert "<m:sSup>" in doc_xml

    # Protected HITL approve blocks missing asset token / Devanagari while allowing valid fixes
    import pymupdf as fitz

    doc = fitz.open()
    p = doc.new_page(width=612, height=792)
    p.insert_text((50, 80), "1. Consider the diagram below:", fontsize=11)
    p.draw_rect(fitz.Rect(60, 110, 160, 180), color=(0, 0, 0), width=1.5)
    p.insert_text((50, 210), "Find $x^2", fontsize=11)  # broken LaTeX -> quarantined
    pdf_bytes = doc.tobytes()

    cfg = Settings(
        database_url=f"sqlite:///{(tmp_path / 'hitl.db').as_posix()}",
        storage_backend="local",
        local_storage_dir=tmp_path / "docx_store",
        ocr_backend="none",
    )
    app = create_app(settings=cfg, store=store)
    client = TestClient(app)
    ing = client.post("/documents/ingest", files={"file": ("30-1-1.pdf", pdf_bytes, "application/pdf")}).json()
    qid = ing["questions"][0]["question_id"]
    asset_id = ing["questions"][0]["assets"][0]["asset_id"]
    assert ing["quarantined_count"] == 1

    # Reject dropping required asset token
    r_miss = client.post(f"/quarantine/{qid}/approve", json={"body_text": "Consider diagram.\nFind $x^2$."})
    assert r_miss.status_code == 422
    assert "anchor token" in r_miss.json()["detail"]

    # Reject Devanagari leak
    r_hi = client.post(f"/quarantine/{qid}/approve", json={"body_text": f"प्रश्न [[IMG:{asset_id}]] Find $x^2$"})
    assert r_hi.status_code == 422

    # Valid edit passes and marks verified
    r_ok = client.post(
        f"/quarantine/{qid}/approve",
        json={"body_text": f"Consider the diagram below:\n[[IMG:{asset_id}]]\nFind $x^2$."},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "verified"
    app.state.engine.dispose()


def test_word_export_inline_assets_px_sizing_and_repo_hardening(tmp_path):
    import zipfile
    from uuid import uuid4

    from PIL import Image
    from stem_pipeline.db.repository import QuestionBankRepository
    from stem_pipeline.db.schema import create_db_engine, create_session_factory, init_db
    from stem_pipeline.models import (
        AssetResponse,
        AssetType,
        QuestionRetrievalResponse,
        QuestionStatus,
        QuestionValidationResult,
    )

    store = LocalObjectStore(tmp_path / "hard_store", bucket="qbank")
    img_buf = io.BytesIO()
    Image.new("RGB", (140, 90), (235, 235, 235)).save(img_buf, format="PNG")
    img_uri = store.put_bytes("inline_fig.png", img_buf.getvalue(), content_type="image/png")

    aid = uuid4()
    q_inline = QuestionRetrievalResponse(
        doc_id=uuid4(),
        question_id=uuid4(),
        question_no="14A",
        question_order=1,
        status=QuestionStatus.VERIFIED,
        body_text=f"See circuit [[IMG:{aid}]] and compute $I_0$.\nOR\nFind $R_{{eq}}$.",
        assets=[
            AssetResponse(
                asset_id=aid,
                asset_type=AssetType.IMAGE,
                image_url=img_uri,
                bbox=BBox(page=1, x0=10, y0=10, x1=150, y1=100),
                width_ratio=0.5,
            )
        ],
        source_pages=[1],
        source_crop_url="local://qbank/c.png",
        content_sha256="b" * 64,
        marks_text="3",
        has_internal_or=True,
    )

    frag = build_cbse_word_fragment(q_inline, store, include_marks=True, page_width_pt=450.0)
    assert 'width="300"' in frag
    assert "style=\"width:225.0pt;height:auto;\"" in frag

    docx_bytes = export_questions_to_docx([q_inline], store, title="Inline Assets", include_marks=True)
    with zipfile.ZipFile(io.BytesIO(docx_bytes), "r") as zf:
        names = zf.namelist()
        doc_xml = zf.read("word/document.xml").decode("utf-8")
    assert any(n.startswith("word/media/image") for n in names)
    assert "See circuit" in doc_xml and "and compute" in doc_xml
    assert "<w:tblBorders>" in doc_xml

    # Repository hardening: case-insensitive 14A/14a, CBSE metadata PATCH, anchor sync, integrity verify
    cfg = Settings(
        database_url=f"sqlite:///{(tmp_path / 'hard.db').as_posix()}",
        storage_backend="local",
        local_storage_dir=tmp_path / "hard_store",
        ocr_backend="none",
    )
    app = create_app(settings=cfg, store=store)
    client = TestClient(app)

    import pymupdf as fitz

    pdf = fitz.open()
    page = pdf.new_page(width=612, height=792)
    page.insert_text((50, 80), "14A. Consider diagram below:", fontsize=11)
    page.draw_rect(fitz.Rect(60, 110, 160, 180), color=(0, 0, 0), width=1.5)
    page.insert_text((50, 210), "Find $x^2", fontsize=11)  # broken latex -> pending_review
    ing = client.post("/documents/ingest", files={"file": ("30-2-1.pdf", pdf.tobytes(), "application/pdf")}).json()
    doc_id = ing["doc_id"]
    qid = ing["questions"][0]["question_id"]
    a_id = ing["questions"][0]["assets"][0]["asset_id"]

    # Case-insensitive retrieval
    assert client.get(f"/documents/{doc_id}/questions/14a").status_code == 200
    assert len(client.get(f"/documents/{doc_id}/questions?question_nos=14a").json()) == 1
    assert len(client.get("/questions/search?question_nos=14a").json()) == 1

    # Full CBSE metadata PATCH
    patch_res = client.patch(
        f"/documents/{doc_id}",
        json={"exam_year": 2024, "standard": "10", "subject_code": "241", "qp_code": "430/2/1", "set_no": "Set-1", "exam_type": "MAIN"},
    )
    assert patch_res.status_code == 200
    assert patch_res.json()["qp_code"] == "430/2/1"
    assert patch_res.json()["subject_code"] == "241"

    # Integrity verify before tamper
    assert client.get(f"/questions/{qid}/verify-integrity").json()["verified"] is True

    # Approve with edited text updates anchor lines cleanly
    app_ok = client.post(
        f"/quarantine/{qid}/approve",
        json={"body_text": f"Updated diagram prompt:\n[[IMG:{a_id}]]\nUpdated angle prompt."},
    )
    assert app_ok.status_code == 200
    approved_asset = app_ok.json()["assets"][0]
    assert approved_asset["anchor_line_before"] == "Updated diagram prompt:"
    assert approved_asset["anchor_line_after"] == "Updated angle prompt."

    # Repository refuses failed revalidation without force_override
    eng = create_db_engine(cfg.database_url)
    init_db(eng)
    Session = create_session_factory(eng)
    with Session() as sess:
        repo = QuestionBankRepository(sess)
        failed_val = QuestionValidationResult(
            question_id=uuid4(),
            question_no="14A",
            passed=False,
            checks=[],
            failure_reasons=["broken syntax"],
        )
        try:
            repo.approve_question(uuid4(), revalidation=failed_val)
        except ValueError:
            pass
        import pytest

        with pytest.raises(ValueError):
            repo.approve_question(app_ok.json()["question_id"], revalidation=failed_val)
    eng.dispose()
    app.state.engine.dispose()


def test_tampered_asset_blocks_word_copy_and_docx_export(tmp_path):
    import pymupdf as fitz

    store = LocalObjectStore(tmp_path / "tamper_store", bucket="qbank")
    cfg = Settings(
        database_url=f"sqlite:///{(tmp_path / 'tamper.db').as_posix()}",
        storage_backend="local",
        local_storage_dir=tmp_path / "tamper_store",
        ocr_backend="none",
    )
    app = create_app(settings=cfg, store=store)
    client = TestClient(app)

    doc = fitz.open()
    p = doc.new_page(width=612, height=792)
    p.insert_text((50, 80), "1. Consider the figure below:", fontsize=11)
    p.draw_rect(fitz.Rect(60, 110, 160, 180), color=(0, 0, 0), width=1.5)
    p.insert_text((50, 210), "Find area.", fontsize=11)
    ing = client.post("/documents/ingest", files={"file": ("30-1-1.pdf", doc.tobytes(), "application/pdf")}).json()
    qid = ing["questions"][0]["question_id"]
    img_url = ing["questions"][0]["assets"][0]["image_url"]

    # Corrupt 1 byte of the stored PNG on disk
    png_path = store._resolve_path(img_url)
    raw = bytearray(png_path.read_bytes())
    raw[-1] ^= 0xFF
    png_path.write_bytes(bytes(raw))

    r_copy = client.post(f"/questions/{qid}/copy-word?write_clipboard=false")
    assert r_copy.status_code == 409
    r_docx = client.post("/questions/export-docx", json={"question_ids": [qid]})
    assert r_docx.status_code == 409
    app.state.engine.dispose()
