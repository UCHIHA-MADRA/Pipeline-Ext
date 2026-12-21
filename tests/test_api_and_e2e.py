from __future__ import annotations

from fastapi.testclient import TestClient

from stem_pipeline.api.app import create_app
from stem_pipeline.config import Settings
from stem_pipeline.storage.object_store import LocalObjectStore
from tests.conftest import (
    build_born_digital_stem_pdf,
    build_scanned_pdf,
    build_skipped_sequence_pdf,
)


def test_e2e_ingest_retrieve_and_deduplicate(local_settings: Settings, local_store: LocalObjectStore):
    app = create_app(settings=local_settings, store=local_store)
    client = TestClient(app)

    pdf_bytes = build_born_digital_stem_pdf()
    resp = client.post(
        "/documents/ingest",
        files={"file": ("physics_exam_cl.12_2025.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_pages"] == 2
    assert data["exam_year"] == 2025
    assert data["standard"] == "12"
    assert data["verified_count"] == 4
    assert data["quarantined_count"] == 0
    assert data["duplicate"] is False

    doc_id = data["doc_id"]

    # Deduplication by SHA-256 on re-upload, and force_reingest=true replaces cleanly
    dup_resp = client.post(
        "/documents/ingest",
        files={"file": ("physics_exam_copy.pdf", pdf_bytes, "application/pdf")},
    )
    assert dup_resp.status_code == 200
    assert dup_resp.json()["duplicate"] is True
    assert dup_resp.json()["doc_id"] == doc_id

    re_resp = client.post(
        "/documents/ingest?force_reingest=true",
        files={"file": ("physics_exam_cl.12_2025.pdf", pdf_bytes, "application/pdf")},
    )
    assert re_resp.status_code == 200
    assert re_resp.json()["duplicate"] is False
    doc_id = re_resp.json()["doc_id"]

    # Document summary listing + year/standard update
    docs_resp = client.get("/documents?year=2025&standard=12&search=physics")
    assert docs_resp.status_code == 200
    docs_list = docs_resp.json()
    assert len(docs_list) == 1
    assert docs_list[0]["doc_id"] == doc_id
    assert docs_list[0]["verified_count"] == 4
    assert docs_list[0]["exam_year"] == 2025
    assert docs_list[0]["standard"] == "12"

    patch_resp = client.patch(f"/documents/{doc_id}", json={"exam_year": 2024, "standard": "10"})
    assert patch_resp.status_code == 200
    assert patch_resp.json()["exam_year"] == 2024
    assert patch_resp.json()["standard"] == "10"

    # Cross-document question search by year, standard, keyword, and asset filter
    search_resp = client.get("/questions/search?year=2024&standard=10&q=circuit&has_assets=true")
    assert search_resp.status_code == 200
    assert [q["question_no"] for q in search_resp.json()] == ["4"]

    # Live database overview endpoint
    db_resp = client.get("/database/overview")
    assert db_resp.status_code == 200
    db_data = db_resp.json()
    assert db_data["dialect"] == "sqlite"
    assert db_data["counts"]["documents"] == 1
    assert db_data["counts"]["questions"] == 4

    # Indexed lookup by (doc_id, question_no)
    q4_resp = client.get(f"/documents/{doc_id}/questions/4")
    assert q4_resp.status_code == 200
    q4 = q4_resp.json()
    assert q4["status"] == "verified"
    assert len(q4["assets"]) == 2
    assert "[[IMG:" in q4["body_text"]
    assert "[[TBL:" in q4["body_text"]
    assert q4["assets"][0]["anchor_line_before"] == "Consider the circuit shown below."
    assert q4["assets"][1]["anchor_line_after"] == "Use the values above to compute total power dissipated."

    # Audit crop & asset PNG retrieval via API
    crop_key = q4["source_crop_url"].replace("local://qbank/", "")
    crop_img_resp = client.get(f"/assets/{crop_key}")
    assert crop_img_resp.status_code == 200
    assert crop_img_resp.headers["content-type"] == "image/png"
    assert crop_img_resp.content.startswith(b"\x89PNG")

    # Multi-question retrieval via comma-separated query filter and range (1-3)
    multi_resp = client.get(f"/documents/{doc_id}/questions?question_nos=1,4&status=verified")
    assert multi_resp.status_code == 200
    assert [q["question_no"] for q in multi_resp.json()] == ["1", "4"]

    range_resp = client.get("/questions/search?question_nos=1-3")
    assert range_resp.status_code == 200
    assert [q["question_no"] for q in range_resp.json()] == ["1", "2", "3"]

    # Multi-question retrieval via JSON batch endpoint (including missing number check)
    batch_resp = client.post(
        f"/documents/{doc_id}/questions/batch",
        json={"question_nos": ["2", "4", "99"], "verified_only": True},
    )
    assert batch_resp.status_code == 200
    batch_data = batch_resp.json()
    assert [q["question_no"] for q in batch_data["questions"]] == ["2", "4"]
    assert batch_data["missing_question_nos"] == ["99"]


def test_e2e_quarantine_and_hitl_approval(local_settings: Settings, local_store: LocalObjectStore):
    app = create_app(settings=local_settings, store=local_store)
    client = TestClient(app)

    # Skipped sequence PDF must fail sanity check and route Q3 to quarantine
    bad_pdf = build_skipped_sequence_pdf()
    resp = client.post(
        "/documents/ingest",
        files={"file": ("broken_seq.pdf", bad_pdf, "application/pdf")},
    )
    assert resp.status_code == 200
    ingested = resp.json()
    assert ingested["quarantined_count"] == 1

    # Scanned PDF without OCR engine also routes to quarantine
    scan_pdf = build_scanned_pdf()
    scan_resp = client.post(
        "/documents/ingest",
        files={"file": ("scan.pdf", scan_pdf, "application/pdf")},
    )
    assert scan_resp.status_code == 200

    # Check Quarantine Queue
    q_list = client.get("/quarantine").json()
    assert len(q_list) >= 1
    target = q_list[0]
    qid = target["question_id"]

    # Reject HITL approval if edited LaTeX is invalid
    bad_approve = client.post(
        f"/quarantine/{qid}/approve",
        json={"body_text": r"Broken math $\frac{1}{2$", "reviewer": "alice"},
    )
    assert bad_approve.status_code == 422

    # Valid HITL approval clears question and marks verified
    ok_approve = client.post(
        f"/quarantine/{qid}/approve",
        json={"body_text": r"Corrected question with valid math $\frac{1}{2}$.", "reviewer": "alice"},
    )
    assert ok_approve.status_code == 200
    approved = ok_approve.json()
    assert approved["status"] == "verified"

    # Workbench UI loads cleanly with Browse & Ask, Upload, Quarantine, and Database views
    ui = client.get("/review")
    assert ui.status_code == 200
    assert "Question Bank, Search" in ui.text
    assert "Browse &amp; Ask Questions" in ui.text
    assert "Database" in ui.text


def test_multi_paper_question_number_differentiation(local_settings: Settings, local_store: LocalObjectStore):
    import pymupdf as fitz

    def _build_paper(tag: str) -> bytes:
        doc = fitz.open()
        page = doc.new_page(width=612, height=792)
        for idx in range(1, 5):
            y = 70 + (idx - 1) * 70
            page.insert_text((50, y), f"{idx}. Paper {tag} question {idx}. Solve $x + {idx} = 0$.", fontsize=11)
        return doc.tobytes()

    app = create_app(settings=local_settings, store=local_store)
    client = TestClient(app)

    r1 = client.post(
        "/documents/ingest",
        files={"file": ("math_cl.10_2025.pdf", _build_paper("Alpha"), "application/pdf")},
    )
    r2 = client.post(
        "/documents/ingest",
        files={"file": ("math_cl.10_2026.pdf", _build_paper("Beta"), "application/pdf")},
    )
    assert r1.status_code == 200 and r2.status_code == 200
    doc1 = r1.json()["doc_id"]
    doc2 = r2.json()["doc_id"]
    assert doc1 != doc2

    # Scoped endpoint differentiates identical question numbers by doc_id
    q4_doc1 = client.get(f"/documents/{doc1}/questions/4").json()
    q4_doc2 = client.get(f"/documents/{doc2}/questions/4").json()
    assert q4_doc1["doc_id"] == doc1
    assert q4_doc2["doc_id"] == doc2
    assert q4_doc1["question_id"] != q4_doc2["question_id"]
    assert "Paper Alpha" in q4_doc1["body_text"]
    assert "Paper Beta" in q4_doc2["body_text"]

    # Cross-paper search across doc_ids returns both Q.4 records with distinguishing metadata
    multi = client.get(f"/questions/search?doc_ids={doc1},{doc2}&question_nos=4")
    assert multi.status_code == 200
    items = multi.json()
    assert len(items) == 2
    by_doc = {item["doc_id"]: item for item in items}
    assert by_doc[doc1]["filename"] == "math_cl.10_2025.pdf"
    assert by_doc[doc1]["exam_year"] == 2025
    assert by_doc[doc2]["filename"] == "math_cl.10_2026.pdf"
    assert by_doc[doc2]["exam_year"] == 2026

    # Invalid doc_ids yields 422
    bad = client.get("/questions/search?doc_ids=not-a-uuid")
    assert bad.status_code == 422

    ui = client.get("/review")
    assert ui.status_code == 200
    assert "selectDbDocument" in ui.text
    assert "openPaperInBrowse" in ui.text
    assert "renderQuestionCards" in ui.text
    assert "Ask for specific questions" in ui.text


def test_sqlite_persists_across_app_restart_and_atomic_reingest(tmp_path):
    import pymupdf as fitz

    db_file = tmp_path / "persistent.db"
    store_dir = tmp_path / "store"
    cfg = Settings(
        database_url=f"sqlite:///{db_file.as_posix()}",
        storage_backend="local",
        local_storage_dir=store_dir,
        ocr_backend="none",
    )

    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((50, 80), "1. A person has Rs 4,200 and angle 60°.", fontsize=11)
    pdf_bytes = doc.tobytes()

    # 1. First server instance ingests the PDF and stores UTF-8 currency/angle text
    app1 = create_app(settings=cfg)
    c1 = TestClient(app1)
    res1 = c1.post("/documents/ingest", files={"file": ("persist_2026_cl10.pdf", pdf_bytes, "application/pdf")})
    assert res1.status_code == 200
    doc_id = res1.json()["doc_id"]
    qid = res1.json()["questions"][0]["question_id"]
    upd = c1.post(
        f"/quarantine/{qid}/approve",
        json={"body_text": "A person has ₹ 4,200 and ∠ AOB = 60°."},
    )
    assert upd.status_code == 200
    app1.state.engine.dispose()

    # 2. Simulate full server restart (brand-new FastAPI app pointing at same DB & store)
    app2 = create_app(settings=cfg)
    c2 = TestClient(app2)
    docs_after = c2.get("/documents").json()
    assert len(docs_after) == 1
    assert docs_after[0]["doc_id"] == doc_id
    q1 = c2.get(f"/documents/{doc_id}/questions/1").json()
    assert "₹ 4,200 and ∠ AOB = 60°." in q1["body_text"]

    # 3. Failed force_reingest must NOT delete existing database record
    def _boom(*_args, **_kwargs):
        raise RuntimeError("Simulated mid-ingestion stop")

    from stem_pipeline.pipeline.layout import PyMuPDFLayoutDetector

    class FailingLayout(PyMuPDFLayoutDetector):
        def segment_page(self, *args, **kwargs):
            _boom()

    app3 = create_app(settings=cfg, layout_detector=FailingLayout(cfg))
    c3 = TestClient(app3, raise_server_exceptions=False)
    res_fail = c3.post(
        "/documents/ingest?force_reingest=true",
        files={"file": ("persist_2026_cl10.pdf", pdf_bytes, "application/pdf")},
    )
    assert res_fail.status_code == 500
    assert len(c3.get("/documents").json()) == 1
    app2.state.engine.dispose()
    app3.state.engine.dispose()


def test_parse_cbse_maths_filename_variants():
    from stem_pipeline.pipeline.orchestrator import parse_cbse_maths_filename

    assert parse_cbse_maths_filename("30_2_1_Mathematics Std._cl.10.pdf") == {
        "qp_code": "30/2/1",
        "standard": "10",
        "subject_code": "041",
        "set_no": "Set-1",
        "exam_type": "MAIN",
    }
    assert parse_cbse_maths_filename("1158-3_430-4-3 Mathematics (Basic).pdf") == {
        "qp_code": "430/4/3",
        "standard": "10",
        "subject_code": "241",
        "set_no": "Set-3",
        "exam_type": "MAIN",
    }
    assert parse_cbse_maths_filename("1164_30(B)_Mathematics Standard.pdf") == {
        "qp_code": "30(B)",
        "standard": "10",
        "subject_code": "041",
        "set_no": None,
        "exam_type": "VI",
    }


def test_explicit_database_reset_requires_confirmation_and_wipes_store(tmp_path):
    import pymupdf as fitz

    cfg = Settings(
        database_url=f"sqlite:///{(tmp_path / 'perm.db').as_posix()}",
        storage_backend="local",
        local_storage_dir=tmp_path / "store",
        ocr_backend="none",
    )
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((50, 80), "1. Permanent DB check.", fontsize=11)
    pdf_bytes = doc.tobytes()

    app = create_app(settings=cfg)
    client = TestClient(app)
    res = client.post("/documents/ingest", files={"file": ("30_2_1_test.pdf", pdf_bytes, "application/pdf")})
    assert res.status_code == 200
    assert len(client.get("/documents").json()) == 1
    assert any((tmp_path / "store").rglob("*.png"))

    # Wrong confirmation must fail cleanly without touching data
    bad = client.post("/database/reset", json={"confirm": "no"})
    assert bad.status_code == 400
    assert len(client.get("/documents").json()) == 1

    # Exact "RESET" clears all DB rows and stored PNGs
    ok = client.post("/database/reset", json={"confirm": "RESET"})
    assert ok.status_code == 200
    assert ok.json()["reset"] is True
    assert client.get("/database/overview").json()["counts"]["questions"] == 0
    assert not list((tmp_path / "store").rglob("*.png"))
    app.state.engine.dispose()


def test_unedited_quarantine_approve_rejects_broken_latex(local_settings: Settings, local_store: LocalObjectStore):
    import pymupdf as fitz

    doc = fitz.open()
    p = doc.new_page(width=612, height=792)
    p.insert_text((50, 80), "1. Simplify $x + 1", fontsize=11)  # unclosed $ -> pending_review
    app = create_app(settings=local_settings, store=local_store)
    client = TestClient(app)
    ing = client.post("/documents/ingest", files={"file": ("30-1-1.pdf", doc.tobytes(), "application/pdf")}).json()
    qid = ing["questions"][0]["question_id"]
    assert ing["quarantined_count"] == 1

    # Unedited approval (body_text=None) must still fail validation with 422
    r_bad = client.post(f"/quarantine/{qid}/approve", json={})
    assert r_bad.status_code == 422
    q_items = client.get("/quarantine").json()
    assert len(q_items) == 1
    app.state.engine.dispose()


def test_gemini_remediation_learns_rules_and_gates_invalid_edits(local_settings: Settings, local_store: LocalObjectStore, tmp_path, monkeypatch):
    import pymupdf as fitz
    from stem_pipeline.db.repository import QuestionBankRepository
    from stem_pipeline.db.schema import create_db_engine, create_session_factory, init_db
    from stem_pipeline.pipeline.gemini_remediator import (
        apply_learned_rules,
        load_learned_rules,
        remediate_quarantined_questions,
    )

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    rules_file = tmp_path / "learned_rules.json"
    cfg = local_settings.model_copy(update={"learned_rules_path": rules_file, "gemini_api_key": None})

    doc = fitz.open()
    p = doc.new_page(width=612, height=792)
    p.insert_text((50, 80), "1. Prove that cosec? θ = sec 0 + 1 and $x + 1", fontsize=11)
    app = create_app(settings=cfg, store=local_store)
    client = TestClient(app)

    # Endpoint requires an API key
    r_no_key = client.post("/quarantine/remediate", json={})
    assert r_no_key.status_code == 400

    ing = client.post("/documents/ingest", files={"file": ("30-1-1.pdf", doc.tobytes(), "application/pdf")}).json()
    doc_id = ing["doc_id"]
    assert ing["quarantined_count"] == 1

    eng = create_db_engine(cfg.database_url)
    init_db(eng)
    Session = create_session_factory(eng)
    with Session() as sess:
        repo = QuestionBankRepository(sess)

        # 1. Invalid Gemini response (unclosed LaTeX) must be rejected and stay quarantined
        bad_rep = remediate_quarantined_questions(
            repo=repo,
            store=local_store,
            settings=cfg,
            api_key="test-key",
            vision_fn=lambda **_kw: "Prove that $\\csc^2 \\theta = \\sec \\theta + 1",
        )
        assert bad_rep["failed"] == 1
        assert bad_rep["verified"] == 0
        assert len(repo.list_quarantine_queue()) == 1

        # 2. Valid Gemini response fixes the question, verifies it permanently, and learns safe rules
        ok_rep = remediate_quarantined_questions(
            repo=repo,
            store=local_store,
            settings=cfg,
            api_key="test-key",
            vision_fn=lambda **_kw: r"Prove that $\operatorname{cosec}^2 \theta$ = sec \theta + 1 and $x + 1$",
        )
        assert ok_rep["verified"] == 1
        assert ok_rep["failed"] == 0
        assert len(repo.list_quarantine_queue()) == 0
        assert rules_file.exists()
        learned = load_learned_rules(rules_file)
        assert any(r.pattern == "cosec?" and r.replacement == r"$\operatorname{cosec}^2" for r in learned) or len(learned) >= 1

        # Learned rule applies deterministically on future text matching the learned pattern
        applied = apply_learned_rules(
            "Prove that cosec? θ = sec 0 + 1 and $x + 1",
            rules_file,
        )
        assert "cosec?" not in applied

    eng.dispose()
    app.state.engine.dispose()


def test_openai_compatible_remediation_endpoint(local_settings: Settings, local_store: LocalObjectStore, tmp_path, monkeypatch):
    import pymupdf as fitz
    import stem_pipeline.pipeline.gemini_remediator as rem_mod

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    rules_file = tmp_path / "learned_rules_oai.json"
    cfg = local_settings.model_copy(update={"learned_rules_path": rules_file, "gemini_api_key": None})

    doc = fitz.open()
    p = doc.new_page(width=612, height=792)
    p.insert_text((50, 80), "1. Solve $x + 1", fontsize=11)  # unclosed $ -> pending_review
    app = create_app(settings=cfg, store=local_store)
    client = TestClient(app)

    ing = client.post("/documents/ingest", files={"file": ("30-1-1.pdf", doc.tobytes(), "application/pdf")}).json()
    assert ing["quarantined_count"] == 1

    captured: dict = {}

    def _fake_post(url: str, payload: dict, headers: dict, max_retries: int = 3, timeout_sec: int = 120):
        captured["url"] = url
        captured["model"] = payload.get("model")
        captured["auth"] = headers.get("Authorization")
        return {
            "choices": [
                {
                    "message": {
                        "content": '{"corrected_body_text": "Solve $x + 1 = 2$"}'
                    }
                }
            ]
        }

    monkeypatch.setattr(rem_mod, "_post_json_with_retries", _fake_post)

    res = client.post(
        "/quarantine/remediate",
        json={
            "backend": "openai_compatible",
            "base_url": "http://127.0.0.1:11434/v1",
            "model": "deepseek-ocr",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["verified"] == 1
    assert body["failed"] == 0
    assert captured["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert captured["model"] == "deepseek-ocr"
    assert body["results"][0]["status"] == "verified"
    assert len(client.get("/quarantine").json()) == 0

    app.state.engine.dispose()
