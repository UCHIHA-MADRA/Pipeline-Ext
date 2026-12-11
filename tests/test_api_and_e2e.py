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

    # Deduplication by SHA-256 on re-upload
    dup_resp = client.post(
        "/documents/ingest",
        files={"file": ("physics_exam_copy.pdf", pdf_bytes, "application/pdf")},
    )
    assert dup_resp.status_code == 200
    assert dup_resp.json()["duplicate"] is True
    assert dup_resp.json()["doc_id"] == doc_id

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
