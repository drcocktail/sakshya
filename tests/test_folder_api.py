"""API health, negative-case, corrupt-input, and folder reconciliation endpoint tests."""

import base64

from fastapi.testclient import TestClient

import app as web_app
from tests.test_ledger import _hero_base_docs


def test_api_health_and_negative_cases():
    client = TestClient(web_app.app)
    r = client.get("/state")
    assert r.status_code == 200
    assert "presets" in r.json() and "samples" in r.json()

    # Folder UI page serves cleanly
    rf = client.get("/folder")
    assert rf.status_code == 200
    assert "Hero intervention" in rf.text

    # Corrupt file upload to /page -> 400
    r_bad = client.post("/page", content=b"not-a-valid-image-or-pdf")
    assert r_bad.status_code == 400

    # Empty question to /ask -> 400
    r_q = client.post("/ask", json={"question": "   "})
    assert r_q.status_code == 400

    # Missing sample file -> 404
    r_miss = client.post("/ask", json={"sample": "does-not-exist.png", "question": "What is the total?"})
    assert r_miss.status_code == 404

    # Empty /folder/reconcile -> 400
    r_rec = client.post("/folder/reconcile", json={"documents": []})
    assert r_rec.status_code == 400

    # Unknown /folder/examples scenario -> 404 (or 404 when bundle absent)
    r_ex = client.get("/folder/examples/nonexistent")
    assert r_ex.status_code == 404


def test_folder_reconcile_and_live_review_override_endpoint():
    client = TestClient(web_app.app)
    docs = _hero_base_docs()
    # Swap receipt to trigger hold on INV-7351 while leaving INV-73S1 cleared
    swapped = [d for d in docs if d["doc_id"] != "hero_rct_6345"]
    swapped.append({
        "doc_id": "hero_rct_swap", "file_name": "hero_rct_swap.png", "content_hash": "hash-swap",
        "ocr_text": "DECCAN PAPER COMPANY Payment Receipt RCT-6345 INV-7449 INR 4000.00",
        "fields": [
            {"name": "document_type", "status": "answered", "answer": "Payment Receipt"},
            {"name": "supplier_name", "status": "answered", "answer": "DECCAN PAPER COMPANY"},
            {"name": "document_number", "status": "answered", "answer": "RCT-6345"},
            {"name": "invoice_number", "status": "answered", "answer": "INV-7449"},
            {"name": "currency", "status": "answered", "answer": "INR"},
            {"name": "amount", "status": "answered", "answer": "4000.00"},
        ],
    })
    r = client.post("/folder/reconcile", json={"documents": swapped, "intent": "explain_hold", "target": "INV-7351"})
    assert r.status_code == 200
    body = r.json()
    assert body["ledger"]["verified_outstanding_by_currency"] == {"INR": "0.00"}
    assert body["query_result"]["status"] == "held"
    assert "INV-7351" not in body["csv"] and "INV-73S1" in body["csv"]

    # Absent query path via API
    r_abs = client.post("/folder/reconcile", json={"documents": docs, "intent": "supporting_docs", "target": "INV-9999"})
    assert r_abs.status_code == 200
    assert r_abs.json()["query_result"]["status"] == "absent"

    # Human reviewer corrects swapped receipt ref back to INV-7351 -> ledger clears live and marks reviewed!
    r_rev = client.post("/folder/review", json={
        "documents": swapped, "doc_id": "hero_rct_swap", "field": "invoice_number", "value": "INV-7351", "action": "correct",
    })
    assert r_rev.status_code == 200
    rb = r_rev.json()
    assert rb["diff"]["before_totals"] == {"INR": "0.00"}
    assert rb["diff"]["after_totals"] == {"INR": "6000.00"}
    inv7351 = next(t for t in rb["ledger"]["transactions"] if t["invoice_number"] == "INV-7351")
    assert inv7351["status"] == "cleared" and inv7351["reviewed_by_human"] is True


def test_folder_examples_real_h100_scenarios():
    client = TestClient(web_app.app)
    r_base = client.get("/folder/examples/baseline")
    assert r_base.status_code == 200
    assert len(r_base.json()["ledger"]["held"]) == 0
    assert len(r_base.json()["ledger"]["cleared"]) >= 1

    r_swap = client.get("/folder/examples/swap_receipt")
    assert r_swap.status_code == 200
    assert len(r_swap.json()["ledger"]["held"]) >= 1
    assert len(r_swap.json()["ledger"]["orphan_documents"]) >= 1

    r_dup = client.get("/folder/examples/add_duplicate")
    assert r_dup.status_code == 200
    assert len(r_dup.json()["ledger"]["duplicates_deduped"]) == 1
    assert len(r_dup.json()["ledger"]["held"]) == 0
