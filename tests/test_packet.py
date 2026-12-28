from fastapi import FastAPI
from fastapi.testclient import TestClient

from sakshya import packet


def _app(monkeypatch, extractor):
    monkeypatch.setattr(packet.document, "extract_pages", extractor)
    app = FastAPI()
    async def prepare(image):
        return image, [], {}

    packet.install(app, lambda body: ([object()], 1), prepare, lambda: object(), lambda q, seen: {})
    return TestClient(app)


def _answered(fields, **kwargs):
    return {"status": "answered", "proof_ok": True, "fields": [{"name": f["name"], "status": "answered", "answer": {"invoice_number": "INV-1", "purchase_order_number": "PO-1", "grand_total": "100.00", "currency": "INR", "amount_paid": "100.00", "credit_amount": "0.00", "document_number": "R-1"}.get(f["name"]), "evidence": {"page": 1, "boxes": [[0, 1, 2, 3]]}} for f in fields]}


def test_packet_keeps_documents_separate_and_reconciles_links(monkeypatch):
    seen = []

    async def extract(prepared, fields, reader, report, **kwargs):
        seen.append([f["name"] for f in fields])
        return _answered(fields)

    client = _app(monkeypatch, extract)
    response = client.post("/packet", json={"documents": [{"role": "invoice", "image": "x"}, {"role": "receipt", "image": "y"}, {"role": "purchase_order", "image": "z"}]})
    assert response.status_code == 200
    body = response.json()
    assert len(body["documents"]) == 3
    assert seen[0] != seen[1]
    assert body["authenticity"] == "not_assessed"
    assert body["status"] == "consistent"


def test_unverified_document_forces_packet_review(monkeypatch):
    async def extract(prepared, fields, reader, report, **kwargs):
        result = _answered(fields)
        result["fields"][0]["status"] = "person"
        result["fields"][0]["answer"] = None
        return result

    client = _app(monkeypatch, extract)
    response = client.post("/packet", json={"documents": [{"role": "invoice", "image": "x"}]})
    assert response.status_code == 200
    assert response.json()["status"] == "incomplete"
    assert response.json()["documents"][0]["status"] == "person"


def test_missing_proof_ok_forces_review(monkeypatch):
    async def extract(prepared, fields, reader, report, **kwargs):
        result = _answered(fields)
        result.pop("proof_ok")
        return result

    client = _app(monkeypatch, extract)
    response = client.post("/packet", json={"documents": [{"role": "invoice", "image": "x"}]})
    assert response.status_code == 200
    assert response.json()["documents"][0]["status"] == "person"


def test_missing_invoice_rejected(monkeypatch):
    async def extract(*args, **kwargs):
        raise AssertionError("must not extract")

    client = _app(monkeypatch, extract)
    response = client.post("/packet", json={"documents": [{"role": "receipt", "image": "x"}]})
    assert response.status_code == 400


def test_unsupported_role_rejected_before_extraction(monkeypatch):
    async def extract(*args, **kwargs):
        raise AssertionError("must not extract")

    client = _app(monkeypatch, extract)
    response = client.post("/packet", json={"documents": [{"role": "statement", "image": "x"}]})
    assert response.status_code == 400


def test_page_budget_enforced(monkeypatch):
    async def extract(*args, **kwargs):
        raise AssertionError("must not extract")

    app = FastAPI()
    async def prepare(image):
        return image, [], {}

    packet.install(app, lambda body: ([object()] * 2, 2), prepare, lambda: object(), lambda q, seen: {}, limit=1)
    response = TestClient(app).post("/packet", json={"documents": [{"role": "invoice", "image": "x"}]})
    assert response.status_code == 413
