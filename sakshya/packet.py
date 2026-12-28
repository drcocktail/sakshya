"""HTTP packet extraction endpoint with conservative transaction reconciliation."""

import asyncio

from fastapi import HTTPException

from sakshya import document, transaction


_FIELDS = {
    "invoice": [
        {"name": "invoice_number", "question": "What is the invoice number?"},
        {"name": "purchase_order_number", "question": "What purchase order number does this invoice reference?"},
        {"name": "grand_total", "question": "What is the invoice grand total amount payable?"},
        {"name": "currency", "question": "What currency is the invoice total expressed in?"},
    ],
    "purchase_order": [
        {"name": "purchase_order_number", "question": "What is the purchase order number?"},
        {"name": "grand_total", "question": "What is the purchase order total amount?"},
        {"name": "currency", "question": "What currency is the purchase order amount expressed in?"},
    ],
    "receipt": [
        {"name": "document_number", "question": "What is the receipt number?"},
        {"name": "invoice_number", "question": "What invoice number does this receipt refer to?"},
        {"name": "amount_paid", "question": "What amount was paid on this receipt?"},
        {"name": "currency", "question": "What currency is the payment expressed in?"},
    ],
    "credit_note": [
        {"name": "document_number", "question": "What is the credit note number?"},
        {"name": "invoice_number", "question": "What invoice number does this credit note refer to?"},
        {"name": "credit_amount", "question": "What is the total credit amount on this credit note?"},
        {"name": "currency", "question": "What currency is the credit expressed in?"},
    ],
}


def _field_rows(result):
    rows = []
    for f in result.get("fields", []) if isinstance(result, dict) else []:
        proof = f.get("proof") if isinstance(f.get("proof"), dict) else {}
        rows.append({"name": f.get("name"), "status": f.get("status", "person"), "answer": f.get("answer"), "evidence": proof.get("where") or f.get("evidence")})
    return rows


def _safe_result(role, result):
    """Require every requested extraction decision to be verified before packet use."""
    rows = _field_rows(result)
    expected = {f["name"] for f in _FIELDS[role]}
    names = [x["name"] for x in rows]
    def has_evidence(value):
        return isinstance(value, dict) and bool(value.get("page")) and bool(value.get("evidence") or value.get("boxes"))

    if not isinstance(result, dict) or result.get("status") != "answered" or result.get("proof_ok") is not True or len(rows) != len(expected) or set(names) != expected or len(names) != len(set(names)) or any(x["status"] != "answered" or x["answer"] in (None, "") or not has_evidence(x["evidence"]) for x in rows):
        return {"role": role, "status": "person", "answer": None, "why": "one or more document fields were not verified", "fields": rows}
    return {"role": role, "status": "answered", "fields": rows}


def install(app, decode_pages, prepare_page, _live_reader, report, limit=10):
    """Register POST /packet. The app supplies its existing decode/prepare/reader pipeline."""

    @app.post("/packet")
    async def packet_endpoint(body: dict):
        if not isinstance(body, dict) or not isinstance(body.get("documents"), list) or not body["documents"]:
            raise HTTPException(status_code=400, detail="documents must be a non-empty list")
        if len(body["documents"]) > 8:
            raise HTTPException(status_code=413, detail="packet exceeds the document limit")
        if not any(isinstance(d, dict) and str(d.get("role", "")).casefold() == "invoice" for d in body["documents"]):
            raise HTTPException(status_code=400, detail="packet requires an invoice document")
        encoded_size = 0
        for doc in body["documents"]:
            if not isinstance(doc, dict) or str(doc.get("role", "")).casefold() not in _FIELDS:
                raise HTTPException(400, "Every document must have a supported role.")
            images = doc.get("images") or [doc.get("image")]
            if not isinstance(images, list) or not all(isinstance(v, str) and v for v in images):
                raise HTTPException(400, "Each document needs a base64 image or PDF.")
            encoded_size += sum(map(len, images))
            if len(images) > limit or encoded_size > 80 * 2**20:
                raise HTTPException(413, "The packet is too large.")
        try:
            reader = _live_reader()
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=409, detail="live document reader is unavailable") from exc
        outputs, decoded = [], []
        used = 0
        for doc in body["documents"]:
            role = doc["role"].casefold()
            try:
                imgs, total = await asyncio.to_thread(decode_pages, doc)
            except Exception as exc:
                raise HTTPException(status_code=400, detail="document image could not be decoded") from exc
            if not imgs or total < 1:
                raise HTTPException(status_code=400, detail="each document must contain at least one decodable page")
            used += int(total)
            if used > int(limit):
                raise HTTPException(status_code=413, detail="packet exceeds the page limit")
            decoded.append((role, imgs, total))
        for role, imgs, total in decoded:
            prepared = await asyncio.gather(*(prepare_page(image) for image in imgs))
            result = await document.extract_pages(prepared, _FIELDS[role], reader, report, pages_total=total, active=body.get("active") is True)
            outputs.append(_safe_result(role, result))
        reconciled = transaction.reconcile(outputs)
        if not reconciled["conflicts"] and any(x["status"] != "answered" for x in outputs):
            reconciled = dict(reconciled, status="incomplete", missing_evidence=[*reconciled["missing_evidence"], {"type": "document_extraction", "result": "missing", "evidence": [], "detail": "At least one document did not have every field verified."}])
        return {"status": reconciled["status"], "documents": outputs, "reconciliation": reconciled, "authenticity": "not_assessed"}

    return app
