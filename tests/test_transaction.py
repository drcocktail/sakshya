from sakshya.transaction import reconcile


def field(name, answer, status="answered"):
    return {"name": name, "answer": answer, "status": status}


def test_matching_po_invoice_receipt_and_credit_reconcile():
    result = reconcile([
        {"role": "purchase_order", "fields": [field("po_number", "PO-100")]},
        {"role": "invoice", "fields": [field("invoice_number", "INV-7"), field("purchase_order_number", "PO-100"), field("grand_total", "120.00")]},
        {"role": "receipt", "fields": [field("invoice_number", "INV-7"), field("amount_paid", "80")]},
        {"role": "credit_note", "fields": [field("invoice_number", "INV-7"), field("credit_amount", "20")]},
    ])
    assert result["status"] == "consistent"
    assert {c["type"] for c in result["checks"]} >= {"identifier_link", "payments_vs_total", "credits_vs_total", "payments_and_credits_vs_total"}
    assert result["conflicts"] == []


def test_mismatched_purchase_order_reference_is_conflict():
    result = reconcile([
        {"role": "purchase_order", "fields": [field("po_number", "PO-100")]},
        {"role": "invoice", "fields": [field("purchase_order_number", "PO-101"), field("invoice_number", "INV-7"), field("grand_total", "120")]},
    ])
    assert result["status"] == "conflict"
    assert any(c["type"] == "identifier_link" for c in result["conflicts"])


def test_payments_and_credits_cannot_exceed_invoice_total():
    result = reconcile([
        {"role": "invoice", "fields": [field("invoice_number", "INV-7"), field("grand_total", "100")]},
        {"role": "receipt", "fields": [field("invoice_number", "INV-7"), field("amount_paid", "80")]},
        {"role": "credit_note", "fields": [field("invoice_number", "INV-7"), field("credit_amount", "30")]},
    ])
    assert result["status"] == "conflict"
    assert any(c["type"] == "payments_and_credits_vs_total" for c in result["conflicts"])


def test_unanswered_fields_are_missing_not_zero_or_conflicts():
    result = reconcile([
        {"role": "invoice", "fields": [field("invoice_number", "INV-7"), field("grand_total", "100")]},
        {"role": "receipt", "fields": [field("invoice_number", "INV-7"), field("amount_paid", "0", status="person")]},
    ])
    assert result["status"] == "incomplete"
    assert not any(c["type"] == "payments_vs_total" for c in result["checks"])


def test_missing_invoice_target_for_receipt_reference_is_incomplete():
    result = reconcile([
        {"role": "receipt", "fields": [field("invoice_number", "INV-7"), field("amount_paid", "40")]},
    ])
    assert result["status"] == "incomplete"
    assert any(c["type"] == "identifier_link" and c["result"] == "missing" for c in result["checks"])


def test_total_disagreement_inside_invoice_is_conflict():
    result = reconcile([
        {"role": "invoice", "fields": [field("invoice_number", "INV-7"), field("grand_total", "100"), field("total", "101")]},
    ])
    assert result["status"] == "conflict"
    assert any(c["type"] == "invoice_total" for c in result["conflicts"])


def test_identifier_lookalikes_are_not_automatically_merged():
    result = reconcile([
        {"role": "purchase_order", "fields": [field("po_number", "PO-1O0")]},
        {"role": "invoice", "fields": [field("invoice_number", "INV-7"), field("purchase_order_number", "PO-100"), field("grand_total", "100")]},
    ])
    assert result["status"] == "conflict"
    assert any(c["type"] == "identifier_link" for c in result["conflicts"])


def test_duplicate_invoice_id_across_documents_is_conflict():
    result = reconcile([
        {"role": "invoice", "fields": [field("invoice_number", "INV-7"), field("grand_total", "100")]},
        {"role": "invoice", "fields": [field("invoice_number", "INV-7"), field("grand_total", "100")]},
    ])
    assert result["status"] == "conflict"
    assert any(c["type"] == "duplicate_invoice_id" for c in result["conflicts"])


def test_duplicate_receipt_is_conflict():
    result = reconcile([
        {"role": "invoice", "fields": [field("invoice_number", "INV-7"), field("grand_total", "100")]},
        {"role": "receipt", "fields": [field("document_number", "R-1"), field("invoice_number", "INV-7"), field("amount_paid", "30")]},
        {"role": "receipt", "fields": [field("document_number", "R-1"), field("invoice_number", "INV-7"), field("amount_paid", "30")]},
    ])
    assert result["status"] == "conflict"
    assert any(c["type"] == "duplicate_payment" for c in result["conflicts"])


def test_linked_po_currency_mismatch_is_conflict():
    result = reconcile([
        {"role": "purchase_order", "fields": [field("po_number", "PO-1"), field("currency", "USD")]},
        {"role": "invoice", "fields": [field("invoice_number", "INV-7"), field("po_number", "PO-1"), field("grand_total", "100"), field("currency", "INR")]},
    ])
    assert result["status"] == "conflict"
    assert any(c["type"] == "currency" for c in result["conflicts"])
