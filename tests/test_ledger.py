"""Unit tests for Indian distributor messy-folder reconciliation, deduplication, retrieval, and reviewer overrides."""

from sakshya import ledger


def _mk_doc(doc_id, role, supplier, doc_no, amount, inv_no=None, po_no=None, currency="INR", date="12-11-2026", content_hash=None, held_field=None):
    f_specs = [
        ("document_type", role),
        ("supplier_name", supplier),
        ("document_number", doc_no),
        ("invoice_number", doc_no if role == "Invoice" else inv_no),
        ("purchase_order_number", doc_no if role == "Purchase Order" else po_no),
        ("document_date", date),
        ("currency", currency),
        ("amount", amount),
    ]
    fields = []
    for name, val in f_specs:
        if name == held_field:
            fields.append({"name": name, "status": "person", "decision": "review", "answer": None, "direct_patram": val, "reason": "disputed read", "region": [[10, 10, 100, 40]]})
        elif val is None:
            fields.append({"name": name, "status": "absent", "decision": "abstain", "answer": None, "region": []})
        else:
            fields.append({"name": name, "status": "answered", "decision": "accept", "answer": val, "region": [[10, 10, 100, 40]]})
    ocr = f"{supplier} {role} {doc_no} {inv_no or ''} {po_no or ''} {currency} {amount}"
    return {
        "doc_id": doc_id,
        "file_name": f"{doc_id}.png",
        "content_hash": content_hash or f"hash-{doc_id}",
        "ocr_text": ocr,
        "fields": fields,
    }


def _hero_base_docs():
    return [
        _mk_doc("hero_inv_7351", "Invoice", "DECCAN PAPER COMPANY", "INV-7351", "12500.00", po_no="PO-8429"),
        _mk_doc("hero_po_8429", "Purchase Order", "DECCAN PAPER COMPANY", "PO-8429", "12500.00"),
        _mk_doc("hero_cn_204", "Credit Note", "DECCAN PAPER COMPANY", "CN-204", "2500.00", inv_no="INV-7351"),
        _mk_doc("hero_rct_6345", "Payment Receipt", "DECCAN PAPER COMPANY", "RCT-6345", "4000.00", inv_no="INV-7351"),
        _mk_doc("hero_inv_73S1", "Invoice", "SAHYADRI PACKAGING LLP", "INV-73S1", "8200.00", po_no="PO-9104"),
        _mk_doc("hero_rct_9102", "Payment Receipt", "SAHYADRI PACKAGING LLP", "RCT-9102", "8200.00", inv_no="INV-73S1"),
    ]


def test_hero_intervention_baseline_swap_and_duplicate():
    # 1. Baseline: INR 12,500 - 2,500 - 4,000 = 6,000 remaining; Vendor B INV-73S1 = 0.00
    base = ledger.reconcile_folder(_hero_base_docs())
    by_inv = {t["invoice_number"]: t for t in base["transactions"]}
    assert by_inv["INV-7351"]["status"] == "cleared"
    assert by_inv["INV-7351"]["remaining"] == "6000.00"
    assert by_inv["INV-73S1"]["status"] == "cleared"
    assert by_inv["INV-73S1"]["remaining"] == "0.00"
    assert base["verified_outstanding_by_currency"] == {"INR": "6000.00"}

    # 2. Swap ONLY Receipt 1 to reference INV-7449 -> INV-7351 loses clearance, INV-73S1 UNCHANGED!
    swapped = [d for d in _hero_base_docs() if d["doc_id"] != "hero_rct_6345"]
    swapped.append(_mk_doc("hero_rct_swap", "Payment Receipt", "DECCAN PAPER COMPANY", "RCT-6345", "4000.00", inv_no="INV-7449"))
    res_swap = ledger.reconcile_folder(swapped)
    s_by_inv = {t["invoice_number"]: t for t in res_swap["transactions"]}
    assert s_by_inv["INV-7351"]["status"] == "held"
    assert s_by_inv["INV-7351"]["remaining"] is None
    assert any(c["type"] == "identifier_link" and "INV-7449" in c["detail"] for c in s_by_inv["INV-7351"]["conflicts"])
    assert s_by_inv["INV-73S1"]["status"] == "cleared"
    assert s_by_inv["INV-73S1"]["remaining"] == "0.00"
    # Held invoice excluded from verified totals and verified CSV!
    assert res_swap["verified_outstanding_by_currency"] == {"INR": "0.00"}
    csv_out = ledger.export_verified_csv(res_swap)
    assert "INV-73S1" in csv_out and "INV-7351" not in csv_out

    # 3. Restore correct receipt AND add exact duplicate copy -> deduplicated, zero double counting!
    dup_docs = _hero_base_docs() + [
        _mk_doc("hero_rct_6345_copy", "Payment Receipt", "DECCAN PAPER COMPANY", "RCT-6345", "4000.00", inv_no="INV-7351", content_hash="hash-hero_rct_6345")
    ]
    res_dup = ledger.reconcile_folder(dup_docs)
    assert len(res_dup["duplicates_deduped"]) == 1
    d_by_inv = {t["invoice_number"]: t for t in res_dup["transactions"]}
    assert d_by_inv["INV-7351"]["status"] == "cleared"
    assert d_by_inv["INV-7351"]["remaining"] == "6000.00"


def test_o_zero_distinct_and_missing_receipt_conditional_and_multi_invoice_po():
    docs = [
        _mk_doc("inv_O", "Invoice", "MALABAR SPICE", "INV-20O8", "14400.00"),
        _mk_doc("rct_O", "Payment Receipt", "MALABAR SPICE", "RCT-1", "14400.00", inv_no="INV-20O8"),
        _mk_doc("inv_0", "Invoice", "NARMADA CHEM", "INV-2008", "14400.00"),
        _mk_doc("rct_0", "Payment Receipt", "NARMADA CHEM", "RCT-2", "5000.00", inv_no="INV-2008"),
        _mk_doc("inv_norct", "Invoice", "GODAVARI TEXTILES", "INV-5102", "24600.00", po_no="PO-5102"),
        _mk_doc("po_multi", "Purchase Order", "KAVERI HARDWARE", "PO-4410", "27500.00"),
        _mk_doc("inv_m1", "Invoice", "KAVERI HARDWARE", "INV-4410A", "18000.00", po_no="PO-4410"),
        _mk_doc("inv_m2", "Invoice", "KAVERI HARDWARE", "INV-4410B", "9500.00", po_no="PO-4410"),
        _mk_doc("rct_m1", "Payment Receipt", "KAVERI HARDWARE", "RCT-4401", "10000.00", inv_no="INV-4410A"),
        _mk_doc("rct_m2", "Payment Receipt", "KAVERI HARDWARE", "RCT-4402", "9500.00", inv_no="INV-4410B"),
    ]
    res = ledger.reconcile_folder(docs)
    by_inv = {t["invoice_number"]: t for t in res["transactions"]}
    assert by_inv["INV-20O8"]["remaining"] == "0.00"
    assert by_inv["INV-2008"]["remaining"] == "9400.00"
    assert by_inv["INV-5102"]["status"] == "conditional" and by_inv["INV-5102"]["remaining"] is None
    assert by_inv["INV-4410A"]["remaining"] == "8000.00" and "po_multi" in by_inv["INV-4410A"]["doc_ids"]
    assert by_inv["INV-4410B"]["remaining"] == "0.00" and "po_multi" in by_inv["INV-4410B"]["doc_ids"]


def test_folder_index_three_intents_absent_and_reviewer_override():
    docs = [
        _mk_doc("inv1", "Invoice", "DECCAN PAPER", "INV-7351", "12500.00", held_field="amount"),
        _mk_doc("rct1", "Payment Receipt", "DECCAN PAPER", "RCT-6345", "4000.00", inv_no="INV-7351"),
    ]
    idx = ledger.FolderIndex(docs)
    # Absent query path
    q_abs = idx.query("outstanding_balances", "INV-9999")
    assert q_abs["status"] == "absent" and q_abs["abstention_kind"] == "absent"
    # Held explanation path
    q_hold = idx.query("explain_hold", "INV-7351")
    assert q_hold["status"] == "held" and q_hold["conflicts"]
    # Reviewer corrects/confirms held amount -> reruns checks and marks reviewed forever!
    fixed_docs = ledger.apply_review_override(docs, "inv1", "amount", "12500.00", action="confirm")
    idx2 = ledger.FolderIndex(fixed_docs)
    q_bal = idx2.query("outstanding_balances", "INV-7351")
    assert q_bal["status"] == "cleared"
    assert q_bal["remaining"] == "8500.00"
    assert q_bal["transaction"]["reviewed_by_human"] is True
