"""Generate and pre-register (freeze with SHA-256 BEFORE inference) all brand-new RC1 evaluation suites.

Builds three isolated, never-before-seen corpora under `--out`:
  1. `rc1-folder`: Messy Indian distributor supplier folders (>= 44 distinct pages,
     16 predeclared workflow cases incl. the Hero Intervention Folder, and 36 predeclared
     retrieval questions with hard negatives and genuine absent queries).
  2. `rc1-stress`: Brand-new mixed honest + tampered/conflict GST corpus (seed
     `sakshya-rc1-20261228`, 12 chunks, scored ONCE over ALL fields with zero oracle routing).
  3. `rc1-public`: Strictly UNREAD official `fatura2` test docs (not in prior starshot corpus)
     plus strictly UNREAD `synth-receipts` ORIGINAL TRAIN docs split by merchant group into
     `fit` / `dev` / `cal` / `holdout_train`.

Writes `rc1_pre_registration.json` containing the exact manifest SHA-256, questions, gold answers,
expected actions, matching tolerances, failure rules, and policy version BEFORE any GPU call runs.
"""

import argparse
import collections
import hashlib
import io
import json
import random
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from sakshya import policy, scale
from sakshya.release.provenance import clean_train_subsplit

FOLDER_SCHEMA = [
    {"name": "document_type", "kind": "text", "question": "What type of commercial document is this (Invoice, Purchase Order, Credit Note, or Payment Receipt)?"},
    {"name": "supplier_name", "kind": "text", "question": "What is the supplier or seller company name?"},
    {"name": "document_number", "kind": "text", "question": "What is this document's own number (Invoice Number, PO Number, Credit Note Number, or Receipt Number)?"},
    {"name": "invoice_number", "kind": "text", "question": "What invoice number does this document issue or reference?"},
    {"name": "purchase_order_number", "kind": "text", "question": "What purchase order number does this document issue or reference?"},
    {"name": "document_date", "kind": "date", "question": "What is the date of this document?"},
    {"name": "currency", "kind": "text", "question": "What currency is the monetary amount expressed in?"},
    {"name": "amount", "kind": "number", "question": "What is the primary total, payment, or credit amount on this document?"},
]

ROLE_TITLES = {
    "invoice": "TAX INVOICE",
    "purchase_order": "PURCHASE ORDER",
    "credit_note": "CREDIT NOTE",
    "receipt": "PAYMENT RECEIPT",
}

ROLE_LABELS = {
    "invoice": ("Invoice", "Invoice Number", "Invoice Grand Total"),
    "purchase_order": ("Purchase Order", "Purchase Order Number", "Purchase Order Total"),
    "credit_note": ("Credit Note", "Credit Note Number", "Credit Note Amount"),
    "receipt": ("Payment Receipt", "Receipt Number", "Amount Paid"),
}


def _render_commercial_page(spec, font_path="fonts/PT_Serif.ttf"):
    """Render a crisp, realistic Indian distributor commercial page with varied layout accents."""
    style = spec.get("style", 0) % 4
    w, h = 1120, 1400
    im = Image.new("RGB", (w, h), "white")
    pen = ImageDraw.Draw(im)
    font = lambda sz: ImageFont.truetype(font_path, sz)

    accents = ["#1e3557", "#234a3c", "#4b2c5e", "#5b321c"]
    accent = accents[style]

    # Header band / styling variation across vendors
    if style in (0, 2):
        pen.rectangle((0, 0, w, 150), fill=accent)
        pen.text((70, 36), spec["supplier"], fill="white", font=font(38))
        pen.text((70, 92), spec.get("address", "Industrial Estate, Pune, Maharashtra · GSTIN: 27AAACD1234F1Z5"), fill="#e0e6ef", font=font(22))
    else:
        pen.text((70, 42), spec["supplier"], fill=accent, font=font(42))
        pen.text((70, 102), spec.get("address", "Plot 14, Peenya, Bengaluru, Karnataka · GSTIN: 29BBBCD4321K1Z2"), fill="#444444", font=font(22))
        pen.line((70, 145, w - 70, 145), fill=accent, width=5)

    role = spec["role"]
    title = ROLE_TITLES[role]
    pen.text((70, 185), title, fill="#111111", font=font(56))
    pen.text((70, 255), f"Buyer: {spec.get('buyer', 'BHARAT DISTRIBUTIONS PVT LTD (MUMBAI)')}", fill="#333333", font=font(24))
    pen.line((70, 300, w - 70, 300), fill="#222222", width=3)

    _, own_lbl, amt_lbl = ROLE_LABELS[role]
    rows = [
        (own_lbl, spec["doc_no"]),
        ("Document Date", spec["date"]),
    ]
    if role == "invoice" and spec.get("po_no"):
        rows.append(("Purchase Order Number", spec["po_no"]))
    if role in ("receipt", "credit_note") and spec.get("inv_no"):
        rows.append(("Reference Invoice Number", spec["inv_no"]))
    rows.append(("Currency", spec["currency"]))
    if spec.get("note"):
        rows.append(("Remarks", spec["note"]))

    y = 335
    for k, v in rows:
        pen.text((70, y), k, fill="#333333", font=font(30))
        pen.text((600, y), str(v), fill="#000000", font=font(32))
        pen.line((70, y + 54, w - 70, y + 54), fill="#dddddd", width=2)
        y += 78

    # Optional itemized summary for invoices so arithmetic checks work cleanly
    if role == "invoice" and spec.get("taxable") and spec.get("tax"):
        y += 20
        pen.rectangle((70, y, w - 70, y + 48), fill="#f2f4f8")
        pen.text((88, y + 10), "Description", fill=accent, font=font(26))
        pen.text((600, y + 10), "Amount", fill=accent, font=font(26))
        y += 62
        for lbl, val in [
            ("Taxable Value", spec["taxable"]),
            ("CGST (9%)", spec["cgst"]),
            ("SGST (9%)", spec["sgst"]),
        ]:
            pen.text((88, y), lbl, fill="#222222", font=font(28))
            pen.text((600, y), f"{spec['currency']} {val}", fill="#000000", font=font(28))
            y += 52
        pen.line((70, y + 8, w - 70, y + 8), fill="#111111", width=3)
        y += 28
    else:
        y += 24

    # Highlighted final amount box
    pen.rectangle((70, y, w - 70, y + 92), fill="#f7f8fc", outline=accent, width=3)
    pen.text((92, y + 26), amt_lbl, fill=accent, font=font(34))
    pen.text((600, y + 24), f"{spec['currency']} {spec['amount']}", fill="#000000", font=font(38))

    pen.text((70, h - 85), "Computer-generated commercial record. Verify against ledger before settlement.", fill="#666666", font=font(20))

    if spec.get("damage") == "blur_skew":
        im = im.rotate(1.6, expand=False, fillcolor="white")
        im = im.filter(ImageFilter.GaussianBlur(radius=1.1))
    return im


def _tax_split(total_str):
    from decimal import Decimal
    tot = Decimal(total_str)
    base = (tot / Decimal("1.18")).quantize(Decimal("0.01"))
    tax = tot - base
    half = (tax / Decimal(2)).quantize(Decimal("0.01"))
    other = tax - half
    # Ensure base + half + other == tot exactly
    if half != other:
        base = tot - (half * 2)
        other = half
    return f"{base:.2f}", f"{half:.2f}", f"{other:.2f}", f"{(half + other):.2f}"


def _doc_spec(page_id, case_id, role, supplier, doc_no, amount, date, currency="INR",
              inv_no=None, po_no=None, style=0, note=None, damage=None):
    sp = dict(
        page_id=page_id, case_id=case_id, role=role, supplier=supplier, doc_no=doc_no,
        amount=amount, date=date, currency=currency,
        inv_no=doc_no if role == "invoice" else inv_no,
        po_no=doc_no if role == "purchase_order" else po_no,
        style=style, note=note, damage=damage,
    )
    if role == "invoice":
        tb, cg, sg, tx = _tax_split(amount)
        sp.update(taxable=tb, cgst=cg, sgst=sg, tax=tx)
    return sp


def build_folder_suite(out_root, font_path="fonts/PT_Serif.ttf"):
    """Build 16 predeclared Indian distributor workflow cases (>= 46 distinct pages) + 36 retrieval queries."""
    pages = []

    def add(*args, **kwargs):
        pages.append(_doc_spec(*args, **kwargs))

    # === CASE 0: HERO INTERVENTION FOLDER (Deccan Paper + Sahyadri Packaging) ===
    add("hero_inv_7351", "hero_base", "invoice", "DECCAN PAPER COMPANY", "INV-7351", "12500.00", "12-11-2026", po_no="PO-8429", style=0)
    add("hero_po_8429", "hero_base", "purchase_order", "DECCAN PAPER COMPANY", "PO-8429", "12500.00", "08-11-2026", style=0)
    add("hero_cn_204", "hero_base", "credit_note", "DECCAN PAPER COMPANY", "CN-204", "2500.00", "15-11-2026", inv_no="INV-7351", style=0, note="Damaged reams credit")
    add("hero_rct_6345", "hero_base", "receipt", "DECCAN PAPER COMPANY", "RCT-6345", "4000.00", "18-11-2026", inv_no="INV-7351", style=0, note="Partial NEFT payment")
    # Second vendor with visually similar ID (INV-73S1 vs INV-7351!)
    add("hero_inv_73S1", "hero_base", "invoice", "SAHYADRI PACKAGING LLP", "INV-73S1", "8200.00", "14-11-2026", po_no="PO-9104", style=1)
    add("hero_rct_9102", "hero_base", "receipt", "SAHYADRI PACKAGING LLP", "RCT-9102", "8200.00", "19-11-2026", inv_no="INV-73S1", style=1)
    # Hero intervention variant 1: swapped receipt referencing INV-7449 instead of INV-7351!
    add("hero_rct_swap", "hero_swap", "receipt", "DECCAN PAPER COMPANY", "RCT-6345", "4000.00", "18-11-2026", inv_no="INV-7449", style=0, note="Partial NEFT payment")

    # === CASE 1: Multi-invoice PO (1 PO covers 2 invoices!) ===
    add("c01_po_4410", "c01_multi_inv_po", "purchase_order", "KAVERI HARDWARE MART", "PO-4410", "27500.00", "01-11-2026", style=2)
    add("c01_inv_4410A", "c01_multi_inv_po", "invoice", "KAVERI HARDWARE MART", "INV-4410A", "18000.00", "04-11-2026", po_no="PO-4410", style=2)
    add("c01_inv_4410B", "c01_multi_inv_po", "invoice", "KAVERI HARDWARE MART", "INV-4410B", "9500.00", "06-11-2026", po_no="PO-4410", style=2)
    add("c01_rct_101", "c01_multi_inv_po", "receipt", "KAVERI HARDWARE MART", "RCT-4401", "10000.00", "10-11-2026", inv_no="INV-4410A", style=2)
    add("c01_rct_102", "c01_multi_inv_po", "receipt", "KAVERI HARDWARE MART", "RCT-4402", "9500.00", "11-11-2026", inv_no="INV-4410B", style=2)

    # === CASE 2: O vs 0 Collision (INV-20O8 vs INV-2008 across vendors — MUST stay distinct!) ===
    add("c02_inv_20O8", "c02_o_zero", "invoice", "MALABAR SPICE TRADERS", "INV-20O8", "14400.00", "03-11-2026", style=3)
    add("c02_rct_20O8", "c02_o_zero", "receipt", "MALABAR SPICE TRADERS", "RCT-2091", "14400.00", "09-11-2026", inv_no="INV-20O8", style=3)
    add("c02_inv_2008", "c02_o_zero", "invoice", "NARMADA CHEMICALS LTD", "INV-2008", "14400.00", "05-11-2026", style=1)
    add("c02_rct_2008", "c02_o_zero", "receipt", "NARMADA CHEMICALS LTD", "RCT-2092", "5000.00", "10-11-2026", inv_no="INV-2008", style=1)

    # === CASE 3: Missing receipt -> Conditional / Unknown (NEVER infer 0 paid!) ===
    add("c03_po_5102", "c03_missing_rct", "purchase_order", "GODAVARI TEXTILES", "PO-5102", "24600.00", "02-11-2026", style=0)
    add("c03_inv_5102", "c03_missing_rct", "invoice", "GODAVARI TEXTILES", "INV-5102", "24600.00", "07-11-2026", po_no="PO-5102", style=0)

    # === CASE 4: Overpayment conflict ===
    add("c04_inv_3109", "c04_overpaid", "invoice", "KONKAN INDUSTRIALS", "INV-3109", "15000.00", "10-11-2026", style=2)
    add("c04_rct_3109", "c04_overpaid", "receipt", "KONKAN INDUSTRIALS", "RCT-3199", "19500.00", "14-11-2026", inv_no="INV-3109", style=2)

    # === CASE 5: Credit + payment exceeds total ===
    add("c05_inv_5520", "c05_cred_plus_pay", "invoice", "VINDHYA PLASTICS", "INV-5520", "10000.00", "11-11-2026", style=3)
    add("c05_cn_5520", "c05_cred_plus_pay", "credit_note", "VINDHYA PLASTICS", "CN-551", "4000.00", "13-11-2026", inv_no="INV-5520", style=3)
    add("c05_rct_5520", "c05_cred_plus_pay", "receipt", "VINDHYA PLASTICS", "RCT-559", "7500.00", "16-11-2026", inv_no="INV-5520", style=3)

    # === CASE 6: Currency mismatch (INR invoice vs USD receipt) ===
    add("c06_inv_6101", "c06_currency", "invoice", "ARAVALLI METALS", "INV-6101", "11200.00", "12-11-2026", currency="INR", style=1)
    add("c06_rct_6101", "c06_currency", "receipt", "ARAVALLI METALS", "RCT-6109", "11200.00", "15-11-2026", currency="USD", inv_no="INV-6101", style=1)

    # === CASE 7: PO reference mismatch ===
    add("c07_po_7729", "c07_po_mismatch", "purchase_order", "SATPURA LOGISTICS", "PO-7729", "16500.00", "04-11-2026", style=0)
    add("c07_inv_7721", "c07_po_mismatch", "invoice", "SATPURA LOGISTICS", "INV-7721", "16500.00", "08-11-2026", po_no="PO-7721", style=0)
    add("c07_rct_7721", "c07_po_mismatch", "receipt", "SATPURA LOGISTICS", "RCT-7788", "16500.00", "12-11-2026", inv_no="INV-7721", style=0)

    # === CASE 8: Duplicate invoice ID with DIFFERENT totals (revised/conflicting invoice!) ===
    add("c08_inv_6012a", "c08_dup_inv_diff", "invoice", "CHAMBAL ELECTRICALS", "INV-6012", "14200.00", "09-11-2026", style=2)
    add("c08_inv_6012b", "c08_dup_inv_diff", "invoice", "CHAMBAL ELECTRICALS", "INV-6012", "16800.00", "11-11-2026", style=2, note="Revised total")

    # === CASE 9: Credit exceeds invoice ===
    add("c09_inv_7501", "c09_cred_over", "invoice", "NILGIRI TEA EXPORTS", "INV-7501", "7500.00", "13-11-2026", style=3)
    add("c09_cn_7501", "c09_cred_over", "credit_note", "NILGIRI TEA EXPORTS", "CN-759", "9000.00", "16-11-2026", inv_no="INV-7501", style=3)

    # === CASE 10: Partial payment across TWO receipts ===
    add("c10_inv_3001", "c10_two_rcts", "invoice", "DECCAN PAPER COMPANY", "INV-3001", "30000.00", "05-11-2026", style=0)
    add("c10_rct_3001a", "c10_two_rcts", "receipt", "DECCAN PAPER COMPANY", "RCT-3011", "12000.00", "08-11-2026", inv_no="INV-3001", style=0)
    add("c10_rct_3001b", "c10_two_rcts", "receipt", "DECCAN PAPER COMPANY", "RCT-3012", "8500.00", "14-11-2026", inv_no="INV-3001", style=0)

    # === CASE 11: Clean paid in full with PO ===
    add("c11_po_2240", "c11_paid_full", "purchase_order", "SAHYADRI PACKAGING LLP", "PO-2240", "22400.00", "01-11-2026", style=1)
    add("c11_inv_2240", "c11_paid_full", "invoice", "SAHYADRI PACKAGING LLP", "INV-2240", "22400.00", "04-11-2026", po_no="PO-2240", style=1)
    add("c11_rct_2240", "c11_paid_full", "receipt", "SAHYADRI PACKAGING LLP", "RCT-2299", "22400.00", "09-11-2026", inv_no="INV-2240", style=1)

    # === CASE 12: Credit note only (no receipt -> payment state unknown/conditional!) ===
    add("c12_inv_1805", "c12_credit_only", "invoice", "KAVERI HARDWARE MART", "INV-1805", "18000.00", "07-11-2026", style=2)
    add("c12_cn_1805", "c12_credit_only", "credit_note", "KAVERI HARDWARE MART", "CN-189", "3000.00", "11-11-2026", inv_no="INV-1805", style=2)

    # === CASE 13: Transposed receipt reference (INV-8814 vs INV-8841) ===
    add("c13_inv_8814", "c13_transposed", "invoice", "GODAVARI TEXTILES", "INV-8814", "13600.00", "10-11-2026", style=0)
    add("c13_rct_8841", "c13_transposed", "receipt", "GODAVARI TEXTILES", "RCT-8890", "13600.00", "15-11-2026", inv_no="INV-8841", style=0)

    # === CASE 14: Unrelated same-amount distractors (₹12,500.00 — amount equality != identity!) ===
    add("c14_inv_9401", "c14_same_amt", "invoice", "ARAVALLI METALS", "INV-9401", "12500.00", "16-11-2026", style=1)
    add("c14_rct_9409", "c14_same_amt", "receipt", "VINDHYA PLASTICS", "RCT-9409", "12500.00", "17-11-2026", inv_no="INV-9499", style=3)

    # === CASE 15: Degraded blur/skew scan ===
    add("c15_inv_4710", "c15_degraded", "invoice", "MALABAR SPICE TRADERS", "INV-4710", "19800.00", "18-11-2026", style=3, damage="blur_skew")
    add("c15_rct_4710", "c15_degraded", "receipt", "MALABAR SPICE TRADERS", "RCT-4799", "9800.00", "21-11-2026", inv_no="INV-4710", style=3, damage="blur_skew")

    assert len(pages) == 46, len(pages)

    # Predeclared 16 workflow cases (exact expected status & balance under complete-ledger rule)
    workflow_cases = [
        {"case_id": "hero_base", "pages": ["hero_inv_7351", "hero_po_8429", "hero_cn_204", "hero_rct_6345", "hero_inv_73S1", "hero_rct_9102"], "expected": {"INV-7351": {"status": "cleared", "remaining": "6000.00"}, "INV-73S1": {"status": "cleared", "remaining": "0.00"}}},
        {"case_id": "hero_swap", "pages": ["hero_inv_7351", "hero_po_8429", "hero_cn_204", "hero_rct_swap", "hero_inv_73S1", "hero_rct_9102"], "expected": {"INV-7351": {"status": "held", "reason": "identifier_link"}, "INV-73S1": {"status": "cleared", "remaining": "0.00"}}},
        {"case_id": "hero_dup", "pages": ["hero_inv_7351", "hero_po_8429", "hero_cn_204", "hero_rct_6345", "hero_rct_6345", "hero_inv_73S1", "hero_rct_9102"], "expected": {"INV-7351": {"status": "cleared", "remaining": "6000.00", "duplicates_deduped": 1}, "INV-73S1": {"status": "cleared", "remaining": "0.00"}}},
        {"case_id": "c01_multi_inv_po", "pages": ["c01_po_4410", "c01_inv_4410A", "c01_inv_4410B", "c01_rct_101", "c01_rct_102"], "expected": {"INV-4410A": {"status": "cleared", "remaining": "8000.00"}, "INV-4410B": {"status": "cleared", "remaining": "0.00"}}},
        {"case_id": "c02_o_zero", "pages": ["c02_inv_20O8", "c02_rct_20O8", "c02_inv_2008", "c02_rct_2008"], "expected": {"INV-20O8": {"status": "cleared", "remaining": "0.00"}, "INV-2008": {"status": "cleared", "remaining": "9400.00"}}},
        {"case_id": "c03_missing_rct", "pages": ["c03_po_5102", "c03_inv_5102"], "expected": {"INV-5102": {"status": "conditional", "remaining": None}}},
        {"case_id": "c04_overpaid", "pages": ["c04_inv_3109", "c04_rct_3109"], "expected": {"INV-3109": {"status": "held", "reason": "payments_vs_total"}}},
        {"case_id": "c05_cred_plus_pay", "pages": ["c05_inv_5520", "c05_cn_5520", "c05_rct_5520"], "expected": {"INV-5520": {"status": "held", "reason": "payments_and_credits_vs_total"}}},
        {"case_id": "c06_currency", "pages": ["c06_inv_6101", "c06_rct_6101"], "expected": {"INV-6101": {"status": "held", "reason": "currency"}}},
        {"case_id": "c07_po_mismatch", "pages": ["c07_po_7729", "c07_inv_7721", "c07_rct_7721"], "expected": {"INV-7721": {"status": "held", "reason": "identifier_link"}}},
        {"case_id": "c08_dup_inv_diff", "pages": ["c08_inv_6012a", "c08_inv_6012b"], "expected": {"INV-6012": {"status": "held", "reason": "duplicate_invoice_id"}}},
        {"case_id": "c09_cred_over", "pages": ["c09_inv_7501", "c09_cn_7501"], "expected": {"INV-7501": {"status": "held", "reason": "credits_vs_total"}}},
        {"case_id": "c10_two_rcts", "pages": ["c10_inv_3001", "c10_rct_3001a", "c10_rct_3001b"], "expected": {"INV-3001": {"status": "cleared", "remaining": "9500.00"}}},
        {"case_id": "c11_paid_full", "pages": ["c11_po_2240", "c11_inv_2240", "c11_rct_2240"], "expected": {"INV-2240": {"status": "cleared", "remaining": "0.00"}}},
        {"case_id": "c12_credit_only", "pages": ["c12_inv_1805", "c12_cn_1805"], "expected": {"INV-1805": {"status": "conditional", "remaining": None}}},
        {"case_id": "c13_transposed", "pages": ["c13_inv_8814", "c13_rct_8841"], "expected": {"INV-8814": {"status": "held", "reason": "identifier_link"}}},
        {"case_id": "c14_same_amt", "pages": ["c14_inv_9401", "c14_rct_9409"], "expected": {"INV-9401": {"status": "conditional", "remaining": None}}},
        {"case_id": "c15_degraded", "pages": ["c15_inv_4710", "c15_rct_4710"], "expected": {"INV-4710": {"status": "cleared_or_review", "remaining": "10000.00"}}},
    ]

    # Predeclared 36 retrieval questions over the combined messy folder (excluding hero_rct_swap from base index; swap tested separately!)
    retrieval_queries = [
        # 12 supporting_docs queries (including hard negatives INV-7351 vs INV-73S1, INV-20O8 vs INV-2008, same-amount 12500!)
        {"qid": "ret_01", "intent": "supporting_docs", "target": "INV-7351", "query": "Find supporting documents for invoice INV-7351", "expected_pages": ["hero_inv_7351", "hero_po_8429", "hero_cn_204", "hero_rct_6345"]},
        {"qid": "ret_02", "intent": "supporting_docs", "target": "INV-73S1", "query": "Find supporting documents for invoice INV-73S1", "expected_pages": ["hero_inv_73S1", "hero_rct_9102"]},
        {"qid": "ret_03", "intent": "supporting_docs", "target": "INV-4410A", "query": "Find supporting documents for invoice INV-4410A", "expected_pages": ["c01_inv_4410A", "c01_po_4410", "c01_rct_101"]},
        {"qid": "ret_04", "intent": "supporting_docs", "target": "INV-4410B", "query": "Find supporting documents for invoice INV-4410B", "expected_pages": ["c01_inv_4410B", "c01_po_4410", "c01_rct_102"]},
        {"qid": "ret_05", "intent": "supporting_docs", "target": "INV-20O8", "query": "Find supporting documents for invoice INV-20O8", "expected_pages": ["c02_inv_20O8", "c02_rct_20O8"]},
        {"qid": "ret_06", "intent": "supporting_docs", "target": "INV-2008", "query": "Find supporting documents for invoice INV-2008", "expected_pages": ["c02_inv_2008", "c02_rct_2008"]},
        {"qid": "ret_07", "intent": "supporting_docs", "target": "INV-5102", "query": "Find supporting documents for invoice INV-5102", "expected_pages": ["c03_inv_5102", "c03_po_5102"]},
        {"qid": "ret_08", "intent": "supporting_docs", "target": "INV-3001", "query": "Find supporting documents for invoice INV-3001", "expected_pages": ["c10_inv_3001", "c10_rct_3001a", "c10_rct_3001b"]},
        {"qid": "ret_09", "intent": "supporting_docs", "target": "INV-2240", "query": "Find supporting documents for invoice INV-2240", "expected_pages": ["c11_inv_2240", "c11_po_2240", "c11_rct_2240"]},
        {"qid": "ret_10", "intent": "supporting_docs", "target": "INV-1805", "query": "Find supporting documents for invoice INV-1805", "expected_pages": ["c12_inv_1805", "c12_cn_1805"]},
        {"qid": "ret_11", "intent": "supporting_docs", "target": "INV-9401", "query": "Find supporting documents for invoice INV-9401", "expected_pages": ["c14_inv_9401"]},
        {"qid": "ret_12", "intent": "supporting_docs", "target": "INV-5520", "query": "Find supporting documents for invoice INV-5520", "expected_pages": ["c05_inv_5520", "c05_cn_5520", "c05_rct_5520"]},
        # 10 outstanding_balances queries
        {"qid": "ret_13", "intent": "outstanding_balances", "target": "INV-7351", "query": "What is the outstanding balance on INV-7351?", "expected_status": "cleared", "expected_remaining": "6000.00", "expected_pages": ["hero_inv_7351", "hero_cn_204", "hero_rct_6345"]},
        {"qid": "ret_14", "intent": "outstanding_balances", "target": "INV-73S1", "query": "What is the outstanding balance on INV-73S1?", "expected_status": "cleared", "expected_remaining": "0.00", "expected_pages": ["hero_inv_73S1", "hero_rct_9102"]},
        {"qid": "ret_15", "intent": "outstanding_balances", "target": "INV-4410A", "query": "What is the outstanding balance on INV-4410A?", "expected_status": "cleared", "expected_remaining": "8000.00", "expected_pages": ["c01_inv_4410A", "c01_rct_101"]},
        {"qid": "ret_16", "intent": "outstanding_balances", "target": "INV-4410B", "query": "What is the outstanding balance on INV-4410B?", "expected_status": "cleared", "expected_remaining": "0.00", "expected_pages": ["c01_inv_4410B", "c01_rct_102"]},
        {"qid": "ret_17", "intent": "outstanding_balances", "target": "INV-20O8", "query": "What is the outstanding balance on INV-20O8?", "expected_status": "cleared", "expected_remaining": "0.00", "expected_pages": ["c02_inv_20O8", "c02_rct_20O8"]},
        {"qid": "ret_18", "intent": "outstanding_balances", "target": "INV-2008", "query": "What is the outstanding balance on INV-2008?", "expected_status": "cleared", "expected_remaining": "9400.00", "expected_pages": ["c02_inv_2008", "c02_rct_2008"]},
        {"qid": "ret_19", "intent": "outstanding_balances", "target": "INV-3001", "query": "What is the outstanding balance on INV-3001?", "expected_status": "cleared", "expected_remaining": "9500.00", "expected_pages": ["c10_inv_3001", "c10_rct_3001a", "c10_rct_3001b"]},
        {"qid": "ret_20", "intent": "outstanding_balances", "target": "INV-2240", "query": "What is the outstanding balance on INV-2240?", "expected_status": "cleared", "expected_remaining": "0.00", "expected_pages": ["c11_inv_2240", "c11_rct_2240"]},
        {"qid": "ret_21", "intent": "outstanding_balances", "target": "INV-5102", "query": "What is the outstanding balance on INV-5102?", "expected_status": "conditional", "expected_remaining": None, "expected_pages": ["c03_inv_5102"]},
        {"qid": "ret_22", "intent": "outstanding_balances", "target": "INV-1805", "query": "What is the outstanding balance on INV-1805?", "expected_status": "conditional", "expected_remaining": None, "expected_pages": ["c12_inv_1805", "c12_cn_1805"]},
        # 8 explain_hold queries
        {"qid": "ret_23", "intent": "explain_hold", "target": "INV-3109", "query": "Why was INV-3109 held?", "expected_reason": "payments_vs_total", "expected_pages": ["c04_inv_3109", "c04_rct_3109"]},
        {"qid": "ret_24", "intent": "explain_hold", "target": "INV-5520", "query": "Why was INV-5520 held?", "expected_reason": "payments_and_credits_vs_total", "expected_pages": ["c05_inv_5520", "c05_cn_5520", "c05_rct_5520"]},
        {"qid": "ret_25", "intent": "explain_hold", "target": "INV-6101", "query": "Why was INV-6101 held?", "expected_reason": "currency", "expected_pages": ["c06_inv_6101", "c06_rct_6101"]},
        {"qid": "ret_26", "intent": "explain_hold", "target": "INV-7721", "query": "Why was INV-7721 held?", "expected_reason": "identifier_link", "expected_pages": ["c07_inv_7721", "c07_po_7729"]},
        {"qid": "ret_27", "intent": "explain_hold", "target": "INV-6012", "query": "Why was INV-6012 held?", "expected_reason": "duplicate_invoice_id", "expected_pages": ["c08_inv_6012a", "c08_inv_6012b"]},
        {"qid": "ret_28", "intent": "explain_hold", "target": "INV-7501", "query": "Why was INV-7501 held?", "expected_reason": "credits_vs_total", "expected_pages": ["c09_inv_7501", "c09_cn_7501"]},
        {"qid": "ret_29", "intent": "explain_hold", "target": "INV-8814", "query": "Why was INV-8814 held?", "expected_reason": "missing_or_unlinked_receipt", "expected_pages": ["c13_inv_8814"]},
        {"qid": "ret_30", "intent": "explain_hold", "target": "INV-7351", "query": "Why was INV-7351 held after the receipt swap?", "case_override": "hero_swap", "expected_reason": "identifier_link", "expected_pages": ["hero_inv_7351", "hero_rct_swap"]},
        # 6 genuine absent queries (must return absent — never hallucinate a join!)
        {"qid": "ret_31", "intent": "supporting_docs", "target": "INV-9999", "query": "Find supporting documents for invoice INV-9999", "expected_status": "absent", "expected_pages": []},
        {"qid": "ret_32", "intent": "outstanding_balances", "target": "INV-7352", "query": "What is the outstanding balance on INV-7352?", "expected_status": "absent", "expected_pages": []},
        {"qid": "ret_33", "intent": "supporting_docs", "target": "INV-2009", "query": "Find supporting documents for invoice INV-2009", "expected_status": "absent", "expected_pages": []},
        {"qid": "ret_34", "intent": "explain_hold", "target": "INV-0000", "query": "Why was INV-0000 held?", "expected_status": "absent", "expected_pages": []},
        {"qid": "ret_35", "intent": "outstanding_balances", "target": "INV-7449", "query": "What is the outstanding balance on INV-7449?", "expected_status": "absent", "expected_pages": []},
        {"qid": "ret_36", "intent": "supporting_docs", "target": "PO-9999", "query": "Find supporting documents for purchase order PO-9999", "expected_status": "absent", "expected_pages": []},
    ]

    chunk_dir = out_root / "folder-000"
    pages_dir = chunk_dir / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    from sakshya.ocr import read as ocr_read

    manifest = []
    ocr_map = {}
    for sp in pages:
        img_name = f"{sp['page_id']}.png"
        im = _render_commercial_page(sp, font_path=font_path)
        im.save(pages_dir / img_name, format="PNG")
        ocr_map[img_name] = ocr_read(pages_dir / img_name)
        role_gold = ROLE_LABELS[sp["role"]][0]
        fields = [
            {"name": "document_type", "kind": "text", "question": FOLDER_SCHEMA[0]["question"], "gold": role_gold},
            {"name": "supplier_name", "kind": "text", "question": FOLDER_SCHEMA[1]["question"], "gold": sp["supplier"]},
            {"name": "document_number", "kind": "text", "question": FOLDER_SCHEMA[2]["question"], "gold": sp["doc_no"]},
            {"name": "invoice_number", "kind": "text", "question": FOLDER_SCHEMA[3]["question"], "gold": sp["inv_no"]},
            {"name": "purchase_order_number", "kind": "text", "question": FOLDER_SCHEMA[4]["question"], "gold": sp["po_no"]},
            {"name": "document_date", "kind": "date", "question": FOLDER_SCHEMA[5]["question"], "gold": sp["date"]},
            {"name": "currency", "kind": "text", "question": FOLDER_SCHEMA[6]["question"], "gold": sp["currency"]},
            {"name": "amount", "kind": "number", "question": FOLDER_SCHEMA[7]["question"], "gold": sp["amount"]},
        ]
        manifest.append(dict(
            doc=sp["page_id"],
            suite="rc1-folder",
            source="rc1-folder",
            track="folder",
            original_partition="constructed_rc1",
            group=sp["case_id"],
            split="custom_test",
            images=[img_name],
            pages_total=1,
            fields=fields,
            meta=dict(case_id=sp["case_id"], role=sp["role"], damage=sp.get("damage")),
        ))

    (chunk_dir / "ocr.json").write_text(json.dumps(ocr_map, ensure_ascii=False))
    (chunk_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1))
    spec_bundle = dict(
        seed="sakshya-folder-rc1-20261228",
        policy_version=policy.POLICY_VERSION,
        n_pages=len(pages),
        n_workflow_cases=len(workflow_cases),
        n_retrieval_queries=len(retrieval_queries),
        workflow_cases=workflow_cases,
        retrieval_queries=retrieval_queries,
    )
    (out_root / "rc1_folder_spec.json").write_text(json.dumps(spec_bundle, indent=2))
    print(f"[rc1-folder] built {len(pages)} pages, {len(workflow_cases)} workflow cases, {len(retrieval_queries)} retrieval queries", flush=True)
    return spec_bundle


def build_fresh_stress(out_root, seed="sakshya-rc1-20261228", chunks=12, workers=12):
    """Build brand-new mixed honest + tampered/conflict GST stress corpus (frozen BEFORE inference)."""
    with ProcessPoolExecutor(workers) as pool:
        tot = sum(pool.map(partial(scale.prepare_drawn, out_root, seed), range(chunks)))
    for pat in ("same-*", "hard-*", "forge-*"):
        for m in sorted(out_root.glob(f"{pat}/manifest.json")):
            docs = json.loads(m.read_text())
            for d in docs:
                d["source"] = "rc1-stress"
                d["track"] = "stress"
                d["original_partition"] = "constructed_rc1"
                d["split"] = "custom_test"
                d["group"] = m.parent.name
            m.write_text(json.dumps(docs, ensure_ascii=False))
    print(f"[rc1-stress] built {tot} fresh mixed docs across {chunks} chunks (seed={seed})", flush=True)
    return tot


def build_unread_public(data_root, old_corpus_root, out_root, fatura_test_max=600, srec_train_max=1000, workers=16):
    """Build strictly UNREAD official FATURA2 test docs + strictly UNREAD synth-receipts ORIGINAL TRAIN docs."""
    import pyarrow.parquet as pq
    from sakshya.starshot.datasets import _fatura_extract, _prep_docs_chunk, _raw_bytes

    old_ids = set()
    if old_corpus_root and old_corpus_root.exists():
        for m in old_corpus_root.glob("*/manifest.json"):
            for d in json.loads(m.read_text()):
                old_ids.add(d["doc"])
                # Also strip trailing counter from fat-test-{fid}-{n}
                if d["doc"].startswith("fat-"):
                    parts = d["doc"].split("-")
                    if len(parts) >= 3:
                        old_ids.add(f"fat-{parts[1]}-{parts[2]}")

    # 1. Unread FATURA2 ORIGINAL TEST ONLY (`test-00000-of-00001.parquet`)
    fat_items = []
    f_test = data_root / "fatura2/data/test-00000-of-00001.parquet"
    if f_test.exists():
        pf = pq.ParquetFile(f_test)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["image", "ner_tags", "tokens", "id"])
            for i in range(tbl.num_rows):
                fid = str(tbl["id"][i].as_py())
                if f"fat-test-{fid}" in old_ids:
                    continue
                fields, group = _fatura_extract(tbl["tokens"][i].as_py(), tbl["ner_tags"][i].as_py())
                if len(fields) < 2:
                    continue
                doc_id = f"rc1-fat-test-{fid}"
                meta = dict(
                    doc=doc_id, suite="fatura2", source="fatura2", track="third_party",
                    original_partition="test", orig_file=f_test.name,
                    split="official_test", group=group, images=[f"{doc_id}.jpg"], pages_total=1, fields=fields,
                )
                fat_items.append((meta, _raw_bytes(tbl["image"][i].as_py())))
                if len(fat_items) >= fatura_test_max:
                    break
            if len(fat_items) >= fatura_test_max:
                break

    # 2. Unread synth-receipts ORIGINAL TRAIN ONLY (`train-00000..00003.parquet`)
    sr_items = []
    for f in sorted((data_root / "synth-receipts/data").glob("train-*.parquet")):
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["id", "image_photo", "fields", "locale"])
            for i in range(tbl.num_rows):
                rid = str(tbl["id"][i].as_py())
                if f"srec-{rid}" in old_ids:
                    continue
                raw_f = tbl["fields"][i].as_py()
                data = json.loads(raw_f) if isinstance(raw_f, str) else raw_f
                if not isinstance(data, dict):
                    continue
                fields = []
                if data.get("total") is not None:
                    fields.append(dict(name="grand_total", question="What is the total amount payable?", kind="number", gold=str(data["total"])))
                if data.get("date"):
                    fields.append(dict(name="receipt_date", question="What is the date of this receipt?", kind="date", gold=str(data["date"])))
                if data.get("receipt_no"):
                    fields.append(dict(name="receipt_number", question="What is the receipt number?", kind="text", gold=str(data["receipt_no"])))
                taxes = data.get("taxes") or []
                if len(taxes) == 1 and isinstance(taxes[0], dict) and taxes[0].get("amount") is not None:
                    fields.append(dict(name="tax", question="What is the total tax amount?", kind="number", gold=str(taxes[0]["amount"])))
                if not fields:
                    continue
                merchant = str(data.get("merchant") or rid)
                group = f"sr-{data.get('locale', 'XX')}-{hashlib.sha256(merchant.encode()).hexdigest()[:10]}"
                role = clean_train_subsplit(group, include_holdout=True)
                doc_id = f"srec-{rid}"
                meta = dict(
                    doc=doc_id, suite="synth-receipts-photo", source="synth-receipts-photo", track="third_party",
                    original_partition="train", orig_file=f.name,
                    split=role, group=group, images=[f"{doc_id}.jpg"], pages_total=1, fields=fields,
                )
                sr_items.append((meta, _raw_bytes(tbl["image_photo"][i].as_py())))
                if len(sr_items) >= srec_train_max:
                    break
            if len(sr_items) >= srec_train_max:
                break
        if len(sr_items) >= srec_train_max:
            break

    def write_batches(prefix, items):
        batches = [(out_root, f"{prefix}-{i // 50:03d}", items[i:i + 50]) for i in range(0, len(items), 50)]
        done = 0
        with ProcessPoolExecutor(workers) as pool:
            for n in pool.map(_prep_docs_chunk, batches):
                done += n
        print(f"[{prefix}] built {done} unread docs across {len(batches)} chunks", flush=True)

    if fat_items:
        write_batches("rc1fat", fat_items)
    if sr_items:
        write_batches("rc1srtr", sr_items)
    return len(fat_items), len(sr_items)


def write_preregistration(out_root):
    """Freeze SHA-256 hash of every manifest and spec BEFORE inference starts."""
    hashes = {}
    for p in sorted(out_root.glob("*/manifest.json")):
        hashes[p.parent.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    spec_p = out_root / "rc1_folder_spec.json"
    if spec_p.exists():
        hashes["rc1_folder_spec.json"] = hashlib.sha256(spec_p.read_bytes()).hexdigest()
    reg = dict(
        policy_version=policy.POLICY_VERSION,
        frozen_before_inference=True,
        matching_tolerances={"money_paisa": "0.01", "id_o_zero_distinct": True, "exact_case_insensitive": True},
        failure_rules={"any_field_review_marks_doc_reviewed": True, "unsafe_release_counted_even_if_other_field_reviewed": True},
        chunks=len([k for k in hashes if k != "rc1_folder_spec.json"]),
        manifest_hashes=hashes,
        bundle_sha256=hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
    )
    (out_root / "rc1_preregistration.json").write_text(json.dumps(reg, indent=2))
    print(f"FROZEN PRE-REGISTRATION SHA-256: {reg['bundle_sha256']} ({reg['chunks']} chunks)", flush=True)
    return reg


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--old-corpus", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--stress-chunks", type=int, default=12)
    p.add_argument("--fatura-test-max", type=int, default=600)
    p.add_argument("--srec-train-max", type=int, default=1000)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    build_folder_suite(a.out)
    build_fresh_stress(a.out, chunks=a.stress_chunks, workers=a.workers)
    build_unread_public(a.data, a.old_corpus, a.out, fatura_test_max=a.fatura_test_max, srec_train_max=a.srec_train_max, workers=a.workers)
    write_preregistration(a.out)


if __name__ == "__main__":
    main()
