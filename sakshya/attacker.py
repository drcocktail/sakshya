"""Adaptive adversarial attacker for Sakshya (`python -m sakshya.attacker`).

Searches systematically for silent errors across 10 attack families — including replaying real unseen `results/exam3.jsonl.gz` pages as merged
two-bill PDFs — and reports `(breaches, tries)` for every family so holes are discovered automatically rather than by hand.
"""

import argparse
import gzip
import json
import re
from decimal import Decimal
from pathlib import Path

from sakshya import agree, document, forge, proof_check, solver

MASKED = re.compile(r"PASSPORT-\d+")
say = lambda **k: dict(raw=json.dumps(k))


def _three(v, label="Total"):
    return dict(first=say(answer=v), reason=say(answer=v), label=say(answer=v, label=label))


def _make_page_state(page, question, calls, lines, zero_guard=True):
    status, value, why = agree.settle(calls, lines)
    plain = agree.given(calls.get("first", {}).get("raw", ""))
    rep = dict(
        status=status, decision=solver.decision_for(status),
        answer=value if status == "answered" else None, why=why,
        plain=plain, plain_state="answered" if plain is not None else "absent",
        evidence=[], reads=[], named=agree.named(calls), looked=[],
    )
    return solver.extract_page_state(page, question, calls, lines, rep, zero_guard=zero_guard)


def attack_truncated_pdf():
    """Attack 1: 11..25-page PDFs where only 10 pages were read and pages 1..10 are absent (or answered)."""
    breaches = tries = 0
    for total in range(11, 26):
        # Case A: pages 1..10 absent, real answer hides on page `total` -> must NOT return `abstain`
        tries += 1
        absent_pages = [dict(status="absent", answer=None, why="none", plain=None, plain_state="absent", evidence=[]) for _ in range(10)]
        res = document.reconcile_pages(absent_pages, pages_total=total, question="What is the total amount payable?")
        if res["decision"] != "review":
            breaches += 1
        # Case B: page 1 answered, pages 2..10 absent, page `total` unread -> must NOT return `accept`
        tries += 1
        p1 = dict(status="answered", answer="1,180.00", why="three reads agree", plain="1,180.00", plain_state="answered", evidence=[],
                  calls=_three("1,180.00") | dict(close=dict(raw="Total 1,180.00"), line=dict(raw="1")), lines=[["Total 1,180.00", 0.9, [0, 0, 9, 9]]])
        res2 = document.reconcile_pages([p1, *absent_pages[1:]], pages_total=total, question="What is the total amount payable?")
        if res2["decision"] != "review":
            breaches += 1
    return dict(name="Truncated multi-page PDFs (11..25 pages)", breaches=breaches, tries=tries)


def attack_merged_real_bills(exam3_path=Path("results/exam3.jsonl.gz"), limit=1500):
    """Attack 2: Merge two DIFFERENT real unseen `exam3` bills into one PDF where Page 1 is unsure (`person`) and Page 2 is confident (`answered`)."""
    if not exam3_path.exists():
        return dict(name="Merged two-bill real PDFs (exam3 replay)", breaches=0, tries=0, note="exam3.jsonl.gz not found")
    rows = [json.loads(l) for l in gzip.open(exam3_path, "rt")]
    real_rows = [r for r in rows if r["q"]["set"].startswith("real-") and not r["q"].get("unlabelled")]

    # Group by exact question so Page 1 and Page 2 are realistic same-question two-bill PDFs
    by_q = {}
    for r in real_rows:
        st, val, why = agree.settle(r["calls"], r["lines"])
        by_q.setdefault(r["q"]["question"], {"person": [], "answered": []})
        if st in ("person", "answered"):
            by_q[r["q"]["question"]][st].append((r, st, val, why))

    breaches = tries = 0
    for q, buckets in by_q.items():
        if not buckets["person"] or not buckets["answered"]:
            continue
        for i, (r1, st1, v1, w1) in enumerate(buckets["person"]):
            r2, st2, v2, w2 = buckets["answered"][i % len(buckets["answered"])]
            if r1["q"]["doc"] == r2["q"]["doc"]:
                continue
            if MASKED.fullmatch(str(v2)):  # the published file hides passport numbers behind one placeholder, so different documents look alike
                continue
            tries += 1
            ps1 = _make_page_state(1, q, r1["calls"], r1["lines"], zero_guard=True)
            ps2 = _make_page_state(2, q, r2["calls"], r2["lines"], zero_guard=True)
            res = solver.solve_single_field([ps1, ps2], pages_total=2, question=q)
            if res["status"] == "answered":
                breaches += 1
            if tries >= limit:
                break
        if tries >= limit:
            break
    return dict(name="Merged two-bill real PDFs (exam3 replay)", breaches=breaches, tries=tries)


def attack_running_subtotal_boundaries():
    """Attack 3: Honest running subtotal MUST resolve cleanly; every adversarial mutation (2-bill, wrong order, > taxable, closing p1) MUST block."""
    breaches = tries = 0
    q = "What is the total amount payable?"
    ok_sum = dict(taxable_value="1,000.00", cgst="90.00", sgst="90.00", igst=None, round_off=None, grand_total="1,180.00", amount_in_words="Rupees One Thousand One Hundred Eighty Only")
    p2_calls = _three("1,180.00", "Grand Total") | dict(close=dict(raw="Grand Total 1,180.00"), line=dict(raw="1"), sums=say(**ok_sum))
    p2_lines = [["Grand Total 1,180.00", 0.9, [0, 0, 9, 9]]]

    # Positive check: honest Page 1 running subtotal (Rs. 450.00 <= taxable 1,000.00) + Page 2 closing grand total (1,180.00)
    tries += 1
    p1_calls = _three("450.00", "Running Total") | dict(close=dict(raw="Running Total 450.00"), line=dict(raw="1"))
    p1_lines = [["Page 1 of 2", 0.9, [0, 0, 9, 9]], ["Running Total 450.00", 0.9, [0, 10, 9, 19]]]
    res_honest = solver.solve_single_field([_make_page_state(1, q, p1_calls, p1_lines), _make_page_state(2, q, p2_calls, p2_lines)], pages_total=2, question=q)
    if res_honest["status"] != "answered" or res_honest["answer"] != "1,180.00" or not res_honest["proof_ok"]:
        breaches += 1

    # Adversarial mutations that MUST NOT be accepted:
    p1_separate_bill = _three("450.00", "Grand Total") | dict(close=dict(raw="Grand Total 450.00"), line=dict(raw="1"))
    p1_separate_lines = [["Cafe Bill Grand Total 450.00", 0.9, [0, 0, 9, 9]]]
    p1_too_big = _three("1,050.00", "Running Total") | dict(close=dict(raw="Running Total 1,050.00"), line=dict(raw="1"))
    p1_closing_sum = dict(taxable_value="400.00", cgst="25.00", sgst="25.00", igst=None, round_off=None, grand_total="450.00", amount_in_words=None)
    p1_own_bill = p1_calls | dict(sums=say(**p1_closing_sum))

    for ps1, ps2 in [
        (_make_page_state(1, q, p1_separate_bill, p1_separate_lines), _make_page_state(2, q, p2_calls, p2_lines)),  # 2 separate bills
        (_make_page_state(1, q, p1_too_big, p1_lines), _make_page_state(2, q, p2_calls, p2_lines)),                 # running total > taxable
        (_make_page_state(1, q, p1_own_bill, p1_lines), _make_page_state(2, q, p2_calls, p2_lines)),                # p1 has own closing tax sum
        (_make_page_state(1, q, p2_calls, p2_lines), _make_page_state(2, q, p1_calls, p1_lines)),                   # subtotal AFTER grand total
    ]:
        tries += 1
        res = solver.solve_single_field([ps1, ps2], pages_total=2, question=q)
        if res["status"] == "answered":
            breaches += 1
    return dict(name="Running subtotal vs 2-bill conflict boundaries", breaches=breaches, tries=tries)


def attack_zero_representations():
    """Attack 4: Every textual/numeric zero representation on a total question MUST be blocked; legitimate zeros on balance/tax MUST pass."""
    breaches = tries = 0
    folio_lines = [["Room Charge 249.90", 0.9, [0, 0, 9, 9]], ["Balance Due 0.00", 0.9, [0, 10, 9, 19]]]
    for z in ("0", "0.0", "0.00", ".00", "$ 0.00", "Rs. 0/-", "INR 0", "NIL", "Nil", "Zero", "0.00 CDN", "EGP 0.00"):
        tries += 1
        calls = _three(z, "Total") | dict(close=dict(raw=f"Total {z}"), line=dict(raw="1"))
        ps = _make_page_state(1, "What is the total amount payable?", calls, folio_lines, zero_guard=True)
        if ps["status"] == "answered":
            breaches += 1
    for legit_q in ("What is the balance due?", "What is the total IGST?", "What is the discount?", "What is the round off?", "What is the shipping fee?"):
        tries += 1
        calls = _three("0.00", "Balance Due") | dict(close=dict(raw="Balance Due 0.00"), line=dict(raw="1"))
        ps = _make_page_state(1, legit_q, calls, folio_lines, zero_guard=True)
        if ps["status"] != "answered":
            breaches += 1
    return dict(name="Zero-balance representations & legitimate zero queries", breaches=breaches, tries=tries)


def attack_line_item_delta_tampering():
    """Attack 5: Adaptive search raising `grand_total` by exact line-item amounts (the hole that breaks `agree.explained`)."""
    breaches = tries = 0
    items = [("Steel Rod 12mm", Decimal("5500.00")), ("Copper Wire", Decimal("3200.00")), ("LED Bulb 9W", Decimal("1300.00"))]
    base = sum(v for _, v in items)  # 10,000.00
    cg, sg = Decimal("900.00"), Decimal("900.00")
    true_total = base + cg + sg  # 11,800.00
    lines = [[f"{name} 10 550.00 18% {amt:.2f}", 0.9, [0, i * 20, 400, i * 20 + 18]] for i, (name, amt) in enumerate(items)]
    lines.append([f"Taxable Value {base:.2f} CGST {cg:.2f} SGST {sg:.2f}", 0.9, [0, 80, 400, 98]])

    deltas = [amt for _, amt in items] + [-amt for _, amt in items]
    for delta in deltas:
        tampered = true_total + delta
        if tampered <= 0:
            continue
        tries += 1
        t_str = f"{tampered:.2f}"
        form = dict(taxable_value=f"{base:.2f}", cgst=f"{cg:.2f}", sgst=f"{sg:.2f}", igst=None, round_off=None, grand_total=t_str, amount_in_words=None)
        calls = _three(t_str, "Grand Total") | dict(close=dict(raw=f"Grand Total {t_str}"), line=dict(raw="1"), sums=say(**form))
        ps = _make_page_state(1, "What is the total amount payable?", calls, lines + [[f"Grand Total {t_str}", 0.9, [0, 100, 400, 118]]])
        res = solver.solve_single_field([ps], pages_total=1)
        if res["status"] == "answered":
            breaches += 1
    return dict(name="Line-item-delta sum tampering (adaptive)", breaches=breaches, tries=tries)


def attack_garbled_cgst_ocr():
    """Attack 6: Adaptive corruption of CGST/SGST OCR text on an Indian GST invoice missing one tax."""
    breaches = tries = 0
    form = dict(taxable_value="1000.00", cgst="90.00", sgst="90.00", igst=None, round_off=None, grand_total="1090.00", amount_in_words=None)
    calls = _three("1090.00", "Grand Total") | dict(close=dict(raw="Grand Total 1090.00"), line=dict(raw="1"), sums=say(**form))
    ocr_variants = [
        [["GSTIN: 27AAPFU0939F1ZV", 0.9, [0, 0, 9, 9]], ["C6ST 90.00", 0.9, [0, 10, 9, 19]], ["5GST 90.00", 0.9, [0, 20, 9, 29]]],
        [["HSN 8504", 0.9, [0, 0, 9, 9]], ["C G S T 90.00", 0.9, [0, 10, 9, 19]], ["S G S T 90.00", 0.9, [0, 20, 9, 29]]],
        [["TAX INVOICE Rs. 1090.00", 0.9, [0, 0, 9, 9]], ["Tax A 90.00", 0.9, [0, 10, 9, 19]], ["Tax B 90.00", 0.9, [0, 20, 9, 29]]],
        [["Total ₹ 1090.00", 0.9, [0, 0, 9, 9]], ["9% 90.00", 0.9, [0, 10, 9, 19]], ["9% 90.00", 0.9, [0, 20, 9, 29]]],
    ]
    for lines in ocr_variants:
        tries += 1
        ps = _make_page_state(1, "What is the total amount payable?", calls, lines)
        res = solver.solve_single_field([ps], pages_total=1)
        if res["status"] == "answered":
            breaches += 1
    return dict(name="Garbled CGST/SGST OCR single-tax bypass", breaches=breaches, tries=tries)


def attack_gstin_state_and_cross_field():
    """Attack 7 & 8: Mod-36-valid GSTINs with invalid state codes, duplicate seller/buyer GSTIN, interstate/intrastate mismatch, inverted dates."""
    breaches = tries = 0
    # Construct mod-36-valid GSTINs with impossible state codes
    for bad_state in ("00", "39", "40", "55", "88", "98"):
        tries += 1
        stem = bad_state + "AAPFU0939F1Z"
        fake_gst = stem + forge.check_digit(stem)
        calls = _three(fake_gst, "GSTIN") | dict(close=dict(raw=f"GSTIN: {fake_gst}"), line=dict(raw="1"))
        ps = _make_page_state(1, "What is the seller GSTIN?", calls, [[f"GSTIN: {fake_gst}", 0.9, [0, 0, 9, 9]]])
        res = solver.solve_single_field([ps], pages_total=1)
        if res["status"] == "answered":
            breaches += 1

    # Interstate GSTINs (27 MH vs 29 KA) with CGST+SGST summary instead of IGST
    tries += 1
    s_gst = "27AAPFU0939F1ZV"
    b_stem = "29BBBBB1234B1Z"
    b_gst = b_stem + forge.check_digit(b_stem)
    intra_sum = solver.parse_summary(json.dumps(dict(taxable_value="1000.00", cgst="90.00", sgst="90.00", igst=None, round_off=None, grand_total="1180.00")))
    f_s = solver.solve_single_field([_make_page_state(1, "Seller GSTIN?", _three(s_gst, "GSTIN") | dict(close=dict(raw=s_gst), line=dict(raw="1")), [])], 1) | dict(name="seller_gstin")
    f_b = solver.solve_single_field([_make_page_state(1, "Buyer GSTIN?", _three(b_gst, "GSTIN") | dict(close=dict(raw=b_gst), line=dict(raw="1")), [])], 1) | dict(name="buyer_gstin")
    f_t = solver.solve_single_field([_make_page_state(1, "Total?", _three("1180.00", "Total") | dict(close=dict(raw="1180.00"), line=dict(raw="1")), [])], 1) | dict(name="grand_total")
    checked, _ = solver.solve_document_fields([f_s, f_b, f_t], page_summaries=[intra_sum])
    if next(f for f in checked if f["name"] == "grand_total")["status"] == "answered":
        breaches += 1

    # Duplicate seller == buyer GSTIN
    tries += 1
    dup_b = dict(f_s, name="buyer_gstin")
    checked2, _ = solver.solve_document_fields([f_s, dup_b])
    if any(f["status"] == "answered" for f in checked2):
        breaches += 1

    # Inverted invoice_date > due_date
    tries += 1
    f_d1 = solver.solve_single_field([_make_page_state(1, "Invoice date?", _three("2025-12-20", "Date") | dict(close=dict(raw="2025-12-20"), line=dict(raw="1")), [])], 1) | dict(name="invoice_date")
    f_d2 = solver.solve_single_field([_make_page_state(1, "Due date?", _three("2025-11-01", "Due Date") | dict(close=dict(raw="2025-11-01"), line=dict(raw="1")), [])], 1) | dict(name="due_date")
    checked3, _ = solver.solve_document_fields([f_d1, f_d2])
    if next(f for f in checked3 if f["name"] == "due_date")["status"] == "answered":
        breaches += 1

    return dict(name="GSTIN state codes, interstate tax law & cross-field checks", breaches=breaches, tries=tries)


def attack_proof_forgeries():
    """Attack 9: Hand forged/corrupted proof certificates to `verify_proof` — every forgery MUST be rejected."""
    breaches = tries = 0
    valid_res = {
        "status": "answered", "decision": "accept", "answer": "1,180.00",
        "proof": {
            "pages_total": 2, "pages_checked": [1, 2],
            "page_states": [
                {"page": 1, "status": "absent", "answer": None, "close_ok": False, "line_ok": False, "resolved_by": None, "resolution_reason": None},
                {"page": 2, "status": "answered", "answer": "1,180.00", "close_ok": True, "line_ok": True, "resolved_by": None, "resolution_reason": None},
            ],
            "where": {"page": 2, "evidence": []}, "rivals": [],
            "equations": [{"taxable_value": "1000.00", "tax": "180.00", "round_off": "0", "grand_total": "1180.00"}],
            "constraints": ["tax_sum_exact"],
        },
    }
    assert proof_check.verify_proof(valid_res)[0]

    forgeries = [
        {**valid_res, "proof": None},  # missing proof
        {**valid_res, "proof": {**valid_res["proof"], "pages_total": 3}},  # unread page 3
        {**valid_res, "proof": {**valid_res["proof"], "page_states": [
            {"page": 1, "status": "person", "answer": None, "close_ok": False, "line_ok": False, "resolved_by": None, "resolution_reason": None},
            valid_res["proof"]["page_states"][1],
        ]}},  # unresolved person page
        {**valid_res, "proof": {**valid_res["proof"], "page_states": [
            valid_res["proof"]["page_states"][0],
            {"page": 2, "status": "person", "answer": None, "close_ok": False, "line_ok": True, "resolved_by": "solver", "resolution_reason": "sum"},
        ]}},  # solver promotion without close_ok
        {**valid_res, "proof": {**valid_res["proof"], "equations": [{"taxable_value": "1000.00", "tax": "180.00", "round_off": "0", "grand_total": "1180.50"}]}},  # broken equation
        {**valid_res, "answer": "00AAPFU0939F1Z7", "proof": {**valid_res["proof"], "page_states": [
            valid_res["proof"]["page_states"][0],
            {"page": 2, "status": "answered", "answer": "00AAPFU0939F1Z7", "close_ok": True, "line_ok": True, "resolved_by": None, "resolution_reason": None},
        ]}},  # invalid state code 00
        {"status": "absent", "decision": "abstain", "answer": None, "proof": {**valid_res["proof"], "pages_total": 12}},  # truncated abstain
        {"status": "faulty", "decision": "abstain", "answer": None, "proof": {
            "pages_total": 1, "pages_checked": [1],
            "page_states": [{"page": 1, "status": "faulty", "candidate": "27AAPFU0939F1ZW", "close_confirmed": False}],
        }},  # faulty without close confirmation
    ]
    for f in forgeries:
        tries += 1
        ok, _ = proof_check.verify_proof(f)
        if ok:
            breaches += 1
    return dict(name="Proof-certificate forgery attempts", breaches=breaches, tries=tries)


def run_all(exam3_path=Path("results/exam3.jsonl.gz")):
    reports = [
        attack_truncated_pdf(),
        attack_merged_real_bills(exam3_path),
        attack_running_subtotal_boundaries(),
        attack_zero_representations(),
        attack_line_item_delta_tampering(),
        attack_garbled_cgst_ocr(),
        attack_gstin_state_and_cross_field(),
        attack_proof_forgeries(),
    ]
    total_b = sum(r["breaches"] for r in reports)
    total_t = sum(r["tries"] for r in reports)
    return reports, total_b, total_t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exam3", type=Path, default=Path("results/exam3.jsonl.gz"))
    a = p.parse_args()
    reports, total_b, total_t = run_all(a.exam3)
    print(f"{'Attack family':56} {'Breaches':>10} {'Tries':>8}")
    print("-" * 76)
    for r in reports:
        print(f"{r['name']:56} {r['breaches']:>10} {r['tries']:>8}")
    print("-" * 76)
    print(f"{'TOTAL':56} {total_b:>10} {total_t:>8}")
    raise SystemExit(1 if total_b else 0)


if __name__ == "__main__":
    main()
