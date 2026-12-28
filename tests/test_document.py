import asyncio
import json

from PIL import Image

from sakshya import agree, document
from sakshya.trial import CLOSE

say = lambda **k: dict(raw=json.dumps(k))


def _page_report(question, seen):
    calls, lines = seen["calls"], seen["ocr"]
    status, value, why = agree.settle(calls, lines)
    plain = agree.given(calls["first"]["raw"])
    boxes = [line for _, line in agree.spots(lines, value)][:3] if status == "answered" and value is not None else []
    return dict(status=status, decision=document.decision_for(status), answer=value if status == "answered" else None,
                why=why, looked=[], plain=plain, plain_state="answered" if plain is not None else "absent",
                reads=[], named=agree.named(calls), evidence=boxes)


def test_multipage_finds_answer_on_page_three_and_never_falsely_abstains():
    p1 = dict(status="absent", answer=None, why="three reads all say the page does not show it", plain=None, plain_state="absent", evidence=[])
    p2 = dict(status="absent", answer=None, why="three reads all say the page does not show it", plain=None, plain_state="absent", evidence=[])
    p3 = dict(status="answered", answer="Rs. 1,18,000.00", why="three reads agree, and a close look shows the same characters",
              plain="Rs. 1,18,000.00", plain_state="answered", evidence=[[10, 20, 200, 40]])
    got = document.reconcile_pages([p1, p2, p3])
    assert (got["status"], got["decision"], got["answer"], got["page"], got["pages_checked"]) == ("answered", "accept", "Rs. 1,18,000.00", 3, 3)
    assert got["evidence"] == [[10, 20, 200, 40]]
    # Absent only when EVERY page confirms absent
    all_absent = document.reconcile_pages([p1, p2])
    assert (all_absent["status"], all_absent["decision"], all_absent["pages_checked"]) == ("absent", "abstain", 2)


def test_multipage_contradiction_or_hard_warning_escalates_to_review():
    a = dict(status="answered", answer="1,180.00", why="three reads agree", plain="1,180.00", plain_state="answered", evidence=[])
    b = dict(status="answered", answer="1,780.00", why="three reads agree", plain="1,780.00", plain_state="answered", evidence=[])
    conflict = document.reconcile_pages([a, b])
    assert (conflict["status"], conflict["decision"], conflict["answer"]) == ("person", "review", None)
    assert "pages 1 and 2" in conflict["why"]

    warn = dict(status="person", answer=None, why="the amounts on the page do not add up", plain="1,180.00", plain_state="answered", evidence=[])
    blocked = document.reconcile_pages([a, warn])
    assert (blocked["status"], blocked["decision"]) == ("person", "review")

    faulty = dict(
        status="faulty", answer=None, why="the check digit shows this GSTIN is impossible, confirmed on a close look",
        plain="27AAPFU0939F1ZW", plain_state="answered", evidence=[],
        calls={
            "first": say(answer="27AAPFU0939F1ZW"), "reason": say(answer="27AAPFU0939F1ZW"),
            "label": say(answer="27AAPFU0939F1ZW", label="GSTIN"), "close": dict(raw="GSTIN: 27AAPFU0939F1ZW"), "line": dict(raw="1"),
        },
        lines=[["GSTIN: 27AAPFU0939F1ZW", 0.9, [0, 0, 9, 9]]],
    )
    got_f = document.reconcile_pages([a, faulty])
    assert (got_f["status"], got_f["decision"], got_f["page"], got_f["proof_ok"]) == ("faulty", "abstain", 2, True)


def test_extract_pages_across_two_pages_and_cross_checks():
    # Tint pages subtly so even zoomed line crops identify which page they came from
    img1 = Image.new("RGB", (400, 200), (255, 250, 250))
    img2 = Image.new("RGB", (400, 200), (250, 250, 255))
    lines1 = [["Invoice No.: INV-7788", 0.95, [10, 10, 220, 30]], ["Seller GSTIN: 27AAPFU0939F1ZV", 0.95, [10, 40, 300, 60]]]
    lines2 = [["Grand Total: 1,180.00", 0.95, [10, 10, 220, 30]], ["Taxable: 1,000.00 CGST: 90.00 SGST: 90.00", 0.95, [10, 40, 360, 60]]]
    prepared = [(img1, lines1, {}), (img2, lines2, {})]

    async def ask(images, prompt, limit):
        is_p1 = images[0].getpixel((0, 0))[0] > images[0].getpixel((0, 0))[2]
        if prompt == CLOSE:
            return dict(raw="Invoice No.: INV-7788 | Seller GSTIN: 27AAPFU0939F1ZV" if is_p1 else "Grand Total: 1,180.00")
        if "What kind of line" in prompt:
            return say(line=1)
        if "taxable_value" in prompt:
            return say(taxable_value="1,000.00", cgst="90.00", sgst="90.00", igst=None, round_off=None, grand_total="1,180.00", amount_in_words=None)
        if "invoice number" in prompt.lower():
            return say(answer="INV-7788" if is_p1 else None, label="Invoice No." if is_p1 else None)
        if "seller" in prompt.lower():
            return say(answer="27AAPFU0939F1ZV" if is_p1 else None, label="Seller GSTIN" if is_p1 else None)
        if "total" in prompt.lower():
            return say(answer="1,180.00" if not is_p1 else None, label="Grand Total" if not is_p1 else None)
        return say(answer=None, label=None)

    fields = [
        {"name": "invoice_number", "question": "What is the invoice number?"},
        {"name": "seller_gstin", "question": "What is the GSTIN of the seller (supplier)?"},
        {"name": "grand_total", "question": "What is the total amount payable?"},
    ]
    res = asyncio.run(document.extract_pages(prepared, fields, ask, _page_report))
    assert (res["status"], res["decision"], res["pages_checked"]) == ("answered", "accept", 2)
    by_name = {f["name"]: f for f in res["fields"]}
    assert (by_name["invoice_number"]["answer"], by_name["invoice_number"]["page"]) == ("INV-7788", 1)
    assert (by_name["seller_gstin"]["answer"], by_name["seller_gstin"]["page"]) == ("27AAPFU0939F1ZV", 1)
    assert (by_name["grand_total"]["answer"], by_name["grand_total"]["page"]) == ("1,180.00", 2)


def test_cross_check_catches_duplicate_gstin_and_impossible_subtotal():
    def proved(name, val):
        rep = dict(status="answered", answer=val, why="ok", plain=val, plain_state="answered", evidence=[],
                   calls={"first": say(answer=val), "reason": say(answer=val), "label": say(answer=val, label=name),
                          "close": dict(raw=val), "line": dict(raw="1")}, lines=[])
        return document.reconcile_pages([rep], pages_total=1) | dict(name=name)

    fields = [
        proved("seller_gstin", "27AAPFU0939F1ZV"),
        proved("buyer_gstin", "27AAPFU0939F1ZV"),
        proved("taxable_value", "1,000.00"),
        proved("grand_total", "800.00"),
    ]
    checked, notes = document.cross_check(fields)
    assert len(notes) == 2
    by_name = {f["name"]: f for f in checked}
    assert by_name["seller_gstin"]["decision"] == by_name["buyer_gstin"]["decision"] == "review"
    assert by_name["grand_total"]["decision"] == "review"
    assert by_name["taxable_value"]["decision"] == "accept"
    summary = document.summarize_document(checked, notes)
    assert summary["decision"] == "review" and set(summary["review_fields"]) == {"seller_gstin", "buyer_gstin", "grand_total"}


def test_zero_balance_guard_escalates_zero_on_non_zero_bill():
    rep = dict(status="answered", answer="$ 0.00", why="three reads agree", plain="$ 0.00", plain_state="answered", evidence=[])
    folio_lines = [["Room Charge 249.90", 0.9, [0, 0, 100, 20]], ["Balance Due $ 0.00", 0.9, [0, 20, 100, 40]]]
    guarded = document.apply_zero_guard(rep, folio_lines, question="What is the total amount payable?")
    assert (guarded["status"], guarded["decision"], guarded["answer"]) == ("person", "review", None)
    # Legitimate zero queries (balance due, IGST) are NEVER blocked
    legit = document.apply_zero_guard(rep, folio_lines, question="What is the balance due?")
    assert (legit["status"], legit["decision"], legit["answer"]) == ("answered", "accept", "$ 0.00")
    # A genuinely zero bill (no amounts >= 1) is NOT blocked
    zero_lines = [["Free sample 0.00", 0.9, [0, 0, 100, 20]]]
    ok = document.apply_zero_guard(rep, zero_lines, question="What is the total amount payable?")
    assert (ok["status"], ok["decision"], ok["answer"]) == ("answered", "accept", "$ 0.00")
    # Normal non-zero total is untouched
    normal = dict(rep, answer="249.90")
    ok2 = document.apply_zero_guard(normal, folio_lines, question="What is the total amount payable?")
    assert (ok2["status"], ok2["decision"], ok2["answer"]) == ("answered", "accept", "249.90")


def test_multipage_eval_generator_produces_valid_manifest(tmp_path):
    from sakshya import multipage_eval

    docs = multipage_eval.generate(tmp_path, seed="test-seed")
    assert len(docs) == 45
    assert sum(len(d["images"]) for d in docs) == 75
    assert all((tmp_path / "pages" / name).is_file() for d in docs for name in d["images"])


def test_saved_multipage_eval_reproduces_zero_silent_errors(capsys):
    from pathlib import Path
    from sakshya import multipage_eval

    saved = Path("results/multipage-eval.jsonl.gz")
    if not saved.exists():
        return
    multipage_eval.score(saved)
    out = capsys.readouterr().out
    assert "page-2 totals found: 19/20" in out
    assert "wrong= 0  false_abstain= 0" in out


def test_adaptive_attacker_finds_zero_breaches():
    from sakshya import attacker

    reports, total_b, total_t = attacker.run_all()
    assert total_t >= 70
    assert total_b == 0, reports


def test_solver_handles_negative_currency_round_off_and_unanimous_state_prefix():
    from decimal import Decimal
    from sakshya import solver

    # Negative round_off after currency prefix must parse to -0.30 and close cleanly
    raw = json.dumps({
        "taxable_value": "Rs. 186644.46",
        "cgst": "Rs. 20152.92",
        "sgst": "Rs. 20152.92",
        "igst": None,
        "round_off": "Rs. -0.30",
        "grand_total": "Rs. 226950.00",
        "amount_in_words": "Rupees two lakh twenty six thousand nine hundred fifty Only",
    })
    s = solver.parse_summary(raw)
    assert s is not None and s["closes"] is True and s["round_off"] == Decimal("-0.30")

    # Even if buyer_gstin goes to review (14-char OCR glitch), unanimous 2-digit state prefix '24' vs seller '29' blocks CGST+SGST
    seller_calls = {"first": say(answer="29BJQXN7280D1Z8"), "reason": say(answer="29BJQXN7280D1Z8"), "label": say(answer="29BJQXN7280D1Z8", label="GSTIN"), "close": dict(raw="29BJQXN7280D1Z8"), "line": dict(raw="1")}
    buyer_calls = {"first": say(answer="24AQMG9770C1ZG"), "reason": say(answer="24AQMG9770C1ZG"), "label": say(answer="24AQMG9770C1ZG", label="GSTIN"), "close": dict(raw="24AQMGH9770C1ZG"), "line": dict(raw="1")}
    total_calls = {"first": say(answer="Rs. 226950.00"), "reason": say(answer="Rs. 226950.00"), "label": say(answer="Rs. 226950.00", label="Grand Total"), "close": dict(raw="Rs. 226950.00"), "line": dict(raw="1"), "sums": dict(raw=raw)}
    s_ps = solver.extract_page_state(1, "seller gstin", seller_calls, [], _page_report("seller gstin", dict(calls=seller_calls, ocr=[])))
    b_ps = solver.extract_page_state(1, "buyer gstin", buyer_calls, [], _page_report("buyer gstin", dict(calls=buyer_calls, ocr=[])))
    t_ps = solver.extract_page_state(1, "total", total_calls, [], _page_report("total", dict(calls=total_calls, ocr=[])))
    fields = [
        solver.solve_single_field([s_ps], 1) | dict(name="seller_gstin"),
        solver.solve_single_field([b_ps], 1) | dict(name="buyer_gstin"),
        solver.solve_single_field([t_ps], 1) | dict(name="grand_total"),
    ]
    checked, notes = solver.solve_document_fields(fields, page_summaries=[t_ps["summary"]])
    by_name = {f["name"]: f for f in checked}
    assert by_name["buyer_gstin"]["decision"] == "review"
    assert by_name["grand_total"]["decision"] == "review"
    assert any("different states" in n for n in notes)


def test_saved_dgx_live_redteam_reproduces_zero_silent_errors(capsys):
    from pathlib import Path
    from sakshya import live_attacker

    for name in ("results/dgx-redteam.jsonl.gz", "results/dgx-redteam-v2.jsonl.gz"):
        saved = Path(name)
        if not saved.exists():
            continue
        live_attacker.score(saved)
        out = capsys.readouterr().out
        for line in out.splitlines():
            parts = line.split()
            if len(parts) == 5 and parts[1] == "solver":
                assert int(parts[3]) == 0, f"Silent error on {name}: {line}"




def _page(n, status, answer=None, candidate=None, why="ok", rivals=(), only_unsure=False):
    return dict(page=n, status=status, decision="", answer=answer, candidate=candidate or answer, agreed_count=1, why=why, plain=answer, plain_state="answered",
                evidence=[], reads=[], named=None, looked=[], close_ok=True, line_ok=True, close_confirmed=False, is_subtotal_page=False, only_unsure=only_unsure,
                service_code=False, gstin_state_prefix=None, summary=None, rivals=[dict(value=v, source="reason", page=n) for v in rivals],
                resolved_by=None, resolution_reason=None)


def test_a_page_that_shows_no_other_value_does_not_block_a_clear_answer():
    from sakshya import solver

    clear = _page(1, "answered", "ORD-4417")
    solve = lambda other: solver.solve_single_field([clear, other], 2, "What is the order number?")
    quiet = solve(_page(2, "person", why="the reads disagree on whether the page shows it", only_unsure=True))
    assert (quiet["status"], quiet["answer"], quiet["proof_ok"]) == ("answered", "ORD-4417", True)
    assert quiet["proof"]["page_states"][1]["resolution_reason"] == "page_shows_no_other_value"
    assert solve(_page(2, "person", candidate="ORD-4417", why="the reads give different answers", only_unsure=True))["status"] == "answered"
    # Another value anywhere on that page, or a doubt about whether the page is true, still stops it.
    assert solve(_page(2, "person", candidate="ORD-4471", only_unsure=True))["status"] == "person"
    assert solve(_page(2, "person", candidate="ORD-4417", rivals=["ORD-4471"], only_unsure=True))["status"] == "person"
    assert solve(_page(2, "person", candidate="ORD-4417", why="the amounts on the page do not add up"))["status"] == "person"


def test_a_printed_service_code_needs_its_column():
    from sakshya import solver

    line = lambda *texts: [[x, 0.9, [0, 0, 9, 9]] for x in texts]
    assert solver.prints_service_code(line("HSN/SAC", "Room charges", "996311"))
    assert not solver.prints_service_code(line("Qty", "9963"))
    assert not solver.prints_service_code(line("HSN", "8471", "9,963.00"))


def test_an_unreadable_reply_is_not_a_blank_page():
    from sakshya import solver

    assert solver.reply_is_clear('{"answer": null}') and solver.reply_is_clear("No such number is printed.\n\nnull")
    assert not solver.reply_is_clear("{}") and not solver.reply_is_clear("") and not solver.reply_is_clear("The number may be ORD-4471.")


def test_pages_are_read_together_only_when_print_says_they_belong_together():
    from sakshya import solver, together

    line = lambda *texts: [[x, 0.9, [0, 0, 9, 9]] for x in texts]
    assert together.page_number(line("Order 5", "Page 2 of 3")) == (2, 3)
    assert together.page_number(line("Page 1 of 2", "Page 2 of 2")) is None
    assert together.one_document([(1, 2), (2, 2)]) and together.one_document([None, (2, 2)])
    assert not together.one_document([None, None]) and not together.one_document([(1, 1), (1, 1)]) and not together.one_document([(2, 2), (1, 2)])

    states = [_page(1, "answered", "03/03/20"), _page(2, "answered", "03/01/20")]
    own = lambda a, b: {"own 1": say(answer=a), "own 2": say(answer=b)}
    five = lambda v: {f"whole {i}": say(answer=v) for i in range(5)} | own("379098", "379098-1")
    solve = lambda states, calls, numbers=((1, 2), (2, 2)): solver.solve_single_field(
        states, 2, "What is the contract end date?", dict(cuts=["03/03/20", "03/01/20"], numbers=[*numbers], calls=calls))
    good = solve(states, five("03/03/20"))
    assert (good["status"], good["answer"], good["proof_ok"]) == ("answered", "03/03/20", True)
    # The later page needs both cut-out picks as well.
    assert solve(states, five("03/01/20"))["status"] == "person"
    assert solve(states, five("03/01/20") | {"pick": dict(raw="2"), "pick back": dict(raw="1")})["answer"] == "03/01/20"
    # One different read, no matching page numbers, a doubt about the sums, or two complete bills all go to a person.
    assert solve(states, five("03/03/20") | {"whole 3": say(answer="03/01/20")})["status"] == "person"
    assert solve(states, five("03/03/20"), numbers=((1, 1), (1, 1)))["status"] == "person"
    assert solve([states[0], _page(2, "person", why="the amounts on the page do not add up")], five("03/03/20"))["status"] == "person"
    assert solve(states, five("03/03/20") | own("379098", "379099"))["status"] == "person"
    assert solve(states, five("03/03/20") | own("379098", "3790981"))["status"] == "person"
    assert solve(states, five("03/03/20") | own(None, None))["status"] == "person"
    assert solve(states, five("03/03/20") | own("379098", None))["status"] == "answered"
    bills = [dict(s, summary=dict(closes=True, grand_total=n, taxable_value=n, tax=0, round_off=0, words=None)) for s, n in zip(states, (100, 200))]
    assert solve(bills, five("03/03/20"))["status"] == "person"


def test_a_forged_joint_read_fails_the_proof_check():
    from sakshya import proof_check, solver

    states = [_page(1, "answered", "A-100"), _page(2, "answered", "B-200")]
    reads = dict(cuts=[], numbers=[(1, 2), (2, 2)], calls={f"whole {i}": say(answer="A-100") for i in range(5)} | {"own 1": say(answer="A-100"), "own 2": say(answer=None)})
    out = solver.solve_single_field(states, 2, "What is the order number?", reads)
    assert proof_check.verify_proof(out)[0]
    out["proof"]["together"] = dict(reads, numbers=[(1, 1), (1, 1)])
    assert not proof_check.verify_proof(out)[0]


def test_the_dial_keeps_the_rules_answer_and_ranks_doubt():
    from sakshya import dial, solver

    risk = lambda states: dial.risk(dial.evidence(states, solver.solve_single_field(states, len(states), "What is the order number?"), len(states))[1])
    clear = [_page(1, "answered", "ORD-4417")]
    clash = [_page(1, "answered", "ORD-4417"), _page(2, "answered", "ORD-9000")]
    answer, features = dial.evidence(clear, solver.solve_single_field(clear, 1, "What is the order number?"), 1)
    assert answer == "ORD-4417" and len(features) == len(dial.NAMES)
    assert risk(clear) < 0.05 < risk(clash)
