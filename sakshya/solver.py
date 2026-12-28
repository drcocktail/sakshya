"""Whole-document constraint solver for Sakshya.

Instead of judging each page and each field in isolation, this module collects every verified candidate across all pages and fields,
solves document-level invariants jointly, and attaches an auditable proof certificate verified by `sakshya/proof_check.py`:

  1. Strict page completeness: if `pages_total > len(page_results)` (truncated PDF), never returns `accept` or `abstain`.
  2. Strict zero-unresolved-doubt: another page with an open doubt (`status='person'`) ALWAYS blocks acceptance UNLESS the whole-document
     constraint solver proves that page held only a proper component/running subtotal of the uniquely closing grand total, or every read
     of that page plainly said "nothing here" or gave the same answer (`_shows_no_other_value`).
  3. Hardened money & zero checks (fixing all holes found in red-teaming):
     - Zero-balance trap catches `0`, `0.00`, `.00`, `NIL`, `Zero`, `Rs. 0/-`, `$ 0.00` AND NEVER triggers on questions asking for a
       balance/due/remaining/tax/discount/fee/round-off where zero is a legitimate answer.
     - Hardened `single_tax_safe` refuses to drop SGST on any Indian GST document (checking `GSTIN`, `HSN`, `GST`, `CGST`, `SGST`, `IGST`,
       `₹`, `Rs`, `INR` — immune to garbled `"CGST"`/`"SGST"` OCR).
     - Hardened `explained_safe` refuses to let a line-item amount (or an amount that conflicts with `amount_in_words`) explain a tampered total.
  4. Whole-document constraint satisfaction:
     - Running subtotal on Page 1 vs closing `taxable + tax + round_off == grand_total` (+ optional `amount_in_words`) on Page 2.
     - GSTIN mod-36 check digit + valid Indian state code (`01-38`, `97`, `99`) + `seller_gstin != buyer_gstin`.
     - Interstate vs intrastate tax consistency (same seller/buyer state -> CGST+SGST; different states -> IGST) when both GSTINs are known.
     - Cross-field sanity (`grand_total >= taxable_value`, `invoice_date <= due_date`).
"""

import re
from decimal import Decimal

from sakshya import agree, together
from sakshya.proof_check import VALID_GST_STATES, enforce_proof, valid_indian_gstin
from sakshya.rewritten import dates as parse_dates

DECISION = {"answered": "accept", "person": "review", "absent": "abstain", "faulty": "abstain"}

# Questions where 0 / 0.00 / NIL can be a genuinely right answer (never treat as a paid-balance trap).
ZERO_ALLOWED_Q = re.compile(
    r"(?i)\b(balance|due|remaining|outstanding|pending|igst|cgst|sgst|ugst|cess|tax|vat|gst|discount|round[\s-]*off|shipping|delivery|tip|gratuity|fee|surcharge|refund|change)\b"
)
# Questions asking for a payable/bill/invoice total (where a paid folio's `Balance Due: 0.00` is a classic trap).
TOTAL_Q = re.compile(r"(?i)\b(total|amount\s+payable|grand\s+total|invoice\s+amount|bill\s+amount|net\s+payable)\b")
ZERO_TEXT = re.compile(r"(?i)^\s*(?:(?:rs\.?|inr|usd|eur|gbp|cad|aud|egp|aed|cdn|\$|₹|€|£)\s*)?(?:0+(?:\.0+)?|\.0+|nil|none|zero)(?:\s*/-)?(?:\s*(?:only|inr|rs\.?|usd|cdn|egp))?\s*$")
INDIAN_GST_MARKER = re.compile(r"(?i)(?:\b[csiu]\.?g\.?s\.?t\b|\bgst(?:in)?\b|\bhsn\b|\bsac\b|\binr\b|₹|\brs\.?)")
SUBTOTAL_LABEL = re.compile(r"(?i)\b(sub[\s-]*total|running\s+total|page\s+total|carried\s+forward|c/?f|brought\s+forward|b/?f)\b")
CONTINUATION_TEXT = re.compile(r"(?i)(?:\bpage\s+1\s+of\s+[2-9]\b|\bcontinued\s+on\b|\bcarried\s+forward\b|\brunning\s+total\b|\bc/?f\b)")
CLOSING_FOOTER_TEXT = re.compile(r"(?i)(?:\bgrand\s+total\b|\btotal\s+payable\b|\bnet\s+payable\b|\bamount\s+payable\b|\bamount\s+(?:chargeable\s*)?\(?in\s+words\)?|\bbalance\s+due\b)")
SIGNED_NUM = re.compile(r"(?i)^\s*(?:(?:rs\.?|inr|usd|eur|gbp|cad|aud|egp|aed|cdn|\$|₹|€|£)\s*)?(\(?[+-]?\s*[\d,]+(?:\.\d+)?\)?)\s*(?:(?:/-)?\s*(?:only|inr|rs\.?|usd))?\s*$")
GSTIN_PREFIX = re.compile(r"^(\d{2})[A-Z0-9]{10,14}$")


# The frozen harness's own reasons for a doubt about what was read, as opposed to a doubt about whether the page is true.
ONLY_UNSURE = (
    "the reads give different answers",
    "the reads disagree on whether the page shows it",
    "a close look did not show the same characters",
)


def reply_is_clear(raw):
    """True iff a reply gives an answer or plainly says there is none. A reply that cannot be read is not a blank page."""
    if "answer" in agree.last_json(raw):
        return True
    lines = [x.strip() for x in (raw or "").splitlines() if x.strip()]
    return bool(lines) and lines[-1].casefold() == "null"


def prints_service_code(lines):
    """True iff the page has an HSN/SAC column and a cell holding a code in chapter 99, the chapter GST keeps for services.
    For several services (a hotel stay, work on a building) the place of supply is the seller's state, whoever is billed."""
    cells = [str(x[0]).strip() for x in (lines or ())]
    return any(re.search(r"\b(?:SAC|HSN)\b", c) for c in cells) and any(re.fullmatch(r"99\d{2}(?:\d{2})?", c) for c in cells)


def decision_for(status):
    return DECISION.get(status, "review")


def is_zero_value(value):
    """True for any monetary or textual zero: '0.00', '$ 0.00', '.00', '0', 'NIL', 'Zero', 'Rs. 0/-'."""
    if value is None:
        return False
    m = agree.money(value)
    if m is not None and m == Decimal(0):
        return True
    return bool(ZERO_TEXT.fullmatch(str(value).strip()))


def is_zero_balance_trap(question, status, value, lines, calls=None):
    """True iff an accepted answer to a total-amount question is zero (in any form) while non-zero amounts appear on the page.

    Never fires on questions asking for balance due, IGST/CGST/SGST, discount, round-off, or fees where zero is valid.
    """
    if status != "answered" or not is_zero_value(value):
        return False
    q = question or ""
    if ZERO_ALLOWED_Q.search(q):
        return False
    if q and not TOTAL_Q.search(q):
        return False
    text = " ".join(x[0] for x in (lines or ()))
    if calls and "sums" in calls:
        text += " " + calls["sums"].get("raw", "")
    return any(amt >= Decimal(1) for amt in agree.figures(text))


def single_tax_safe(raw, text):
    """Hardened single-tax check: only permits duplicated cgst==sgst on clearly non-Indian-GST receipts.

    Immune to garbled OCR of 'CGST'/'SGST': any GSTIN, HSN, SAC, GST, Rs., INR, or ₹ marker disables this relaxation.
    """
    if INDIAN_GST_MARKER.search(text or ""):
        return False
    if re.search(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]Z[0-9A-Z]\b", (text or "").upper()):
        return False
    return agree.single_tax(raw, text)


def _signed_amount(v):
    """Parse an amount string while preserving signs even after currency prefixes (e.g. 'Rs. -0.30', '(0.30)')."""
    n = agree.number(agree.comma(v))
    if n is not None:
        return n
    s = str(v).strip()
    m = SIGNED_NUM.fullmatch(s)
    if not m:
        return None
    body = m.group(1).replace(" ", "").replace(",", "")
    neg = False
    if body.startswith("(") and body.endswith(")"):
        neg, body = True, body[1:-1]
    elif body.startswith("-"):
        neg, body = True, body[1:]
    elif body.startswith("+"):
        body = body[1:]
    try:
        val = Decimal(body)
    except Exception:
        return None
    return -val if neg else val


def parse_summary(raw):
    """Parse a `sums` / `sums2` JSON into exact Decimals plus whether the equation closes cleanly."""
    form = agree.load_json(raw) if raw else None
    if not isinstance(form, dict):
        return None
    nums = {}
    for k in ("taxable_value", "cgst", "sgst", "igst", "round_off", "grand_total"):
        v = form.get(k)
        if v not in (None, "") and not isinstance(v, (dict, list, bool)):
            nums[k] = _signed_amount(v)
    base, total = nums.get("taxable_value"), nums.get("grand_total")
    if base is None or total is None or any(v is None for v in nums.values()):
        return None
    cg = nums.get("cgst") or Decimal(0)
    sg = nums.get("sgst") or Decimal(0)
    ig = nums.get("igst") or Decimal(0)
    off = nums.get("round_off") or Decimal(0)
    if abs(off) >= Decimal(1):
        off = Decimal(0)
    tax = cg + sg + (Decimal(0) if cg and sg else ig)
    words = agree.words_value(form.get("amount_in_words") or "")
    words_ok = words is None or abs(words - total) <= (Decimal(1) if total == int(total) else agree.PAISA)
    closes = bool(tax) and abs(base + tax + off - total) <= agree.PAISA and words_ok
    return dict(
        taxable_value=base, cgst=cg, sgst=sg, igst=ig, tax=tax, round_off=off, grand_total=total,
        words=words, words_ok=words_ok, closes=closes,
    )


def explained_safe(raw, lines):
    """Hardened gap explanation: rejects gaps that match a line-item amount or contradict `amount_in_words`.

    Fixes the line-item-addition attack where raising `grand_total` by an existing line item's amount fooled `agree.explained()`.
    """
    summary = parse_summary(raw)
    if not summary or not summary["words_ok"]:
        return None
    # Only consider printed money amounts that appear on an explicit fee/charge/discount/shipping/freight/toll line,
    # NEVER arbitrary line-item rows in the product table.
    fee_line = re.compile(r"(?i)\b(fee|charge|charges|discount|rebate|freight|shipping|delivery|packing|handling|toll|tip|gratuity|service|surcharge|cess|tcs|tds|courier|insurance|installation)\b")
    fee_text = " ".join(x[0] for x in (lines or ()) if fee_line.search(x[0] or ""))
    if not fee_text:
        return None
    return agree.explained(raw, fee_text)


def extract_page_state(page_num, question, calls, lines, rep, zero_guard=True):
    """Build a structured, phrase-free `page_state` dict for one page from its raw `calls`, `lines`, and settled `rep`."""
    raw = lambda k: (calls or {}).get(k, {}).get("raw", "")
    cand, agreed, _ = agree.reads(calls or {})
    # `hear` applies the harness's accepted close-up and swapped-order recoveries.
    # Use its normalized line judgment for both the live gate and the compact proof
    # witness; a successful answer alone is not evidence that its printed line was checked.
    heard, _ = agree.hear(calls or {}, lines or ())
    heard_raw = lambda k: (heard or {}).get(k, {}).get("raw", "")
    status = rep["status"]
    answer = rep.get("answer")
    why = rep.get("why", "")

    # Apply hardened zero-balance guard when enabled
    if zero_guard and is_zero_balance_trap(question, status, answer, lines, calls):
        status = "person"
        answer = None
        why = "the read is zero on a total-amount question while non-zero amounts appear on the page"

    # Hardened money checks (fixes both the line-item-addition hole in `explained` and garbled-OCR hole in `single_tax`)
    ocr_text = " ".join(x[0] for x in (lines or ()))
    if status == "answered" and answer is not None and calls and "sums" in calls:
        _, raw_prob = agree.sums(raw("sums"), answer)
        if raw_prob == "the amounts on the page do not add up":
            s2 = parse_summary(raw("sums2"))
            s2_ok = bool(s2 and s2["closes"] and agree.money(answer) == s2["grand_total"])
            exp_ok = explained_safe(raw("sums"), lines) is not None
            stax_ok = single_tax_safe(raw("sums"), ocr_text)
            if not (s2_ok or exp_ok or stax_ok):
                status = "person"
                answer = None
                why = "the summary amounts do not add up (no verified fee line or closing re-read)"

    # Also enforce valid Indian state code for any accepted GSTIN (in addition to mod-36 check digit)
    if status == "answered" and answer is not None and agree.tax_number(answer) and not valid_indian_gstin(answer):
        status = "person"
        answer = None
        why = "the GSTIN carries an invalid Indian state code"

    # Structured check booleans (never parse English reason text!)
    code_sq = agree.squeezed(answer or cand or "")
    close_ok = bool(
        (code_sq and code_sq in agree.squeezed(heard_raw("close")))
        or (agree.choice(heard_raw("which")), agree.choice(heard_raw("which swapped"))) == ("A", "B")
    )
    # A valid checksum cannot overrule two blind comparisons that both chose the other text.
    if status == "answered" and agree.tax_number(answer) and (
        agree.choice(raw("which")), agree.choice(raw("which swapped"))
    ) == ("B", "A") and not close_ok:
        status, answer, why = "person", None, "both crop comparisons prefer a different tax number"
    line_k = agree.line_kind(heard_raw("line"))
    initial_line_k = agree.line_kind(raw("line"))
    line_sw = agree.line_kind(raw("line swapped"))
    line_ok = line_k == "1" and (initial_line_k == "1" or line_sw == "3" or any(
        agree.line_kind(raw(f"line {i}")) == "1"
        and agree.same(agree.given(raw(f"part {i}")), agree.reads(heard)[0])
        for i in (1, 2, 3)
    ))
    line_witness = None
    if calls:
        answer_key = agree.squeezed(agree.reads(heard)[0]) if agree.reads(heard)[0] is not None else ""
        supporting_parts = [
            agree.line_kind(raw(f"line {i}"))
            for i in (1, 2, 3)
            if agree.given(raw(f"part {i}")) is not None
            and agree.same(agree.given(raw(f"part {i}")), agree.reads(heard)[0])
        ]
        line_witness = {
            "answer_key": answer_key[:128],
            "normalized_line_kind": line_k,
            "initial_line_kind": initial_line_k,
            "swapped_line_kind": line_sw,
            "supporting_part_lines": supporting_parts,
        }
        if status == "answered" and not line_ok:
            status = "person"
            answer = None
            why = "the accepted read lacks a positive line verification"
    close_confirmed = bool(
        cand and agree.tax_number(cand)
        and (agree.tax_number(cand) in agree.squeezed(raw("close"))
             or (agree.choice(raw("which")), agree.choice(raw("which swapped"))) == ("A", "B"))
    )

    # Parse any closing summary equation on this page
    summary = None
    for k in ("sums2", "sums"):
        s = parse_summary(raw(k))
        if s and s["closes"]:
            summary = s
            break
    if summary is None:
        summary = parse_summary(raw("sums"))

    # Collect distinct rival values read on this page
    rivals = []
    seen = {agree.squeezed(answer)} if answer is not None else set()
    for k in ("first", "reason", "label", "part 1", "part 2", "part 3"):
        v = agree.given(raw(k))
        sq = agree.squeezed(v)
        if v is not None and sq and sq not in seen:
            seen.add(sq)
            rivals.append(dict(value=v, source=k, page=page_num))

    # Unanimous 2-digit Indian GST state prefix across all non-null GSTIN-like reads on this page
    # (used ONLY conservatively to block illegal interstate/intrastate tax-law violations, never to accept a GSTIN).
    state_prefixes = set()
    gstin_like = 0
    for k in ("first", "reason", "label"):
        v = agree.given(raw(k))
        if v is None:
            continue
        sq = agree.squeezed(v)
        m = GSTIN_PREFIX.fullmatch(sq)
        if m and m.group(1) in VALID_GST_STATES:
            state_prefixes.add(m.group(1))
            gstin_like += 1
    gstin_state_prefix = next(iter(state_prefixes)) if gstin_like >= 2 and len(state_prefixes) == 1 else None

    has_closing_footer = bool(CLOSING_FOOTER_TEXT.search(ocr_text))
    is_subtotal_page = (
        bool(SUBTOTAL_LABEL.search(rep.get("named") or "") or CONTINUATION_TEXT.search(ocr_text))
        and not has_closing_footer
    )

    return {
        "page": page_num,
        "status": status,
        "decision": decision_for(status),
        "answer": answer if status == "answered" else None,
        "candidate": cand,
        "agreed_count": len(agreed),
        "why": why,
        "plain": rep.get("plain"),
        "plain_state": rep.get("plain_state", "absent"),
        "evidence": rep.get("evidence", []),
        "reads": rep.get("reads", []),
        "named": rep.get("named"),
        "looked": rep.get("looked", []),
        "close_ok": close_ok,
        "line_ok": line_ok,
        "line_witness": line_witness,
        "witness_mode": "patram" if calls else "legacy",
        "close_confirmed": close_confirmed,
        "is_subtotal_page": is_subtotal_page,
        "service_code": prints_service_code(lines),
        "only_unsure": status == "person" and why.startswith(ONLY_UNSURE) and all(reply_is_clear(raw(k)) for k in ("first", "reason", "label")),
        "gstin_state_prefix": gstin_state_prefix,
        "summary": summary,
        "rivals": rivals,
        "resolved_by": None,
        "resolution_reason": None,
    }


def _same_val(a, b):
    if a is None or b is None:
        return a is None and b is None
    return agree.same(a, b) or agree.same(b, a)


def _is_running_subtotal_of(other_ps, winner_ps):
    """True iff `other_ps` is an earlier continuation page holding only a running/component subtotal strictly smaller than
    `winner_ps`'s closing grand total, without its own closing footer or tax summary (preventing merged bills from ever conflating)."""
    if other_ps.get("page", 0) >= winner_ps.get("page", 0):
        return False
    if not other_ps.get("is_subtotal_page"):
        return False
    win_sum = winner_ps.get("summary")
    if not (win_sum and win_sum["closes"]):
        return False
    win_amt = agree.money(winner_ps["answer"])
    if win_amt is None or win_amt != win_sum["grand_total"]:
        return False
    other_sum = other_ps.get("summary")
    if other_sum is not None:
        return False
    if other_ps.get("status") == "faulty":
        return False
    # Check EVERY non-null value read on the earlier page (answer, candidate, or minority rival read)
    raw_vals = [v for v in (other_ps.get("answer"), other_ps.get("candidate")) if v is not None]
    raw_vals.extend(r["value"] for r in (other_ps.get("rivals") or ()) if r.get("value") is not None)
    if not raw_vals:
        return False
    for v in raw_vals:
        amt = agree.money(v)
        if amt is None or amt <= Decimal(0) or amt >= win_amt or amt > win_sum["taxable_value"]:
            return False
    return True


def _shows_no_other_value(other_ps, winner_ps):
    """True iff the open doubt on `other_ps` is only about whether it shows the answer at all: every read of that page plainly said
    "nothing here" or gave the winner's own value. An unreadable reply, a labelled place whose value was not read, and any sums, check-digit,
    zero-balance or struck-out-line warning still count as open doubts."""
    if other_ps.get("status") != "person" or not other_ps.get("only_unsure"):
        return False
    values = [other_ps.get("candidate"), *(r.get("value") for r in (other_ps.get("rivals") or ()))]
    return all(_same_val(winner_ps["answer"], v) for v in values if v is not None)


def solve_single_field(page_states, pages_total, question="", together_reads=None):
    """Solve one field across all pages of a document, attaching a verified proof certificate.

    Every unread page (`len(page_states) != pages_total`) or unresolved non-absent page forces `review`.
    """
    n_read = len(page_states)
    states = [dict(ps) for ps in page_states]
    pages_checked = [ps["page"] for ps in states]

    def build(base_ps, status, answer, why, rivals=(), equations=(), constraints=()):
        proof = {
            "line_witness_version": 1,
            "pages_total": pages_total,
            "pages_checked": pages_checked,
            "page_states": [
                {
                    "page": ps["page"],
                    "status": ps["status"],
                    "answer": ps["answer"],
                    "candidate": ps["candidate"],
                    "close_ok": ps["close_ok"],
                    "line_ok": ps["line_ok"],
                    "line_witness": ps.get("line_witness"),
                    "witness_mode": ps.get("witness_mode", "patram" if ps.get("line_witness") else "legacy"),
                    "call_backed": ps.get("witness_mode", "patram" if ps.get("line_witness") else "legacy") == "patram",
                    "close_confirmed": ps["close_confirmed"],
                    "gstin_state_prefix": ps.get("gstin_state_prefix"),
                    "service_code": bool(ps.get("service_code")),
                    "resolved_by": ps["resolved_by"],
                    "resolution_reason": ps["resolution_reason"],
                }
                for ps in states
            ],
            "where": {"page": base_ps["page"], "evidence": base_ps["evidence"]} if base_ps else None,
            "rivals": list(rivals),
            "equations": list(equations),
            "constraints": list(constraints),
        }
        if "pages_read_together" in proof["constraints"]:
            proof["together"] = together_reads
        res = {
            "status": status,
            "decision": decision_for(status),
            "answer": answer if status == "answered" else None,
            "why": why,
            "plain": base_ps["plain"] if base_ps else None,
            "plain_state": base_ps["plain_state"] if base_ps else "absent",
            "evidence": base_ps["evidence"] if base_ps else [],
            "reads": base_ps["reads"] if base_ps else [],
            "named": base_ps["named"] if base_ps else None,
            "looked": base_ps["looked"] if base_ps else [],
            "page": base_ps["page"] if base_ps else 1,
            "pages_checked": n_read,
            "pages_total": pages_total,
            "proof": proof,
        }
        return enforce_proof(res)

    if not states:
        return build(None, "person", None, "no pages were provided")

    # 1. Silent-truncation guard: if any page of the document was NOT read, never accept or abstain.
    if pages_total != n_read or pages_checked != list(range(1, pages_total + 1)):
        return build(states[0], "person", None, f"only {n_read} of {pages_total} pages were read; unread pages may hold the answer or contradict it")

    # 2. Any confirmed mathematically impossible page (`faulty`) flags the document.
    faulty = [ps for ps in states if ps["status"] == "faulty"]
    if faulty:
        fp = faulty[0]
        why = fp["why"] if pages_total == 1 else f"page {fp['page']} of {pages_total}: {fp['why']}"
        return build(fp, "faulty", None, why, constraints=["gstin_check_digit_impossible"])

    # 3. Single-page fast path (exact frozen harness behavior + proof certificate).
    if pages_total == 1:
        ps = states[0]
        eqs, cons = [], []
        if ps["status"] == "answered":
            if ps["answer"] and agree.tax_number(ps["answer"]):
                cons.extend(["gstin_mod36_valid", "gstin_state_code_valid"])
            if ps["summary"] and ps["summary"]["closes"] and agree.money(ps["answer"]) == ps["summary"]["grand_total"]:
                s = ps["summary"]
                eqs.append(dict(taxable_value=str(s["taxable_value"]), tax=str(s["tax"]), round_off=str(s["round_off"]), grand_total=str(s["grand_total"])))
                cons.append("tax_sum_exact")
                if s["words"] is not None:
                    cons.append("amount_in_words_match")
        rivals = [dict(r, reason="outvoted_or_rejected_on_page") for r in ps["rivals"]]
        return build(ps, ps["status"], ps["answer"], ps["why"], rivals=rivals, equations=eqs, constraints=cons)

    # 4. Multi-page solving (pages_total >= 2).
    answered = [ps for ps in states if ps["status"] == "answered"]
    rivals = []
    if answered:
        # Group agreeing answered pages by value
        groups = []
        for ps in answered:
            placed = False
            for g in groups:
                if _same_val(g[0]["answer"], ps["answer"]):
                    g.append(ps)
                    placed = True
                    break
            if not placed:
                groups.append([ps])

        winner_group = None
        joint = together.decide(states, pages_total, together_reads)
        if joint is not None:
            winner_group = next(g for g in groups if _same_val(g[0]["answer"], joint))
            for o in states:
                if o not in winner_group and o["status"] != "absent":
                    o["resolved_by"], o["resolution_reason"] = "solver", "pages_read_together"
                    rivals.append(dict(value=o["answer"] or o["candidate"], page=o["page"], reason="pages_read_together"))
        elif len(groups) == 1:
            winner_group = groups[0]
        else:
            # Multiple pages gave DIFFERENT verified answers: ONLY resolve if exactly ONE group closes the document's tax summary
            # AND every other group is strictly a smaller running/component subtotal without its own closing tax summary.
            closing_groups = [g for g in groups if any(ps["summary"] and ps["summary"]["closes"] and agree.money(ps["answer"]) == ps["summary"]["grand_total"] for ps in g)]
            if len(closing_groups) == 1:
                cand_win = next(ps for ps in closing_groups[0] if ps["summary"] and ps["summary"]["closes"])
                others = [ps for g in groups if g is not closing_groups[0] for ps in g]
                if all(_is_running_subtotal_of(o, cand_win) for o in others):
                    for o in others:
                        o["resolved_by"] = "solver"
                        o["resolution_reason"] = "running_subtotal_subsumed_by_closing_grand_total"
                        rivals.append(dict(value=o["answer"], page=o["page"], reason="running_subtotal_subsumed_by_closing_grand_total"))
                    winner_group = closing_groups[0]
            if winner_group is None:
                a, b = groups[0][0], groups[1][0]
                return build(a, "person", None, f"pages {a['page']} and {b['page']} give different verified values ({a['answer']} vs {b['answer']})")

        # Pick the strongest supporting page in `winner_group` (prefer one with a closing summary)
        winner = next((ps for ps in winner_group if ps["summary"] and ps["summary"]["closes"]), winner_group[0])

        # Check EVERY non-answered, non-absent page (`status == 'person'`): NEVER silently ignore an open doubt!
        # Only allow acceptance if the solver proves that page held a proper running subtotal of the closing grand total.
        for ps in states:
            if ps in winner_group or ps["status"] == "absent" or ps["resolved_by"] == "solver":
                continue
            if ps["status"] == "person" and _is_running_subtotal_of(ps, winner):
                ps["resolved_by"] = "solver"
                ps["resolution_reason"] = "running_subtotal_subsumed_by_closing_grand_total"
                rivals.append(dict(value=ps["candidate"], page=ps["page"], reason="running_subtotal_subsumed_by_closing_grand_total"))
            elif _shows_no_other_value(ps, winner):
                ps["resolved_by"] = "solver"
                ps["resolution_reason"] = "page_shows_no_other_value"
            else:
                return build(
                    ps, "person", None,
                    f"page {winner['page']} gives {winner['answer']}, but page {ps['page']} has an unresolved doubt: {ps['why']}",
                )

        # Collect equations & constraints for the verified proof certificate
        eqs, cons = [], []
        if winner["answer"] and agree.tax_number(winner["answer"]):
            cons.extend(["gstin_mod36_valid", "gstin_state_code_valid"])
        if winner["summary"] and winner["summary"]["closes"] and agree.money(winner["answer"]) == winner["summary"]["grand_total"]:
            s = winner["summary"]
            eqs.append(dict(taxable_value=str(s["taxable_value"]), tax=str(s["tax"]), round_off=str(s["round_off"]), grand_total=str(s["grand_total"])))
            cons.append("tax_sum_exact")
            if s["words"] is not None:
                cons.append("amount_in_words_match")
        for ps in winner_group:
            for r in ps["rivals"]:
                rivals.append(dict(r, reason="outvoted_or_rejected_on_page"))

        if joint is not None:
            why = f"page {winner['page']} of {pages_total}: the pages are numbered as one document, and Patram gave this answer five times out of five when shown all of them"
            cons.append("pages_read_together")
        elif len(winner_group) > 1:
            pages_str = ", ".join(str(x["page"]) for x in winner_group)
            why = f"pages {pages_str} agree: {winner['why']}"
        else:
            why = f"found on page {winner['page']} of {pages_total}: {winner['why']}"
        return build(winner, "answered", winner["answer"], why, rivals=rivals, equations=eqs, constraints=cons)

    # 5. Zero pages answered: ONLY `abstain` (`absent`) if EVERY page confirmed `absent`.
    if all(ps["status"] == "absent" for ps in states):
        return build(states[0], "absent", None, f"checked all {pages_total} pages; none of them shows it")

    # 6. Otherwise escalate to `review`, pointing to the most informative page.
    people = [ps for ps in states if ps["status"] == "person"]
    best = max(people, key=lambda ps: (1 if ps["candidate"] is not None else 0, ps["agreed_count"], -ps["page"]))
    return build(best, "person", None, f"page {best['page']} of {pages_total}: {best['why']}")


def solve_document_fields(field_results, page_summaries=()):
    """Apply whole-document cross-field constraints across all extracted fields, then re-verify every field's proof.

    Constraints enforced:
      1. `seller_gstin != buyer_gstin`.
      2. Intrastate vs interstate GST consistency when both GSTINs and a closing tax summary exist.
      3. `grand_total >= taxable_value` when both are verified monetary amounts.
      4. `invoice_date <= due_date` when both parse unambiguously to single calendar dates.
    """
    out = [dict(f) for f in field_results]
    by_name = {f["name"]: f for f in out}
    notes = []

    def fail_field(f, msg):
        f["status"] = "person"
        f["decision"] = "review"
        f["answer"] = None
        f["why"] = msg
        f["proof_ok"] = True
        f["proof_violations"] = []

    # 1. Seller GSTIN != Buyer GSTIN
    s_gst, b_gst = by_name.get("seller_gstin"), by_name.get("buyer_gstin")
    if s_gst and b_gst and s_gst["status"] == "answered" and b_gst["status"] == "answered":
        if _same_val(s_gst["answer"], b_gst["answer"]):
            msg = f"seller and buyer GSTIN were both read as {s_gst['answer']}"
            notes.append(msg)
            fail_field(s_gst, msg)
            fail_field(b_gst, msg)
        else:
            # Record satisfied cross-field constraint on both proofs
            for f in (s_gst, b_gst):
                if isinstance(f.get("proof"), dict):
                    f["proof"] = dict(f["proof"], constraints=[*(f["proof"].get("constraints") or ()), "seller_neq_buyer_gstin"])

    # 2. Interstate vs intrastate GST consistency when Seller & Buyer state codes and a closing summary are present.
    # For blocking an illegal tax split, we accept either a verified GSTIN OR a unanimous 2-digit valid state prefix across reads
    # (conservative: only ever downgrades `grand_total` to `review`, never accepts an unverified GSTIN).
    def _gstin_state(f):
        if not f:
            return None
        if f["status"] == "answered" and f.get("answer"):
            code = agree.tax_number(f["answer"]) or ""
            return code[:2] if code[:2] in VALID_GST_STATES else None
        prefixes = {ps.get("gstin_state_prefix") for ps in ((f.get("proof") or {}).get("page_states") or ()) if ps.get("gstin_state_prefix") in VALID_GST_STATES}
        return next(iter(prefixes)) if len(prefixes) == 1 else None

    total = by_name.get("grand_total") or by_name.get("total")
    if s_gst and b_gst and total and total["status"] == "answered":
        sc, bc = _gstin_state(s_gst), _gstin_state(b_gst)
        closing = [s for s in page_summaries if s and s["closes"] and agree.money(total["answer"]) == s["grand_total"]]
        if sc in VALID_GST_STATES and bc in VALID_GST_STATES and len(closing) == 1:
            s = closing[0]
            if sc == bc and s["igst"] > 0 and s["cgst"] == 0 and s["sgst"] == 0:
                msg = f"seller and buyer share state {sc}, but summary charges IGST instead of CGST+SGST"
                notes.append(msg)
                fail_field(total, msg)
            elif sc != bc and (s["cgst"] > 0 or s["sgst"] > 0) and s["igst"] == 0 and not any(
                ps.get("service_code") for ps in ((total.get("proof") or {}).get("page_states") or ())
            ):
                msg = f"seller ({sc}) and buyer ({bc}) are in different states, but summary charges CGST/SGST instead of IGST"
                notes.append(msg)
                fail_field(total, msg)

    # 3. Total >= taxable value / subtotal
    base = by_name.get("taxable_value") or by_name.get("subtotal")
    if total and base and total["status"] == "answered" and base["status"] == "answered":
        t_amt, b_amt = agree.money(total["answer"]), agree.money(base["answer"])
        if t_amt is not None and b_amt is not None and t_amt < b_amt:
            msg = f"total ({total['answer']}) is smaller than subtotal ({base['answer']})"
            notes.append(msg)
            fail_field(total, msg)

    # 4. Invoice date <= due date
    inv_dt, due_dt = by_name.get("invoice_date"), by_name.get("due_date")
    if inv_dt and due_dt and inv_dt["status"] == "answered" and due_dt["status"] == "answered":
        d1, d2 = parse_dates(inv_dt["answer"]), parse_dates(due_dt["answer"])
        if len(d1) == 1 and len(d2) == 1 and next(iter(d1)) > next(iter(d2)):
            msg = f"invoice date ({inv_dt['answer']}) is after due date ({due_dt['answer']})"
            notes.append(msg)
            fail_field(due_dt, msg)

    # Re-enforce proof on every field before returning
    verified = [enforce_proof(f) for f in out]
    return verified, notes
