"""Independent, zero-AI proof certificate verification for Sakshya decisions.

Every document-level answer carries a structured `proof` dict listing:
  - `pages_total` and `pages_checked` (every page of the document must be checked; an unread page invalidates `accept` and `abstain`)
  - `page_states`: structured per-page outcome & check flags (no English substring heuristics)
  - `answer`, `where` (1-indexed page + evidence boxes), `rivals` (every other candidate and why it lost)
  - `constraints`: structured deterministic proofs verified (GSTIN mod-36 + valid state code, arithmetic equations, cross-field checks)

`verify_proof(result)` uses NO AI and NO model calls. If any invariant fails, callers MUST downgrade the result to `review` (`status="person"`).
"""

from decimal import Decimal

from sakshya import agree, together

# Valid Indian GST State/UT codes (01-38, 97 = Other Territory, 99 = Centre Jurisdiction).
VALID_GST_STATES = {f"{i:02d}" for i in range(1, 39)} | {"97", "99"}


def valid_indian_gstin(value):
    """True iff `value` is a 15-char GSTIN whose mod-36 check digit AND Indian state code both hold."""
    code = agree.tax_number(value)
    return bool(code) and agree.valid(code) and code[:2] in VALID_GST_STATES


def _same_val(a, b):
    if a is None or b is None:
        return a is None and b is None
    return agree.same(a, b) or agree.same(b, a)


def _line_witness_ok(page, value, strict=False):
    """Check the compact line-check witness for one call-backed accepted read."""
    if page.get("witness_mode") is None and not strict:
        # Proofs written before line-witness versioning remain readable.
        return True
    if page.get("witness_mode") == "legacy":
        # Older deterministic fixtures and saved pre-Patram reports have no model
        # call bundle from which a line witness can be reconstructed.
        return page.get("line_witness") is None and (not strict or page.get("call_backed") is False)
    if page.get("witness_mode") != "patram":
        return False
    witness = page.get("line_witness")
    if not isinstance(witness, dict):
        return False
    values = value if isinstance(value, (list, tuple, set)) else (value,)
    if witness.get("answer_key") not in {agree.squeezed(v) for v in values if v is not None}:
        return False
    if witness.get("normalized_line_kind") != "1":
        return False
    direct = witness.get("initial_line_kind") == "1"
    swapped = witness.get("swapped_line_kind") == "3"
    parts = witness.get("supporting_part_lines")
    from_parts = isinstance(parts, list) and bool(parts) and all(x == "1" for x in parts)
    return bool(page.get("line_ok") is True and (direct or swapped or from_parts))


def _read_together(reads, ans, pages_total):
    """True iff the saved reads show pages numbered in order and Patram giving this answer five times out of five."""
    if not isinstance(reads, dict) or len(reads.get("numbers") or ()) != pages_total or not together.one_document(reads["numbers"]):
        return False
    if not together.one_number(together.own_numbers(reads["calls"], pages_total)):
        return False
    return all(_same_val(agree.given((reads["calls"].get(f"whole {i}") or {}).get("raw", "")), ans) for i in range(5))


def verify_proof(result):
    """Independently verify a document-level result dict carrying a `proof` certificate.

    Returns `(ok: bool, violations: list[str])`.
    """
    violations = []
    status = result.get("status")
    decision = result.get("decision")
    proof = result.get("proof")

    if not isinstance(proof, dict):
        return False, ["missing proof certificate"]

    # Review is always safe (no silent error possible when escalating to a human).
    if status == "person" and decision == "review":
        return True, []

    # 1. Status <-> Decision consistency
    expected_dec = {"answered": "accept", "absent": "abstain", "faulty": "abstain", "person": "review"}.get(status)
    if decision != expected_dec:
        violations.append(f"decision {decision!r} does not match status {status!r}")

    # 2. Complete page coverage invariant (kills silent PDF truncation)
    pages_total = proof.get("pages_total")
    pages_checked = proof.get("pages_checked")
    page_states = proof.get("page_states")
    if not isinstance(pages_total, int) or pages_total < 1:
        violations.append("invalid pages_total")
        return False, violations
    if not isinstance(pages_checked, list) or pages_checked != list(range(1, pages_total + 1)):
        violations.append(f"unread pages exist: checked {pages_checked} of 1..{pages_total}")
    if not isinstance(page_states, list) or len(page_states) != pages_total:
        violations.append("page_states does not cover every page")
        return False, violations

    # 3. Decision-specific invariants
    if status == "absent":
        if result.get("answer") is not None:
            violations.append("absent result must not carry an answer")
        non_absent = [ps["page"] for ps in page_states if ps.get("status") != "absent"]
        if non_absent:
            violations.append(f"abstain/absent invalid while page(s) {non_absent} are not absent")
        return len(violations) == 0, violations

    if status == "faulty":
        if result.get("answer") is not None:
            violations.append("faulty result must not carry an answer")
        faulty_pages = [ps for ps in page_states if ps.get("status") == "faulty"]
        if not faulty_pages:
            violations.append("faulty result has no faulty page in proof")
        else:
            fp = faulty_pages[0]
            code = agree.tax_number(fp.get("candidate") or "")
            if not code or not agree.broken(code):
                violations.append("faulty proof candidate is not a check-digit-broken GSTIN")
            if code and agree.unsure_gstin(code):
                violations.append("faulty proof candidate has O/0 or I/1 twin ambiguity")
            if not fp.get("close_confirmed"):
                violations.append("faulty proof lacks close-up confirmation")
        return len(violations) == 0, violations

    if status == "answered":
        ans = result.get("answer")
        if ans is None or str(ans).strip() == "":
            violations.append("accepted result has empty answer")
            return False, violations

        where = proof.get("where") or {}
        ans_page = where.get("page")
        if not isinstance(ans_page, int) or not (1 <= ans_page <= pages_total):
            violations.append(f"invalid where.page: {ans_page!r}")
            return False, violations

        # Supporting page must have verified the accepted value (or solver promoted a close_ok + line_ok candidate).
        by_page = {ps["page"]: ps for ps in page_states}
        strict_line_witness = proof.get("line_witness_version") == 1
        for ps in page_states:
            if ps.get("status") == "answered" and not _line_witness_ok(ps, ps.get("answer"), strict_line_witness):
                violations.append(f"page {ps.get('page')} lacks a positive line witness for its accepted read")
        sp = by_page.get(ans_page)
        if not sp:
            violations.append(f"supporting page {ans_page} missing from page_states")
            return False, violations

        if sp.get("status") == "answered":
            if not _same_val(sp.get("answer"), ans):
                violations.append(f"supporting page {ans_page} answered {sp.get('answer')!r}, not {ans!r}")
        elif sp.get("resolved_by") == "solver":
            if not (sp.get("close_ok") and sp.get("line_ok")):
                violations.append(f"solver-selected answer on page {ans_page} lacks close_ok + line_ok verification")
            if not _line_witness_ok(sp, [ans, sp.get("answer"), sp.get("candidate")], strict_line_witness):
                violations.append(f"solver-selected answer on page {ans_page} lacks a positive line witness")
        else:
            violations.append(f"supporting page {ans_page} is neither answered nor solver-verified")

        # Every OTHER page must be absent, agreeing answered, or explicitly resolved by the solver.
        for ps in page_states:
            p = ps["page"]
            if p == ans_page:
                continue
            st = ps.get("status")
            if st == "absent":
                continue
            if st == "answered" and _same_val(ps.get("answer"), ans):
                continue
            if ps.get("resolution_reason") == "pages_read_together" and not _read_together(proof.get("together"), ans, pages_total):
                violations.append(f"page {p} was set aside without five matching reads of numbered pages")
                continue
            if ps.get("resolved_by") == "solver" and ps.get("resolution_reason"):
                continue
            violations.append(f"unresolved state on page {p} (status={st!r})")

        # If the accepted value is a GSTIN, independently re-verify mod-36 check digit AND Indian state code.
        code = agree.tax_number(ans)
        if code:
            if not agree.valid(code):
                violations.append(f"accepted GSTIN {code} fails mod-36 check digit")
            if code[:2] not in VALID_GST_STATES:
                violations.append(f"accepted GSTIN {code} has invalid Indian state code {code[:2]!r}")

        # Re-verify any arithmetic equations cited in constraints.
        for eq in proof.get("equations") or ():
            try:
                base = Decimal(str(eq["taxable_value"]))
                tax = Decimal(str(eq["tax"]))
                off = Decimal(str(eq.get("round_off", "0")))
                total = Decimal(str(eq["grand_total"]))
            except Exception:
                violations.append("malformed arithmetic equation in proof")
                continue
            if abs(off) >= Decimal(1):
                violations.append(f"round_off {off} exceeds 1.00")
            if abs(base + tax + off - total) > agree.PAISA:
                violations.append(f"cited equation does not balance: {base} + {tax} + {off} != {total}")

        return len(violations) == 0, violations

    violations.append(f"unknown status {status!r}")
    return False, violations


def enforce_proof(result):
    """Verify `result` with `verify_proof`. If any violation is found, downgrade safely to `review` (`status='person'`)."""
    ok, violations = verify_proof(result)
    out = dict(result)
    out["proof_ok"] = ok
    out["proof_violations"] = violations
    if ok:
        return out
    out["status"] = "person"
    out["decision"] = "review"
    out["answer"] = None
    out["why"] = "proof check failed: " + "; ".join(violations)
    return out
