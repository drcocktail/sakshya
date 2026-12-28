from decimal import Decimal

from sakshya import solver, strict


def test_component_needs_its_own_matching_summary():
    result = dict(status="answered", page=1, answer="100.00")
    question = "What is the total IGST amount?"
    states = [dict(page=1, summary=None)]
    assert strict.check(result, question, states)["status"] == "person"
    states[0]["summary"] = dict(closes=True, igst=Decimal("100"))
    assert strict.check(result, question, states) == result
    states[0]["summary"]["igst"] = Decimal("101")
    assert strict.check(result, question, states)["answer"] is None
    assert strict.check(result, "What is the IGST rate?", states) == result


def test_checksum_cannot_override_both_opposite_crop_votes():
    code = "07UZPCF6872ZZZ4"
    calls = {k: {"raw": '{"answer":"' + code + '"}'} for k in ("first", "reason", "label")}
    calls.update({"line": {"raw": "1"}, "which": {"raw": "B"}, "which swapped": {"raw": "A"}})
    state = solver.extract_page_state(1, "Supplier GSTIN?", calls, [], dict(status="answered", answer=code))
    assert state["status"] == "person"
    assert "crop comparisons" in state["why"]


def test_prior_reference_needs_competitor_to_escalate():
    result = dict(status="answered", page=1, answer="A12", named="Original invoice no")
    assert strict.check(result, "Invoice number?", [dict(rivals=[])]) == result
    checked = strict.check(result, "Invoice number?", [dict(rivals=[{"value":"A13"}])])
    assert checked["status"] == "person"
