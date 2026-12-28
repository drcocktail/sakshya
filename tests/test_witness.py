import copy
import json

from sakshya import proof_check, solver


def _say(**payload):
    return {"raw": json.dumps(payload)}


def _state(witness):
    return {
        "page": 1,
        "status": "answered",
        "decision": "accept",
        "answer": "ORD-4417",
        "candidate": "ORD-4417",
        "agreed_count": 3,
        "why": "three reads agree, and a close look shows the same characters",
        "plain": "ORD-4417",
        "plain_state": "answered",
        "evidence": [],
        "reads": [],
        "named": "order number",
        "looked": [],
        "close_ok": True,
        "line_ok": True,
        "line_witness": witness,
        "witness_mode": "patram",
        "close_confirmed": False,
        "is_subtotal_page": False,
        "service_code": False,
        "only_unsure": False,
        "gstin_state_prefix": None,
        "summary": None,
        "rivals": [],
        "resolved_by": None,
        "resolution_reason": None,
    }


def _witness(**overrides):
    return {
        "answer_key": "ORD4417",
        "normalized_line_kind": "1",
        "initial_line_kind": "1",
        "swapped_line_kind": None,
        "supporting_part_lines": [],
    } | overrides


def _accepted(witness):
    return solver.solve_single_field([_state(witness)], 1, "What is the order number?")


def _live_rep(value="ORD-4417"):
    return {
        "status": "answered",
        "answer": value,
        "why": "three reads agree and a close look shows the same characters",
        "plain": value,
        "plain_state": "answered",
        "evidence": [],
    }


def test_proof_accepts_direct_and_normalized_swapped_line_witnesses():
    direct = _accepted(_witness())
    assert direct["status"] == "answered" and proof_check.verify_proof(direct)[0]

    swapped = _accepted(_witness(initial_line_kind="2", swapped_line_kind="3"))
    assert swapped["status"] == "answered" and proof_check.verify_proof(swapped)[0]


def test_proof_rejects_missing_unreadable_or_mismatched_line_witnesses():
    original = _accepted(_witness())
    for mutate in (
        lambda p: p["proof"]["page_states"][0].pop("line_witness"),
        lambda p: p["proof"]["page_states"][0]["line_witness"].update(normalized_line_kind=None),
        lambda p: p["proof"]["page_states"][0]["line_witness"].update(answer_key="ORD9000"),
        lambda p: p["proof"]["page_states"][0]["line_witness"].update(
            initial_line_kind=None, swapped_line_kind=None, supporting_part_lines=[]
        ),
        lambda p: p["proof"]["page_states"][0].update(witness_mode="unknown"),
    ):
        changed = copy.deepcopy(original)
        mutate(changed)
        assert not proof_check.verify_proof(changed)[0]


def test_live_answer_without_positive_line_check_is_escalated():
    calls = {
        "first": _say(answer="ORD-4417"),
        "reason": _say(answer="ORD-4417"),
        "label": _say(answer="ORD-4417", label="Order No."),
        "close": {"raw": "ORD-4417"},
    }
    missing = solver.extract_page_state(1, "What is the order number?", calls, [], _live_rep(), zero_guard=False)
    assert missing["status"] == "person" and not missing["line_ok"]


def test_live_swapped_line_recovery_is_preserved_by_hear():
    calls = {
        "first": _say(answer="ORD-4417"),
        "reason": _say(answer="ORD-4417"),
        "label": _say(answer="ORD-4417", label="Order No."),
        "close": {"raw": "ORD-4417"},
        "line": _say(line=2),
        "line swapped": _say(line=3),
    }
    page = solver.extract_page_state(1, "What is the order number?", calls, [], _live_rep(), zero_guard=False)
    assert page["status"] == "answered" and page["line_ok"]
    assert page["line_witness"]["initial_line_kind"] == "2"
    assert page["line_witness"]["swapped_line_kind"] == "3"
    result = solver.solve_single_field([page], 1, "What is the order number?")
    assert result["status"] == "answered" and proof_check.verify_proof(result)[0]
