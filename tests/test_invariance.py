"""Invariance, provenance-integrity, and single-policy parity tests for Sakshya RC1."""

import copy
import json

import pytest

from sakshya import document, policy, solver
from sakshya.release import provenance


def _sample_calls(val="12,500.00", label="Grand Total", line="1"):
    return {
        "first": {"raw": json.dumps({"answer": val})},
        "reason": {"raw": f'Reasoning: total is {val}.\n{json.dumps({"answer": val})}'},
        "label": {"raw": json.dumps({"label": label, "answer": val})},
        "close": {"raw": f"{label} {val}"},
        "line": {"raw": json.dumps({"line": int(line)})},
        "sums": {"raw": json.dumps({
            "taxable_value": "10,593.22", "cgst": "953.39", "sgst": "953.39",
            "igst": None, "round_off": None, "grand_total": val, "amount_in_words": None,
        })},
    }


def _sample_lines(val="12,500.00", label="Grand Total"):
    return [
        (f"{label} {val}", 0.98, [100, 500, 420, 540]),
        ("Subtotal 10,593.22", 0.97, [100, 440, 420, 480]),
    ]


def test_policy_invariant_to_evaluator_metadata():
    """Deleting or permuting gold, conflict, split, source, suite, track must NEVER change any decision."""
    q = "What is the total amount payable?"
    calls = _sample_calls()
    lines = _sample_lines()
    rep = {"status": "answered", "answer": "12,500.00", "why": "three reads agree", "plain": "12,500.00", "evidence": [[100, 500, 420, 540]]}

    st_clean = solver.extract_page_state(1, q, calls, lines, rep, zero_guard=True)
    res_clean = policy.decide_field(q, [st_clean], pages_total=1, calls_by_page={1: calls})

    # Inject adversarial evaluator metadata into page state & verify byte-identical output
    st_meta = copy.deepcopy(st_clean)
    st_meta.update(dict(gold="99,999.00", conflict=True, split="test", source="fatura2", suite="tamper: digit", track="stress"))
    res_meta = policy.decide_field(q, [st_meta], pages_total=1, calls_by_page={1: calls})

    assert res_clean["status"] == res_meta["status"] == "answered"
    assert res_clean["decision"] == res_meta["decision"] == "accept"
    assert res_clean["answer"] == res_meta["answer"] == "12,500.00"
    assert res_clean["abstention_kind"] is None
    assert res_clean["proof_ok"] is True
    assert res_clean["authenticity"] == "not_assessed"
    assert res_clean["policy_version"] == policy.POLICY_VERSION


def test_policy_never_converts_ambiguous_to_absent():
    """Conflicting reads must return `review` (`person`) with a targeted `smallest_question`, never `absent`."""
    q = "What is the invoice number?"
    calls = {
        "first": {"raw": '{"answer": "INV-7351"}'},
        "reason": {"raw": '{"answer": "INV-7449"}'},
        "label": {"raw": '{"label": "Invoice No", "answer": "INV-7351"}'},
    }
    lines = [("Invoice No INV-7351", 0.97, [50, 100, 300, 140]), ("Ref INV-7449", 0.96, [50, 150, 300, 190])]
    rep = {"status": "person", "answer": None, "why": "the reads give different answers", "plain": "INV-7351", "evidence": [[50, 100, 300, 140]]}
    st = solver.extract_page_state(1, q, calls, lines, rep, zero_guard=True)
    res = policy.decide_field(q, [st], pages_total=1, calls_by_page={1: calls})
    assert res["status"] == "person"
    assert res["decision"] == "review"
    assert res["abstention_kind"] is None
    assert res["smallest_question"] and "INV-7351" in res["smallest_question"] and "INV-7449" in res["smallest_question"]
    assert res["direct_patram"] == "INV-7351"
    assert "INV-7449" in res["alternatives"]


def test_policy_separates_absent_and_invalid_abstentions():
    """Justified absence has abstention_kind='absent'; impossible GSTIN has abstention_kind='invalid'."""
    q_abs = "What is the purchase order number?"
    calls_abs = {
        "first": {"raw": '{"answer": null}'},
        "reason": {"raw": '{"answer": null}'},
        "label": {"raw": '{"label": null, "answer": null}'},
    }
    st_abs = solver.extract_page_state(1, q_abs, calls_abs, [], {"status": "absent", "answer": None, "why": "three reads all say absent", "plain": None, "evidence": []})
    res_abs = policy.decide_field(q_abs, [st_abs], pages_total=1, calls_by_page={1: calls_abs})
    assert res_abs["status"] == "absent"
    assert res_abs["decision"] == "abstain"
    assert res_abs["abstention_kind"] == "absent"

    # Sentinel placeholder is held for review (never accepted silently)
    q_num = "What is the total amount payable?"
    calls_na = _sample_calls(val="N/A")
    st_na = solver.extract_page_state(1, q_num, calls_na, _sample_lines("N/A"), {"status": "answered", "answer": "N/A", "why": "three reads agree", "plain": "N/A", "evidence": [[100, 500, 420, 540]]})
    res_na = policy.decide_field(q_num, [st_na], pages_total=1, calls_by_page={1: calls_na})
    assert res_na["status"] == "person"
    assert res_na["decision"] == "review"


def test_infer_kind_uses_only_question_or_schema():
    assert policy.infer_kind("What is the seller GSTIN?") == "gstin"
    assert policy.infer_kind("What is the invoice date?") == "date"
    assert policy.infer_kind("What is the total amount payable?") == "number"
    assert policy.infer_kind("Who signed this memo?") == "text"
    assert policy.infer_kind("Who signed this memo?", explicit_kind="number") == "number"


def test_reconcile_pages_matches_decide_field_parity():
    q = "What is the total amount payable?"
    calls = _sample_calls()
    lines = _sample_lines()
    rep = {"status": "answered", "answer": "12,500.00", "why": "three reads agree", "plain": "12,500.00", "evidence": [[100, 500, 420, 540]]}
    r1 = document.reconcile_pages([dict(rep, calls=calls, lines=lines)], pages_total=1, question=q)
    st = solver.extract_page_state(1, q, calls, lines, rep, zero_guard=False)
    r2 = policy.decide_field(q, [st], pages_total=1, calls_by_page={1: calls})
    assert (r1["status"], r1["decision"], r1["answer"], r1["proof_ok"]) == (r2["status"], r2["decision"], r2["answer"], r2["proof_ok"])


def test_provenance_invariants_block_test_in_fit_and_group_leak():
    good = [
        {"source": "fatura2", "original_partition": "train", "doc_hash": "a1", "group_hash": "g1", "role": "fit"},
        {"source": "fatura2", "original_partition": "train", "doc_hash": "a2", "group_hash": "g2", "role": "cal"},
        {"source": "fatura2", "original_partition": "test", "doc_hash": "a3", "group_hash": "g3", "role": "official_test"},
    ]
    assert provenance.assert_manifest_invariants(good) is True

    bad_test_in_dev = [
        {"source": "fatura2", "original_partition": "test", "doc_hash": "b1", "group_hash": "g1", "role": "dev"},
    ]
    with pytest.raises(AssertionError, match="CONTAMINATION"):
        provenance.assert_manifest_invariants(bad_test_in_dev)

    bad_group_leak = [
        {"source": "fatura2", "original_partition": "train", "doc_hash": "c1", "group_hash": "g1", "role": "fit"},
        {"source": "fatura2", "original_partition": "train", "doc_hash": "c2", "group_hash": "g1", "role": "cal"},
    ]
    with pytest.raises(AssertionError, match="GROUP LEAKAGE"):
        provenance.assert_manifest_invariants(bad_group_leak)
