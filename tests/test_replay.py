import json
from collections import Counter
import pytest

from sakshya import dial, frontier, priority, scale_replay, transaction


def test_historical_filing_counts_by_question_and_complete_document():
    rows = priority.load("results/filings.jsonl.gz")
    weights = json.loads(dial.WEIGHTS.read_text())
    expected = {
        "plain": ((2346, 51, 0), (1227, 50, 0)),
        "rules": ((2117, 14, 266), (1037, 12, 228)),
        "risk0.05": ((2261, 16, 120), (1153, 14, 110)),
    }
    for policy, want in expected.items():
        counts = scale_replay.summarize(rows, policy, weights)
        assert tuple((c["right"], c["wrong"], c["person"]) for c in counts) == want


def test_review_beats_wrong_in_mixed_document_and_dial_can_recover():
    rows = [dict(doc="A", rules="person", candidate="right", features=[0]),
            dict(doc="A", rules="wrong", candidate="wrong", features=[0]),
            dict(doc="B", rules="right", candidate="right", features=[0])]
    weights = {"start": -9, "each": [1]}
    assert scale_replay.summarize(rows, "rules", weights)[1] == Counter(person=1, right=1)
    assert scale_replay.summarize(rows, "risk0.05", weights)[1] == Counter(wrong=1, right=1)


def test_wrong_frozen_answer_is_never_changed_based_on_label():
    row = dict(q={"kind": "text", "gold": "A1", "question": "number?"})
    item = dict(row=row, second=("answered", "Z9"), ranked=[("A1", 1.)], has_candidates=True)
    assert frontier._rank_policy(item, .95) == ("wrong", "Z9")


def test_filing_snapshots_are_disjoint_and_have_no_text_or_answers(tmp_path):
    dev = priority.load("results/filings-dev.jsonl.gz")
    test = priority.load("results/filings.jsonl.gz")
    assert {r["doc"] for r in dev}.isdisjoint(r["doc"] for r in test)
    assert len(test) == 2397
    assert len({r["doc"] for r in test}) == 1277
    for r in dev + test:
        assert set(r) == {"doc", "features", "priority", "plain", "rules", "candidate", "split"}
        assert len(r["priority"]) == len(priority.FEATURES)
        assert all(type(x) in (int, float) for x in r["priority"] + r["features"])
    with pytest.raises(ValueError):
        priority.train("results/filings.jsonl.gz", tmp_path / "forbidden.json")


@pytest.mark.parametrize("value", ["NaN", "1,0", "12.345", "-5", "1e2", "unknown"])
def test_unreadable_payment_forces_review(value):
    def doc(role, **fields):
        return dict(role=role, fields=[dict(name=k, status="answered", answer=v) for k, v in fields.items()])
    result = transaction.reconcile([doc("invoice", invoice_number="A1", total="100"),
                                    doc("receipt", invoice_number="A1", amount_paid=value)])
    assert result["status"] == "incomplete"
