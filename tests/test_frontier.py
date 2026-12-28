from sakshya import frontier


def row(gold="A1", kind="text"):
    return {"q": {"set": "real-india", "doc": "d1", "question": "invoice number?", "gold": gold, "kind": kind}, "calls": {}}


def test_rank_policy_keeps_frozen_answer_and_faulty(monkeypatch):
    item = {"row": row(), "second": ("answered", "A1"), "ranked": [], "has_candidates": False}
    assert frontier._rank_policy(item, .99) == ("right", "A1")
    item["second"] = ("faulty", "bad")
    assert frontier._rank_policy(item, .99) == ("faulty", "bad")


def test_empty_candidate_pool_is_review_and_null_is_explicit_absence():
    item = {"row": row(gold=None), "second": ("person", None), "ranked": [], "has_candidates": False}
    assert frontier._rank_policy(item, .9) == ("review", None)
    item["ranked"] = [(None, .99)]
    item["has_candidates"] = True
    assert frontier._rank_policy(item, .95) == ("right", None)


def test_threshold_and_false_absence_are_counted():
    item = {"row": row(gold="A1"), "second": ("person", None),
            "ranked": [(None, .94)], "has_candidates": True}
    assert frontier._rank_policy(item, .95) == ("review", None)
    assert frontier._rank_policy(item, .90)[0] == "false_absent"
    assert frontier._metrics([item], lambda x: frontier._rank_policy(x, .90))[-1] == 1
