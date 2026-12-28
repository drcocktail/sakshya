"""Historical, label-informed candidate-selection diagnostics on saved Exam 3 reads.

No model inference is performed. Candidate scores are ranking scores, not probabilities.
"""
import gzip
import json
from collections import defaultdict
from pathlib import Path

from sakshya import agree, exam3, ranker
from sakshya.real import AADHAAR, right
from sakshya.rewritten import fair
from sakshya.trial import given

READS = Path("results/exam3.jsonl.gz")
PARTS = ("reason", "label", "part 1", "part 2", "part 3")


def load(path=READS):
    with gzip.open(path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    return [r for r in rows if r["q"]["doc"] not in AADHAAR
            and r["q"]["set"].startswith("real-") and not r["q"].get("unlabelled")]


def _candidate_answer(value):
    return ("absent", None) if value is None else ("answered", value)


def _judged(row, status, value, judge=fair):
    if status == "faulty":
        return "faulty", value
    if judge(row["q"], status, value):
        return "right", value
    return ("false_absent" if status == "absent" else "wrong"), value


def _reported(row, result, judge):
    status, value = result
    if status == "person":
        return "review", None
    return _judged(row, status, value, judge)


def _prepare(rows, judge):
    prepared = []
    for row in rows:
        second = exam3.second(row)
        ranked = ranker.rank(row["q"]["question"], row["calls"])
        pool = []
        if second[0] != "person" and judge(row["q"], *second):
            pool.append(second[1])
        once_value = exam3.once(row)[1]
        once_status = "absent" if once_value is None else "answered"
        if judge(row["q"], once_status, once_value):
            pool.append(once_value)
        for key in PARTS:
            value = given(row["calls"].get(key, {}).get("raw", ""))
            if value is not None and judge(row["q"], "answered", value):
                pool.append(value)
        prepared.append({"row": row, "judge": judge, "second": second, "ranked": ranked,
                         "has_candidates": bool(ranked),
                         "oracle": list(dict.fromkeys(pool))})
    return prepared


def _oracle(item):
    row = item["row"]
    # Oracle is a label-informed opportunity bound. Do not invent absence when
    # every non-null pool candidate is wrong or no candidate exists.
    candidates = item["oracle"]
    if not candidates:
        return "review", None
    value = candidates[0]
    status, value = _candidate_answer(value)
    return _judged(row, status, value, item["judge"])


def _rank_policy(item, threshold=None):
    row = item["row"]
    if item["second"][0] == "faulty":
        return "faulty", item["second"][1]
    judge = item.get("judge", fair)
    if threshold is not None and item["second"][0] != "person":
        return _judged(row, *item["second"], judge)
    if not item["has_candidates"] or not item["ranked"]:
        return "review", None
    value, score = item["ranked"][0]
    if threshold is not None and score < threshold:
        return "review", None
    # None is an explicit null candidate and is a valid absence hypothesis.
    return _judged(row, *_candidate_answer(value), judge)


def _metrics(items, policy):
    docs = defaultdict(list)
    for item in items:
        q = item["row"]["q"]
        docs[(q["set"], q["doc"])].append(policy(item))
    total = correct = wrong = review = false_absent = 0
    for decisions in docs.values():
        total += 1
        if any(status in ("review", "faulty") for status, _ in decisions):
            review += 1
        elif any(status in ("wrong", "false_absent") for status, _ in decisions):
            wrong += 1
        else:
            correct += 1
        false_absent += sum(status == "false_absent" for status, _ in decisions)
    return total, correct, wrong, review, false_absent


def _show(name, items, policy):
    total, correct, wrong, review, false_absent = _metrics(items, policy)
    pct = (100 * correct / total) if total else 0
    print(f"{name}: {correct}/{total} correct automatic ({pct:.1f}%); {wrong} wrong automatic; "
          f"{review} review; false absences={false_absent}")


def report(path=READS):
    rows = load(path)
    adjusted_rows = agree.audited(rows)
    # Keep a shared prepared cache so each threshold does not rerun settlement or ranking.
    original = _prepare(rows, right)
    adjusted = _prepare(adjusted_rows, fair)
    print("HISTORICAL EXAM 3: ORIGINAL AND ADJUSTED FROZEN SECOND-LOOK RESULTS")
    _show("Published labels", original, lambda x: _reported(x["row"], x["second"], x["judge"]))
    _show("Adjusted labels", adjusted, lambda x: _reported(x["row"], x["second"], x["judge"]))
    print("\nLABEL-INFORMED CANDIDATE OPPORTUNITY (uses labels; not deployable)")
    _show("Published labels, oracle pool", original, _oracle)
    _show("Adjusted labels, oracle pool", adjusted, _oracle)
    print("\nRANKER TOP CANDIDATE (hypothetical, unverified; score is not a probability)")
    for threshold in (.90, .95, .99):
        _show(f"Published labels, score >= {threshold:.2f}", original,
              lambda x, t=threshold: _rank_policy(x, t))
        _show(f"Adjusted labels, score >= {threshold:.2f}", adjusted,
              lambda x, t=threshold: _rank_policy(x, t))
    _show("Published labels, ranker top alone", original, lambda x: _rank_policy(x))
    _show("Adjusted labels, ranker top alone", adjusted, lambda x: _rank_policy(x))


def main():
    report()


if __name__ == "__main__":
    main()
