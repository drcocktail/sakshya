"""Score complete-document outcomes and policy transitions from saved reads."""

from __future__ import annotations

import argparse
import gzip
from collections import Counter, defaultdict
from pathlib import Path

from sakshya.score import WAYS, grade


DEFAULT_RUN = Path("results/exam2/receipts-run.jsonl.gz")
OUTCOMES = ("correct", "wrong", "deferred")


def load_documents(path: Path):
    """Grade saved question rows and group them by original document ID."""
    documents = defaultdict(list)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = grade(line)
                documents[row["id"].rsplit(":", 1)[0]].append(row)
    return documents


def document_outcome(rows, way):
    outcomes = [row["ways"][way] for row in rows]
    deferred = any(status == "person" for status, _ in outcomes)
    wrong = any(not right for _, right in outcomes)
    if deferred:
        state = "deferred"
    elif wrong:
        state = "wrong"
    else:
        state = "correct"
    return state, wrong


def summarize(documents):
    summaries = {}
    for way, _ in WAYS:
        counts = Counter()
        for rows in documents.values():
            state, any_wrong = document_outcome(rows, way)
            counts[state] += 1
            counts["any_wrong"] += any_wrong
        summaries[way] = counts
    return summaries


def transitions(documents, source, target):
    matrix = Counter()
    for rows in documents.values():
        before, _ = document_outcome(rows, source)
        after, _ = document_outcome(rows, target)
        matrix[before, after] += 1
    return matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", nargs="?", type=Path, default=DEFAULT_RUN)
    args = parser.parse_args()

    documents = load_documents(args.run)
    summaries = summarize(documents)
    print(f"Documents: {len(documents)}")
    print(f"{'Policy':<8}{'Correct full':>14}{'Wrong full':>12}{'Deferred':>11}{'Any wrong':>12}")
    for way, label in WAYS:
        c = summaries[way]
        print(
            f"{way:<8}{c['correct']:>14,}{c['wrong']:>12,}"
            f"{c['deferred']:>11,}{c['any_wrong']:>12,}  {label}"
        )

    print("\nDocument transitions (rows: previous, columns: next)")
    for (source, source_label), (target, target_label) in zip(WAYS, WAYS[1:]):
        matrix = transitions(documents, source, target)
        print(f"{source} -> {target} ({source_label} -> {target_label})")
        print(f"{'from \\ to':<12}{'correct':>12}{'wrong':>12}{'deferred':>12}")
        for before in OUTCOMES:
            print(
                f"{before:<12}"
                + "".join(f"{matrix[before, after]:>12,}" for after in OUTCOMES)
            )


if __name__ == "__main__":
    main()
