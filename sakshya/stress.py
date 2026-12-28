"""Score saved synthetic cohorts, preserving separate must-stop and answerable counts."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from sakshya import scale, solver, strict


def export(folder):
    for path in sorted((folder / "out").glob("*.jsonl.gz")):
        docs = defaultdict(list)
        with gzip.open(path, "rt") as stream:
            for line in stream:
                r = json.loads(line)
                if r["suite"] not in {"ad-buy-form", "registration-form"}:
                    docs[r["doc"]].append(r)
        if not docs:
            continue
        chunk = next(iter(docs.values()))[0]["chunk"]
        text = json.loads((folder / chunk / "ocr.json").read_text())
        for group in docs.values():
            fields, guarded, summaries = [], [], []
            for r in group:
                states = scale.page_states(r, text)
                summaries.extend(s["summary"] for s in states if s["summary"])
                q = r["field"]["question"]
                res = solver.solve_single_field(states, r["pages_total"], q, r.get("together"))
                fields.append(dict(res, name=r["field"]["name"], question=q))
                guarded.append(strict.check(fields[-1], q, states))
            def score(results):
                checked = solver.solve_document_fields(results, summaries)[0]
                return [scale.result(r["field"], f["status"], f["answer"]) for r, f in zip(group, checked, strict=True)]
            yield dict(suite=group[0]["suite"], must_stop=[bool(r["field"].get("conflict")) for r in group],
                       rules=score(fields), strict=score(guarded))


def report(rows):
    if not rows:
        raise ValueError("Empty stress suite")
    print(len(rows), "constructed documents")
    for policy in ("rules", "strict"):
        answerable, unsafe, stops = Counter(), Counter(), 0
        for row in rows:
            for conflict, outcome in zip(row["must_stop"], row[policy], strict=True):
                if conflict:
                    stops += 1
                    if outcome != "person":
                        unsafe[row["suite"]] += 1
                else:
                    answerable[outcome] += 1
        print(policy, "answerable", dict(answerable), "unsafe", sum(unsafe.values()), "of", stops, dict(unsafe))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", type=Path)
    p.add_argument("path", type=Path)
    args = p.parse_args()
    if args.export:
        with gzip.open(args.path, "wt") as stream:
            for record in export(args.export):
                print(json.dumps(record), file=stream)
    with gzip.open(args.path, "rt") as stream:
        report([json.loads(line) for line in stream])
