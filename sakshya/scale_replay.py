"""Replay saved filing outcomes and the frozen dial without shipping page text or answers."""
import argparse
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from sakshya import agree, dial, priority, scale, solver

SUITES = {"ad-buy-form", "registration-form"}
POLICIES = ("plain", "rules", "risk0.02", "risk0.05", "risk0.1", "risk0.5")


def aggregate(values):
    return "person" if "person" in values else "wrong" if "wrong" in values else "right"


def summarize(rows, policy, weights):
    questions, docs = Counter(), defaultdict(list)
    for row in rows:
        if policy.startswith("risk"):
            outcome = row["candidate"] if dial.risk(row["features"], weights) < float(policy[4:]) else "person"
        else:
            outcome = row[policy]
        questions[outcome] += 1
        docs[row["doc"]].append(outcome)
    return questions, Counter(aggregate(v) for v in docs.values())


def export(folder, out, development=False):
    # Dates were read in separate files. Solve all fields together before grouping their outcomes.
    docs = defaultdict(list)
    if development:
        paths = [p for name, pattern in (("scale-open", "re-*"), ("again2-open", "ad-*"), ("again2-dates", "ad-*"))
                 for p in sorted((folder / name / "out").glob(pattern + ".jsonl.gz"))]
        folder = folder / "scale-open"
    else:
        paths = sorted((folder / "out").glob("*.jsonl.gz"))
    for path in paths:
        with gzip.open(path, "rt") as stream:
            for line in stream:
                r = json.loads(line)
                if development and "again2-open" in path.parts and r["field"]["name"] in ("flight_from", "flight_to"):
                    continue
                # Match the full-date eligibility rule used when the original filing manifest was made.
                if development and "again2-dates" in path.parts and not re.fullmatch(r"\d{1,2}[/-]\d{1,2}[/-](?:\d{2}|\d{4})", str(r["field"]["gold"])):
                    continue
                if r["suite"] in SUITES:
                    docs[r["doc"]].append(r)
    if not docs:
        raise ValueError("No filing reads in supplied directory")
    rows, cache = [], {}
    for doc, group in docs.items():
        fields, states, sums = [], [], []
        for r in group:
            chunk = folder / r["chunk"]
            if chunk not in cache:
                cache.clear()
                cache[chunk] = json.loads((chunk / "ocr.json").read_text())
            pages = scale.page_states(r, cache[chunk])
            states.append(pages)
            sums.extend(s["summary"] for s in pages if s["summary"])
            f = r["field"]
            fields.append(solver.solve_single_field(pages, r["pages_total"], f["question"], r.get("together")) | {"name": f["name"]})
        checked, _ = solver.solve_document_fields(fields, sums)
        for r, pages, result in zip(group, states, checked, strict=True):
            plain = next((v for p in r["pages"] if (v := agree.given(p["calls"]["first"]["raw"])) is not None), None)
            candidate, extended = priority.evidence(r["field"]["question"], pages, result, r["pages_total"], r.get("together"))
            features = extended[:len(dial.NAMES)]
            def judge(v):
                return scale.result(r["field"], "absent" if v is None else "answered", v)
            rows.append(dict(doc=hashlib.sha256(doc.encode()).hexdigest()[:20], features=features,
                             priority=extended, split="development" if development else "evaluation",
                             plain=judge(plain), candidate=judge(candidate),
                             rules=scale.result(r["field"], result["status"], result["answer"])))
    out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out, "wt") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")


def replay(path):
    with gzip.open(path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    if not rows:
        raise ValueError("No outcomes in snapshot")
    weights = json.loads(dial.WEIGHTS.read_text())
    for policy in POLICIES:
        q, d = summarize(rows, policy, weights)
        auto = d["right"] + d["wrong"]
        accuracy = f"{d['right']/auto:.2%}" if auto else "n/a"
        def counts(c):
            return "/".join(str(c[k]) for k in ("right", "wrong", "person"))
        print(f"{policy:10} right/wrong/review   questions {counts(q):16} documents {counts(d):16} "
              f"handled {auto/sum(d.values()):.2%}  right among handled {accuracy}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--export", type=Path)
    p.add_argument("--out", "--replay", type=Path, default=Path("results/filings.jsonl.gz"))
    p.add_argument("--development", action="store_true")
    a = p.parse_args()
    if a.export:
        export(a.export, a.out, a.development)
    replay(a.out)
