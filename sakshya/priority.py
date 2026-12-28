"""Estimate review priority for real filings using development data only. Never override proof checks."""
import argparse
import gzip
import json
import math
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from sakshya import agree, dial, together

MODEL = Path(__file__).with_name("priority.json")
FEATURES = dial.NAMES + ["date", "amount", "identifier", "digits only", "mixed", "has separator",
                         "short", "long", "unreadable", "null", "multiple plain", "labelled",
                         "page support", "plain support", "located", "close", "positive line",
                         "same candidate twice", "all absent", "missing on date", "missing on amount",
                         "missing on identifier", "date with rivals", "amount with rivals", "identifier with rivals"]


def evidence(question, states, result, total, joint=None):
    value, base = dial.evidence(states, result, total, joint)
    words = set(re.findall(r"\w+", question.lower()))
    types = ["date" in words, bool(words & {"amount", "total"}), bool(words & {"number", "id"})]
    same = lambda v: v is not None and value is not None and together.same(v, value)
    matching = [s for s in states if same(s["answer"]) or same(s["candidate"])]
    plain = [s["plain"] for s in states if s["plain"] is not None]
    code = agree.squeezed(value)
    extra = [*types, code.isdigit(), any(c.isalpha() for c in code) and any(c.isdigit() for c in code),
             len(code) < len(value or ""), 0 < len(code) <= 3, len(code) > 12,
             any(s["plain_state"] == "unreadable" for s in states), value is None,
             len(set(plain)) > 1, any(s["named"] for s in matching), len(matching)/max(len(states), 1),
             sum(map(same, plain))/max(len(plain), 1), any(s["evidence"] for s in matching),
             any(s["close_ok"] for s in matching), any(s["line_ok"] for s in matching),
             len(matching) >= 2, all(s["status"] == "absent" for s in states),
             *(t and value is None for t in types), *(t and base[4] > 1 for t in types)]
    return value, base + list(map(float, extra))


@lru_cache(maxsize=1)
def model():
    weights = json.loads(MODEL.read_text())
    if weights["names"] != FEATURES:
        raise ValueError("Filing priority schema mismatch")
    return weights


def fit(rows):
    import numpy as np
    prior = json.loads(dial.WEIGHTS.read_text())
    start = np.array([prior["start"], *prior["each"], *([0.] * (len(FEATURES)-len(dial.NAMES)))])
    X = np.array([[1., *r["priority"]] for r in rows])
    y = np.array([int(r["candidate"] == "wrong") for r in rows])
    w = start.copy()
    penalty = np.eye(len(start)) * 2
    penalty[0, 0] = .1
    def objective(v):
        z = X @ v
        return np.sum(np.logaddexp(0, z) - y*z) + 0.5 * (v-start) @ penalty @ (v-start)

    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        delta = np.linalg.solve(X.T @ ((p*(1-p))[:, None]*X) + penalty, X.T @ (p-y) + penalty @ (w-start))
        if np.linalg.norm(delta) < 1e-8:
            break
        loss = objective(w)
        while objective(w - delta) > loss:
            delta *= .5
        w -= delta
    else:
        raise RuntimeError("Priority fit failed to converge")
    return dict(names=FEATURES, start=float(w[0]), each=w[1:].tolist(), questions=len(rows))


def scores(rows, weights):
    docs = defaultdict(list)
    for r in rows:
        docs[r["doc"]].append(r)
    return sorted((max(dial.risk(r["priority"], weights) for r in group), key,
                   any(r["candidate"] == "wrong" for r in group)) for key, group in docs.items())


def load(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def train(path, out):
    rows = load(path)
    if not rows or any(r.get("split") != "development" for r in rows):
        raise ValueError("Only development filings may be used to fit the review queue")
    folds = [int(r["doc"], 16) % 5 for r in rows]
    oof = []
    for i in range(5):
        w = fit([r for r, fold in zip(rows, folds) if fold != i])
        oof.extend(scores([r for r, fold in zip(rows, folds) if fold == i], w))
    oof.sort()
    cut = oof[int(.925 * len(oof))][0]
    print("Development OOF", len(oof), "docs. Threshold", cut, "wrong", sum(bad for s, _, bad in oof if s < cut))
    out.write_text(json.dumps(dict(fit(rows), threshold=cut, documents=len(oof)), indent=2) + "\n")


def report(rows):
    w = model()
    order = scores(rows, w)
    for setting in (w["threshold"], .02, .05, .10):
        accepted = [bad for s, _, bad in order if s < setting]
        print(f"Priority <{setting:.5f}  documents right/wrong/review "
              f"{len(accepted)-sum(accepted)}/{sum(accepted)}/{len(order)-len(accepted)}")
    frozen = json.loads(dial.WEIGHTS.read_text())
    by_doc = defaultdict(list)
    for r in rows:
        by_doc[r["doc"]].append(dial.risk(r["features"], frozen))
    k = sum(max(v) < .05 for v in by_doc.values())
    print("At original 5% dial volume", k, "documents, priority wrong", sum(bad for _, _, bad in order[:k]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--out", type=Path, default=MODEL)
    parser.add_argument("--replay", type=Path, default=Path("results/filings.jsonl.gz"))
    args = parser.parse_args()
    if args.fit:
        train(args.fit, args.out)
    else:
        report(load(args.replay))
