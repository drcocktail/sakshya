"""Rank existing Patram candidates. A score orders investigations, never proves a claim."""
import argparse
import hashlib
import json
import math
import re
from functools import lru_cache
from pathlib import Path

from sakshya import agree

MODEL = Path(__file__).with_name("ranker.json")
KEYS = ("first", "reason", "label")
FEATURES = ("bias", "null", "first", "reason", "label", "two", "three", "different",
            "malformed", "null_votes", "label_present", "label_support", "label_overlap",
            "all_digits", "money", "valid_code", "broken_code", "short", "long",
            "total", "date", "identifier", "null_and_label", "numeric_total", "date_pattern")


def state(raw):
    obj = agree.last_json(raw)
    if "answer" not in obj:
        return "invalid"
    if obj["answer"] is None or str(obj["answer"]).strip().lower() == "null":
        return "absent"
    return "value" if agree.given(raw) is not None else "invalid"


def candidates(question, calls):
    raw = [calls.get(k, {}).get("raw", "") for k in KEYS]
    values = [agree.given(x) for x in raw]
    states = [state(x) for x in raw]
    pool = list(dict.fromkeys(v for v, s in zip(values, states) if s != "invalid"))
    label = agree.named(calls) or ""
    words = lambda text: set(re.findall(r"\w{3,}", text.casefold())) - {"what", "the", "this", "for", "and"}
    overlap = bool(words(label) & words(question))
    total = bool(words(question) & {"total", "amount", "payable", "gross"})
    for value in pool:
        supports = [s != "invalid" and (v == value or agree.same(v, value)) for v, s in zip(values, states)]
        text = value or ""
        n = sum(supports)
        features = (1, value is None, *supports, n >= 2, n == 3, len(pool) > 1,
                    states.count("invalid"), states.count("absent"), bool(label), bool(label and supports[2]),
                    overlap and supports[2], text.isdigit(), agree.money(value) is not None, bool(agree.valid(value)),
                    bool(agree.broken(value)), len(text) < 4, len(text) > 22, total, "date" in words(question),
                    "number" in words(question), value is None and bool(label), total and any(c.isdigit() for c in text),
                    bool(re.search(r"\d+[-/.]\d+[-/.]\d+", text)))
        yield value, tuple(map(int, features))


@lru_cache(maxsize=1)
def weights():
    obj = json.loads(MODEL.read_text())
    if obj["features"] != list(FEATURES) or len(obj["weights"]) != len(FEATURES):
        raise ValueError("Candidate model and feature schema differ")
    return obj["weights"]


def rank(question, calls, coefficients=None):
    w = weights() if coefficients is None else coefficients
    scores = []
    for value, x in candidates(question, calls):
        z = sum(a*b for a, b in zip(w, x))
        scores.append((value, 1 / (1 + math.exp(-max(-50, min(50, z))))))
    return sorted(scores, key=lambda item: -item[1])


def fit(paths, out):
    """Training is opt-in and restricted to labelled practice rows. Never save text."""
    import numpy as np
    from sakshya.real import AADHAAR, right

    X, y, seen = [], [], set()
    for path in sorted(paths):
        with path.open() as stream:
            for line in stream:
                r = json.loads(line)
                q = r["q"]
                if q.get("split") != "practice":
                    raise ValueError("Training requires practice rows only")
                if q["set"] not in {"real-india", "real-abroad", "real-adbuys"} or q["doc"] in AADHAAR or q.get("unlabelled"):
                    continue
                key = (q["set"], q["id"])
                if key in seen:
                    raise ValueError("Duplicate training question")
                seen.add(key)
                for v, x in candidates(q["question"], r["calls"]):
                    X.append(x)
                    y.append(int(right(q, "answered" if v is not None else "absent", v)))
    if len(set(y)) != 2:
        raise ValueError("Need both correct and incorrect practice candidates")
    x = np.asarray(X, dtype=float)
    w = np.zeros(x.shape[1])
    penalty = np.eye(len(w)) * 2.0
    penalty[0, 0] = 0
    for _ in range(40):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -40, 40)))
        delta = np.linalg.solve(x.T @ ((p * (1-p))[:, None] * x) + penalty, x.T @ (p-y) + penalty @ w)
        w -= delta
        if np.linalg.norm(delta) < 1e-8:
            break
    fingerprint = hashlib.sha256(json.dumps(sorted(seen)).encode()).hexdigest()
    obj = dict(features=FEATURES, weights=w.round(10).tolist(), questions=len(seen), candidates=len(y),
               split="practice", training_ids_sha256=fingerprint)
    out.write_text(json.dumps(obj, indent=2) + "\n")
    print(f"{len(seen)} practice questions, {len(y)} candidates, {sum(y)} correct")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fit(args.paths, args.out)
