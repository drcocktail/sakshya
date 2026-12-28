"""The dial: how likely is each answer to be wrong, so that the user can choose how much goes to a person.

The frozen rules give one operating point. This gives the rest of the curve. A small logistic fit turns the evidence already saved for an answer
into a chance of being wrong. It never changes an answer the rules gave, and at the "rules" setting nothing changes at all.
"""

import json
import math
from pathlib import Path

from sakshya import agree, together

WEIGHTS = Path(__file__).with_name("dial.json")
NAMES = ["rules accept", "rules say absent", "share of reads", "all reads agree", "values seen", "pages that agree", "pages that differ", "first read agrees", "nothing read",
         "sums doubt", "truth doubt", "different pages", "close look failed", "money", "more pages", "read together", "read together agrees", "not all pages read"]
SUMS = ("the amounts on the page do not add up", "the summary amounts do not add up", "the amount in words is a different amount")
TRUTH = ("the check digit", "no longer stands", "tells the reader", "invalid Indian state code", "the read is zero", "different states", "share state", "both read as")


def best(states, out, reads=None):
    """(the answer to show, how many reads gave it, how many reads there were). It is the rules' own answer whenever they gave one."""
    votes = []
    for s in states:
        found = [v for v in [s["answer"], s["candidate"]] if v is not None]
        weight = max(1, s["agreed_count"])
        votes += [(found[0], weight)] if found else []
        votes += [(r["value"], 1) for r in s["rivals"]]
    if reads:
        votes += [(v, 1) for i in range(5) if (v := agree.given(reads["calls"].get(f"whole {i}", {}).get("raw", ""))) is not None]
    groups = []
    for v, n in votes:
        for g in groups:
            if together.same(g[0], v):
                g[1] += n
                break
        else:
            groups.append([v, n])
    total = sum(n for _, n in groups)
    if out["status"] == "answered":
        return out["answer"], sum(n for v, n in groups if together.same(v, out["answer"])), total, len(groups)
    if out["status"] == "absent" or not groups:
        return None, 0, total, len(groups)
    v, n = max(groups, key=lambda g: g[1])
    return v, n, total, len(groups)


def evidence(states, out, pages_total, reads=None):
    """(answer, features in the order of NAMES)."""
    answer, n, total, kinds = best(states, out, reads)
    whys = [s["why"] or "" for s in states if s["status"] in ("person", "faulty")] + [out["why"] or ""]
    has = lambda words: any(w in y for w in words for y in whys)
    said = [s["answer"] for s in states if s["status"] == "answered"]
    whole = [agree.given(reads["calls"].get(f"whole {i}", {}).get("raw", "")) for i in range(5)] if reads else []
    plain = next((s["plain"] for s in states if s["plain"] is not None), None)
    share = n / total if total else 0
    return answer, [float(x) for x in (
        out["status"] == "answered", out["status"] == "absent", share, share == 1, min(kinds, 5), min(3, sum(together.same(v, answer) for v in said)),
        min(3, sum(not together.same(v, answer) for v in said)), together.same(plain, answer) or (plain is None and answer is None), total == 0, has(SUMS),
        out["status"] == "faulty" or has(TRUTH), has(("different verified values",)), has(("a close look did not show",)),
        answer is not None and agree.money(answer) is not None, math.log(max(1, len(states))), bool(reads),
        sum(together.same(v, answer) for v in whole) / 5 if whole else 0, len(states) != pages_total)]


def risk(features, weights=None):
    """The chance that the answer is wrong."""
    w = weights or json.loads(WEIGHTS.read_text())
    z = w["start"] + sum(a * b for a, b in zip(w["each"], features))
    return 1 / (1 + math.exp(-max(-30, min(30, z))))
