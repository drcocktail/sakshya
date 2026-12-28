"""Turn the evidence from the experiments into an outcome, with a scorecard anyone can read.

  python -m sakshya.weigh TRIAL.jsonl --out card.json      learn the points from practice pages
  python -m sakshya.weigh TRIAL.jsonl --card card.json     grade a run with a finished card

Each experiment either supports the answer or does not. Support is worth a whole number of points, never fewer than zero,
and an answer is given when its points reach the bar. The points come from one set of practice sellers and the bar from another.
"""

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np

from sakshya.bound import upper_bound
from sakshya.proofs import GSTIN, gstin_valid
from sakshya.real import alike, right
from sakshya.trial import candidates, given, last_json, spots, squeezed

VALUE = {
    "printed": "OCR finds the value on the page",
    "again": "reasoning about the page leads to the same value as reading it straight off",
    "close up": "the cut-out, enlarged and copied out by a read that was not told the value, holds the same characters",
    "alone": "with the value painted out, no other candidate steps forward",
    "duel": "it wins side by side against the other candidate, in both orders",
    "blind": "described without the question, it still answers the question",
    "rival fails": "the other candidate, described the same way, does not",
    "code": "it is a GSTIN and its check digit is right",
}
ABSENT = {
    "again": "reading straight off and reasoning both say outright that there is nothing",
    "closest fails": "the only candidate found, described without the question, does not answer it",
}


def evidence(calls, lines):
    """(outcome that is on trial, its value, what supports it)."""
    raw = lambda k: calls.get(k, {}).get("raw", "")
    reason = given(raw("reason"))
    fits = lambda k: last_json(raw(f"match {k}")).get("answers")
    value, rival, near = (candidates(calls)[k] for k in ("first", "rival", "closest"))
    if value is None:
        # A reply that was cut off says nothing about the page, so silence is not a finding.
        said = all("answer" in last_json(raw(k)) for k in ("reason", "again"))
        looked = reason is not None or "closest" in last_json(raw("closest"))
        return "absent", None, {"again": said and reason is None, "closest fails": looked and (near is None or fits("closest") is False)}
    alone = "without" in calls and (rival is None or alike(rival, value))
    won = last_json(raw("duel")).get("piece") == 1 and last_json(raw("duel swapped")).get("piece") == 2
    code = squeezed(value)
    return "answered", value, {
        "printed": bool(spots(lines, value)), "again": alike(reason, value), "close up": bool(code) and code in squeezed(raw("close up")), "alone": alone, "duel": alone or won, "blind": fits("first") is True,
        "rival fails": alone or fits("rival") is False, "code": bool(GSTIN.fullmatch(code) and gstin_valid(code))}


def broken_code(value):
    """Shaped like a GSTIN and failing its own arithmetic: some character is wrong, whoever misread it."""
    code = squeezed(value)
    return bool(GSTIN.fullmatch(code)) and not gstin_valid(code)


def settle(calls, lines, card):
    outcome, value, seen = evidence(calls, lines)
    points = sum(card[outcome]["points"].get(k, 0) for k, yes in seen.items() if yes)
    if outcome == "answered" and broken_code(value):
        return "person", None, "the check digit shows a character is wrong", points
    for_, not_ = ([k for k, yes in seen.items() if yes is want] for want in (True, False))
    names = VALUE if outcome == "answered" else ABSENT
    if outcome == "absent" and not all("answer" in last_json(calls.get(k, {}).get("raw", "")) for k in ("reason", "again")):
        return "person", None, "a reading was cut off or gave no clear reply", points
    if points >= card[outcome]["bar"]:
        return outcome, value, "; ".join(names[k] for k in for_ if card[outcome]["points"].get(k)), points
    return "person", None, "not shown: " + "; ".join(names[k] for k in not_ if card[outcome]["points"].get(k)), points


def points_for(seen, good, names, most=6, steps=4000):
    """Logistic regression with weights that cannot go below zero, rounded to whole points."""
    x, y = np.array([[float(s[n]) for n in names] for s in seen]), np.array(good, float)
    if len(set(good)) < 2:
        return {n: 1 for n in names}
    w, b = np.zeros(len(names)), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(x @ w + b)))
        w = np.maximum(0, w - 0.5 * (x.T @ (p - y) / len(y) + 0.003 * w))
        b -= 0.5 * float((p - y).mean())
    unit = w.max() / most or 1
    return {n: int(round(v / unit)) for n, v in zip(names, w)}


def bar_for(points, seen, good, spare):
    """The lowest bar at which wrong answers among those given stay within the allowance. Lower bars send fewer to a person."""
    total = [sum(points[k] for k, yes in s.items() if yes) for s in seen]
    best = sum(points.values()) + 1  # out of reach: send everything to a person
    for bar in sorted(set(total), reverse=True):
        kept = [g for t, g in zip(total, good) if t >= bar]
        if kept.count(False) <= spare * len(kept):
            best = bar
    return best


def build(rows, spare=0.005):
    from sakshya.learn import part_of

    card = {}
    for outcome, names in (("answered", VALUE), ("absent", ABSENT)):
        sides = collections.defaultdict(list)
        for r in rows:
            got, value, seen = evidence(r["calls"], r["lines"])
            if got == outcome and not broken_code(value):
                sides["bar" if part_of(r["q"]["group"]) == "settle" else "points"].append((seen, right(r["q"], got, value)))
        points = points_for(*map(list, zip(*sides["points"])), list(names)) if sides["points"] else {n: 1 for n in names}
        bar = bar_for(points, *map(list, zip(*sides["bar"])), spare) if sides["bar"] else sum(points.values()) + 1
        card[outcome] = dict(points=points, bar=bar, seen={k: len(v) for k, v in sides.items()})
    return card


def report(rows, card):
    groups = collections.defaultdict(list)
    for r in rows:
        status, value, why, _ = settle(r["calls"], r["lines"], card)
        plain = given(r["calls"]["again"]["raw"]) if "again" in r["calls"] else None
        for g in (r["q"]["set"], "all"):
            groups[g].append((status, right(r["q"], status, value), right(r["q"], "absent" if plain is None else "answered", plain), r, value, why))
    print(f"{'set':18}{'n':>6}{'plain Patram wrong':>20}{'given':>8}{'wrong':>7}{'person':>9}   wrong per 1,000 given, and its 95% bound")
    for g, x in sorted(groups.items()):
        kept = [y for y in x if y[0] != "person"]
        wrong = sum(not y[1] for y in kept)
        print(f"{g:18}{len(x):6}{sum(not y[2] for y in x):20}{len(kept):8}{wrong:7}{1 - len(kept) / len(x):9.1%}   " + (f"{1000 * wrong / len(kept):.1f}, {1000 * upper_bound(wrong, len(kept)):.1f}" if kept else "none given"))
    return groups["all"]


def main():
    from sakshya.learn import part_of

    p = argparse.ArgumentParser()
    p.add_argument("trials", nargs="+", type=Path)
    p.add_argument("--card", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--spare", type=float, default=0.005, help="wrong answers allowed among those given, on practice")
    p.add_argument("--failures", action="store_true")
    a = p.parse_args()
    rows = [r for r in (json.loads(l) for f in a.trials for l in f.read_text().splitlines()) if not r["q"].get("unlabelled")]
    if a.card:
        card = json.loads(a.card.read_text())
    else:
        assert all(r["q"]["split"] == "practice" for r in rows), "the card may only be learned from practice pages"
        card = build(rows, a.spare)
        a.out.write_text(json.dumps(card, indent=1))
        print(json.dumps(card, indent=1))
        print("\nsellers that set the bar, so slightly flattering")
        report([r for r in rows if part_of(r["q"]["group"]) == "settle"], card)
        print("\nall practice pages")
    for status, ok, _, r, value, why in report(rows, card):
        if a.failures and status != "person" and not ok:
            print(r["q"]["id"], repr(value), "| label", r["q"]["gold"], "|", why)


if __name__ == "__main__":
    main()
