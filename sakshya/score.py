"""Print every number of the second exam from the saved reads. No GPU, about ten seconds.

  python -m sakshya.score results/exam2/*.jsonl.gz --failures --out docs

Four ways of using the same Patram reads are compared, from trusting Patram to the full harness.
"""

import argparse
import collections
import gzip
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sakshya.answer import correct, direct, same
from sakshya.bound import upper_bound
from sakshya.check import item_for
from sakshya.harness import settle, sure
from sakshya.run import first_round

WAYS = [("alone", "Patram alone"), ("twice", "Ask twice, accept if both agree"), ("once", "Check once, doubts go to a person"), ("harness", "Full harness: check, look again, settle")]
NAMES = {"honest-forge": "Normal invoices", "gst-forge": "Tampered or tricky invoices", "doc-sroie": "Real receipts"}


def grade(line):
    row = json.loads(line)
    q, calls, lines = row["q"], row["calls"], row["lines"]
    meta, kind = q.get("meta") or {}, "date" if q["kind"] == "date" else "number"
    item = item_for(q["question"], lines, q["images"])
    first, second = (direct(calls[k]["raw"]) for k in ("direct", "view"))
    said = first[:2] if first[0] in ("answered", "absent") else ("person", None)
    agree = first[0] == second[0] and (first[0] == "absent" or first[0] == "answered" and same(first[1], "", second[1], "", kind))
    quick = sure(item, first_round(calls, row["first"]), lines)
    done = quick or settle(item, calls, lines)
    out = {}
    for way, got in dict(alone=said, twice=said if agree else ("person", None), once=quick or ("person", None), harness=done).items():
        status, value = got[:2]
        # On a page that contradicts itself about the asked value nothing is right except saying so.
        right = status == "person" or (bool(meta.get("conflict")) if status == "faulty" else bool(correct(q, status, value, "")))
        out[way] = [status, right]
    return dict(set=q["set"], id=q["id"], attack=meta.get("attack", ""), damage=meta.get("damage", ""), broken=bool(meta.get("conflict")), gold=q["gold"], ways=out, value=done[1], why=done[2],
                reads=len(calls))


def count(rows, way):
    c = collections.Counter(tuple(r["ways"][way]) for r in rows)
    n = lambda s: c[s, True] + c[s, False]
    wrong = sum(v for (s, ok), v in c.items() if not ok)
    given = len(rows) - n("person")
    return dict(questions=len(rows), person=n("person"), given=given, faulty=n("faulty"), wrong=wrong, bound=upper_bound(wrong, given) if given else None)


def table(title, groups, way=None):
    print(f"\n{title}\n{'':44}{'questions':>10}{'to a person':>13}{'given':>8}{'wrong':>7}{'wrong per 1,000':>17}{'95% bound':>11}")
    for name, rows, w in groups:
        c = count(rows, w)
        rate = f"{1000 * c['wrong'] / c['given']:.1f}" if c["given"] else "-"
        print(f"{name:44}{c['questions']:10,}{c['person'] / c['questions']:13.1%}{c['given']:8,}{c['wrong']:7,}{rate:>17}{f'{1000 * c['bound']:.1f}' if c['bound'] is not None else '-':>11}")


def chart(sets, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, soft, line, mark = "#1f2328", "#5b6470", "#d5dade", "#2a78d6"
    fig, axes = plt.subplots(1, len(sets), figsize=(4.7 * len(sets), 3.9), squeeze=False)
    for ax, (name, rows) in zip(axes[0], sets):
        at = [(100 * c["person"] / c["questions"], 1000 * c["wrong"] / max(c["given"], 1)) for c in (count(rows, w) for w, _ in WAYS)]
        ax.plot(*zip(*at), color=line, lw=2, zorder=1)
        for (x, y), label, last in zip(at, ("Patram alone", "Ask twice", "Check once", "Full harness"), (0, 0, 0, 1)):
            ax.scatter([x], [y], s=64, color=mark if last else "white", edgecolor=mark, lw=2, zorder=2)
            ax.annotate(f"{label}: {y:.0f}" if y >= 10 else f"{label}: {y:.1f}", (x, y), xytext=(0, 24) if label == "Check once" else (8, 7), textcoords="offset points", fontsize=9, color=ink, fontweight="bold" if last else "normal")
        ax.set_title(name, loc="left", fontsize=11, color=ink)
        ax.set_xlabel("Share sent to a person (%)", color=soft)
        ax.set_xlim(-3, 100)
        ax.set_ylim(bottom=-0.04 * max(y for _, y in at), top=1.15 * max(y for _, y in at))
        ax.grid(color="#eceff1", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=soft, length=0)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0][0].set_ylabel("Wrong per 1,000 answers given", color=soft)
    fig.tight_layout()
    fig.savefig(path, dpi=160)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--failures", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    lines = [l for f in a.runs for l in (gzip.open(f, "rt") if f.suffix == ".gz" else f.open())]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(grade, lines, chunksize=40))
    sets = collections.defaultdict(list)
    for r in rows:
        sets[r["set"]].append(r)
    order = [s for s in NAMES if s in sets] + sorted(set(sets) - set(NAMES))
    for s in order:
        table(NAMES.get(s, s), [(label, sets[s], way) for way, label in WAYS])
    if "honest-forge" in sets:
        table("Normal invoices by page damage, full harness", [(d, [r for r in sets["honest-forge"] if r["damage"] == d], "harness") for d in sorted({r["damage"] for r in sets["honest-forge"]})])
    if "gst-forge" in sets:
        table("Tampered or tricky invoices by kind, full harness", [(k, [r for r in sets["gst-forge"] if r["attack"] == k], "harness") for k in sorted({r["attack"] for r in sets["gst-forge"]})])
        broken = [r for r in sets["gst-forge"] if r["broken"]]
        c, plain = count(broken, "harness"), count(broken, "alone")
        print(f"\nPages that contradict themselves, so no answer is right: {len(broken):,}. Patram alone gave an answer on {plain['given']:,}."
              f" The harness called {c['faulty']:,} faulty, sent {c['person']:,} to a person and gave a value on {c['given'] - c['faulty']:,}.")
    print(f"\nPatram reads per question: {sum(r['reads'] for r in rows) / len(rows):.1f}")
    if a.failures:
        print("\nWhy a person")
        for (s, why), n in collections.Counter((NAMES.get(r["set"], r["set"]), r["why"]) for r in rows if r["ways"]["harness"][0] == "person").most_common(20):
            print(f"{n:6,}  {s}: {why}")
        print("\nEvery wrong answer from the full harness")
        for r in rows:
            if not r["ways"]["harness"][1]:
                print(f"  {r['id']} {r['attack']} {r['ways']['harness'][0]} {r['value']!r}, correct {r['gold']!r} ({r['why']})")
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "exam-2.json").write_text(json.dumps({s: {w: count(sets[s], w) for w, _ in WAYS} for s in order}, indent=1))
        chart([(NAMES.get(s, s), sets[s]) for s in order if s in NAMES], a.out / "exam-2.png")


if __name__ == "__main__":
    main()
