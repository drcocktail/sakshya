"""Recompute every published number from the saved raw Patram reads and OCR lines. Needs no GPU.

Each question goes through the same path as app.py: typed words and page in, status out. The correct
answer is read only here, for grading.

  python -m sakshya.evaluate results                  every set, the tables and the chart
  python -m sakshya.evaluate results --failures       also list every wrong accept and wrong "not on the page"
"""

import argparse
import collections
import gzip
import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sakshya.answer import correct
from sakshya.bound import upper_bound
from sakshya.check import item_for
from sakshya.decide import decide
from sakshya.features import record

STEPS = ["Patram alone", "two reads agree", "+ OCR finds the text", "+ whole-page read agrees", "Sakshya, all checks"]


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        yield from map(json.loads, f)


def confidence(call):
    """Patram's lowest token probability inside the answer value."""
    if "pieces" not in call:
        return None
    text, spans = "", []
    for t in call["pieces"]:
        spans.append((len(text), len(text) + len(t)))
        text += t
    m = re.search(r'"answer"\s*:\s*', text)
    lo = m.end() if m else 0
    return min(p for p, (a, b) in zip(call["logp"], spans) if b > lo)


def grade(job):
    q, lines = job
    calls = q["calls"]
    r = record(item_for(q["question"], lines, q["images"]), calls, lines)
    state, answer = r["direct"][:2]
    status, why = decide(r)
    said = {"answered": "accept", "absent": "abstain"}.get(state, "review")  # what plain Patram returns
    two = said if r["view_agrees"] else "review"
    seen = two if state != "answered" or r["printed"] else "review"
    whole = seen if r.get("page_agrees" if state == "answered" else "page_absent") else "review"
    return dict(set=q["set"], id=q["id"], doc=q["doc"], meta=q.get("meta") or {}, right=correct(q, *r["direct"]), answer=answer, gold=q["gold"],
                question=q["question"], image=q["images"][0], why=why, steps=[said, two, seen, whole, status], confidence=confidence(calls["direct"]))


def count(graded, step=-1):
    c = collections.Counter()
    for g in graded:
        s = g["steps"][step]
        c[s] += 1
        c["wrong " + s] += s != "review" and not g["right"]
    n = len(graded)
    given = c["accept"] + c["abstain"]
    return dict(questions=n, accepted=c["accept"], wrong_accepted=c["wrong accept"], not_on_page=c["abstain"], wrong_not_on_page=c["wrong abstain"],
                to_person=n - given, share_to_person=round((n - given) / n, 4), given=given, wrong=c["wrong accept"] + c["wrong abstain"])


def curve(graded):
    """Accept by Patram's confidence alone, for every threshold: (share to a person, share wrong among given)."""
    got = sorted(((g["confidence"], g["right"]) for g in graded if g["confidence"] is not None and g["steps"][0] != "review"), reverse=True)
    out, wrong = [], 0
    for i, (p, right) in enumerate(got, 1):
        wrong += not right
        if i == len(got) or got[i][0] != p:
            out.append((1 - i / len(graded), wrong / i, i, wrong))
    return out


def table(head, body):
    body = [[f"{x:,}" if isinstance(x, int) else str(x) for x in r] for r in body]
    width = [max(len(r[i]) for r in [head] + body) for i in range(len(head))]
    for r in [head, ["-" * w for w in width]] + body:
        print("| " + " | ".join(x.ljust(w) if i == 0 else x.rjust(w) for i, (x, w) in enumerate(zip(r, width))) + " |")
    print()


def percent(x, places=1):
    return f"{100 * x:.{places}f}%"


def chart(sets, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "sans-serif", "font.size": 10, "svg.fonttype": "none", "svg.hashsalt": "sakshya"})
    ink, soft, ours, base = "#1d1f3d", "#5b5e7a", "#4a50c8", "#c2571a"
    fig, axes = plt.subplots(1, len(sets), figsize=(5.2 * len(sets), 4.1), squeeze=False)
    for ax, (name, graded) in zip(axes[0], sets.items()):
        line = curve(graded)
        points = [count(graded, i) for i in range(len(STEPS))]
        x = [100 * p["share_to_person"] for p in points]
        y = [100 * p["wrong"] / max(1, p["given"]) for p in points]
        if line:
            keep = [p for p in line if p[2] >= 50]
            ax.plot([100 * p[0] for p in keep], [100 * p[1] for p in keep], color=base, lw=2, label="Patram's own confidence, every threshold")
        ax.plot(x, y, color=ours, lw=2, marker="o", ms=8, mec="white", mew=1.5, label="Sakshya, adding one check at a time", clip_on=False, zorder=3)
        for i in (0, len(STEPS) - 1):
            p = points[i]
            note = f"{STEPS[i]}\n{p['wrong']:,} wrong of {p['given']:,}"
            up = i == 0
            ax.annotate(note, (x[i], y[i]), textcoords="offset points", xytext=(10, 4) if up else (12, 8), ha="left", color=ink, fontsize=9)
        ax.set_xlim(0, 100)
        ax.set_ylim(0, max(max(y), 1) * 1.18)
        ax.set_title(name, loc="left", color=ink, fontweight="bold")
        ax.set_xlabel("Sent to a person (%)", color=soft)
        ax.set_ylabel("Wrong among answers given (%)", color=soft)
        ax.grid(axis="y", color="#e4e5ec", lw=0.8)
        ax.tick_params(colors=soft, length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b9bbca")
    axes[0][0].legend(loc="upper center", bbox_to_anchor=(0.5 * len(sets) + 0.05 * (len(sets) - 1), -0.17), ncol=2, frameon=False, labelcolor=ink)
    fig.savefig(path, bbox_inches="tight", dpi=160, metadata={"Date": None} if str(path).endswith("svg") else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--failures", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, default=Path("docs"))
    a = p.parse_args()
    files = sorted(f for f in a.folder.glob("*.jsonl.gz") if not f.name.startswith("ocr-"))
    jobs = []
    for f in files:
        ocr = {r["image"]: r["lines"] for r in rows(a.folder / f"ocr-{f.name}")}
        jobs += [(q, [l for n in q["images"] for l in ocr[n]]) for q in rows(f)]
    with ProcessPoolExecutor(a.workers) as pool:
        graded = list(pool.map(grade, jobs, chunksize=100))
    sets = collections.OrderedDict()
    for g in graded:
        sets.setdefault(g["set"], []).append(g)

    head = ["Set", "Questions", "Accepted", "Wrong", "Not on the page", "Wrong", "Sent to a person", "95% upper bound on wrong accepts"]
    out, body = {}, []
    for name, gs in sets.items():
        c = count(gs)
        # The bound needs independent questions, so it is given only where every page has one question.
        single = len({g["doc"] for g in gs}) == len(gs)
        c["upper_bound"] = round(upper_bound(c["wrong_accepted"], c["accepted"]), 6) if single and c["accepted"] else None
        c["steps"] = {s: count(gs, i) for i, s in enumerate(STEPS)}
        c["checks"] = dict(collections.Counter(g["why"][0] for g in gs if g["steps"][-1] == "review").most_common())
        out[name] = c
        body.append([name, c["questions"], c["accepted"], c["wrong_accepted"], c["not_on_page"], c["wrong_not_on_page"],
                     percent(c["share_to_person"]), percent(c["upper_bound"], 3) if c["upper_bound"] is not None else "several per page"])
    print("Final status of every question\n")
    table(head, body)

    print("What each check adds: wrong / given (sent to a person)\n")
    table(["Set"] + STEPS, [[name] + [f"{s['wrong']:,} / {s['given']:,} ({percent(s['share_to_person'], 0)})" for s in c["steps"].values()] for name, c in out.items()])

    print("Patram's own confidence, set to send the same share to a person\n")
    body = []
    for name, gs in sets.items():
        line, c = curve(gs), out[name]
        if line:
            near = min(line, key=lambda q: abs(q[2] - c["given"]))
            c["confidence_same_share"] = dict(given=near[2], wrong=near[3])
            body.append([name, f"{near[3]:,} wrong of {near[2]:,}", f"{c['wrong']:,} wrong of {c['given']:,}"])
    table(["Set", "Confidence threshold", "Sakshya"], body)

    for key, title in (("attack", "Attacks by type"), ("damage", "Generated pages by damage"), ("words", "Generated pages by label wording")):
        groups = collections.defaultdict(list)
        for g in graded:
            if key in g["meta"] and g["set"] in ("honest", "attacks"):
                groups[g["set"], g["meta"][key]].append(g)
        if groups:
            print(title + "\n")
            cs = {k: (count(v), count(v, 1)) for k, v in sorted(groups.items())}
            out["by " + key] = {" / ".join(k): v[0] for k, v in cs.items()}
            table(["Set", key, "Questions", "Two reads agree: wrong / given", "Sakshya: wrong / given", "Sent to a person"],
                  [[k[0], k[1], c["questions"], f"{t['wrong']:,} / {t['given']:,}", f"{c['wrong']:,} / {c['given']:,}", percent(c["share_to_person"])] for k, (c, t) in cs.items()])

    bad = [g for g in graded if g["steps"][-1] != "review" and not g["right"]]
    out["failures"] = [{k: g[k] for k in ("set", "id", "image", "question", "answer", "gold", "why", "meta")} | dict(status=g["steps"][-1]) for g in bad]
    print(f"{len(bad)} wrong in total" + ("" if a.failures else ", listed in docs/results.json"))
    if a.failures:
        for g in bad:
            print(f"  {g['set']} {g['id']}: {g['steps'][-1]}, answered {g['answer']!r}, correct {g['gold']!r} ({g['why'][0]})")
    a.out.mkdir(exist_ok=True)
    (a.out / "results.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    shown = {t: sets[n] for n, t in (("honest", "Ordinary invoices"), ("attacks", "Invoices built to mislead")) if n in sets}
    chart(shown or dict(list(sets.items())[:2]), a.out / "tradeoff.png")


if __name__ == "__main__":
    main()
