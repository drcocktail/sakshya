"""Time the fast engine on real questions, at several settings, with Patram loaded once. Both halves run this.

python -m sakshya.speed QUESTIONS.jsonl FOLDER --ways '[{"bits": 8}, {"bits": 4, "blanks": 0.1}]'
QUESTIONS holds rows of an earlier run (q, lines, calls). The replies go to FOLDER/<way>.jsonl in the same form, so that agree.py can settle and score them.
"""

import argparse
import asyncio
import collections
import json
import time
from pathlib import Path

import torch
from PIL import Image

from sakshya import agree
from sakshya.pair import connect, facts, load, meet, used
from sakshya.swift import Engine, Swift, second_half


# The reasoning read as a short table instead of an essay. Not in use: here to be measured.
BRIEF = ("Question about this document: {q}\n\nList every printed value that might answer it, five at most: the value as printed, the words printed beside it, and"
         " whether it fits or, in a few words, why not. Another document's number, another party's number and a value that no longer stands do not fit."
         + agree.NOTE + '{lessons}\n\nReturn only JSON {{"seen": [["value", "words beside it", "fits, or why not"]], "answer": the value that answers the question'
         " exactly, copied as printed, or null}}")


def compare(old, new):
    """Of the reads made in both runs, how many gave the same value, and the same words throughout."""
    n = collections.Counter()
    for k in old.keys() & new.keys():
        for r in old[k]["calls"].keys() & new[k]["calls"].keys():
            a, b = old[k]["calls"][r]["raw"], new[k]["calls"][r]["raw"]
            n[r, "all"] += 1
            n[r, "same words"] += a == b
            n[r, "same value"] += a == b or (agree.given(a) is not None and agree.same(agree.given(a), agree.given(b))) or agree.given(a) is agree.given(b) is None
    return "  ".join(f"{r}: {n[r, 'same value']}/{n[r, 'all']} values, {n[r, 'same words']} word for word" for r in ("first", "label", "reason") if n[r, "all"])


def run(e, old, pages, at_once, count, folder, name, say):
    """Every question of an earlier run, asked again of engine e."""
    gate, t, new = asyncio.Semaphore(at_once), time.monotonic(), {}

    async def one(r):
        async with gate:
            q = r["q"]
            page = await asyncio.to_thread(lambda: Image.open(pages / q["images"][0]).convert("RGB"))
            calls = await agree.look(e.one, q["question"], r["lines"], page)
            new[q["id"]] = dict(q=q, lines=r["lines"], calls=calls)

    async def everything():
        await asyncio.gather(*(one(r) for r in list(old.values())[:count]))

    e.loop.run_until_complete(everything())
    s = time.monotonic() - t
    e.close()
    (folder / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new.values()))
    say(f"=== {name}: {len(new)} questions in {s:.0f} s, {60 * len(new) / s:.1f} a minute\n=== {name}: {compare(old, new)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("questions", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--ways", type=json.loads, default=[{}])
    p.add_argument("--pages", type=Path, default=Path("pages"))
    p.add_argument("--model", default="model")
    p.add_argument("--meet", type=Path, required=True)
    p.add_argument("--at-once", type=int, default=48)
    p.add_argument("--count", type=int)
    p.add_argument("--old", action="store_true", help="time the first two-card engine instead")
    a = p.parse_args()
    old = {r["q"]["id"]: r for r in map(json.loads, a.questions.open())}
    a.folder.mkdir(parents=True, exist_ok=True)
    if a.old:
        e = connect(a.model, a.meet)
        if e:
            run(e, old, a.pages, a.at_once, a.count, a.folder, "old", lambda s: print(s, flush=True))
        return
    say = lambda s: print(s, flush=True)
    say(facts("cuda:0"))
    first, wire = meet(a.meet, say)
    half, model = load(a.model, first, 15 / 32, "cuda:0", torch.float16, Swift)
    torch.cuda.empty_cache()
    say(f"{'first' if first else 'second'} half loaded, card {used('cuda:0')}")
    for way in a.ways:
        half.K = half.V = half.Ks = half.Vs = None  # make room for the next arena
        half.recorded, half.pool = {}, None
        torch.cuda.empty_cache()
        if not first:
            second_half(wire, half, say)
            continue
        long, brief = agree.REASON, way.pop("brief", False)
        agree.REASON = BRIEF if brief else long
        e = Engine(wire, half, model, a.model, **way)
        name = "-".join(f"{k}{v}" for k, v in way.items()) + "-brief" * brief or "plain"
        say(f"\n=== {name}: {e.room()}")
        run(e, old, a.pages, a.at_once, a.count, a.folder, name, say)
        agree.REASON = long


if __name__ == "__main__":
    main()
