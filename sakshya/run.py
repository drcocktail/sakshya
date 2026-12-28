"""Run the whole harness over a manifest and grade it: straighten, OCR, read, check, look again, settle.

  python -m sakshya.run MANIFEST.jsonl --images FOLDER --scratch PAGES --prepare                straighten and OCR, no GPU
  python -m sakshya.run MANIFEST.jsonl --scratch PAGES --model MODEL --out RUN.jsonl            needs a GPU, resumes
  python -m sakshya.run --grade RUN                                                regrade saved reads, no GPU
"""

import argparse
import asyncio
import collections
import faulthandler
import gzip
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from PIL import Image, ImageOps

from sakshya.answer import correct
from sakshya.bound import upper_bound
from sakshya.check import item_for
from sakshya.harness import answer, settle, straighten, sure
from sakshya.ocr import read, upright


def prepare(name, source, target):
    image, lines = upright(ImageOps.exif_transpose(Image.open(source / name)).convert("RGB"), target / name)
    level = straighten(image)
    if level is image:
        return name, lines
    level.save(target / name, quality=95)
    return name, read(target / name)


def first_round(calls, order):
    return {k: calls[k] for k in order if k in calls}


def grade(row):
    """Settle again from the saved reads, then compare with the correct answer, which nothing before this line sees."""
    q, lines, calls = row["q"], row["lines"], row["calls"]
    item = item_for(q["question"], lines, q["images"])
    done = sure(item, first_round(calls, row["first"]), lines) or settle(item, calls, lines)
    status, value, why = done
    conflict = bool((q.get("meta") or {}).get("conflict"))
    right = status == "person" or (conflict if status == "faulty" else correct(q, status, value, ""))
    return dict(set=q["set"], kind=(q.get("meta") or {}).get("attack", ""), id=q["id"], status=status, value=value, why=why, right=bool(right), gold=q["gold"], looks=1 if len(calls) == len(row["first"]) else 2)


def report(graded, failures):
    groups = collections.defaultdict(list)
    for g in graded:
        groups[g["set"] + ("/" + g["kind"] if "forge" in g["set"] else "")].append(g)
    print(f"{'set':22}{'n':>6}{'answered':>10}{'wrong':>7}{'absent':>8}{'wrong':>7}{'faulty':>8}{'wrong':>7}{'person':>9}   wrong per 1,000 given, 95% bound")
    for name, rows in sorted(groups.items()):
        c = collections.Counter((g["status"], g["right"]) for g in rows)
        n = lambda s: c[s, True] + c[s, False]
        given, wrong = len(rows) - n("person"), sum(c[s, False] for s in ("answered", "absent", "faulty"))
        print(f"{name:22}{len(rows):6}{n('answered'):10}{c['answered', False]:7}{n('absent'):8}{c['absent', False]:7}{n('faulty'):8}{c['faulty', False]:7}{n('person') / len(rows):9.1%}   {f'{1000 * upper_bound(wrong, given):.1f}' if given else 'none given'}")
    if failures:
        print("\nwhy a person")
        for (name, why), k in collections.Counter((g["set"] + "/" + g["kind"], g["why"]) for g in graded if g["status"] == "person").most_common(25):
            print(f"{k:5} {name} {why}")
        print("\nwrong")
        for g in graded:
            if not g["right"]:
                print(g["id"], g["kind"], g["status"], repr(g["value"]), "|", g["why"], "| correct", g["gold"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifests", nargs="*", type=Path)
    p.add_argument("--grade", nargs="+", type=Path)
    p.add_argument("--images", type=Path)
    p.add_argument("--model", default="model")
    p.add_argument("--out", type=Path)
    p.add_argument("--scratch", type=Path, help="folder for the straightened pages")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--open", type=int, default=64)
    p.add_argument("--failures", action="store_true")
    p.add_argument("--prepare", action="store_true")
    a = p.parse_args()
    if a.grade:
        rows = [json.loads(l) for f in a.grade for l in (gzip.open(f, "rt") if f.suffix == ".gz" else f.open())]
        with ProcessPoolExecutor(a.workers) as pool:
            return report(list(pool.map(grade, rows, chunksize=40)), a.failures)
    items = [json.loads(l) for m in a.manifests for l in m.read_text().splitlines()]
    if a.prepare:
        # A separate step on purpose: starting the model from a process that already ran a pool of workers can hang.
        a.scratch.mkdir(parents=True, exist_ok=True)
        names, start = sorted({n for q in items for n in q["images"]}), time.monotonic()
        with ProcessPoolExecutor(a.workers) as pool:
            ocr = dict(pool.map(partial(prepare, source=a.images, target=a.scratch), names))
        (a.scratch / "ocr.json").write_text(json.dumps(ocr, ensure_ascii=False))
        return print(f"{len(names)} pages straightened and read by OCR in {time.monotonic() - start:.0f}s", flush=True)
    ocr = json.loads((a.scratch / "ocr.json").read_text())
    rows = [json.loads(l) for l in a.out.read_text().splitlines()] if a.out.exists() else []
    done = {(x["q"]["set"], x["q"]["id"], x["q"]["question"]) for x in rows}
    items = [q for q in items if (q["set"], q["id"], q["question"]) not in done]
    from sakshya.fast import Fast
    from sakshya.signals import plan

    faulthandler.dump_traceback_later(360, exit=True)  # a model that has not started by now is stuck
    model, graded = Fast(a.model), [grade(x) for x in rows]
    faulthandler.cancel_dump_traceback_later()
    print("model ready", flush=True)
    start = time.monotonic()

    async def one(q, gate):
        async with gate:
            lines = [l for n in q["images"] for l in ocr[n]]
            item = item_for(q["question"], lines, q["images"])
            images = await asyncio.to_thread(lambda: [Image.open(a.scratch / n).convert("RGB") for n in q["images"]])
            first = [c[0] for c in plan(item, images)]
            done = await answer(model.one, item, lines, images)
            return dict(q=q, lines=lines, calls=done["calls"], first=first + (["pick"] if "list" in first else []))

    async def everything(f):
        gate = asyncio.Semaphore(a.open)
        for i, task in enumerate(asyncio.as_completed([one(q, gate) for q in items]), 1):
            row = await task
            print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
            graded.append(grade(row))
            if i % 100 == 0 or i == len(items):
                print(f"{i} questions, {(time.monotonic() - start) / i:.2f} s each", flush=True)

    with a.out.open("a", encoding="utf-8") as f:
        model.loop.run_until_complete(everything(f))
    model.close()
    report(graded, a.failures)


if __name__ == "__main__":
    main()
