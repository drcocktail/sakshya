"""The second round for questions already read once. Any number of independent jobs can run this side by side: each takes the next free share.

python -m sakshya.second READS.jsonl... --pages FOLDER --out FOLDER --pair FOLDER
Rows that the first round settled are left alone. OUT/<share>.jsonl holds only the new replies; share after share is claimed, so nothing is done twice."""

import argparse
import asyncio
import gzip
import json
import os
import time
from pathlib import Path

from PIL import Image

from sakshya import agree

SHARE = 24


def claim(folder, name, stale=240):
    """Take a share. One whose job has shown no sign of life for a while is taken over."""
    mine = folder / f"{name}.claim"
    try:
        if time.time() - mine.stat().st_mtime < stale:
            return None
        mine.rename(folder / f"{name}.left-{os.getpid()}-{time.time():.0f}")
    except FileNotFoundError:
        pass
    try:
        os.close(os.open(mine, os.O_CREAT | os.O_EXCL))
        return mine
    except FileExistsError:
        return None


async def share(ask, rows, pages, mine, out, gate):
    async def one(r):
        async with gate:
            q = r["q"]
            page = await asyncio.to_thread(lambda: Image.open(pages / q["images"][0]).convert("RGB"))
            try:
                calls = await agree.look_again(ask, q["question"], r["calls"], r["lines"], page)
            except RuntimeError:  # the engine is gone: leave the share for another job
                raise
            except Exception as e:  # it stays with a person, and the share is marked so that it can be asked again
                print("LEFT OUT", q["set"], q["id"], type(e).__name__, e, flush=True)
                return dict(key=[q["set"], q["id"]], calls={}, left_out=f"{type(e).__name__}: {e}"[:200])
        return dict(key=[q["set"], q["id"]], calls={k: v for k, v in calls.items() if k not in r["calls"]})

    async def alive():
        while True:
            mine.touch()
            await asyncio.sleep(30)

    beat = asyncio.create_task(alive())
    try:
        made = await asyncio.gather(*map(one, rows))
    finally:
        beat.cancel()
    part = out.with_suffix(f".part-{os.getpid()}")
    part.write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in made))
    part.replace(out)
    return len(made)


async def work(ask, rows, pages, folder, at_once):
    gate, running, count, start = asyncio.Semaphore(at_once), set(), 0, time.monotonic()
    todo = [(f"{i // SHARE:04d}", rows[i:i + SHARE]) for i in range(0, len(rows), SHARE)]
    while True:
        left = [(n, x) for n, x in todo if not (folder / f"{n}.jsonl").exists()]
        for n, x in left:
            if len(running) < 3 and (mine := claim(folder, n)):
                running.add(asyncio.create_task(share(ask, x, pages, mine, folder / f"{n}.jsonl", gate)))
        if not running:
            if not left:
                return
            await asyncio.sleep(10)  # another job holds the last shares: stay, in case it dies
            continue
        done, running = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
        count += sum(d.result() for d in done)
        print(f"{time.strftime('%H:%M:%S')} {count} questions looked at again, {60 * count / (time.monotonic() - start):.0f} a minute, {len(left)} shares were left", flush=True)


def stopped_rows(files):
    rows = {}
    for f in files:
        for n, text in enumerate(gzip.open(f, "rt") if f.suffix == ".gz" else f.open(), 1):
            try:
                r = json.loads(text)
            except ValueError:  # the last line of a job that was cut short: the question was asked again elsewhere
                print(f"NOT READ {f} line {n}", flush=True)
                continue
            rows[r["q"]["set"], r["q"]["id"]] = r
    some = [r for r in rows.values() if agree.stopped(agree.eased(r["calls"], r["lines"]), r["lines"])]
    return sorted(some, key=lambda r: (r["q"]["set"], r["q"]["doc"], r["q"]["id"]))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reads", nargs="+", type=Path)
    p.add_argument("--pages", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--pair", type=Path)
    p.add_argument("--model", default="model")
    p.add_argument("--at-once", type=int, default=64)
    p.add_argument("--old", action="store_true", help="the first two-card engine")
    p.add_argument("--options", type=json.loads, default={})
    a = p.parse_args()
    if a.pair:
        if a.old:
            from sakshya.pair import connect
        else:
            from sakshya.swift import connect

        model = connect(a.model, a.pair, **a.options)
        if model is None:
            return
    else:
        from sakshya.fast import Fast

        model = Fast(a.model)
    a.out.mkdir(parents=True, exist_ok=True)
    rows = stopped_rows(a.reads)
    print(f"{len(rows)} questions were stopped by one check", flush=True)
    model.loop.run_until_complete(work(model.one, rows, a.pages, a.out, a.at_once))
    model.close()


if __name__ == "__main__":
    main()
