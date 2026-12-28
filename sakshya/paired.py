"""Paired active-policy experiment. Replay each baseline, run only the new Patram calls on the GPU."""
import argparse
import asyncio
import gzip
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from sakshya import document, live_attacker, scale, solver
from sakshya.active import Investigator
from sakshya.scale_replay import aggregate


async def compare(group, chunk, text, ask):
    base, active, traces = [], [], []
    original_sums, new_sums = [], []
    calls, images = 0, {}

    async def counted(*args):
        nonlocal calls
        calls += 1
        return await ask(*args)

    investigator = Investigator(counted)
    for r in group:
        field = r["field"]
        q, total = field["question"], r["pages_total"]
        pages = scale.page_states(r, text)
        before = solver.solve_single_field(pages, total, q, r.get("together"))
        base.append(dict(before, name=field["name"]))
        original_sums.extend(s["summary"] for s in pages if s["summary"])
        changed = False
        for i, page in enumerate(r["pages"]):
            if pages[i]["status"] != "person":
                continue
            name = page["image"]
            if name not in images:
                images[name] = await asyncio.to_thread(lambda: Image.open(chunk / "pages" / name).convert("RGB"))
            updated, trace = await document.inspect_page(i + 1, q, images[name], text[name], {}, page["calls"],
                                                         live_attacker._page_report, True, investigator)
            if trace:
                traces.append(trace["reason"])
                if trace["recovered"]:
                    pages[i], changed = updated, True
        if changed:
            # Do not use old joint prompts that included a different candidate set.
            prepared = []
            for p in r["pages"]:
                name = p["image"]
                if name not in images:
                    images[name] = await asyncio.to_thread(lambda: Image.open(chunk / "pages" / name).convert("RGB"))
                prepared.append((images[name], text[name], {}))
            after = await document.solve(counted, q, pages, prepared, total)
        else:
            after = before
        active.append(dict(after, name=field["name"]))
        new_sums.extend(s["summary"] for s in pages if s["summary"])

    def score(fields, sums):
        checked, _ = solver.solve_document_fields(fields, sums)
        return [scale.result(r["field"], f["status"], f["answer"]) for r, f in zip(group, checked, strict=True)]
    return dict(suite=group[0]["suite"], baseline=score(base, original_sums), active=score(active, new_sums),
                traces=traces, calls=calls, must_stop=[bool(r["field"].get("conflict")) for r in group])


def report(rows):
    if not rows:
        raise ValueError("Empty paired experiment")
    for suite in sorted({r["suite"] for r in rows}):
        selected = [r for r in rows if r["suite"] == suite]
        print(suite, len(selected), "documents,", sum(r["calls"] for r in selected), "extra calls")
        for policy in ("baseline", "active"):
            q = Counter(v for r in selected for v in r[policy])
            docs = Counter(aggregate(r[policy]) for r in selected)
            unsafe = sum(c and v != "person" for r in selected for c, v in zip(r["must_stop"], r[policy]))
            print(policy, "questions", dict(q), "docs", dict(docs), "unsafe releases", unsafe)
        print("changes", dict(Counter((aggregate(r["baseline"]), aggregate(r["active"])) for r in selected
                                      if aggregate(r["baseline"]) != aggregate(r["active"]))))
        print("inspections", dict(Counter(t for r in selected for t in r["traces"])))


async def run(args, ask):
    started = time.monotonic()
    gate = asyncio.Semaphore(24)
    rows = []
    opening = gzip.open if args.out.suffix == ".gz" else open
    with opening(args.out, "xt") as stream:
        for folder in args.folders:
            paths = sorted((folder / "out").glob("*.jsonl.gz"))
            if not paths:
                raise ValueError(f"Missing baseline reads in {folder}")
            for path in paths:
                if args.development and path.name.startswith(("ad-", "re-")):
                    # Use the development half only, with the original field manifest per chunk.
                    if path.name.endswith("d.jsonl.gz") or int(path.name[3:6]) % 2 != int(path.name.startswith("re-")):
                        continue
                elif args.development and folder == args.folders[0]:
                    continue
                with gzip.open(path, "rt") as source:
                    data = [json.loads(line) for line in source]
                chunk = folder / data[0]["chunk"]
                text = json.loads((chunk / "ocr.json").read_text())
                groups = defaultdict(list)
                for row in data:
                    groups[row["doc"]].append(row)

                async def one(group):
                    async with gate:
                        return await compare(group, chunk, text, ask)
                results = await asyncio.gather(*(one(g) for g in groups.values()))
                rows.extend(results)
                for result in results:
                    print(json.dumps(result), file=stream)
                stream.flush()
                print(path.name, len(rows), "documents", round(time.monotonic() - started, 2), "s", flush=True)
    report(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="*", type=Path)
    p.add_argument("--model", default="model")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--development", action="store_true", help="First folder is the original scale data, select only development filings")
    args = p.parse_args()
    if args.folders:
        from sakshya.fast import Fast
        model = Fast(args.model)
        try:
            model.loop.run_until_complete(run(args, model.one))
        finally:
            model.close()
            del model
    else:
        opening = gzip.open if args.out.suffix == ".gz" else open
        with opening(args.out, "rt") as stream:
            report([json.loads(line) for line in stream])
