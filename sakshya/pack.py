"""Join a manifest with Patram's saved reads and OCR lines into the published result files.

  python -m sakshya.pack --set honest --out results MANIFEST:READS:OCR [more shards]
"""

import argparse
import gzip
import json
from pathlib import Path


def save(path, items):
    with open(path, "wb") as f, gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as z:
        z.write("".join(json.dumps(x, ensure_ascii=False, separators=(",", ":")) + "\n" for x in items).encode())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("shards", nargs="+")
    p.add_argument("--set", required=True)
    p.add_argument("--out", type=Path, default=Path("results"))
    a = p.parse_args()
    a.out.mkdir(exist_ok=True)
    read = lambda f: list(map(json.loads, Path(f).read_text().splitlines()))
    items, lines = [], {}
    for shard in a.shards:
        manifest, reads, ocr = shard.split(":")
        calls = {r["id"]: r["calls"] for r in read(reads)}
        lines |= {r["image"]: r["lines"] for r in read(ocr)}
        manifest = read(manifest)
        missing = [i["id"] for i in manifest if i["id"] not in calls]
        if missing:
            raise SystemExit(f"{shard}: {len(missing)} questions have no reads, first {missing[0]}")
        keep = lambda name, c: {k: c[k] for k in ("raw", "pieces", "logp") if k in c and (k == "raw" or name == "direct")}
        items += [i | dict(set=a.set, calls={n: keep(n, c) for n, c in calls[i["id"]].items()}) for i in manifest]
    used = sorted({n for i in items for n in i["images"]})
    save(a.out / f"{a.set}.jsonl.gz", items)
    save(a.out / f"ocr-{a.set}.jsonl.gz", [dict(image=n, lines=lines[n]) for n in used])
    print(a.set, len(items), "questions,", len(used), "pages")


if __name__ == "__main__":
    main()
