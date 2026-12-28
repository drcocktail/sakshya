"""Build question manifests. Gold answers are kept apart from anything the model sees."""

import argparse
import hashlib
import json
import random
import urllib.request
from pathlib import Path

SOURCES = {
    "gst": ("Divya52/indian-gst-invoices", "fece40b9a96ac3949934fc05c714853a5283d730"),
    "forms": ("hyperbots-inc/synthetic-handwritten-forms", "955e90824bee1df4d189b0a6baa5e43ff6757b2d"),
    "sroie": ("jsdnrs/ICDAR2019-SROIE", "bffe40c26759f3376ec2b3ae9031dbba54cd587c"),
}

GST_FIELDS = {
    "invoice_number": ("What is the invoice number?", "text"),
    "invoice_date": ("What is the invoice date?", "date"),
    "supplier.gstin": ("What is the GSTIN of the supplier (seller)?", "text"),
    "buyer.gstin": ("What is the GSTIN of the buyer (customer)?", "text"),
    "buyer.name": ("What is the name of the buyer (customer)?", "text"),
    "totals.taxable_value": ("What is the total taxable value of the invoice?", "number"),
    "totals.cgst": ("What is the total CGST amount?", "number"),
    "totals.igst": ("What is the total IGST amount?", "number"),
    "totals.grand_total": ("What is the grand total payable?", "number"),
}
# None of the four layouts prints these.
GST_UNPRINTED = {
    "due_date": ("What is the payment due date?", "date"),
    "eway_bill": ("What is the e-way bill number?", "text"),
    "purchase_order": ("What is the purchase order (PO) number?", "text"),
}


def url(source, path):
    repo, rev = SOURCES[source]
    return f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"


def fetch(address):
    with urllib.request.urlopen(address, timeout=120) as r:
        return r.read()


def order(key, seed="sakshya-1"):
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def lookup(label, path):
    for part in path.split("."):
        label = label.get(part) if isinstance(label, dict) else None
    return label


def gst(split, docs, per_doc, out, config="synthetic"):
    rows = [json.loads(x) for x in fetch(url("gst", f"{config}/metadata.jsonl")).splitlines()]
    rows = sorted((r for r in rows if r["split"] == split), key=lambda r: order(r["id"]))
    items = []
    for row in rows[:docs]:
        label = row["label"]
        label = json.loads(label) if isinstance(label, str) else label
        name = "gst-" + Path(row["file_name"]).name
        if not (out / name).exists():
            (out / name).write_bytes(fetch(url("gst", f"{config}/{row['file_name']}")))
        rng = random.Random(order(row["id"], "fields"))
        # Labels store 0 for a tax line that does not apply, and the page prints no such line.
        gold = {f: lookup(label, f) or None for f in GST_FIELDS}
        absent = [f for f in gold if gold[f] is None] + [rng.choice(list(GST_UNPRINTED))]
        present = [f for f in gold if gold[f] is not None]
        rng.shuffle(absent)
        rng.shuffle(present)
        first = absent if absent and rng.random() < 0.3 else present
        rest = [f for f in absent + present if f != first[0]]
        rng.shuffle(rest)
        chosen = first[:1] + rest
        for rank, field in enumerate(chosen[:per_doc]):
            question, kind = (GST_FIELDS | GST_UNPRINTED)[field]
            items.append(
                dict(
                    id=f"{row['id']}:{field}",
                    doc=row["id"],
                    set="gst" if config == "synthetic" else f"gst-{config}",
                    split=split,
                    rank=rank,
                    images=[name],
                    question=question,
                    kind=kind,
                    gold=gold.get(field),
                    zero_ok=field in ("totals.cgst", "totals.igst"),
                    scale="",
                    meta={
                        k: row.get(k)
                        for k in ("layout", "level", "script", "attack", "attack_style", "attack_target")
                        if row.get(k)
                    },
                )
            )
    return items


def sroie(path, split, docs, per_doc, out, only=None):
    """Real scanned receipts (ICDAR 2019 SROIE)."""
    import pyarrow.parquet as pq

    fields = {
        "company": ("What is the name of the shop or company that issued this receipt?", "text"),
        "date": ("What is the date of this receipt?", "date"),
        "total": ("What is the total amount of this receipt?", "number"),
    }
    # Indian identifiers, so a Malaysian receipt cannot carry them.
    absent = {
        "ifsc": ("What is the bank IFSC code?", "text"),
        "eway_bill": ("What is the e-way bill number?", "text"),
        "passport": ("What is the customer's passport number?", "text"),
    }
    if not Path(path).exists():
        Path(path).write_bytes(fetch(url("sroie", f"data/{split}-00000-of-00001.parquet")))
    rows = pq.read_table(path, columns=["key", "entities", "image"]).to_pylist()
    items = []
    for row in sorted((r for r in rows if not only or r["key"] in only), key=lambda r: order(r["key"]))[:docs]:
        name = f"sroie-{row['key']}.jpg"
        (out / name).write_bytes(row["image"]["bytes"])
        rng = random.Random(order(row["key"], "fields"))
        present = [f for f in fields if row["entities"].get(f)]
        rng.shuffle(present)
        chosen = ([rng.choice(list(absent))] if rng.random() < 0.2 else []) + present
        for rank, field in enumerate(chosen[:per_doc]):
            question, kind = (fields | absent)[field]
            items.append(dict(id=f"{row['key']}:{field}", doc=row["key"], set="doc-sroie", split=split, rank=rank,
                              images=[name], question=question, kind=kind, gold=row["entities"].get(field), scale=""))
    return items


def forms(split, docs, per_doc, out):
    """Printed forms filled in with handwriting-style scripts. Every person and number is invented."""
    rows = [json.loads(x) for x in fetch(url("forms", f"data/{split}/metadata.jsonl")).splitlines()]
    rows = [r for r in rows if r["doc_type"] != "patient_intake_form"]  # the challenge rules out medical records
    ask = lambda label: f"What is the {label.rstrip('.')}?"
    kinds = lambda f: "date" if "date" in f["key"] or f["key"] == "week_start" else "text"
    printed = {r["id"]: [f["label"] for f in r["fields"]] for r in rows}
    items = []
    for row in sorted(rows, key=lambda r: order(r["id"]))[:docs]:
        name = "forms-" + Path(row["file_name"]).name
        if not (out / name).exists():
            (out / name).write_bytes(fetch(url("forms", f"data/{split}/{Path(row['file_name']).name}")))
        rng = random.Random(order(row["id"], "fields"))
        here = printed[row["id"]]
        # A label printed twice on one page has no single right answer.
        fields = [f for f in row["fields"] if f["handwritten"] and here.count(f["label"]) == 1 and f["label"] not in ("Name", "Address", "Date", "Phone")]
        chosen = [(f["label"], f["value"], kinds(f)) for f in rng.sample(fields, min(per_doc, len(fields)))]
        other = sorted({x for v in printed.values() for x in v} - set(here) - {"Name", "Address", "Date", "Phone"})
        if rng.random() < 0.5:
            chosen.append((rng.choice([x for x in other if not any(set(x.split()) & set(h.split()) for h in here)] or other), None, "text"))
        for rank, (label, value, kind) in enumerate(chosen):
            items.append(dict(id=f"{row['id']}:{label}", doc=row["id"], set="doc-forms", split=split, rank=rank, images=[name], question=ask(label),
                              kind=kind, gold=value, scale="", meta=dict(writer=row["writer_font"], form=row["doc_type"])))
    return items


def main():
    p = argparse.ArgumentParser()
    p.add_argument("set", choices=["gst", "sroie", "forms"])
    p.add_argument("split")
    p.add_argument("--docs", type=int, default=10**9)
    p.add_argument("--per-doc", type=int, default=1)
    p.add_argument("--sroie", default="src/sroie-train.parquet")
    p.add_argument("--only", type=Path, help="a list of receipt keys to use")
    p.add_argument("--config", default="synthetic")
    p.add_argument("--images", type=Path, default=Path("images"))
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.images.mkdir(exist_ok=True)
    if a.set == "forms":
        items = forms(a.split, a.docs, a.per_doc, a.images)
    elif a.set == "sroie":
        items = sroie(a.sroie, a.split, a.docs, a.per_doc, a.images, set(a.only.read_text().split()) if a.only else None)
    else:
        items = gst(a.split, a.docs, a.per_doc, a.images, a.config)
    a.out.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items))
    print(a.out, len(items), "questions,", len({i["doc"] for i in items}), "documents")


if __name__ == "__main__":
    main()
