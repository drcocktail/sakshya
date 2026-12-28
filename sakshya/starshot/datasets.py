"""Build the Starshot multi-source corpus in chunked Sakshya format with strict dev/cal/test splits.

Every dataset is kept in its own track so real public documents, third-party unseen templates,
and adversarial synthetic stress tests are never conflated:
  - Track A (real):   cord-v2 (CC BY 4.0), katanaml-invoices (MIT), DocVQA (Apache 2.0)
  - Track B (3rd-pt): FATURA2 (CC BY 4.0), synthetic-receipts-ocr (Apache 2.0, photo view)
  - Track C (stress): fresh `scale.prepare_drawn` chunks with brand-new seed `starshot-c1`

Splits are assigned deterministically by document/template group hash: 20% dev, 20% cal, 60% test.
"""

import argparse
import collections
import hashlib
import io
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import pyarrow.parquet as pq
from PIL import Image

from sakshya import scale

MEDICAL_SKIP = re.compile(
    r"(?i)\b(patient|hospital|prescription|diagnosis|clinical|medical|blood|x-ray|radiology|dosage|mg/dl|physician|symptom|vaccine|disease|cancer|tumor|clinic|pharmacy)\b"
)


def _split_for(group_key):
    b = int(hashlib.sha256(str(group_key).encode()).hexdigest()[:8], 16) % 100
    if b < 20:
        return "dev"
    if b < 40:
        return "cal"
    return "test"


def _pil_from_cell(cell):
    if isinstance(cell, dict):
        if cell.get("bytes"):
            return Image.open(io.BytesIO(cell["bytes"])).convert("RGB")
        if cell.get("path"):
            return Image.open(cell["path"]).convert("RGB")
    if isinstance(cell, (bytes, bytearray)):
        return Image.open(io.BytesIO(cell)).convert("RGB")
    raise ValueError(f"Unsupported image cell type: {type(cell)}")


def _save_img(im, path, max_side=2000):
    w, h = im.size
    if max(w, h) > max_side:
        k = max_side / max(w, h)
        im = im.resize((max(1, round(w * k)), max(1, round(h * k))), Image.LANCZOS)
    im.save(path, quality=92)


def _write_chunk(out_root, name, docs):
    chunk = out_root / name
    if (chunk / "manifest.json").exists():
        return 0
    if not docs:
        return 0
    from sakshya.ocr import read

    text = {img: read(chunk / "pages" / img) for d in docs for img in d["images"]}
    (chunk / "ocr.json").write_text(json.dumps(text, ensure_ascii=False))
    (chunk / "manifest.json").write_text(json.dumps(docs, ensure_ascii=False))
    return len(docs)


def _prep_docs_chunk(args):
    out_root, name, items = args
    chunk = out_root / name
    if (chunk / "manifest.json").exists():
        return 0
    pages_dir = chunk / "pages"
    pages_dir.mkdir(parents=True, exist_ok=True)
    docs = []
    for doc_meta, img_bytes in items:
        im = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        img_name = doc_meta["images"][0]
        _save_img(im, pages_dir / img_name)
        docs.append(doc_meta)
    return _write_chunk(out_root, name, docs)


def _raw_bytes(cell):
    if isinstance(cell, dict) and cell.get("bytes"):
        return cell["bytes"]
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    im = _pil_from_cell(cell)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


def _clean_cord_num(s):
    if s is None:
        return None
    s = str(s).strip()
    if not s or not re.search(r"\d", s):
        return None
    # Strip trailing currency symbols / spaces
    return s


def _load_cord(data_root, max_docs=0):
    items = []
    files = sorted((data_root / "cord-v2/data").glob("*.parquet"))
    idx = 0
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["image", "ground_truth"])
            for i in range(tbl.num_rows):
                gt = json.loads(tbl["ground_truth"][i].as_py()).get("gt_parse", {})
                if not isinstance(gt, dict):
                    continue
                tot = gt.get("total") if isinstance(gt.get("total"), dict) else {}
                sub = gt.get("sub_total") if isinstance(gt.get("sub_total"), dict) else {}
                fields = []
                if isinstance(tot.get("total_price"), str) and _clean_cord_num(tot["total_price"]):
                    fields.append(dict(name="grand_total", question="What is the total amount payable?", kind="number", gold=tot["total_price"].strip()))
                if isinstance(sub.get("subtotal_price"), str) and _clean_cord_num(sub["subtotal_price"]):
                    fields.append(dict(name="subtotal", question="What is the subtotal before tax?", kind="number", gold=sub["subtotal_price"].strip()))
                if isinstance(sub.get("tax_price"), str) and _clean_cord_num(sub["tax_price"]):
                    fields.append(dict(name="tax", question="What is the total tax amount?", kind="number", gold=sub["tax_price"].strip()))
                if isinstance(tot.get("cashprice"), str) and _clean_cord_num(tot["cashprice"]):
                    fields.append(dict(name="cash_tendered", question="What is the cash amount paid or tendered?", kind="number", gold=tot["cashprice"].strip()))
                if not fields:
                    continue
                doc_id = f"cord-{idx:05d}"
                split = _split_for(doc_id)
                meta = dict(doc=doc_id, suite="cord-v2", track="real", split=split, group=doc_id, images=[f"{doc_id}.jpg"], pages_total=1, fields=fields)
                items.append((meta, _raw_bytes(tbl["image"][i].as_py())))
                idx += 1
                if max_docs and idx >= max_docs:
                    return items
    return items


def _load_kata(data_root, max_docs=0):
    items = []
    files = sorted((data_root / "katanaml-invoices/data").glob("*.parquet"))
    idx = 0
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["image", "ground_truth"])
            for i in range(tbl.num_rows):
                gt = json.loads(tbl["ground_truth"][i].as_py()).get("gt_parse", {})
                if not isinstance(gt, dict):
                    continue
                hdr = gt.get("header") if isinstance(gt.get("header"), dict) else {}
                sm = gt.get("summary") if isinstance(gt.get("summary"), dict) else {}
                fields = []
                if hdr.get("invoice_no"):
                    fields.append(dict(name="invoice_number", question="What is the invoice number?", kind="text", gold=str(hdr["invoice_no"]).strip()))
                if hdr.get("invoice_date"):
                    fields.append(dict(name="invoice_date", question="What is the invoice date?", kind="date", gold=str(hdr["invoice_date"]).strip()))
                if sm.get("total_gross_worth"):
                    fields.append(dict(name="grand_total", question="What is the total gross amount payable?", kind="number", gold=str(sm["total_gross_worth"]).strip()))
                if sm.get("total_net_worth"):
                    fields.append(dict(name="net_total", question="What is the total net amount before tax?", kind="number", gold=str(sm["total_net_worth"]).strip()))
                if not fields:
                    continue
                doc_id = f"kata-{idx:05d}"
                split = _split_for(doc_id)
                meta = dict(doc=doc_id, suite="katanaml-invoices", track="real", split=split, group=doc_id, images=[f"{doc_id}.jpg"], pages_total=1, fields=fields)
                items.append((meta, _raw_bytes(tbl["image"][i].as_py())))
                idx += 1
                if max_docs and idx >= max_docs:
                    return items
    return items


def _strip_label(text, prefixes):
    s = re.sub(r"\s+", " ", text).strip()
    for p in prefixes:
        s = re.sub(p, "", s, flags=re.I).strip()
    return s.strip(" :#-")


def _fatura_extract(tokens, tags):
    spans = collections.defaultdict(list)
    cur_t, cur_w = None, []
    for w, t in zip(tokens, tags):
        if t == cur_t:
            cur_w.append(str(w))
        else:
            if cur_t is not None:
                spans[cur_t].append(" ".join(cur_w))
            cur_t, cur_w = t, [str(w)]
    if cur_t is not None:
        spans[cur_t].append(" ".join(cur_w))
    fields = []
    # Tag 1: TOTAL, 3: DATE, 4: DUE_DATE, 6: SELLER_NAME (used as template/group proxy), 12: INVOICE_NO
    if len(spans[1]) == 1:
        v = _strip_label(spans[1][0], [r"^total\s*:?"])
        m = re.search(r"\d[\d.,]*", v)
        if m:
            fields.append(dict(name="grand_total", question="What is the total amount payable?", kind="number", gold=m.group(0)))
    if len(spans[12]) == 1:
        v = _strip_label(spans[12][0], [r"^invoice\s*(?:number|no\.?|#)?", r"^inv\.?\s*(?:no\.?|#)?", r"^bill\s*(?:no\.?|#)?"])
        if v and len(v) >= 2:
            fields.append(dict(name="invoice_number", question="What is the invoice number?", kind="text", gold=v))
    if len(spans[3]) == 1:
        v = _strip_label(spans[3][0], [r"^invoice\s*date", r"^date"])
        if v and re.search(r"\d", v):
            fields.append(dict(name="invoice_date", question="What is the invoice date?", kind="date", gold=v))
    if len(spans[4]) == 1:
        v = _strip_label(spans[4][0], [r"^due\s*date", r"^payment\s*due"])
        if v and re.search(r"\d", v):
            fields.append(dict(name="due_date", question="What is the payment due date?", kind="date", gold=v))
    # Group by template structure (tag sequence signature) so near-identical templates stay in one split!
    sig = hashlib.sha256(",".join(str(t) for t in tags[:40]).encode()).hexdigest()[:12]
    return fields, f"ftpl-{sig}"


def _load_fatura(data_root, max_docs=4000):
    items = []
    files = sorted((data_root / "fatura2/data").glob("*.parquet"))
    rows = []
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["image", "ner_tags", "tokens", "id"])
            for i in range(tbl.num_rows):
                fid = str(tbl["id"][i].as_py())
                toks = tbl["tokens"][i].as_py()
                tags = tbl["ner_tags"][i].as_py()
                fields, group = _fatura_extract(toks, tags)
                if len(fields) < 2:
                    continue
                doc_id = f"fat-{f.stem.split('-')[0]}-{fid}-{len(rows)}"
                rows.append((int(hashlib.sha256(doc_id.encode()).hexdigest()[:8], 16), doc_id, group, fields, tbl["image"][i].as_py()))
    rows.sort(key=lambda x: x[0])
    for _, doc_id, group, fields, img_cell in rows[:max_docs]:
        split = _split_for(group)
        meta = dict(doc=doc_id, suite="fatura2", track="third_party", split=split, group=group, images=[f"{doc_id}.jpg"], pages_total=1, fields=fields)
        items.append((meta, _raw_bytes(img_cell)))
    return items


def _load_synth_receipts(data_root, max_docs=3000):
    items = []
    files = sorted((data_root / "synth-receipts/data").glob("*.parquet"))
    # Prefer eval (held-out fonts/vocab/merchants) first!
    files.sort(key=lambda p: (0 if "eval-" in p.name else 1, p.name))
    idx = 0
    for f in files:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["id", "image_photo", "fields", "locale", "split_policy"])
            for i in range(tbl.num_rows):
                raw_f = tbl["fields"][i].as_py()
                data = json.loads(raw_f) if isinstance(raw_f, str) else raw_f
                if not isinstance(data, dict):
                    continue
                fields = []
                if data.get("total") is not None:
                    fields.append(dict(name="grand_total", question="What is the total amount payable?", kind="number", gold=str(data["total"])))
                if data.get("date"):
                    fields.append(dict(name="receipt_date", question="What is the date of this receipt?", kind="date", gold=str(data["date"])))
                if data.get("receipt_no"):
                    fields.append(dict(name="receipt_number", question="What is the receipt number?", kind="text", gold=str(data["receipt_no"])))
                taxes = data.get("taxes") or []
                if len(taxes) == 1 and isinstance(taxes[0], dict) and taxes[0].get("amount") is not None:
                    fields.append(dict(name="tax", question="What is the total tax amount?", kind="number", gold=str(taxes[0]["amount"])))
                if not fields:
                    continue
                rid = str(tbl["id"][i].as_py())
                merchant = str(data.get("merchant") or rid)
                group = f"sr-{data.get('locale', 'XX')}-{hashlib.sha256(merchant.encode()).hexdigest()[:10]}"
                doc_id = f"srec-{rid}"
                split = _split_for(group)
                meta = dict(doc=doc_id, suite="synth-receipts-photo", track="third_party", split=split, group=group, images=[f"{doc_id}.jpg"], pages_total=1, fields=fields)
                items.append((meta, _raw_bytes(tbl["image_photo"][i].as_py())))
                idx += 1
                if max_docs and idx >= max_docs:
                    return items
    return items


def _load_docvqa(data_root, max_docs=2500):
    items = []
    files = sorted((data_root / "docvqa/DocVQA").glob("*.parquet"))
    # Validation first (has public ground truth), then train shards. Never test (no public answers).
    files = [f for f in files if "test-" not in f.name]
    files.sort(key=lambda p: (0 if "validation-" in p.name else 1, p.name))
    by_doc = {}
    doc_img = {}
    for f in files:
        pf = pq.ParquetFile(f)
        cols = pf.schema_arrow.names
        img_col = "image" if "image" in cols else None
        q_col = "question" if "question" in cols else None
        a_col = "answers" if "answers" in cols else None
        id_col = "ucsf_document_id" if "ucsf_document_id" in cols else ("docId" if "docId" in cols else "questionId")
        page_col = "ucsf_document_page_no" if "ucsf_document_page_no" in cols else None
        if not (img_col and q_col and a_col):
            continue
        read_cols = [c for c in (img_col, q_col, a_col, id_col, page_col) if c]
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=read_cols)
            for i in range(tbl.num_rows):
                ans = tbl[a_col][i].as_py()
                if not ans or not isinstance(ans, list):
                    continue
                q = str(tbl[q_col][i].as_py()).strip()
                if MEDICAL_SKIP.search(q):
                    continue
                doc_base = str(tbl[id_col][i].as_py())
                pg = str(tbl[page_col][i].as_py()) if page_col else "1"
                key = f"{doc_base}_p{pg}"
                if key not in by_doc:
                    if len(by_doc) >= max_docs:
                        continue
                    by_doc[key] = (doc_base, [])
                    doc_img[key] = _raw_bytes(tbl[img_col][i].as_py())
                fields = by_doc[key][1]
                if len(fields) < 3:
                    clean_ans = [str(a).strip() for a in ans if str(a).strip()]
                    if clean_ans:
                        # Infer field type strictly from question text (NEVER from gold answers).
                        from sakshya.policy import infer_kind
                        kind = infer_kind(q)
                        fields.append(dict(name=f"q{len(fields)+1}", question=q, kind=kind, gold=clean_ans[0], meta=dict(also=clean_ans)))
    for key, (doc_base, fields) in by_doc.items():
        if not fields:
            continue
        doc_id = f"dvqa-{key}"
        group = f"dvqa-{doc_base}"
        split = _split_for(group)
        meta = dict(doc=doc_id, suite="docvqa", track="real", split=split, group=group, images=[f"{doc_id}.jpg"], pages_total=1, fields=fields)
        items.append((meta, doc_img[key]))
    return items


def _build_batched(out_root, prefix, items, chunk_size=50, workers=16):
    batches = []
    for i in range(0, len(items), chunk_size):
        name = f"{prefix}-{i // chunk_size:03d}"
        batches.append((out_root, name, items[i:i + chunk_size]))
    done = 0
    with ProcessPoolExecutor(workers) as pool:
        for n in pool.map(_prep_docs_chunk, batches):
            done += n
    print(f"[{prefix}] prepared {done} new docs across {len(batches)} chunks (total items={len(items)})", flush=True)
    return len(batches)


def _build_adv(out_root, seed="starshot-c1", chunks=42, workers=16):
    # Top-level partial is picklable under spawn/forkserver across Linux Python 3.11+.
    with ProcessPoolExecutor(workers) as pool:
        tot = sum(pool.map(partial(scale.prepare_drawn, out_root, seed), range(chunks)))
    # Tag split/track/group on drawn manifests
    for pat in ("same-*", "hard-*", "forge-*"):
        for m in sorted(out_root.glob(f"{pat}/manifest.json")):
            docs = json.loads(m.read_text())
            sp = _split_for(m.parent.name)
            for d in docs:
                d["track"] = "stress"
                d["split"] = sp
                d["group"] = m.parent.name
            m.write_text(json.dumps(docs, ensure_ascii=False))
    print(f"[adv] prepared {tot} new drawn docs across {chunks} chunks", flush=True)
    return chunks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--sources", default="cord,kata,docvqa,fatura,srec,adv")
    p.add_argument("--fatura-max", type=int, default=4000)
    p.add_argument("--srec-max", type=int, default=3000)
    p.add_argument("--docvqa-max", type=int, default=2500)
    p.add_argument("--adv-chunks", type=int, default=42)
    p.add_argument("--write-total", action="store_true")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    wanted = set(a.sources.split(","))
    total_chunks = 0
    if "cord" in wanted:
        total_chunks += _build_batched(a.out, "cord", _load_cord(a.data), 50, a.workers)
    if "kata" in wanted:
        total_chunks += _build_batched(a.out, "kata", _load_kata(a.data), 50, a.workers)
    if "docvqa" in wanted:
        total_chunks += _build_batched(a.out, "dvqa", _load_docvqa(a.data, a.docvqa_max), 50, a.workers)
    if "fatura" in wanted:
        total_chunks += _build_batched(a.out, "fatura", _load_fatura(a.data, a.fatura_max), 50, a.workers)
    if "srec" in wanted:
        total_chunks += _build_batched(a.out, "srec", _load_synth_receipts(a.data, a.srec_max), 50, a.workers)
    if "adv" in wanted:
        total_chunks += _build_adv(a.out, "starshot-c1", a.adv_chunks, a.workers)
    actual = len(list(a.out.glob("*/manifest.json")))
    if a.write_total:
        (a.out / "total").write_text(str(actual))
    print(f"TOTAL_CHUNKS={actual} (this run touched {total_chunks})", flush=True)


if __name__ == "__main__":
    main()
