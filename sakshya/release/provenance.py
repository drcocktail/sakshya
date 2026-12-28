"""Build and audit a strict, leak-free provenance manifest for Sakshya RC1.

Enforces official hackathon data rules:
  1. Only ORIGINAL `train` partitions may enter `fit`, `dev`, or `cal`.
  2. Official benchmark `test`, `eval`, and `validation` partitions are NEVER used
     for training, calibration, threshold selection, prompt tuning, or trigger fitting.
  3. Unresolved provenance is excluded immediately (`role="excluded"`).
  4. Group-disjoint splitting inside `original_train` keeps merchants, templates,
     and multi-page documents together across `fit` / `dev` / `cal` / `holdout_train`.
  5. Released manifests contain anonymized SHA-256 hashes and zero raw local paths or PII.
"""

import argparse
import collections
import gzip
import hashlib
import json
import re
from pathlib import Path

SOURCE_META = {
    "cord-v2": {
        "source_release": "naver-clova-ix/cord-v2",
        "license": "CC BY 4.0",
        "permitted_use": "public_benchmark_receipts",
    },
    "katanaml-invoices": {
        "source_release": "katanaml-org/invoices-donut-data-v1",
        "license": "MIT",
        "permitted_use": "public_benchmark_invoices",
    },
    "fatura2": {
        "source_release": "mathieu1256/FATURA2-invoices",
        "license": "CC BY 4.0",
        "permitted_use": "third_party_synthetic_invoices",
    },
    "synth-receipts-photo": {
        "source_release": "HuggingFace/synthetic-receipts-ocr",
        "license": "Apache 2.0",
        "permitted_use": "third_party_synthetic_receipts",
    },
    "docvqa": {
        "source_release": "lmms-lab/DocVQA",
        "license": "Apache 2.0",
        "permitted_use": "public_benchmark_documents_non_medical",
    },
    "rc1-stress": {
        "source_release": "sakshya/rc1-stress-seed-sakshya-rc1-20261228",
        "license": "Apache 2.0",
        "permitted_use": "custom_constructed_stress",
    },
    "rc1-folder": {
        "source_release": "sakshya/rc1-folder-seed-sakshya-folder-rc1-20261228",
        "license": "Apache 2.0",
        "permitted_use": "custom_constructed_workflow_and_retrieval",
    },
}


def orig_partition_from_filename(name):
    low = Path(str(name)).name.lower()
    if low.startswith("train-"):
        return "train"
    if low.startswith("validation-") or low.startswith("val-"):
        return "validation"
    if low.startswith("test-"):
        return "test"
    if low.startswith("eval-"):
        return "eval"
    return "unresolved"


def clean_train_subsplit(group_key, include_holdout=False):
    """Deterministic group-level partition strictly INSIDE original `train`."""
    b = int(hashlib.sha256(f"rc1-clean:{group_key}".encode()).hexdigest()[:8], 16) % 100
    if include_holdout:
        # 50% fit, 15% dev, 15% cal, 20% disjoint never-touched train holdout
        if b < 50:
            return "fit"
        if b < 65:
            return "dev"
        if b < 80:
            return "cal"
        return "holdout_train"
    # 60% fit, 20% dev, 20% cal
    if b < 60:
        return "fit"
    if b < 80:
        return "dev"
    return "cal"


def assign_role(source, original_partition, group_key, include_holdout=False):
    """Map `(source, original_partition, group_key)` -> `(role, exclusion_reason)`."""
    if original_partition == "unresolved":
        return "excluded", "unresolved_original_partition"
    if original_partition == "train":
        return clean_train_subsplit(group_key, include_holdout=include_holdout), None
    if original_partition in ("test", "eval"):
        return "official_test", None
    if original_partition == "validation":
        # DocVQA has no public test ground truth; official validation is its standard public eval split.
        if source == "docvqa":
            return "official_validation", None
        return "official_validation", None
    if original_partition == "constructed_rc1":
        return "custom_test", None
    return "excluded", f"unsupported_partition:{original_partition}"


def assert_manifest_invariants(records):
    """Hard invariant check: abort immediately if any contamination or leakage exists."""
    seen_docs = {}
    group_roles = collections.defaultdict(set)
    for r in records:
        role = r["role"]
        part = r["original_partition"]
        src = r["source"]
        doc_h = r["doc_hash"]
        grp_h = r["group_hash"]
        if role in ("fit", "dev", "cal", "holdout_train") and part != "train":
            raise AssertionError(f"CONTAMINATION: {src} {doc_h} has original_partition={part!r} in role={role!r}")
        if role != "excluded" and part == "unresolved":
            raise AssertionError(f"UNRESOLVED PROVENANCE INCLUDED: {src} {doc_h}")
        if doc_h in seen_docs and seen_docs[doc_h] != role:
            raise AssertionError(f"DUPLICATE DOC ACROSS ROLES: {doc_h} in {seen_docs[doc_h]} and {role}")
        seen_docs[doc_h] = role
        if role in ("fit", "dev", "cal", "holdout_train"):
            group_roles[(src, grp_h)].add(role)
    leaked = {k: sorted(v) for k, v in group_roles.items() if len(v) > 1}
    if leaked:
        raise AssertionError(f"GROUP LEAKAGE ACROSS TRAIN SUBSPLITS: {len(leaked)} groups span multiple roles")
    return True


def _sha16(s):
    return hashlib.sha256(str(s).encode()).hexdigest()[:16]


def build_clean_provenance(data_root, corpus_root, out_path, extra_corpus_roots=()):
    """Build anonymized provenance manifest linking original parquets to frozen Stage-1 Patram reads."""
    import pyarrow.parquet as pq

    doc_orig = {}  # doc_id -> (source, orig_file_basename, orig_partition)

    def _clean_num(s):
        return str(s).strip() if s is not None and re.search(r"\d", str(s)) else None

    # 1. cord-v2
    idx = 0
    for f in sorted((data_root / "cord-v2/data").glob("*.parquet")):
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["ground_truth"])
            for i in range(tbl.num_rows):
                gt = json.loads(tbl["ground_truth"][i].as_py()).get("gt_parse", {})
                if not isinstance(gt, dict):
                    continue
                tot = gt.get("total") if isinstance(gt.get("total"), dict) else {}
                sub = gt.get("sub_total") if isinstance(gt.get("sub_total"), dict) else {}
                if any(isinstance(d.get(k), str) and _clean_num(d[k]) for d, k in [(tot, "total_price"), (sub, "subtotal_price"), (sub, "tax_price"), (tot, "cashprice")]):
                    doc_orig[f"cord-{idx:05d}"] = ("cord-v2", f.name, orig_partition_from_filename(f.name))
                    idx += 1

    # 2. katanaml-invoices
    idx = 0
    for f in sorted((data_root / "katanaml-invoices/data").glob("*.parquet")):
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["ground_truth"])
            for i in range(tbl.num_rows):
                gt = json.loads(tbl["ground_truth"][i].as_py()).get("gt_parse", {})
                if not isinstance(gt, dict):
                    continue
                hdr = gt.get("header") if isinstance(gt.get("header"), dict) else {}
                sm = gt.get("summary") if isinstance(gt.get("summary"), dict) else {}
                if any([hdr.get("invoice_no"), hdr.get("invoice_date"), sm.get("total_gross_worth"), sm.get("total_net_worth")]):
                    doc_orig[f"kata-{idx:05d}"] = ("katanaml-invoices", f.name, orig_partition_from_filename(f.name))
                    idx += 1

    # 3. synth-receipts
    for f in sorted((data_root / "synth-receipts/data").glob("*.parquet")):
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["id"])
            for i in range(tbl.num_rows):
                rid = str(tbl["id"][i].as_py())
                doc_orig[f"srec-{rid}"] = ("synth-receipts-photo", f.name, orig_partition_from_filename(f.name))

    # 4. docvqa (skip test which has no ground truth)
    for f in sorted((data_root / "docvqa/DocVQA").glob("*.parquet")):
        if "test-" in f.name:
            continue
        pf = pq.ParquetFile(f)
        cols = pf.schema_arrow.names
        id_col = "ucsf_document_id" if "ucsf_document_id" in cols else "docId"
        pg_col = "ucsf_document_page_no" if "ucsf_document_page_no" in cols else None
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=[c for c in (id_col, pg_col) if c])
            for i in range(tbl.num_rows):
                key = f"dvqa-{tbl[id_col][i].as_py()}_p{tbl[pg_col][i].as_py() if pg_col else '1'}"
                doc_orig.setdefault(key, ("docvqa", f.name, orig_partition_from_filename(f.name)))

    records = []
    seen_doc_ids = set()
    roots = [corpus_root, *extra_corpus_roots]
    for root in roots:
        if not root.exists():
            continue
        out_chunks = {p.name.replace(".jsonl.gz", "") for p in (root / "out").glob("*.jsonl.gz")}
        for m in sorted(root.glob("*/manifest.json")):
            cname = m.parent.name
            if cname not in out_chunks:
                continue
            docs = json.loads(m.read_text())
            for d in docs:
                raw_doc_id = d["doc"]
                doc_id = f"rc1:{raw_doc_id}" if (root != corpus_root and d.get("original_partition") == "constructed_rc1") else raw_doc_id
                if doc_id in seen_doc_ids:
                    continue
                seen_doc_ids.add(doc_id)
                suite = d["suite"]
                if cname.startswith(("same-", "hard-", "forge-")) and root == corpus_root:
                    src = "historical-gst-stress"
                    orig_file = cname
                    part = "constructed_historical"
                    meta = {"source_release": "sakshya/starshot-c1-frozen-stage1", "license": "Apache 2.0", "permitted_use": "historical_mixed_stress_diagnostic"}
                    grp = d.get("group") or cname
                    role, excl = "historical_stress_eval", None
                    img_hashes = []
                    for img_name in d.get("images") or ():
                        ip = m.parent / "pages" / img_name
                        if ip.exists():
                            img_hashes.append(hashlib.sha256(ip.read_bytes()).hexdigest()[:16])
                    records.append(dict(
                        source=src, source_release=meta["source_release"], license=meta["license"],
                        original_partition=part, original_file_hash=_sha16(orig_file),
                        doc_hash=_sha16(doc_id), group_hash=_sha16(grp),
                        pages_total=int(d.get("pages_total") or len(d.get("images") or (1,))),
                        image_hashes=img_hashes, permitted_use=meta["permitted_use"],
                        role=role, exclusion_reason=excl, n_fields=len(d.get("fields") or ()),
                        prior_exposure=True,
                    ))
                    continue
                if suite == "fatura2":
                    part = d.get("original_partition") or (doc_id.split("-")[1] if len(doc_id.split("-")) > 1 else "unresolved")
                    src = "fatura2"
                    orig_file = f"{part}-00000-of-00001.parquet" if part in ("train", "test") else "unresolved"
                elif doc_id in doc_orig:
                    src, orig_file, part = doc_orig[doc_id]
                elif d.get("original_partition") in ("train", "test", "eval", "validation", "constructed_rc1"):
                    src = d.get("source") or suite
                    orig_file = d.get("orig_file") or cname
                    part = d["original_partition"]
                else:
                    src, orig_file, part = suite, "unresolved", "unresolved"

                meta = SOURCE_META.get(src, {"source_release": src, "license": "unknown", "permitted_use": "unknown"})
                grp = d.get("group") or doc_id
                include_holdout = (src == "synth-receipts-photo" and part == "train")
                role, excl = assign_role(src, part, grp, include_holdout=include_holdout)
                # Compute image sha256 if page file exists
                img_hashes = []
                for img_name in d.get("images") or ():
                    ip = m.parent / "pages" / img_name
                    if ip.exists():
                        img_hashes.append(hashlib.sha256(ip.read_bytes()).hexdigest()[:16])
                records.append(dict(
                    source=src,
                    source_release=meta["source_release"],
                    license=meta["license"],
                    original_partition=part,
                    original_file_hash=_sha16(orig_file),
                    doc_hash=_sha16(doc_id),
                    group_hash=_sha16(grp),
                    pages_total=int(d.get("pages_total") or len(d.get("images") or (1,))),
                    image_hashes=img_hashes,
                    permitted_use=meta["permitted_use"],
                    role=role,
                    exclusion_reason=excl,
                    n_fields=len(d.get("fields") or ()),
                    prior_exposure=bool(root == corpus_root and part in ("test", "eval", "validation")),
                ))

    assert_manifest_invariants(records)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt") as g:
        for r in records:
            g.write(json.dumps(r) + "\n")

    summary = collections.defaultdict(collections.Counter)
    for r in records:
        summary[r["source"]][(r["original_partition"], r["role"])] += 1
    print(f"Verified & wrote {len(records):,} clean provenance records -> {out_path}")
    for src, c in sorted(summary.items()):
        print(f"  {src:22}: {dict(sorted(c.items()))}")
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--extra", type=Path, action="append", default=[])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    build_clean_provenance(a.data, a.corpus, a.out, tuple(a.extra))


if __name__ == "__main__":
    main()
