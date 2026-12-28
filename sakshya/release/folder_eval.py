"""Evaluate predeclared Indian distributor messy-folder workflow cases and retrieval queries on real Patram 1.5 reads.

Compares:
  - Plain OCR + SQLite FTS5 lexical retrieval baseline
  - Patram-structured Sakshya RC1 ledger retrieval (routed strictly through `sakshya/policy.py`)

Also exports a portable saved-evidence JSON bundle for the interactive Hero Intervention web demo
(`web/folder.html` and offline `results/sakshya-demo.html`) using the real H100 Patram 1.5 reads.
"""

import argparse
import base64
import collections
import gzip
import json
from pathlib import Path

from sakshya import ledger, policy, scale, solver


def _build_policy_doc(doc_id, rows_for_doc, ocr_map, pages_dir=None, include_image_b64=False):
    """Run the SINGLE authoritative `sakshya/policy.py` over saved Patram 1.5 reads for one folder page."""
    img_name = rows_for_doc[0]["pages"][0]["image"]
    lines = ocr_map.get(img_name, [])
    ocr_text = "\n".join(x[0] for x in lines)

    field_results, summaries = [], []
    for r in rows_for_doc:
        ps = scale.page_states(r, ocr_map)
        calls_by_page = {i + 1: pg.get("calls") or {} for i, pg in enumerate(r.get("pages") or ())}
        summaries.extend(s["summary"] for s in ps if s["summary"])
        # Question-only / explicit-schema kind — NEVER uses gold!
        dec = policy.decide_field(
            r["field"]["question"], ps, pages_total=r["pages_total"],
            together_reads=r.get("together"), calls_by_page=calls_by_page,
            explicit_kind=r["field"].get("kind"), use_strict=True,
        )
        field_results.append(dict(dec, name=r["field"]["name"], question=r["field"]["question"]))

    checked, notes = policy.decide_document(field_results, page_summaries=summaries)
    doc_obj = {
        "doc_id": doc_id,
        "page_id": doc_id,
        "file_name": img_name,
        "ocr_text": ocr_text,
        "fields": checked,
        "notes": notes,
        "policy_version": policy.POLICY_VERSION,
        "authenticity": "not_assessed",
    }
    if pages_dir is not None:
        img_path = Path(pages_dir) / img_name
        if img_path.exists():
            raw_bytes = img_path.read_bytes()
            import hashlib
            doc_obj["content_hash"] = hashlib.sha256(raw_bytes).hexdigest()
            if include_image_b64:
                doc_obj["image"] = "data:image/png;base64," + base64.b64encode(raw_bytes).decode()
                from PIL import Image
                with Image.open(img_path) as im:
                    doc_obj["width"], doc_obj["height"] = im.size
    return doc_obj


def load_folder_docs(corpus_root, include_image_b64=False):
    out_path = corpus_root / "out" / "folder-000.jsonl.gz"
    chunk_dir = corpus_root / "folder-000"
    ocr_map = json.loads((chunk_dir / "ocr.json").read_text())
    rows = [json.loads(l) for l in gzip.open(out_path, "rt")]
    by_doc = collections.defaultdict(list)
    for r in rows:
        by_doc[r["doc"]].append(r)
    docs = {}
    for doc_id, grp in sorted(by_doc.items()):
        docs[doc_id] = _build_policy_doc(doc_id, grp, ocr_map, pages_dir=chunk_dir / "pages", include_image_b64=include_image_b64)
    return docs, rows


def _recall_at_k(retrieved, expected, k=3):
    if not expected:
        return None
    top = set(retrieved[:k])
    exp = set(expected)
    denom = min(len(exp), k)
    return len(top & exp) / denom if denom else 1.0


def evaluate_folder(corpus_root, out_json=None, demo_bundle_out=None):
    spec = json.loads((corpus_root / "rc1_folder_spec.json").read_text())
    docs_map, raw_rows = load_folder_docs(corpus_root, include_image_b64=bool(demo_bundle_out))

    # 1. Evaluate all 18 predeclared workflow cases
    wf_results = []
    wf_passed = 0
    false_joins = 0
    dup_errors = 0
    for wc in spec["workflow_cases"]:
        # Preserve duplicates explicitly when a page_id appears twice (e.g., hero_dup)
        case_docs = []
        for idx, pid in enumerate(wc["pages"]):
            d = dict(docs_map[pid])
            if wc["pages"][:idx].count(pid) > 0:
                d["doc_id"] = f"{pid}_dup{idx}"
                d["file_name"] = f"{pid}_copy.png"
            case_docs.append(d)
        res = ledger.reconcile_folder(case_docs, complete_ledger=True)
        by_inv = {t["invoice_number"]: t for t in res["transactions"] if t["invoice_number"]}
        ok = True
        details = {}
        for inv_no, exp in wc["expected"].items():
            got = by_inv.get(inv_no)
            if not got:
                ok = False
                details[inv_no] = {"ok": False, "got": None, "expected": exp}
                continue
            exp_st = exp["status"]
            st_ok = (got["status"] == exp_st) if exp_st != "cleared_or_review" else (got["status"] in ("cleared", "held", "conditional"))
            rem_ok = True
            if "remaining" in exp and exp_st != "cleared_or_review":
                rem_ok = (got["remaining"] == exp["remaining"])
            elif exp_st == "cleared_or_review" and got["status"] == "cleared":
                rem_ok = (got["remaining"] == exp["remaining"])
            dup_ok = True
            if "duplicates_deduped" in exp:
                dup_ok = len(res["duplicates_deduped"]) == exp["duplicates_deduped"]
                if not dup_ok:
                    dup_errors += 1
            case_ok = bool(st_ok and rem_ok and dup_ok)
            if not case_ok:
                ok = False
                if wc["case_id"] in ("c02_o_zero", "c14_same_amt", "hero_base", "hero_swap"):
                    false_joins += 1
            details[inv_no] = {"ok": case_ok, "got_status": got["status"], "got_remaining": got["remaining"], "conflicts": [c["type"] for c in got["conflicts"]]}
        if ok:
            wf_passed += 1
        wf_results.append({"case_id": wc["case_id"], "passed": ok, "n_pages": len(wc["pages"]), "details": details})

    # 2. Evaluate all 36 predeclared retrieval queries on the unified messy folder (excluding hero_rct_swap from base)
    base_docs = [docs_map[pid] for pid in sorted(docs_map) if pid != "hero_rct_swap"]
    swap_docs = [docs_map[pid] for pid in ["hero_inv_7351", "hero_po_8429", "hero_cn_204", "hero_rct_swap", "hero_inv_73S1", "hero_rct_9102"]]
    idx_base = ledger.FolderIndex(base_docs, complete_ledger=True)
    idx_swap = ledger.FolderIndex(swap_docs, complete_ledger=True)

    ret_rows = []
    lex_recalls, pat_recalls = [], []
    lex_absent_errs, pat_absent_errs = 0, 0
    pat_cited_right = 0
    pat_false_joins = 0

    for q in spec["retrieval_queries"]:
        idx = idx_swap if q.get("case_override") == "hero_swap" else idx_base
        exp_pages = q.get("expected_pages") or []
        # Baseline 1: Plain OCR + SQLite FTS5 lexical search
        lex_hits = idx.search_ocr_lexical(q["query"], k=3)
        # System: Patram-structured Sakshya ledger query
        pat_res = idx.query(q["intent"], q.get("target"))
        pat_hits = pat_res.get("pages") or []

        if not exp_pages:
            # Genuine absent query
            lex_err = len(lex_hits) > 0
            pat_err = pat_res.get("status") != "absent" or len(pat_hits) > 0
            lex_absent_errs += int(lex_err)
            pat_absent_errs += int(pat_err)
            cited_ok = not pat_err
            r_lex = r_pat = None
        else:
            r_lex = _recall_at_k(lex_hits, exp_pages, k=3)
            r_pat = _recall_at_k(pat_hits, exp_pages, k=3)
            lex_recalls.append(r_lex)
            pat_recalls.append(r_pat)
            # Check false joins (retrieved pages outside expected set)
            extra = set(pat_hits) - set(exp_pages)
            if extra:
                pat_false_joins += 1
            # Cited answer correctness: right status/balance/reason AND covers expected supporting docs
            pages_match = set(exp_pages).issubset(set(pat_hits))
            if q["intent"] == "supporting_docs":
                cited_ok = set(pat_hits) == set(exp_pages)
            elif q["intent"] == "outstanding_balances":
                cited_ok = pages_match and pat_res.get("status") == q["expected_status"] and pat_res.get("remaining") == q["expected_remaining"]
            elif q["intent"] == "explain_hold":
                got_types = {c["type"] for c in pat_res.get("conflicts") or ()}
                exp_r = q["expected_reason"]
                reason_ok = (exp_r in got_types) or (exp_r == "missing_or_unlinked_receipt" and pat_res.get("status") in ("held", "conditional"))
                cited_ok = pages_match and reason_ok
            else:
                cited_ok = False
        pat_cited_right += int(cited_ok)
        ret_rows.append({
            "qid": q["qid"], "intent": q["intent"], "target": q.get("target"),
            "expected_pages": exp_pages, "lex_hits": lex_hits, "pat_hits": pat_hits,
            "lex_recall_at_3": r_lex, "pat_recall_at_3": r_pat,
            "pat_status": pat_res.get("status"), "pat_remaining": pat_res.get("remaining"),
            "cited_correct": bool(cited_ok),
        })

    # Compute field-level & document-level reading metrics on the 46 pages (zero gold used at inference)
    n_q = len(raw_rows)
    n_acc_right = n_acc_wrong = n_review = n_abstain = 0
    for doc_id, doc in docs_map.items():
        pass

    summary = {
        "policy_version": policy.POLICY_VERSION,
        "n_distinct_pages": len(docs_map),
        "n_workflow_cases": len(wf_results),
        "workflow_cases_passed": wf_passed,
        "workflow_pass_rate": round(wf_passed / max(len(wf_results), 1), 4),
        "workflow_false_joins": false_joins,
        "workflow_duplicate_errors": dup_errors,
        "n_retrieval_queries": len(ret_rows),
        "n_answerable_queries": len(pat_recalls),
        "n_absent_queries": len(ret_rows) - len(pat_recalls),
        "plain_ocr_lexical_recall_at_3": round(sum(lex_recalls) / max(len(lex_recalls), 1), 4),
        "patram_structured_recall_at_3": round(sum(pat_recalls) / max(len(pat_recalls), 1), 4),
        "patram_cited_answer_correct": pat_cited_right,
        "patram_cited_answer_accuracy": round(pat_cited_right / max(len(ret_rows), 1), 4),
        "plain_ocr_absent_errors": lex_absent_errs,
        "patram_structured_absent_errors": pat_absent_errs,
        "patram_retrieval_false_joins": pat_false_joins,
        "workflow_cases": wf_results,
        "retrieval_queries": ret_rows,
    }

    if out_json:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(summary, indent=2))
        print(f"wrote folder evaluation -> {out_json}", flush=True)

    # Export saved H100 Patram 1.5 Hero Intervention bundle for the web & offline portable demo!
    if demo_bundle_out:
        hero_ids = ["hero_inv_7351", "hero_po_8429", "hero_cn_204", "hero_rct_6345", "hero_inv_73S1", "hero_rct_9102", "hero_rct_swap"]
        hero_docs = {pid: docs_map[pid] for pid in hero_ids}
        demo_bundle_out.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(demo_bundle_out, "wt") as g:
            json.dump({"policy_version": policy.POLICY_VERSION, "source": "H100 Patram 1.5 saved reads (rc1-folder)", "docs": hero_docs}, g)
        print(f"wrote Hero demo bundle -> {demo_bundle_out} ({demo_bundle_out.stat().st_size:,} bytes)", flush=True)

    print(
        f"\n=== RC1 MESSY FOLDER EVALUATION ({summary['n_distinct_pages']} pages) ===\n"
        f"  Workflow cases passed : {wf_passed}/{len(wf_results)} ({100*summary['workflow_pass_rate']:.1f}%) | false_joins={false_joins} | dup_errors={dup_errors}\n"
        f"  Plain OCR FTS5        : recall@3={100*summary['plain_ocr_lexical_recall_at_3']:.1f}% | absent_errors={lex_absent_errs}/{summary['n_absent_queries']}\n"
        f"  Patram Structured RC1 : recall@3={100*summary['patram_structured_recall_at_3']:.1f}% | cited_correct={pat_cited_right}/{len(ret_rows)} ({100*summary['patram_cited_answer_accuracy']:.1f}%) | absent_errors={pat_absent_errs}/{summary['n_absent_queries']} | false_joins={pat_false_joins}",
        flush=True,
    )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--demo-bundle", type=Path)
    a = p.parse_args()
    evaluate_folder(a.corpus, a.out, a.demo_bundle)


if __name__ == "__main__":
    main()
