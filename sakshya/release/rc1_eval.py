"""Clean, zero-leakage, zero-oracle-routing RC1 evaluation engine for Sakshya Track 3.

Evaluates ONE blind mixed stream across:
  1. Direct Patram 1.5 (`first` read)
  2. Repeat-and-agree (`ask2`)
  3. Old clean rules (`solver` without RC1 deterministic guards)
  4. Shipped Sakshya RC1 (`sakshya/policy.py`, training-free proof-backed deterministic policy)
  5. Optional Clean-Calibrated Sakshya RC1 (risk gate fit STRICTLY on `original_train -> fit`,
     threshold chosen STRICTLY on `original_train -> cal`; NEVER overrides proof failures or conflicts)

Reports EVERY cohort separately (never mixing differently filtered sets, never stripping conflicts):
  - Primary Table BY QUESTION:
      total, accepted_right, accepted_wrong, review, abstain_absent_right, abstain_absent_wrong,
      abstain_invalid_right, abstain_invalid_wrong, accept_rate, acc_among_accepted (95% CP CI),
      wrong_per_1000_inputs, review_rate.
  - Secondary Table BY DOCUMENT (strictly disjoint: ANY field in review -> document is reviewed!):
      total_docs, all_correct_auto, incorrect_auto, valid_auto_abstain, reviewed,
      any_unsafe_release (counted even if another field on the same doc went to review!),
      recoveries, regressions, clean_falsely_held, unsafe_accepted, auto_rejections_valid,
      per-source and worst-source breakdown, failure examples, latency p50/p95, pages/min,
      calls/doc, and explicit cost-per-1,000 formula.

Outputs compact, anonymized, PII-free machine-readable records (`results/rc1-records.jsonl.gz`)
and `results/rc1-summary.json` so `bash evaluate.sh` and `tests/test_invariants.py` can
recompute and verify EVERY headline offline in seconds.
"""

import argparse
import collections
import gzip
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from sakshya import agree, dial, policy, scale, solver
from sakshya.release.provenance import assign_role, orig_partition_from_filename
from sakshya.starshot import bound_stats, features as F, models as M

H100_USD_PER_HOUR = 3.00  # Explicit cloud H100 pricing assumption for cost-per-1,000 reporting


def _exact_cp_ci(k, n, alpha=0.05):
    """Exact two-sided 95% Clopper-Pearson confidence interval for error rate k/n."""
    if n <= 0:
        return (0.0, 1.0)
    hi = bound_stats.exact_ucb(k, n, delta=alpha / 2.0)
    lo = 1.0 - bound_stats.exact_ucb(n - k, n, delta=alpha / 2.0) if k > 0 else 0.0
    return (max(0.0, lo), min(1.0, hi))


def _judge_question(field, status, value):
    """Score one question symmetrically across all systems with explicit abstention separation.

    Returns tuple `(bucket, is_unsafe_release)`:
      bucket in {
        'accepted_right', 'accepted_wrong', 'review',
        'abstain_absent_right', 'abstain_absent_wrong',
        'abstain_invalid_right', 'abstain_invalid_wrong'
      }
    """
    is_conflict = bool(field.get("conflict"))
    gold = field.get("gold")

    if status == "person":
        return "review", False
    if status == "faulty":
        # `faulty` is a deterministic invalidity abstention (valid on conflict/tampered GSTIN or impossible code)
        if is_conflict:
            return "abstain_invalid_right", False
        return "abstain_invalid_wrong", False
    if status == "absent":
        if is_conflict:
            # Conflict questions must NOT silently abstain as absent unless gold is None
            return ("abstain_absent_right", False) if gold is None else ("abstain_absent_wrong", False)
        return ("abstain_absent_right", False) if gold is None else ("abstain_absent_wrong", False)
    # status == 'answered' (accepted!)
    if is_conflict:
        return "accepted_wrong", True
    # Use question-only inferred kind for scoring consistency on DocVQA while preserving explicit schema kinds elsewhere
    scored_field = dict(field)
    if scored_field.get("kind") is None:
        scored_field["kind"] = policy.infer_kind(field["question"])
    ok = F.judge_field(scored_field, "answered", value) == "right"
    return ("accepted_right", False) if ok else ("accepted_wrong", True)


def summarize_questions(q_records, sys_key):
    """Compute Primary Track-3 QUESTION table for `sys_key`."""
    c = collections.Counter(r[sys_key] for r in q_records)
    n = len(q_records)
    acc_r = c["accepted_right"]
    acc_w = c["accepted_wrong"]
    acc_tot = acc_r + acc_w
    rev = c["review"]
    abs_r = c["abstain_absent_right"]
    abs_w = c["abstain_absent_wrong"]
    inv_r = c["abstain_invalid_right"]
    inv_w = c["abstain_invalid_wrong"]
    abstain_tot = abs_r + abs_w + inv_r + inv_w

    acc_rate = acc_tot / n if n else 0.0
    acc_of_acc = acc_r / acc_tot if acc_tot else None
    err_lo, err_hi = _exact_cp_ci(acc_w, acc_tot) if acc_tot else (0.0, 1.0)
    err_ucb95 = bound_stats.exact_ucb(acc_w, acc_tot, delta=0.05) if acc_tot else 1.0
    wrong_per_1k = 1000.0 * acc_w / n if n else 0.0
    rev_rate = rev / n if n else 0.0

    return {
        "total": n,
        "accepted": acc_tot,
        "accepted_right": acc_r,
        "accepted_wrong": acc_w,
        "review": rev,
        "abstain": abstain_tot,
        "abstain_absent_right": abs_r,
        "abstain_absent_wrong": abs_w,
        "abstain_invalid_right": inv_r,
        "abstain_invalid_wrong": inv_w,
        "accept_rate": round(acc_rate, 6),
        "acc_among_accepted": round(acc_of_acc, 6) if acc_of_acc is not None else None,
        "accepted_err_ci95": [round(err_lo, 6), round(err_hi, 6)],
        "accepted_err_ucb95": round(err_ucb95, 6),
        "wrong_per_1000_inputs": round(wrong_per_1k, 3),
        "review_rate": round(rev_rate, 6),
    }


def _doc_outcome(q_buckets):
    """Strict disjoint document classification (ANY review question makes the whole document reviewed)."""
    if "review" in q_buckets:
        return "reviewed"
    if any(b in ("accepted_wrong", "abstain_absent_wrong", "abstain_invalid_wrong") for b in q_buckets):
        return "incorrect_auto"
    if any(b == "accepted_right" for b in q_buckets):
        return "all_correct_auto"
    return "valid_auto_abstain"


def summarize_documents(q_records, sys_key, plain_key="q_plain"):
    """Compute Secondary Track-3 DOCUMENT table with disjoint counts, unsafe releases, recoveries & regressions."""
    by_doc = collections.defaultdict(list)
    for r in q_records:
        by_doc[r["doc_hash"]].append(r)

    c = collections.Counter()
    any_unsafe_docs = 0
    recoveries = regressions = clean_held = unsafe_accepted = auto_rej_valid = 0
    wall_list, calls_list, pages_total = [], [], 0

    for doc_h, grp in by_doc.items():
        bs = [r[sys_key] for r in grp]
        ps = [r[plain_key] for r in grp]
        out = _doc_outcome(bs)
        plain_out = _doc_outcome(ps)
        c[out] += 1

        has_unsafe = any(b == "accepted_wrong" for b in bs)
        if has_unsafe:
            any_unsafe_docs += 1
        if out == "incorrect_auto" and has_unsafe:
            unsafe_accepted += 1
        if out == "valid_auto_abstain":
            auto_rej_valid += 1

        plain_ok = plain_out in ("all_correct_auto", "valid_auto_abstain")
        sys_ok = out in ("all_correct_auto", "valid_auto_abstain")
        if (not plain_ok) and sys_ok:
            recoveries += 1
        elif plain_ok and out == "incorrect_auto":
            regressions += 1
        elif plain_ok and out == "reviewed" and not any(r["conflict"] for r in grp):
            clean_held += 1

        wall_list.append(sum(float(r.get("wall_s") or 0.0) for r in grp))
        calls_list.append(sum(int(r.get("n_calls") or 0) for r in grp))
        pages_total += int(grp[0].get("pages_total") or 1)

    n_docs = len(by_doc)
    auto_docs = c["all_correct_auto"] + c["incorrect_auto"] + c["valid_auto_abstain"]
    auto_ok = c["all_correct_auto"] + c["valid_auto_abstain"]
    acc_auto = auto_ok / auto_docs if auto_docs else None
    err_ucb95 = bound_stats.exact_ucb(c["incorrect_auto"], auto_docs, delta=0.05) if auto_docs else 1.0

    wall_arr = np.asarray(wall_list, dtype=float) if wall_list else np.zeros(1)
    p50_s = float(np.median(wall_arr))
    p95_s = float(np.percentile(wall_arr, 95))
    mean_calls = float(np.mean(calls_list)) if calls_list else 0.0
    # Note: individual wall_s is per-doc concurrent latency inside batched vLLM; throughput derived from total wall/batch
    total_wall = float(np.sum(wall_arr))
    cost_per_1k_seq = (1000.0 * (total_wall / max(n_docs, 1)) / 3600.0) * H100_USD_PER_HOUR

    return {
        "total_docs": n_docs,
        "all_correct_auto": c["all_correct_auto"],
        "incorrect_auto": c["incorrect_auto"],
        "valid_auto_abstain": c["valid_auto_abstain"],
        "reviewed": c["reviewed"],
        "auto_rate": round(auto_docs / n_docs, 6) if n_docs else 0.0,
        "acc_among_auto": round(acc_auto, 6) if acc_auto is not None else None,
        "auto_err_ucb95": round(err_ucb95, 6),
        "any_unsafe_release_docs": any_unsafe_docs,
        "recoveries_vs_plain": recoveries,
        "regressions_vs_plain": regressions,
        "clean_falsely_held": clean_held,
        "unsafe_accepted_docs": unsafe_accepted,
        "valid_auto_rejections": auto_rej_valid,
        "latency_p50_s": round(p50_s, 3),
        "latency_p95_s": round(p95_s, 3),
        "mean_calls_per_doc": round(mean_calls, 2),
        "pages_total": pages_total,
        "est_usd_per_1000_docs_single_stream": round(cost_per_1k_seq, 2),
        "cost_formula": f"(mean_doc_wall_s / 3600) * ${H100_USD_PER_HOUR:.2f}/H100-hr * 1000 (batched throughput is higher)",
    }


def _build_orig_map(data_root):
    import pyarrow.parquet as pq
    doc_orig = {}

    def _clean_num(s):
        return str(s).strip() if s is not None and re.search(r"\d", str(s)) else None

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

    for f in sorted((data_root / "synth-receipts/data").glob("*.parquet")):
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["id"])
            for i in range(tbl.num_rows):
                rid = str(tbl["id"][i].as_py())
                doc_orig[f"srec-{rid}"] = ("synth-receipts-photo", f.name, orig_partition_from_filename(f.name))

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

    return doc_orig


def extract_clean_records(data_root, old_corpus_root, rc1_corpus_root, out_records):
    """Build anonymized, zero-leakage per-question RC1 records across BOTH historical frozen reads and brand-new RC1 runs."""
    doc_orig = _build_orig_map(data_root)
    records = []
    seen_docs = set()

    # Order: rc1_corpus_root FIRST (brand-new never-seen reads), then old_corpus_root (reusing ONLY frozen Stage-1 reads, skipping old starshot-c1 stress)
    sources = [(rc1_corpus_root, True), (old_corpus_root, False)]
    for root, is_fresh in sources:
        if not root or not root.exists():
            continue
        cache = {}
        for p in sorted((root / "out").glob("*.jsonl.gz")):
            cname = p.name.replace(".jsonl.gz", "")
            # Folder suite is evaluated separately in folder_eval.py (and included in summary)
            if cname.startswith("folder-"):
                continue
            chunk_rows = [json.loads(l) for l in gzip.open(p, "rt")]
            if not chunk_rows:
                continue
            if cname not in cache:
                cache.clear()
                cache[cname] = json.loads((root / cname / "ocr.json").read_text())
            text = cache[cname]
            by_doc = collections.defaultdict(list)
            for r in chunk_rows:
                by_doc[r["doc"]].append(r)

            for raw_doc_id, group in by_doc.items():
                doc_id = f"rc1:{raw_doc_id}" if (is_fresh and cname.startswith(("same-", "hard-", "forge-"))) else raw_doc_id
                if doc_id in seen_docs:
                    continue
                seen_docs.add(doc_id)
                suite = group[0]["suite"]
                # Determine exact original provenance
                if is_fresh and cname.startswith(("same-", "hard-", "forge-")):
                    src, orig_part = "rc1-stress", "constructed_rc1"
                    cohort = "fresh_rc1_stress"
                    role = "custom_test"
                elif (not is_fresh) and cname.startswith(("same-", "hard-", "forge-")):
                    # Blind mixed-stream evaluation over ALL 1,800 historical frozen Stage-1 GST stress docs
                    # (zero oracle conflict filtering; NEVER used in rc1-gate fit/cal!).
                    src, orig_part = "historical-gst-stress", "constructed_historical"
                    cohort = "historical_mixed_gst_stress"
                    role = "historical_stress_eval"
                elif is_fresh and cname.startswith("rc1fat-"):
                    src, orig_part = "fatura2", "test"
                    cohort = "fresh_official_fatura2_test"
                    role = "official_test"
                elif is_fresh and cname.startswith("rc1srtr-"):
                    src, orig_part = "synth-receipts-photo", "train"
                    grp = group[0].get("group") or doc_id
                    role, _ = assign_role(src, orig_part, grp, include_holdout=True)
                    cohort = "fresh_srec_train_holdout" if role == "holdout_train" else "clean_original_train"
                elif suite == "fatura2":
                    part = doc_id.split("-")[1] if len(doc_id.split("-")) > 1 else "unresolved"
                    src, orig_part = "fatura2", part
                    grp = group[0].get("group") or doc_id
                    role, _ = assign_role(src, orig_part, grp, include_holdout=False)
                    cohort = "official_public_test" if orig_part == "test" else "clean_original_train"
                elif doc_id in doc_orig:
                    src, _, orig_part = doc_orig[doc_id]
                    grp = group[0].get("group") or doc_id
                    role, _ = assign_role(src, orig_part, grp, include_holdout=False)
                    if orig_part in ("test", "eval"):
                        cohort = "official_public_test"
                    elif orig_part == "validation":
                        cohort = "official_public_val"
                    else:
                        cohort = "clean_original_train"
                else:
                    continue

                if role == "excluded":
                    continue

                # Run BOTH old clean rules (`solver`) AND shipped RC1 policy (`policy.py`) over ALL fields (ZERO conflict filtering!)
                states_list, sums, old_fields, rc1_fields = [], [], [], []
                for r in group:
                    ps = scale.page_states(r, text)
                    states_list.append(ps)
                    sums.extend(s["summary"] for s in ps if s["summary"])
                    q = r["field"]["question"]
                    calls_by_page = {i + 1: pg.get("calls") or {} for i, pg in enumerate(r.get("pages") or ())}
                    # DocVQA has no explicit user schema -> infer kind ONLY from question!
                    exp_kind = None if src == "docvqa" else r["field"].get("kind")
                    old_f = solver.solve_single_field(ps, r["pages_total"], q, r.get("together")) | {"name": r["field"]["name"]}
                    rc1_f = policy.decide_field(q, ps, r["pages_total"], together_reads=r.get("together"), calls_by_page=calls_by_page, explicit_kind=exp_kind, use_strict=True) | {"name": r["field"]["name"], "question": q}
                    old_fields.append(old_f)
                    rc1_fields.append(rc1_f)

                old_checked, _ = solver.solve_document_fields(old_fields, sums)
                rc1_checked, _ = policy.decide_document(rc1_fields, sums)

                doc_h = hashlib.sha256(doc_id.encode()).hexdigest()[:20]
                grp_h = hashlib.sha256(str(group[0].get("group") or doc_id).encode()).hexdigest()[:16]

                for r, ps, old_res, rc1_res in zip(group, states_list, old_checked, rc1_checked):
                    pages = r.get("pages") or []
                    plain = next((v for pg in pages if (v := agree.given(pg["calls"]["first"]["raw"])) is not None), None)
                    lbl_v = next((v for pg in pages if (v := agree.given(pg["calls"].get("label", {}).get("raw", ""))) is not None), None)
                    ask2_st, ask2_val = (
                        ("answered", plain) if (plain is not None and lbl_v is not None and agree.same(plain, lbl_v))
                        else ("absent", None) if (plain is None and lbl_v is None)
                        else ("person", None)
                    )
                    # Extract zero-leakage feature vector for optional clean-calibrated risk gate
                    _, x_full, _ = F.extract_features(r, text, ps, old_res, rc1_res, rc1_res)
                    first_call = pages[0]["calls"].get("first", {}) if pages else {}
                    _, _, _, f_min_mg, _, _, _, _ = F.call_lp_stats(first_call)
                    patram_unc = -f_min_mg if first_call.get("logp") else 10.0

                    field_for_judge = dict(r["field"])
                    if src == "docvqa":
                        field_for_judge["kind"] = policy.infer_kind(field_for_judge["question"])

                    q_plain, _ = _judge_question(field_for_judge, "absent" if plain is None else "answered", plain)
                    q_ask2, _ = _judge_question(field_for_judge, ask2_st, ask2_val)
                    q_old, _ = _judge_question(field_for_judge, old_res["status"], old_res.get("answer"))
                    q_rc1, _ = _judge_question(field_for_judge, rc1_res["status"], rc1_res.get("answer"))

                    # Evidence invariant check: accepted RC1 answer MUST have proof_ok=True and non-empty page/region!
                    has_ev = bool(rc1_res.get("proof_ok") is True and rc1_res.get("page"))
                    if rc1_res["status"] == "answered" and not has_ev:
                        raise AssertionError(f"ACCEPTED WITHOUT PROOF/PAGE on {src} {doc_h}")

                    records.append(dict(
                        doc_hash=doc_h,
                        group_hash=grp_h,
                        source=src,
                        suite=suite,
                        original_partition=orig_part,
                        role=role,
                        cohort=cohort,
                        fresh_rc1=bool(is_fresh),
                        conflict=bool(r["field"].get("conflict")),
                        pages_total=int(r["pages_total"]),
                        wall_s=round(float(r.get("wall_s") or 0.0), 4),
                        n_calls=sum(len(pg.get("calls") or {}) for pg in pages),
                        patram_unc=round(float(patram_unc), 5),
                        x=[round(float(z), 5) for z in x_full],
                        q_plain=q_plain,
                        q_ask2=q_ask2,
                        q_old=q_old,
                        q_rc1=q_rc1,
                        rc1_proof_ok=bool(rc1_res.get("proof_ok", True)),
                        rc1_has_page=bool(rc1_res.get("page")),
                        policy_version=policy.POLICY_VERSION,
                    ))

    out_records.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_records, "wt") as g:
        for rec in records:
            g.write(json.dumps(rec) + "\n")
    print(f"wrote {len(records):,} clean RC1 question records ({len({r['doc_hash'] for r in records}):,} docs) -> {out_records}", flush=True)
    return records


def fit_clean_risk_gate(records, out_model=None):
    """Fit optional risk gate STRICTLY on `original_train -> fit`, calibrate STRICTLY on `original_train -> cal`.

    Aborts if ANY non-train original_partition row appears in `fit` or `cal`.
    Only tightens `accepted -> review` (never flips `review`/`abstain` to `accepted`).
    """
    fit_rows = [r for r in records if r["role"] == "fit" and r["q_rc1"] in ("accepted_right", "accepted_wrong")]
    cal_rows = [r for r in records if r["role"] == "cal"]
    for r in fit_rows + cal_rows:
        if r["original_partition"] != "train":
            raise AssertionError(f"CONTAMINATION IN CLEAN RISK GATE: {r['source']} {r['original_partition']} in {r['role']}")

    X_fit = np.asarray([r["x"] for r in fit_rows], dtype=float)
    y_fit = np.asarray([int(r["q_rc1"] == "accepted_wrong") for r in fit_rows], dtype=float)
    lr = M.fit_logreg(X_fit, y_fit, l2=4.0)
    gb = M.fit_gbdt(X_fit, y_fit, n_trees=60, lr=0.07, max_depth=3, min_child_hess=4.0, lam=10.0, subsample=0.8, colsample=0.7, seed=42)
    model = dict(kind="blend", weights=[0.4, 0.6], models=[lr, gb])

    # Calibrate document-level threshold strictly on `cal` (`original_train` only!)
    by_doc = collections.defaultdict(list)
    for r in cal_rows:
        by_doc[r["doc_hash"]].append(r)
    cal_risks, cal_errs = [], []
    for grp in by_doc.values():
        if any(r["q_rc1"] == "review" for r in grp):
            continue
        Xs = np.asarray([r["x"] for r in grp], dtype=float)
        risk = float(np.max(M.predict(model, Xs)))
        err = int(any(r["q_rc1"] in ("accepted_wrong", "abstain_absent_wrong", "abstain_invalid_wrong") for r in grp))
        cal_risks.append(risk)
        cal_errs.append(err)

    thresholds = {}
    for alpha in (0.005, 0.01, 0.02, 0.05):
        tau_emp, st_emp = bound_stats.empirical_threshold(cal_risks, cal_errs, target_err=alpha)
        tau_ltt, st_ltt = bound_stats.ltt_threshold(cal_risks, cal_errs, alpha=alpha, delta=0.05)
        thresholds[f"emp_{alpha}"] = {"tau": tau_emp, "cal": st_emp}
        thresholds[f"ltt_{alpha}"] = {"tau": tau_ltt, "cal": st_ltt}

    bundle = {
        "policy_version": policy.POLICY_VERSION,
        "trained_only_on_original_partition": "train",
        "fit_accepted_questions": len(fit_rows),
        "cal_auto_docs": len(cal_risks),
        "model": model,
        "thresholds": thresholds,
    }
    if out_model:
        out_model.parent.mkdir(parents=True, exist_ok=True)
        out_model.write_text(json.dumps(bundle))
    return bundle


def apply_risk_gate_records(records, bundle, tau):
    """Apply clean-calibrated risk gate: only tightens `accepted_* -> review` when risk >= tau."""
    if tau is None:
        return [dict(r, q_rc1_cal=r["q_rc1"]) for r in records]
    model = bundle["model"]
    X = np.asarray([r["x"] for r in records], dtype=float)
    ps = M.predict(model, X)
    out = []
    for r, p in zip(records, ps):
        nr = dict(r)
        if r["q_rc1"] in ("accepted_right", "accepted_wrong") and float(p) >= float(tau):
            nr["q_rc1_cal"] = "review"
        else:
            nr["q_rc1_cal"] = r["q_rc1"]
        nr["rc1_risk"] = round(float(p), 6)
        out.append(nr)
    return out


def score_all_cohorts(records_path, out_summary, model_out=None, folder_summary_path=None):
    rows = [json.loads(l) for l in gzip.open(records_path, "rt")]
    # Verify strict provenance invariant on loaded table
    for r in rows:
        if r["role"] in ("fit", "dev", "cal", "holdout_train") and r["original_partition"] != "train":
            raise AssertionError(f"CONTAMINATION IN TABLE: {r['source']} {r['original_partition']} in {r['role']}")

    gate_bundle = fit_clean_risk_gate(rows, out_model=model_out)
    # Pick emp_0.01 (or fallback emp_0.02 / None) calibrated strictly on `original_train -> cal`
    tau_cal = gate_bundle["thresholds"]["emp_0.01"]["tau"] or gate_bundle["thresholds"]["emp_0.02"]["tau"]
    scored = apply_risk_gate_records(rows, gate_bundle, tau_cal)

    cohorts = {
        "fresh_rc1_stress": [r for r in scored if r["cohort"] == "fresh_rc1_stress"],
        "fresh_official_fatura2_test": [r for r in scored if r["cohort"] == "fresh_official_fatura2_test"],
        "fresh_srec_train_holdout": [r for r in scored if r["cohort"] == "fresh_srec_train_holdout"],
        "official_public_test_all": [r for r in scored if r["role"] == "official_test"],
        "official_public_val_all": [r for r in scored if r["role"] == "official_validation"],
        "historical_mixed_gst_stress": [r for r in scored if r["cohort"] == "historical_mixed_gst_stress"],
        "clean_train_dev": [r for r in scored if r["role"] == "dev"],
    }

    report = {
        "policy_version": policy.POLICY_VERSION,
        "total_records": len(scored),
        "total_unique_docs": len({r["doc_hash"] for r in scored}),
        "clean_risk_gate": {
            "trained_only_on_original_partition": "train",
            "fit_accepted_questions": gate_bundle["fit_accepted_questions"],
            "cal_auto_docs": gate_bundle["cal_auto_docs"],
            "selected_tau_emp01_or_02": tau_cal,
            "thresholds": gate_bundle["thresholds"],
        },
        "cohorts": {},
    }

    for cname, sub in cohorts.items():
        if not sub:
            continue
        systems = {}
        for skey, slbl in [("q_plain", "direct_patram"), ("q_ask2", "ask_twice"), ("q_old", "old_clean_rules"), ("q_rc1", "sakshya_rc1"), ("q_rc1_cal", "sakshya_rc1_calibrated")]:
            systems[slbl] = {
                "by_question": summarize_questions(sub, skey),
                "by_document": summarize_documents(sub, skey),
            }
        # Per-source breakdown for shipped `sakshya_rc1`
        by_src = collections.defaultdict(list)
        for r in sub:
            by_src[r["source"]].append(r)
        per_source = {}
        for src, srows in sorted(by_src.items()):
            per_source[src] = {
                "by_question": summarize_questions(srows, "q_rc1"),
                "by_document": summarize_documents(srows, "q_rc1"),
                "plain_by_document": summarize_documents(srows, "q_plain"),
            }
        # Identify worst-source by accepted question accuracy
        valid_srcs = [(s, d["by_question"]["acc_among_accepted"]) for s, d in per_source.items() if d["by_question"]["acc_among_accepted"] is not None]
        worst_source = min(valid_srcs, key=lambda x: x[1])[0] if valid_srcs else None

        # Calibration-fixed operating curve (thresholds chosen ONLY on original_train -> cal!)
        op_curve = {}
        for op_name in ("ltt_0.01", "emp_0.005", "emp_0.01", "emp_0.02", "emp_0.05"):
            tinfo = gate_bundle["thresholds"].get(op_name) or {}
            tau_op = tinfo.get("tau")
            if tau_op is None:
                op_curve[op_name] = {"tau": None, "cal": tinfo.get("cal"), "observed": None}
                continue
            sub_op = apply_risk_gate_records(sub, gate_bundle, tau_op)
            op_curve[op_name] = {
                "tau": round(float(tau_op), 6),
                "cal": tinfo.get("cal"),
                "observed_by_question": summarize_questions(sub_op, "q_rc1_cal"),
                "observed_by_document": summarize_documents(sub_op, "q_rc1_cal"),
            }

        report["cohorts"][cname] = {
            "n_questions": len(sub),
            "n_docs": len({r["doc_hash"] for r in sub}),
            "n_conflict_questions": sum(r["conflict"] for r in sub),
            "systems": systems,
            "per_source": per_source,
            "worst_source": worst_source,
            "operating_curve": op_curve,
        }

    if folder_summary_path and Path(folder_summary_path).exists():
        report["folder_evaluation"] = json.loads(Path(folder_summary_path).read_text())

    if out_summary:
        out_summary.parent.mkdir(parents=True, exist_ok=True)
        out_summary.write_text(json.dumps(report, indent=2))

    # Print crisp terminal tables
    for cname, cdata in report["cohorts"].items():
        print(f"\n==================== {cname.upper()} (docs={cdata['n_docs']:,}, qs={cdata['n_questions']:,}, conflict_qs={cdata['n_conflict_questions']:,}) ====================")
        print("  [BY QUESTION]")
        print(f"  {'system':24} {'acc_R':>6} {'acc_W':>6} {'rev':>6} {'absR':>5} {'absW':>5} {'invR':>5} | {'acc%':>7} {'acc_of_acc':>10} {'err/1k':>7} {'rev%':>7}")
        for slbl in ("direct_patram", "ask_twice", "old_clean_rules", "sakshya_rc1", "sakshya_rc1_calibrated"):
            q = cdata["systems"][slbl]["by_question"]
            aoa = f"{100*q['acc_among_accepted']:.2f}%" if q["acc_among_accepted"] is not None else "n/a"
            print(f"  {slbl:24} {q['accepted_right']:6,} {q['accepted_wrong']:6,} {q['review']:6,} {q['abstain_absent_right']:5,} {q['abstain_absent_wrong']:5,} {q['abstain_invalid_right']:5,} | {100*q['accept_rate']:6.2f}% {aoa:>10} {q['wrong_per_1000_inputs']:7.1f} {100*q['review_rate']:6.2f}%")
        print("  [BY DOCUMENT]")
        print(f"  {'system':24} {'okAuto':>6} {'badAut':>6} {'okAbs':>5} {'rev':>6} {'unsafe':>6} | {'auto%':>7} {'accAuto':>9} {'rec':>4} {'reg':>4}")
        for slbl in ("direct_patram", "ask_twice", "old_clean_rules", "sakshya_rc1", "sakshya_rc1_calibrated"):
            d = cdata["systems"][slbl]["by_document"]
            aoa = f"{100*d['acc_among_auto']:.2f}%" if d["acc_among_auto"] is not None else "n/a"
            print(f"  {slbl:24} {d['all_correct_auto']:6,} {d['incorrect_auto']:6,} {d['valid_auto_abstain']:5,} {d['reviewed']:6,} {d['any_unsafe_release_docs']:6,} | {100*d['auto_rate']:6.2f}% {aoa:>9} {d['recoveries_vs_plain']:4,} {d['regressions_vs_plain']:4,}")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path)
    p.add_argument("--old-corpus", type=Path)
    p.add_argument("--rc1-corpus", type=Path)
    p.add_argument("--records", type=Path, default=Path("results/rc1-records.jsonl.gz"))
    p.add_argument("--summary", type=Path, default=Path("results/rc1-summary.json"))
    p.add_argument("--model-out", type=Path)
    p.add_argument("--folder-summary", type=Path)
    p.add_argument("--extract", action="store_true")
    p.add_argument("--score", action="store_true")
    a = p.parse_args()
    if a.extract:
        extract_clean_records(a.data, a.old_corpus, a.rc1_corpus, a.records)
    if a.score:
        score_all_cohorts(a.records, a.summary, a.model_out, a.folder_summary)


if __name__ == "__main__":
    main()
