"""Starshot feature extraction, ablation training, Learn-Then-Test calibration, and one-shot test scoring.

Enforces strict separation:
  - `dev`  (20%): feature analysis & model fitting (5-fold grouped CV)
  - `cal`  (20%): Learn-Then-Test / Clopper-Pearson threshold selection ONLY
  - `test` (60%): scored ONCE after freezing model + thresholds

Reports Track A (real public docs), Track B (third-party unseen templates/photos), and
Track C (fresh Indian GST adversarial stress, answerable vs must-stop) separately!
"""

import argparse
import collections
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from sakshya import agree, dial, scale, solver
from sakshya.starshot import bound_stats, features as F, models as M


def _agg_doc(outcomes):
    if "person" in outcomes:
        return "person"
    if "wrong" in outcomes:
        return "wrong"
    return "right"


def build_table(folder, out_path):
    """Extract compact per-question feature records from all chunk *.jsonl.gz outputs."""
    out_dir = folder / "out"
    paths = sorted(out_dir.glob("*.jsonl.gz"))
    if not paths:
        raise ValueError(f"No outputs in {out_dir}")
    rows_out = []
    cache = {}
    for p in paths:
        chunk_rows = [json.loads(l) for l in gzip.open(p, "rt")]
        if not chunk_rows:
            continue
        cname = chunk_rows[0]["chunk"]
        if cname not in cache:
            cache.clear()
            cache[cname] = json.loads((folder / cname / "ocr.json").read_text())
        text = cache[cname]
        # Group by document so cross-field solver runs identically to production
        by_doc = collections.defaultdict(list)
        for r in chunk_rows:
            by_doc[r["doc"]].append(r)
        for doc_id, group in by_doc.items():
            fields, states_list, sums = [], [], []
            for r in group:
                ps = scale.page_states(r, text)
                states_list.append(ps)
                sums.extend(s["summary"] for s in ps if s["summary"])
                fields.append(solver.solve_single_field(ps, r["pages_total"], r["field"]["question"], r.get("together")) | {"name": r["field"]["name"]})
            checked, _ = solver.solve_document_fields(fields, sums)
            for r, ps, base_res in zip(group, states_list, checked):
                q = r["field"]["question"]
                v2_strict = F.v2_decide(q, ps, base_res, r, text, use_multiview=False, use_strict=True)
                v2_mv = F.v2_decide(q, ps, base_res, r, text, use_multiview=True, use_strict=True)
                cand, x, n_base = F.extract_features(r, text, ps, base_res, v2_strict, v2_mv)
                pages = r.get("pages") or []
                plain = next((v for pg in pages if (v := agree.given(pg["calls"]["first"]["raw"])) is not None), None)
                lbl_v = next((v for pg in pages if (v := agree.given(pg["calls"].get("label", {}).get("raw", ""))) is not None), None)
                ask2_status, ask2_val = ("answered", plain) if (plain is not None and lbl_v is not None and agree.same(plain, lbl_v)) else ("absent", None) if (plain is None and lbl_v is None) else ("person", None)
                # Raw Patram mean logp baseline (first call only)
                first_call = pages[0]["calls"].get("first", {}) if pages else {}
                _, f_min_lp, f_mean_lp, f_min_mg, _, _, _, _ = F.call_lp_stats(first_call)
                # Simple Patram uncertainty = -min_margin (higher = riskier)
                patram_unc = -f_min_mg if first_call.get("logp") else 10.0
                # Frozen dial score
                dial_score = float(dial.risk(x[:len(dial.NAMES)]))
                # Outcomes for every baseline & candidate answer
                # Fallback tag inference if an adversarial chunk was claimed before manifest post-tagging
                cname_r = r.get("chunk") or ""
                is_stress = cname_r.startswith(("same-", "hard-", "forge-"))
                track = r.get("track") or ("stress" if is_stress else "unknown")
                split = r.get("split")
                if not split and is_stress:
                    b = int(hashlib.sha256(cname_r.encode()).hexdigest()[:8], 16) % 100
                    split = "dev" if b < 20 else ("cal" if b < 40 else "test")
                group = r.get("group") or (cname_r if is_stress else doc_id)
                rows_out.append(dict(
                    doc=hashlib.sha256(doc_id.encode()).hexdigest()[:20],
                    group=group,
                    suite=r["suite"],
                    track=track,
                    split=split or "test",
                    conflict=bool(r["field"].get("conflict")),
                    wall_s=float(r.get("wall_s") or 0.0),
                    n_calls=sum(len(pg.get("calls") or {}) for pg in pages),
                    x=x,
                    n_base=n_base,
                    patram_unc=patram_unc,
                    dial_score=dial_score,
                    plain=F.judge_field(r["field"], "absent" if plain is None else "answered", plain),
                    ask2=F.judge_field(r["field"], ask2_status, ask2_val),
                    rules=F.judge_field(r["field"], base_res["status"], base_res["answer"]),
                    v2_strict=F.judge_field(r["field"], v2_strict["status"], v2_strict["answer"]),
                    v2_mv=F.judge_field(r["field"], v2_mv["status"], v2_mv["answer"]),
                    cand=F.judge_field(r["field"], "absent" if cand is None else "answered", cand),
                ))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt") as g:
        for row in rows_out:
            g.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows_out):,} question rows ({len({r['doc'] for r in rows_out}):,} docs) -> {out_path}", flush=True)


def _load(path):
    with gzip.open(path, "rt") as g:
        return [json.loads(l) for l in g]


def _doc_records(rows, risk_fn, ans_key="cand"):
    """Aggregate per-question rows into per-document (group, track, suite, conflict, risk, plain, auto_err, ok_at_all)."""
    by_doc = collections.defaultdict(list)
    for r in rows:
        by_doc[r["doc"]].append(r)
    docs = []
    for doc_id, grp in by_doc.items():
        risk = max(risk_fn(r) for r in grp)
        cand_out = _agg_doc([r[ans_key] for r in grp])
        plain_out = _agg_doc([r["plain"] for r in grp])
        docs.append(dict(
            doc=doc_id,
            group=grp[0]["group"],
            track=grp[0]["track"],
            suite=grp[0]["suite"],
            conflict=any(r["conflict"] for r in grp),
            risk=float(risk),
            err=int(cand_out == "wrong"),
            plain_err=int(plain_out == "wrong"),
            wall_s=sum(r["wall_s"] for r in grp),
            n_calls=sum(r["n_calls"] for r in grp),
        ))
    return docs


def _summarize_rule(name, rows, key):
    by_doc = collections.defaultdict(list)
    for r in rows:
        by_doc[r["doc"]].append(r)
    cnt = collections.Counter(_agg_doc([r[key] for r in grp]) for grp in by_doc.values())
    auto = cnt["right"] + cnt["wrong"]
    acc = cnt["right"] / auto if auto else float("nan")
    ucb = bound_stats.exact_ucb(cnt["wrong"], auto) if auto else 1.0
    print(f"  {name:26} {cnt['right']:6,}/{cnt['wrong']:5,}/{cnt['person']:6,} | cov={auto/len(by_doc):6.2%} | acc={acc:7.3%} | 95% err UCB={ucb:6.3%}")


def _summarize_at_tau(name, docs, tau, show_ci=False):
    if tau is None:
        print(f"  {name:26}  (no threshold met target on cal)")
        return
    accepted = [d for d in docs if d["risk"] < tau]
    n = len(accepted)
    k = sum(d["err"] for d in accepted)
    cov = n / len(docs) if docs else 0.0
    acc = (n - k) / n if n else float("nan")
    ucb = bound_stats.exact_ucb(k, n) if n else 1.0
    line = f"  {name:26} {n-k:6,}/{k:5,}/{len(docs)-n:6,} | cov={cov:6.2%} | acc={acc:7.3%} | 95% err UCB={ucb:6.3%}"
    if show_ci and docs:
        ci = bound_stats.cluster_bootstrap_ci(
            [d["group"] for d in docs],
            [d["risk"] < tau for d in docs],
            [d["err"] for d in docs],
            n_boot=1000,
        )
        line += f" | clus[{ci['clusters']}] errCI=[{ci['err_lo']:.3%},{ci['err_hi']:.3%}]"
    print(line)


def _transition(docs, tau):
    c = collections.Counter()
    for d in docs:
        p = "right" if d["plain_err"] == 0 else "wrong"
        s = ("wrong" if d["err"] else "right") if (tau is not None and d["risk"] < tau) else "review"
        c[(p, s)] += 1
    print(
        f"  Transitions (plain->v2): preserved={c[('right','right')]:,} recovered={c[('wrong','right')]:,} "
        f"regression={c[('right','wrong')]:,} prevented={c[('wrong','review')]:,} "
        f"undetected={c[('wrong','wrong')]:,} unnec_review={c[('right','review')]:,}"
    )


def _fit_and_eval(rows, out_model, track_filter=None, allow_conflict=False):
    def keep(r):
        if track_filter and r["track"] not in track_filter:
            return False
        if not allow_conflict and r["conflict"]:
            return False
        return True

    sub = [r for r in rows if keep(r)]
    dev = [r for r in sub if r["split"] == "dev"]
    cal = [r for r in sub if r["split"] == "cal"]
    test = [r for r in sub if r["split"] == "test"]
    print(f"\n==================== TRACK={track_filter or 'ALL'} (conflict={allow_conflict}) ====================")
    print(f"Split Qs: dev={len(dev):,} cal={len(cal):,} test={len(test):,}")
    if len(dev) < 100 or len(cal) < 100 or len(test) < 100:
        print("  Insufficient rows for 3-way split.")
        return None
    X_dev = np.asarray([r["x"] for r in dev], dtype=float)
    y_dev = np.asarray([int(r["cand"] == "wrong") for r in dev], dtype=float)
    n_base = dev[0]["n_base"]

    # Ablation 1: base features only (NO logprobs)
    lr_base = M.fit_logreg(X_dev[:, :n_base], y_dev, l2=4.0)
    # Ablation 2: full features (logprobs + OCR + multi-view)
    lr_full = M.fit_logreg(X_dev, y_dev, l2=4.0)
    gb_full = M.fit_gbdt(X_dev, y_dev, n_trees=80, lr=0.07, max_depth=3, min_child_hess=4.0, lam=8.0, subsample=0.8, colsample=0.7, seed=42)
    blend = dict(kind="blend", weights=[0.4, 0.6], models=[lr_full, gb_full])

    def risk_lr_base(r):
        return float(M.predict(lr_base, np.asarray(r["x"][:n_base], dtype=float)[None, :])[0])

    def risk_blend(r):
        return float(M.predict(blend, np.asarray(r["x"], dtype=float)[None, :])[0])

    def risk_v2_only(r):
        return 0.0 if r["v2_mv"] != "person" else 1.0

    # Compare ranking quality (AUROC / AURC) on untouched TEST docs
    d_test_patram = _doc_records(test, lambda r: r["patram_unc"], ans_key="plain")
    d_test_dial = _doc_records(test, lambda r: r["dial_score"])
    d_test_nologp = _doc_records(test, risk_lr_base)
    d_test_full = _doc_records(test, risk_blend)
    d_cal_full = _doc_records(cal, risk_blend)
    d_cal_nologp = _doc_records(cal, risk_lr_base)
    d_cal_dial = _doc_records(cal, lambda r: r["dial_score"])
    d_cal_patram = _doc_records(cal, lambda r: r["patram_unc"], ans_key="plain")

    print("\n--- Baselines on TEST (whole docs: right / wrong / review) ---")
    for label, key in [("Patram alone", "plain"), ("Ask twice", "ask2"), ("Frozen rules", "rules"), ("v2 strict", "v2_strict"), ("v2 strict+multiview", "v2_mv")]:
        _summarize_rule(label, test, key)

    print("\n--- Ranking Quality on TEST (whole docs) ---")
    for label, docs in [
        ("Patram min-margin only", d_test_patram),
        ("Old dial (18 feat)", d_test_dial),
        ("Starshot no-logp (LR)", d_test_nologp),
        ("Starshot FULL (LR+GBDT)", d_test_full),
    ]:
        auc = bound_stats.auroc([d["risk"] for d in docs], [d["err"] for d in docs])
        rc = bound_stats.aurc([d["risk"] for d in docs], [d["err"] for d in docs])
        print(f"  {label:26} docs={len(docs):6,} err={sum(d['err'] for d in docs):5,} | AUROC={auc:.4f} | AURC={rc:.5f}")

    # Calibrate on CAL ONLY using both Empirical Target & exact finite-sample LTT (95% UCB <= alpha)
    thresholds = {}
    print("\n--- Calibrated Operating Points (threshold picked on CAL ONLY -> scored ONCE on TEST) ---")
    for alpha in (0.001, 0.005, 0.01, 0.02, 0.05):
        tau_emp, cstat_emp = bound_stats.empirical_threshold([d["risk"] for d in d_cal_full], [d["err"] for d in d_cal_full], target_err=alpha)
        tau_ltt, cstat_ltt = bound_stats.ltt_threshold([d["risk"] for d in d_cal_full], [d["err"] for d in d_cal_full], alpha=alpha, delta=0.05)
        thresholds[f"emp_{alpha}"] = dict(tau=tau_emp, cal=cstat_emp)
        thresholds[f"ltt_{alpha}"] = dict(tau=tau_ltt, cal=cstat_ltt)
        print(f"  [target {100*(1-alpha):.1f}% right | alpha={alpha}]")
        _summarize_at_tau(f"  FULL emp@{alpha}", d_test_full, tau_emp, show_ci=(alpha in (0.001, 0.01)))
        _summarize_at_tau(f"  FULL LTT-95@{alpha}", d_test_full, tau_ltt, show_ci=(alpha in (0.001, 0.01)))
        if alpha in (0.001, 0.01):
            for blabel, cdocs, tdocs in [
                ("  Patram-LP emp", d_cal_patram, d_test_patram),
                ("  Old-dial emp", d_cal_dial, d_test_dial),
                ("  No-logp emp", d_cal_nologp, d_test_nologp),
            ]:
                btau, _ = bound_stats.empirical_threshold([d["risk"] for d in cdocs], [d["err"] for d in cdocs], target_err=alpha)
                _summarize_at_tau(blabel, tdocs, btau)
            _transition(d_test_full, tau_emp)

    # Also print matched-error oracle coverage curve (diagnostic only, clearly marked)
    print("\n--- Diagnostic TEST Risk-Coverage Curve (FULL model, NOT a calibrated claim) ---")
    sr = sorted(d_test_full, key=lambda d: d["risk"])
    n_tot = len(sr)
    errs = 0
    for cov_target in (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 1.00):
        m = max(1, int(round(cov_target * n_tot)))
        k = sum(d["err"] for d in sr[:m])
        print(f"  cov={m/n_tot:6.2%} (n={m:5,}) -> wrong={k:4,} | acc={(m-k)/m:7.3%} | 95% err UCB={bound_stats.exact_ucb(k, m):6.3%}")

    # Per-suite breakdown at empirical 99% and 99.9%
    tau_999 = thresholds["emp_0.001"]["tau"]
    tau_99 = thresholds["emp_0.01"]["tau"]
    print("\n--- Per-Suite TEST Breakdown ---")
    for label, tau in [("emp@0.001 (99.9%)", tau_999), ("emp@0.01 (99.0%)", tau_99)]:
        if tau is None:
            continue
        print(f"  [{label}, tau={tau:.5f}]")
        by_s = collections.defaultdict(list)
        for d in d_test_full:
            by_s[d["suite"]].append(d)
        for s in sorted(by_s):
            _summarize_at_tau(f"    {s}", by_s[s], tau)

    # Save bundle
    bundle = dict(
        features=F.FEATURE_NAMES,
        model=blend,
        lr_base=lr_base,
        n_base=n_base,
        thresholds=thresholds,
        dev_docs=len({r["doc"] for r in dev}),
        cal_docs=len(d_cal_full),
        test_docs=len(d_test_full),
    )
    if out_model:
        out_model.parent.mkdir(parents=True, exist_ok=True)
        out_model.write_text(json.dumps(bundle))
    return bundle


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract", type=Path, help="Starshot folder with chunk outputs")
    p.add_argument("--table", type=Path, default=Path("results/starshot-table.jsonl.gz"))
    p.add_argument("--fit-eval", action="store_true")
    p.add_argument("--model-out", type=Path)
    a = p.parse_args()
    if a.extract:
        build_table(a.extract, a.table)
    if a.fit_eval:
        rows = _load(a.table)
        # 1. Real public documents ONLY (Track A)
        _fit_and_eval(rows, a.model_out and a.model_out.with_name("starshot-real.json"), track_filter={"real"})
        # 2. Third-party unseen layouts & photo thermal receipts (Track B)
        _fit_and_eval(rows, a.model_out and a.model_out.with_name("starshot-3p.json"), track_filter={"third_party"})
        # 3. Real + Third-party honest (Track A + B)
        _fit_and_eval(rows, a.model_out, track_filter={"real", "third_party"})
        # 4. Adversarial Indian GST stress (Track C, answerable + must-stop separately!)
        _fit_and_eval(rows, a.model_out and a.model_out.with_name("starshot-stress.json"), track_filter={"stress"}, allow_conflict=False)
        # Check must-stop breaches on Track C test split under v1 / v2_strict / v2_mv
        stop = [r for r in rows if r["track"] == "stress" and r["conflict"] and r["split"] == "test"]
        if stop:
            print(f"\n==================== TRACK C MUST-STOP BREACHES (TEST, n={len(stop):,}) ====================")
            for k in ("plain", "ask2", "rules", "v2_strict", "v2_mv"):
                b = sum(r[k] == "wrong" for r in stop)
                print(f"  {k:20} breaches={b:4,} / {len(stop):4,} ({b/len(stop):.2%})")


if __name__ == "__main__":
    main()
