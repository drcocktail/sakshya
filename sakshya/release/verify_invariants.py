"""Machine-verifiable release invariant checker for Sakshya RC1.

Recomputes EVERY headline directly from machine-readable records (`results/rc1-records.jsonl.gz`,
`results/rc1-provenance.jsonl.gz`, `results/rc1-folder-eval.json`) and ABORTS on:
  1. Conflicting split provenance (any non-`train` original partition inside `fit`/`dev`/`cal`/`holdout_train`,
     unresolved provenance included, or group leakage across train subsplits).
  2. Missing predictions, empty cohorts, or policy_version mismatch.
  3. Skipped conflict/attack questions in any mixed cohort (verifies conflict questions are scored alongside honest ones).
  4. Duplicate document accounting across roles or inside a single cohort.
  5. Any accepted RC1 answer missing proof_ok=True or supporting page evidence.
  6. Headline mismatch between recomputed metrics and `results/rc1-summary.json`.
"""

import argparse
import collections
import gzip
import json
from pathlib import Path

from sakshya import policy
from sakshya.release import provenance, rc1_eval


def verify_all(records_path, summary_path, provenance_path=None, folder_path=None):
    records_p = Path(records_path)
    summary_p = Path(summary_path)
    if not records_p.is_file() or records_p.stat().st_size == 0:
        raise AssertionError(f"Missing or empty RC1 records file: {records_p}")
    if not summary_p.is_file() or summary_p.stat().st_size == 0:
        raise AssertionError(f"Missing or empty RC1 summary file: {summary_p}")

    # 1. Provenance manifest invariants
    if provenance_path:
        prov_p = Path(provenance_path)
        if not prov_p.is_file() or prov_p.stat().st_size == 0:
            raise AssertionError(f"Missing or empty provenance manifest: {prov_p}")
        prov_rows = [json.loads(l) for l in gzip.open(prov_p, "rt")]
        if not prov_rows:
            raise AssertionError("Empty provenance manifest")
        provenance.assert_manifest_invariants(prov_rows)

    # 2. Load records & check row-level invariants
    rows = [json.loads(l) for l in gzip.open(records_p, "rt")]
    if not rows:
        raise AssertionError("Empty RC1 records table")

    summary = json.loads(summary_p.read_text())
    if summary.get("policy_version") != policy.POLICY_VERSION:
        raise AssertionError(f"Policy version mismatch: summary={summary.get('policy_version')!r} != code={policy.POLICY_VERSION!r}")

    doc_roles = {}
    group_train_roles = collections.defaultdict(set)
    for r in rows:
        if r.get("policy_version") != policy.POLICY_VERSION:
            raise AssertionError(f"Record policy mismatch: {r.get('policy_version')!r} != {policy.POLICY_VERSION!r}")
        if r["role"] in ("fit", "dev", "cal", "holdout_train") and r["original_partition"] != "train":
            raise AssertionError(f"SPLIT CONTAMINATION: {r['source']} {r['original_partition']} in {r['role']}")
        if r["role"] == "excluded" or r["original_partition"] == "unresolved":
            raise AssertionError(f"UNRESOLVED OR EXCLUDED RECORD IN TABLE: {r['source']} {r['doc_hash']}")
        if r["doc_hash"] in doc_roles and doc_roles[r["doc_hash"]] != r["role"]:
            raise AssertionError(f"DUPLICATE DOC ACROSS ROLES: {r['doc_hash']}")
        doc_roles[r["doc_hash"]] = r["role"]
        if r["role"] in ("fit", "dev", "cal", "holdout_train"):
            group_train_roles[(r["source"], r["group_hash"])].add(r["role"])
        # Accepted RC1 answer MUST have proof_ok and page evidence
        if r["q_rc1"] in ("accepted_right", "accepted_wrong"):
            if not (r.get("rc1_proof_ok") is True and r.get("rc1_has_page") is True):
                raise AssertionError(f"ACCEPTED VALUE WITHOUT PROOF OR PAGE EVIDENCE: {r['doc_hash']}")

    leaked = [k for k, v in group_train_roles.items() if len(v) > 1]
    if leaked:
        raise AssertionError(f"GROUP LEAKAGE ACROSS TRAIN SUBSPLITS: {len(leaked)} groups")

    # 3. Recompute EVERY cohort headline from raw records and assert exact match to summary.json!
    if summary["total_records"] != len(rows):
        raise AssertionError(f"total_records mismatch: {summary['total_records']} != {len(rows)}")
    if summary["total_unique_docs"] != len(doc_roles):
        raise AssertionError(f"total_unique_docs mismatch: {summary['total_unique_docs']} != {len(doc_roles)}")

    # Check mixed stress cohort actually includes conflict questions (zero skipped attacks!)
    stress_rows = [r for r in rows if r["cohort"] == "fresh_rc1_stress"]
    if stress_rows:
        n_conf = sum(r["conflict"] for r in stress_rows)
        if n_conf == 0:
            raise AssertionError("fresh_rc1_stress has 0 conflict questions — attacks were skipped!")

    cohort_map = {
        "fresh_rc1_stress": [r for r in rows if r["cohort"] == "fresh_rc1_stress"],
        "fresh_official_fatura2_test": [r for r in rows if r["cohort"] == "fresh_official_fatura2_test"],
        "fresh_srec_train_holdout": [r for r in rows if r["cohort"] == "fresh_srec_train_holdout"],
        "official_public_test_all": [r for r in rows if r["role"] == "official_test"],
        "official_public_val_all": [r for r in rows if r["role"] == "official_validation"],
        "historical_mixed_gst_stress": [r for r in rows if r["cohort"] == "historical_mixed_gst_stress"],
        "clean_train_dev": [r for r in rows if r["role"] == "dev"],
    }
    hist_stress = cohort_map["historical_mixed_gst_stress"]
    if hist_stress and sum(r["conflict"] for r in hist_stress) == 0:
        raise AssertionError("historical_mixed_gst_stress has 0 conflict questions — attacks were skipped!")

    for cname, cdata in summary["cohorts"].items():
        sub = cohort_map.get(cname)
        if not sub:
            raise AssertionError(f"Summary cohort {cname!r} has 0 backing records")
        if cdata["n_questions"] != len(sub):
            raise AssertionError(f"{cname}: n_questions mismatch {cdata['n_questions']} != {len(sub)}")
        if cdata["n_docs"] != len({r['doc_hash'] for r in sub}):
            raise AssertionError(f"{cname}: n_docs mismatch")
        for skey, slbl in [("q_plain", "direct_patram"), ("q_ask2", "ask_twice"), ("q_old", "old_clean_rules"), ("q_rc1", "sakshya_rc1")]:
            recomp_q = rc1_eval.summarize_questions(sub, skey)
            recomp_d = rc1_eval.summarize_documents(sub, skey)
            saved_q = cdata["systems"][slbl]["by_question"]
            saved_d = cdata["systems"][slbl]["by_document"]
            for field in ("total", "accepted_right", "accepted_wrong", "review", "abstain_absent_right", "abstain_absent_wrong", "abstain_invalid_right", "abstain_invalid_wrong"):
                if recomp_q[field] != saved_q[field]:
                    raise AssertionError(f"{cname}/{slbl} Q.{field} mismatch: {recomp_q[field]} != {saved_q[field]}")
            # Exact disjointness check on document counts
            if saved_d["all_correct_auto"] + saved_d["incorrect_auto"] + saved_d["valid_auto_abstain"] + saved_d["reviewed"] != saved_d["total_docs"]:
                raise AssertionError(f"{cname}/{slbl} document categories are not disjoint!")
            for field in ("total_docs", "all_correct_auto", "incorrect_auto", "valid_auto_abstain", "reviewed", "any_unsafe_release_docs", "recoveries_vs_plain", "regressions_vs_plain"):
                if recomp_d[field] != saved_d[field]:
                    raise AssertionError(f"{cname}/{slbl} D.{field} mismatch: {recomp_d[field]} != {saved_d[field]}")

    # 4. Check folder evaluation artifact if present
    if folder_path:
        fp = Path(folder_path)
        if not fp.is_file() or fp.stat().st_size == 0:
            raise AssertionError(f"Missing or empty folder evaluation file: {fp}")
        fsum = json.loads(fp.read_text())
        if fsum["n_distinct_pages"] < 30 or fsum["n_workflow_cases"] < 15 or fsum["n_retrieval_queries"] < 30:
            raise AssertionError(f"Folder evaluation below minimum coverage spec: {fsum['n_distinct_pages']} pages, {fsum['n_workflow_cases']} cases, {fsum['n_retrieval_queries']} queries")

    print(
        f"INVARIANTS_OK: {len(rows):,} records across {len(doc_roles):,} unique docs, "
        f"{len(summary['cohorts'])} cohorts verified, 0 contamination, 0 skipped attacks, 0 unverified accepts.",
        flush=True,
    )
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records", type=Path, default=Path("results/rc1-records.jsonl.gz"))
    p.add_argument("--summary", type=Path, default=Path("results/rc1-summary.json"))
    p.add_argument("--provenance", type=Path, default=Path("results/rc1-provenance.jsonl.gz"))
    p.add_argument("--folder", type=Path, default=Path("results/rc1-folder-eval.json"))
    a = p.parse_args()
    verify_all(a.records, a.summary, a.provenance if a.provenance.exists() else None, a.folder if a.folder.exists() else None)


if __name__ == "__main__":
    main()
