"""Machine-verifiable invariant tests: abort on split contamination, missing files, skipped attacks, or unverified accepts."""

import gzip
import json
from pathlib import Path

import pytest

from sakshya import policy
from sakshya.release import verify_invariants as VI

ROOT = Path(__file__).resolve().parents[1]


def _make_record(**kw):
    base = dict(
        doc_hash="doc1", group_hash="grp1", source="fatura2", suite="fatura2",
        original_partition="test", role="official_test", cohort="official_public_test_all",
        fresh_rc1=True, conflict=False, pages_total=1, wall_s=0.5, n_calls=4,
        patram_unc=-2.0, x=[0.0] * 10,
        q_plain="accepted_right", q_ask2="accepted_right", q_old="accepted_right", q_rc1="accepted_right",
        rc1_proof_ok=True, rc1_has_page=True, policy_version=policy.POLICY_VERSION,
    )
    base.update(kw)
    return base


def test_invariants_reject_contamination_unverified_accept_and_mismatch(tmp_path):
    rec_p = tmp_path / "rec.jsonl.gz"
    sum_p = tmp_path / "sum.json"

    def write(rows, summary):
        with gzip.open(rec_p, "wt") as g:
            for r in rows:
                g.write(json.dumps(r) + "\n")
        sum_p.write_text(json.dumps(summary))

    # 1. Contamination: original_partition='test' inside role='fit'
    write([_make_record(role="fit", original_partition="test")], {"policy_version": policy.POLICY_VERSION, "total_records": 1, "total_unique_docs": 1, "cohorts": {}})
    with pytest.raises(AssertionError, match="SPLIT CONTAMINATION"):
        VI.verify_all(rec_p, sum_p)

    # 2. Unverified accepted value (rc1_proof_ok=False)
    write([_make_record(rc1_proof_ok=False)], {"policy_version": policy.POLICY_VERSION, "total_records": 1, "total_unique_docs": 1, "cohorts": {}})
    with pytest.raises(AssertionError, match="WITHOUT PROOF"):
        VI.verify_all(rec_p, sum_p)

    # 3. Skipped attacks in fresh_rc1_stress
    write([_make_record(cohort="fresh_rc1_stress", role="custom_test", original_partition="constructed_rc1", conflict=False)], {"policy_version": policy.POLICY_VERSION, "total_records": 1, "total_unique_docs": 1, "cohorts": {}})
    with pytest.raises(AssertionError, match="0 conflict questions"):
        VI.verify_all(rec_p, sum_p)

    # 4. Missing file fails visibly
    with pytest.raises(AssertionError, match="Missing or empty"):
        VI.verify_all(tmp_path / "missing.jsonl.gz", sum_p)


def test_release_artifacts_verify_cleanly_when_present():
    rec = ROOT / "results" / "rc1-records.jsonl.gz"
    summ = ROOT / "results" / "rc1-summary.json"
    if not (rec.exists() and summ.exists()):
        pytest.skip("RC1 release records not built yet")
    prov = ROOT / "results" / "rc1-provenance.jsonl.gz"
    fold = ROOT / "results" / "rc1-folder-eval.json"
    assert VI.verify_all(rec, summ, prov if prov.exists() else None, fold if fold.exists() else None) is True
