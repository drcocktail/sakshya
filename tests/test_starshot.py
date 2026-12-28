"""Lightweight unit tests for Starshot statistical bounds, models, and v2 root-cause checks."""

import numpy as np

from sakshya.starshot import bound_stats, features as F, models as M


def test_ltt_requires_enough_zero_error_samples():
    risks = np.linspace(0.0, 1.0, 3100)
    errors = np.zeros(3100, dtype=int)
    errors[3050:] = 1
    tau, stats = bound_stats.ltt_threshold(risks, errors, alpha=0.001, delta=0.05)
    assert tau is not None
    assert stats["n"] >= 2995
    assert stats["ucb"] <= 0.001


def test_ltt_stops_when_early_error_breaks_bound():
    risks = np.linspace(0.0, 1.0, 1000)
    errors = np.zeros(1000, dtype=int)
    errors[10] = 1
    tau, stats = bound_stats.ltt_threshold(risks, errors, alpha=0.001, delta=0.05, min_n=50)
    assert tau is None
    assert stats["n"] == 0


def test_auroc_and_aurc():
    s = np.array([0.1, 0.2, 0.8, 0.9])
    y = np.array([0, 0, 1, 1])
    assert bound_stats.auroc(s, y) == 1.0
    assert bound_stats.aurc(s, y) < bound_stats.aurc(-s, y)


def test_logreg_and_gbdt_separate_simple_signal():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(400, 6))
    y = (X[:, 0] + 0.8 * X[:, 1] > 0.5).astype(float)
    lr = M.fit_logreg(X[:300], y[:300])
    gb = M.fit_gbdt(X[:300], y[:300], n_trees=40, lr=0.1, max_depth=3, seed=1)
    assert bound_stats.auroc(M.predict(lr, X[300:]), y[300:]) > 0.9
    assert bound_stats.auroc(M.predict(gb, X[300:]), y[300:]) > 0.9


def test_near_bad_gstin_catches_14_and_16_char_errors():
    assert F.near_bad_gstin("What is the seller GSTIN?", "24MCCCHJ2158W1ZQ")
    assert F.near_bad_gstin("What is the seller GSTIN?", "29QXED6994D125")
    assert not F.near_bad_gstin("What is the seller GSTIN?", "27AAPFU0939F1ZV")
    assert not F.near_bad_gstin("What is the invoice number?", "24MCCCHJ2158W1ZQ")


def test_sentinel_and_strict_rounding():
    assert F.SENTINEL.fullmatch("NA")
    assert F.SENTINEL.fullmatch("N/A")
    assert not F.SENTINEL.fullmatch("INV-101")
    # Non-integral 117013.80 with taxable+tax=117013.86 (0.06 gap, no round_off) must be flagged.
    calls = {"sums": {"raw": '{"taxable_value": "100000.00", "cgst": "8506.93", "sgst": "8506.93", "round_off": null, "grand_total": "117013.80"}'}}
    assert F.strict_rounding_bad(calls, "117013.80")
    # Integral grand_total 117014.00 with 0.14 silent rupee rounding is allowed.
    calls_ok = {"sums": {"raw": '{"taxable_value": "100000.00", "cgst": "8506.93", "sgst": "8506.93", "round_off": null, "grand_total": "117014.00"}'}}
    assert not F.strict_rounding_bad(calls_ok, "117014.00")


def test_lp_span_locates_answer_tokens_not_json_syntax():
    call = {
        "pieces": ['{"', 'answer', '": "', 'C', '512', '"}'],
        "logp": [-0.001, -0.001, -0.001, -0.7, -0.05, -0.001],
        "top2": [-8.0, -8.0, -8.0, -0.8, -5.0, -8.0],
        "ent": [0.01, 0.01, 0.01, 0.9, 0.1, 0.01],
    }
    has, min_lp, _, min_mg, _, max_ent, _, span_len = F.call_lp_stats(call)
    assert has == 1.0
    assert abs(min_lp - (-0.7)) < 1e-6
    assert abs(min_mg - 0.1) < 1e-6
    assert abs(max_ent - 0.9) < 1e-6
    assert span_len == 2.0


def test_judge_field_docvqa_multi_answer():
    field = {"gold": "0.28", "kind": "number", "meta": {"also": ["0.28", "0.28%"]}}
    assert F.judge_field(field, "answered", "0.28") == "right"
    assert F.judge_field(field, "answered", "0.31") == "wrong"
    assert F.judge_field(field, "person", None) == "person"


def test_judge_field_symmetric_locale_numbers():
    assert F.judge_field({"gold": "56.800", "kind": "number"}, "answered", "56,800") == "right"
    assert F.judge_field({"gold": "20,909", "kind": "number"}, "answered", "20.909") == "right"
    assert F.judge_field({"gold": "$7285,98", "kind": "number"}, "answered", "$ 7 285,98") == "right"
    assert F.judge_field({"gold": "56.800", "kind": "number"}, "answered", "56.801") == "wrong"


def test_judge_field_invoice_prefix_symmetric():
    f = {"name": "invoice_number", "kind": "text", "gold": "/11-58/329"}
    assert F.judge_field(f, "answered", "INV/11-58/329") == "right"
    assert F.judge_field(f, "answered", "INV/11-58/328") == "wrong"
    assert F.judge_field({"name": "invoice_number", "kind": "text", "gold": "ID INV/34-21/669"}, "answered", "INV/34-21/669") == "right"
    assert F.judge_field({"name": "invoice_number", "kind": "text", "gold": "21641571"}, "answered", "INV21641571") == "right"


def test_arbiter_inv_flex_and_illegible_clean():
    from sakshya.starshot import arbiter as A

    fenced = 'Here is the summary:\n```json\n[["GRAND TOTAL", "48,000"], ["CASH", "100,000"]]\n```'
    assert A.parse_inv_flex(fenced) == [("GRAND TOTAL", "48,000"), ("CASH", "100,000")]
    val, had_tag, inv = A._extract_value_from_call('{"answer": "<illegible_partial>9075102</illegible_partial>"}')
    assert val == "9075102" and had_tag and not inv
    # Receipt balance triple: cash(100) - change(52) = total(48)
    cash, tot, chg = A._parse_receipt_balance([("GRAND TOTAL", "48.000"), ("TUNAI", "100.000"), ("KEMBALI", "52.000")])
    assert cash and 100000 in cash


def test_arbiter_gstin_tiebreak_never_invents_value():
    from sakshya.starshot import arbiter as A

    # Model scores invalid near-GSTIN slightly higher; tie-break swaps to valid 15-char GSTIN already in pool.
    valid_g = "24YSFFU7815L1Z4"
    invalid_g = "24YSFFU7815LIZ4"
    fake_model = {"kind": "logreg", "mu": [0.0] * len(A.CAND_FEATURES), "sd": [1.0] * len(A.CAND_FEATURES), "w": [0.0] * (len(A.CAND_FEATURES) + 1)}
    c1 = [0.0] * len(A.CAND_FEATURES)
    c2 = [0.0] * len(A.CAND_FEATURES)
    c1[0] = 1.0  # force invalid higher
    fake_model["w"][1] = 2.0
    best, _, _, _ = A.pick_best(fake_model, [(invalid_g, c1), (valid_g, c2)])
    assert best == valid_g
    # When pool contains ONLY invalid GSTIN, pick_best never invents a replacement.
    best2, _, _, _ = A.pick_best(fake_model, [(invalid_g, c1)])
    assert best2 == invalid_g


def test_gpu_arbiter_parse_choice():
    from sakshya.starshot import gpu_arbiter as G

    assert G._parse_choice('Reasoning...\n{"choice": "B", "answer": "48.000"}', ["52.000", "48.000"]) == ("48.000", False, True)
    assert G._parse_choice('{"choice": "NONE", "answer": null}', ["12345", "67890"]) == (None, True, True)
    assert G._parse_choice("Therefore A", ["100.00", "200.00"]) == ("100.00", False, True)


def test_arb_eval_pick_idx_replay_matches_tiebreak():
    from sakshya.starshot import arb_eval as AE

    # Index 0 is broken GSTIN (-1) with higher score, index 1 is valid GSTIN (2) within 2 edits.
    order = AE._pick_idx([0.9, 0.3], [-1, 2], {"0": [1]})
    assert order[0] == 1
    # Unrelated invalid GSTIN without swap edge stays unchanged.
    assert AE._pick_idx([0.9, 0.3], [-1, 2], {})[0] == 0
