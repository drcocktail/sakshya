"""Statistical bounds and Learn-Then-Test (LTT) selective risk calibration."""

import math
import numpy as np

from sakshya.bound import upper_bound


def exact_ucb(errors, n, delta=0.05):
    """Exact one-sided Clopper-Pearson upper bound on error rate."""
    return upper_bound(int(errors), int(n), delta=delta)


def ltt_threshold(risks, errors, alpha=0.001, delta=0.05, min_n=50):
    """Fixed-sequence Learn-Then-Test threshold picking the largest coverage whose exact
    one-sided (1-delta) upper bound on P(wrong | risk < tau) stays <= alpha.

    Returns (tau, stats_dict) or (None, stats_dict) if no threshold satisfies the bound.
    """
    order = np.argsort(risks, kind="mergesort")
    sr = np.asarray(risks, dtype=float)[order]
    se = np.asarray(errors, dtype=int)[order]
    uniq_idx = np.flatnonzero(np.diff(sr) > 0)
    ends = np.append(uniq_idx + 1, len(sr))
    # Start at the smallest prefix size where even 0 errors can clear exact_ucb <= alpha;
    # this depends only on (alpha, delta), never on the observed error labels.
    if 0.0 < alpha < 1.0 and 0.0 < delta < 1.0:
        min_zero_n = int(math.ceil(math.log(delta) / math.log1p(-alpha)))
    else:
        min_zero_n = min_n
    start_n = max(int(min_n), min_zero_n)
    best = None
    for end in ends:
        if end < start_n:
            continue
        k = int(se[:end].sum())
        ucb = exact_ucb(k, int(end), delta=delta)
        if ucb <= alpha:
            tau = float(sr[end] if end < len(sr) else sr[end - 1] + 1e-12)
            best = (tau, dict(n=int(end), errors=k, emp_err=k / int(end), ucb=ucb, coverage=int(end) / len(sr)))
        else:
            # Fixed-sequence testing stops at the first failure to preserve FWER control.
            break
    if best is None:
        return None, dict(n=0, errors=0, emp_err=None, ucb=1.0, coverage=0.0)
    return best


def empirical_threshold(risks, errors, target_err=0.001, min_n=50):
    """Largest threshold whose empirical calibration error rate stays <= target_err."""
    order = np.argsort(risks, kind="mergesort")
    sr = np.asarray(risks, dtype=float)[order]
    se = np.asarray(errors, dtype=int)[order]
    uniq_idx = np.flatnonzero(np.diff(sr) > 0)
    ends = np.append(uniq_idx + 1, len(sr))
    best = None
    for end in ends:
        if end < min_n:
            continue
        k = int(se[:end].sum())
        rate = k / int(end)
        if rate <= target_err:
            tau = float(sr[end] if end < len(sr) else sr[end - 1] + 1e-12)
            best = (tau, dict(n=int(end), errors=k, emp_err=rate, ucb=exact_ucb(k, int(end)), coverage=int(end) / len(sr)))
    if best is None:
        return None, dict(n=0, errors=0, emp_err=None, ucb=1.0, coverage=0.0)
    return best


def cluster_bootstrap_ci(groups, auto_flags, err_flags, n_boot=2000, seed=42):
    """Cluster bootstrap 95% CI for coverage and selective error rate (clustered by doc/template)."""
    rng = np.random.default_rng(seed)
    by_g = {}
    for g, a, e in zip(groups, auto_flags, err_flags):
        if g not in by_g:
            by_g[g] = [0, 0, 0]
        by_g[g][0] += 1
        by_g[g][1] += int(bool(a))
        by_g[g][2] += int(bool(a) and bool(e))
    arr = np.asarray(list(by_g.values()), dtype=float)
    m = len(arr)
    if m == 0:
        return dict(cov_lo=0.0, cov_hi=0.0, err_lo=0.0, err_hi=1.0)
    covs = np.empty(n_boot)
    errs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, m, size=m)
        s = arr[idx].sum(axis=0)
        covs[b] = s[1] / s[0] if s[0] > 0 else 0.0
        errs[b] = s[2] / s[1] if s[1] > 0 else math.nan
    valid_errs = errs[~np.isnan(errs)]
    return dict(
        clusters=m,
        cov_lo=float(np.quantile(covs, 0.025)),
        cov_hi=float(np.quantile(covs, 0.975)),
        err_lo=float(np.quantile(valid_errs, 0.025)) if len(valid_errs) else 0.0,
        err_hi=float(np.quantile(valid_errs, 0.975)) if len(valid_errs) else 1.0,
    )


def auroc(scores, labels):
    """Exact rank-based AUROC (higher score = more likely wrong)."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=int)
    pos = y.sum()
    neg = len(y) - pos
    if pos == 0 or neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s[order[j]] == s[order[i]]:
            j += 1
        r = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = r
        i = j
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2.0) / (pos * neg))


def aurc(risks, errors):
    """Area under the risk-coverage curve (lower is better)."""
    order = np.argsort(risks, kind="mergesort")
    se = np.asarray(errors, dtype=float)[order]
    n = len(se)
    if n == 0:
        return float("nan")
    return float(np.mean(np.cumsum(se) / np.arange(1, n + 1)))
