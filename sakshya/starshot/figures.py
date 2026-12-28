"""Generate publication-grade Starshot risk-coverage-bound and transition figures from saved table."""

import argparse
import collections
import gzip
import json
from pathlib import Path

import numpy as np

from sakshya.starshot import bound_stats, models as M


def _load(path):
    with gzip.open(path, "rt") as g:
        return [json.loads(l) for l in g]


def _doc_scores(rows, risk_fn, ans_key="cand"):
    by_doc = collections.defaultdict(list)
    for r in rows:
        by_doc[r["doc"]].append(r)
    out = []
    for doc_id, grp in by_doc.items():
        risk = max(risk_fn(r) for r in grp)
        vals = [r[ans_key] for r in grp]
        outcome = "person" if "person" in vals else ("wrong" if "wrong" in vals else "right")
        out.append((risk, int(outcome == "wrong"), outcome))
    out.sort(key=lambda t: t[0])
    return out


def _curve(sorted_docs, step=25):
    xs, ys, ucbs = [], [], []
    n = len(sorted_docs)
    if n == 0:
        return xs, ys, ucbs
    errs = np.cumsum([d[1] for d in sorted_docs])
    for m in sorted(set(list(range(max(50, step), n + 1, step)) + [n])):
        k = int(errs[m - 1])
        xs.append(100.0 * m / n)
        ys.append(100.0 * (m - k) / m)
        ucbs.append(100.0 * (1.0 - bound_stats.exact_ucb(k, m)))
    return xs, ys, ucbs


def plot_curves(table_path, model_path, out_png, track_label="Track A+B (Real + Unseen Templates)", tracks=("real", "third_party")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in _load(table_path) if r["split"] == "test" and not r["conflict"] and r["track"] in tracks]
    if not rows:
        raise ValueError(f"No test rows for tracks={tracks}")
    bundle = json.loads(Path(model_path).read_text())
    model = bundle["model"]
    lr_base = bundle["lr_base"]
    n_base = bundle["n_base"]

    d_full = _doc_scores(rows, lambda r: float(M.predict(model, np.asarray(r["x"], dtype=float)[None, :])[0]))
    d_nologp = _doc_scores(rows, lambda r: float(M.predict(lr_base, np.asarray(r["x"][:n_base], dtype=float)[None, :])[0]))
    d_dial = _doc_scores(rows, lambda r: float(r["dial_score"]))
    d_patram = _doc_scores(rows, lambda r: float(r["patram_unc"]), ans_key="plain")

    # Point baselines
    def pt(key):
        by_doc = collections.defaultdict(list)
        for r in rows:
            by_doc[r["doc"]].append(r[key])
        c = collections.Counter("person" if "person" in v else ("wrong" if "wrong" in v else "right") for v in by_doc.values())
        auto = c["right"] + c["wrong"]
        return (100.0 * auto / len(by_doc), 100.0 * c["right"] / auto if auto else 0.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=180)
    fig.patch.set_facecolor("#fbfbfa")
    for ax in (ax1, ax2):
        ax.set_facecolor("#fbfbfa")
        ax.grid(True, alpha=0.25, linewidth=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    styles = [
        ("Sakshya v2 FULL (logprobs+OCR+MV)", d_full, "#0b5d4c", "-", 2.3),
        ("Sakshya v2 (no logprobs)", d_nologp, "#2b6cb0", "--", 1.7),
        ("Old dial (18 feat)", d_dial, "#b7791f", "-.", 1.5),
        ("Patram min-margin only", d_patram, "#888888", ":", 1.5),
    ]
    for label, ds, color, ls, lw in styles:
        xs, ys, ucbs = _curve(ds, step=max(20, len(ds) // 80))
        ax1.plot(xs, ys, label=label, color=color, linestyle=ls, linewidth=lw)
        if "FULL" in label:
            ax2.plot(xs, ys, label="Observed accuracy", color=color, linewidth=2.3)
            ax2.plot(xs, ucbs, label="95% exact LCB (Clopper-Pearson)", color="#b3123f", linestyle="--", linewidth=1.8)
            ax2.fill_between(xs, ucbs, ys, color="#b3123f", alpha=0.09)

    for label, key, marker, color in [
        ("Patram alone", "plain", "v", "#666666"),
        ("Ask twice", "ask2", "s", "#7c5295"),
        ("Frozen rules", "rules", "o", "#c05621"),
        ("v2 strict+MV", "v2_mv", "D", "#0b5d4c"),
    ]:
        cx, cy = pt(key)
        ax1.scatter([cx], [cy], marker=marker, s=62, color=color, zorder=6, label=f"{label} ({cx:.1f}%, {cy:.1f}%)")

    for ax in (ax1, ax2):
        ax.axhline(99.9, color="#b3123f", linestyle=":", linewidth=1.0, alpha=0.7)
        ax.axhline(99.0, color="#262a78", linestyle=":", linewidth=0.9, alpha=0.5)
        ax.set_xlabel("Whole-document automation (%)", fontsize=10)
        ax.set_xlim(left=0, right=102)
        ax.set_ylim(bottom=max(80, min(96, pt("plain")[1] - 2)), top=100.15)
    ax1.set_ylabel("Accuracy among automated docs (%)", fontsize=10)
    ax1.set_title(f"{track_label}\nRisk-Coverage Frontier (n = {len(d_full):,} untouched test docs)", fontsize=10.5, fontweight="bold")
    ax1.legend(loc="lower left", fontsize=7.5, frameon=True, facecolor="white", framealpha=0.9)
    ax2.set_title("Exact Finite-Sample Safety Bound\n(Sakshya v2 FULL, one-sided 95% Clopper-Pearson)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Accuracy / lower confidence bound (%)", fontsize=10)
    ax2.legend(loc="lower left", fontsize=8, frameon=True, facecolor="white", framealpha=0.9)
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    print(f"saved {out_png}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--label", default="Track A+B (Real + Unseen Templates)")
    p.add_argument("--tracks", default="real,third_party")
    a = p.parse_args()
    plot_curves(a.table, a.model, a.out, a.label, tuple(a.tracks.split(",")))


if __name__ == "__main__":
    main()
