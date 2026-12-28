"""Generate crisp publication-grade SVG risk-coverage and exact-bound figures with zero matplotlib dep."""

import argparse
import collections
import gzip
import html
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
    for grp in by_doc.values():
        risk = max(risk_fn(r) for r in grp)
        vals = [r[ans_key] for r in grp]
        outcome = "person" if "person" in vals else ("wrong" if "wrong" in vals else "right")
        out.append((risk, int(outcome == "wrong"), outcome))
    out.sort(key=lambda t: t[0])
    return out


def _curve(sorted_docs, step=25):
    xs, ys, lcbs = [], [], []
    n = len(sorted_docs)
    if n == 0:
        return xs, ys, lcbs
    errs = np.cumsum([d[1] for d in sorted_docs])
    for m in sorted(set(list(range(max(50, step), n + 1, step)) + [n])):
        k = int(errs[m - 1])
        xs.append(100.0 * m / n)
        ys.append(100.0 * (m - k) / m)
        lcbs.append(100.0 * (1.0 - bound_stats.exact_ucb(k, m)))
    return xs, ys, lcbs


def _polyline(pts):
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)


def render_svg(table_path, model_path, out_svg, title, tracks=("real", "third_party"), y_min=88.0):
    rows = [r for r in _load(table_path) if r["split"] == "test" and not r["conflict"] and r["track"] in tracks]
    bundle = json.loads(Path(model_path).read_text())
    model, lr_base, n_base = bundle["model"], bundle["lr_base"], bundle["n_base"]

    d_full = _doc_scores(rows, lambda r: float(M.predict(model, np.asarray(r["x"], dtype=float)[None, :])[0]))
    d_nologp = _doc_scores(rows, lambda r: float(M.predict(lr_base, np.asarray(r["x"][:n_base], dtype=float)[None, :])[0]))
    d_dial = _doc_scores(rows, lambda r: float(r["dial_score"]))
    d_patram = _doc_scores(rows, lambda r: float(r["patram_unc"]), ans_key="plain")

    def pt(key):
        by_doc = collections.defaultdict(list)
        for r in rows:
            by_doc[r["doc"]].append(r[key])
        c = collections.Counter("person" if "person" in v else ("wrong" if "wrong" in v else "right") for v in by_doc.values())
        auto = c["right"] + c["wrong"]
        return (100.0 * auto / len(by_doc), 100.0 * c["right"] / auto if auto else 0.0)

    W, H = 1040, 405
    y_max = 100.25

    def map_panel(px, pw, x_pct, y_pct):
        py, ph = 52, 248
        sx = px + (x_pct / 102.0) * pw
        sy = py + ((y_max - max(y_min, min(y_max, y_pct))) / (y_max - y_min)) * ph
        return sx, sy

    els = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="DejaVu Sans, Helvetica, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#fbfbfa" rx="4"/>',
    ]

    p1x, p2x, pw = 66, 588, 412
    panels = [
        (p1x, pw, f"{title} (n = {len(d_full):,})"),
        (p2x, pw, "Sakshya v2 FULL · 95% Clopper-Pearson Bound"),
    ]
    for px, w_, ptitle in panels:
        els.append(f'<text x="{px + w_/2:.1f}" y="28" text-anchor="middle" font-size="11.5" font-weight="700" fill="#262a78">{html.escape(ptitle)}</text>')
        els.append(f'<rect x="{px}" y="52" width="{w_}" height="248" fill="#ffffff" stroke="#d9dce6" stroke-width="1"/>')
        for xv in (0, 20, 40, 60, 80, 100):
            gx, _ = map_panel(px, w_, xv, y_min)
            els.append(f'<line x1="{gx:.1f}" y1="52" x2="{gx:.1f}" y2="300" stroke="#eceef4" stroke-width="1"/>')
            els.append(f'<text x="{gx:.1f}" y="318" text-anchor="middle" font-size="10" fill="#5a5e93">{xv}%</text>')
        y_step = 2.0 if (y_max - y_min) <= 13 else 4.0
        yv = y_min
        while yv <= 100.01:
            _, gy = map_panel(px, w_, 0, yv)
            els.append(f'<line x1="{px}" y1="{gy:.1f}" x2="{px + w_}" y2="{gy:.1f}" stroke="#eceef4" stroke-width="1"/>')
            els.append(f'<text x="{px - 8}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="10" fill="#5a5e93">{yv:.0f}%</text>')
            yv += y_step
        for ref, col, lbl in ((99.9, "#b3123f", "99.9%"), (99.0, "#262a78", "99.0%")):
            if ref >= y_min:
                _, ry = map_panel(px, w_, 0, ref)
                els.append(f'<line x1="{px}" y1="{ry:.1f}" x2="{px + w_}" y2="{ry:.1f}" stroke="{col}" stroke-width="1" stroke-dasharray="3 3" opacity="0.65"/>')
                els.append(f'<text x="{px + w_ - 4}" y="{ry - 3:.1f}" text-anchor="end" font-size="8.5" fill="{col}" opacity="0.9">{lbl}</text>')
        els.append(f'<text x="{px + w_/2:.1f}" y="338" text-anchor="middle" font-size="10.5" fill="#262a78">Whole-document automation (%)</text>')
    els.append('<text x="18" y="176" transform="rotate(-90 18 176)" text-anchor="middle" font-size="10.5" fill="#262a78">Accuracy among automated (%)</text>')
    els.append('<text x="536" y="176" transform="rotate(-90 536 176)" text-anchor="middle" font-size="10.5" fill="#262a78">Accuracy / 95% lower bound (%)</text>')

    step = max(25, len(d_full) // 90)
    for label, ds, col, dash, sw in [
        ("Patram min-margin", d_patram, "#8d92a8", "2 3", 1.7),
        ("Old dial (18 feat)", d_dial, "#b7791f", "6 3 2 3", 1.7),
        ("v2 no-logp (LR)", d_nologp, "#2b6cb0", "6 3", 1.9),
        ("v2 FULL (LR+GBDT)", d_full, "#0b5d4c", "", 2.6),
    ]:
        xs, ys, lcbs = _curve(ds, step=step)
        pts = [map_panel(p1x, pw, x, y) for x, y in zip(xs, ys)]
        da = f' stroke-dasharray="{dash}"' if dash else ""
        els.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}"{da} points="{_polyline(pts)}"/>')
        if label == "v2 FULL (LR+GBDT)":
            p_acc = [map_panel(p2x, pw, x, y) for x, y in zip(xs, ys)]
            p_lcb = [map_panel(p2x, pw, x, l) for x, l in zip(xs, lcbs)]
            band = _polyline(p_acc) + " " + _polyline(reversed(p_lcb))
            els.append(f'<polygon fill="#b3123f" fill-opacity="0.11" points="{band}"/>')
            els.append(f'<polyline fill="none" stroke="#0b5d4c" stroke-width="2.6" points="{_polyline(p_acc)}"/>')
            els.append(f'<polyline fill="none" stroke="#b3123f" stroke-width="1.9" stroke-dasharray="6 4" points="{_polyline(p_lcb)}"/>')

    # Keep all point-baseline labels strictly inside Panel 1 (always anchored left of dot when cx > 55%).
    offsets = {"plain": (-8, 13), "ask2": (-8, 12), "rules": (-8, -8)}
    for lbl, key, col in [("Patram alone", "plain", "#555555"), ("Ask twice", "ask2", "#7c5295"), ("Frozen rules", "rules", "#c05621")]:
        cx, cy = pt(key)
        sx, sy = map_panel(p1x, pw, cx, cy)
        els.append(f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="4.5" fill="{col}" stroke="#fff" stroke-width="1.2"/>')
        dx, dy = offsets[key]
        anch = "end" if cx > 55 else "start"
        if cx <= 55:
            dx = 8
        els.append(f'<rect x="{sx + dx - (132 if anch == "end" else 0):.1f}" y="{sy + dy - 9:.1f}" width="132" height="12" fill="#ffffff" fill-opacity="0.82" rx="2"/>')
        els.append(f'<text x="{sx + dx:.1f}" y="{sy + dy:.1f}" text-anchor="{anch}" font-size="8.6" font-weight="700" fill="{col}">{lbl} ({cx:.1f}%, {cy:.1f}%)</text>')

    # Two-row crisp legends centered cleanly under each panel (zero overlap possible).
    leg1_rows = [
        [("#0b5d4c", "", "v2 FULL (LR+GBDT)"), ("#2b6cb0", "6 3", "v2 no-logp (LR)")],
        [("#b7791f", "6 3 2 3", "Old dial (18 feat)"), ("#8d92a8", "2 3", "Patram min-margin")],
    ]
    for ri, items in enumerate(leg1_rows):
        ly = 364 + ri * 17
        lx = p1x + 56
        for col, dash, name in items:
            da = f' stroke-dasharray="{dash}"' if dash else ""
            els.append(f'<line x1="{lx}" y1="{ly}" x2="{lx + 20}" y2="{ly}" stroke="{col}" stroke-width="2.3"{da}/>')
            els.append(f'<text x="{lx + 26}" y="{ly + 3.5}" font-size="9.5" fill="#262a78">{name}</text>')
            lx += 165

    leg2 = [("#0b5d4c", "", "Observed accuracy"), ("#b3123f", "6 4", "95% exact Clopper-Pearson LCB")]
    lx = p2x + 30
    for col, dash, name in leg2:
        da = f' stroke-dasharray="{dash}"' if dash else ""
        els.append(f'<line x1="{lx}" y1="364" x2="{lx + 20}" y2="364" stroke="{col}" stroke-width="2.3"{da}/>')
        els.append(f'<text x="{lx + 26}" y="367.5" font-size="9.5" fill="#262a78">{name}</text>')
        lx += 155

    els.append("</svg>")
    Path(out_svg).parent.mkdir(parents=True, exist_ok=True)
    Path(out_svg).write_text("\n".join(els))
    print(f"wrote {out_svg}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--table", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--title", default="Track A+B (Real + Unseen Templates)")
    p.add_argument("--tracks", default="real,third_party")
    p.add_argument("--y-min", type=float, default=88.0)
    a = p.parse_args()
    render_svg(a.table, a.model, a.out, a.title, tuple(a.tracks.split(",")), a.y_min)


if __name__ == "__main__":
    main()
