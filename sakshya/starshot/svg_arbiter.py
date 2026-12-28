"""Render a publication-grade SVG chart comparing 100%-automated (0%-review) accuracy across methods."""

import argparse
import html
from pathlib import Path


def render_zero_review_svg(groups, out_svg, title="100% Automated (0% Human Review) — Untouched TEST Accuracy"):
    """groups: list of dicts {label, n, plain, dial, arb, oracle} with percentages 0..100."""
    W, H = 1040, 355
    px, py, pw, ph = 66, 52, 944, 224
    y_min, y_max = 60.0, 105.0

    def sy(val):
        return py + ((y_max - max(y_min, min(y_max, val))) / (y_max - y_min)) * ph

    els = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="DejaVu Sans, Helvetica, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#fbfbfa" rx="4"/>',
        f'<text x="{W/2:.1f}" y="28" text-anchor="middle" font-size="12.5" font-weight="700" fill="#262a78">{html.escape(title)}</text>',
        f'<text x="{W/2:.1f}" y="44" text-anchor="middle" font-size="9.5" fill="#5a5e93">Whole-document exact accuracy with zero documents deferred to humans (higher is better)</text>',
        f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#ffffff" stroke="#d9dce6" stroke-width="1"/>',
    ]

    for yv in (60, 70, 80, 90, 95, 100):
        gy = sy(yv)
        dash = ' stroke-dasharray="3 3"' if yv in (95, 100) else ""
        col = "#0b5d4c" if yv == 100 else "#eceef4"
        els.append(f'<line x1="{px}" y1="{gy:.1f}" x2="{px + pw}" y2="{gy:.1f}" stroke="{col}" stroke-width="1"{dash} opacity="0.8"/>')
        els.append(f'<text x="{px - 8}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="10" fill="#5a5e93">{yv}%</text>')

    series = [
        ("plain", "Patram alone", "#8d92a8"),
        ("dial", "Old dial.best()", "#b7791f"),
        ("arb", "Sakshya Arbiter", "#0b5d4c"),
        ("oracle", "Saved-view ceiling", "#2b6cb0"),
    ]
    slot = pw / max(len(groups), 1)
    bw = min(28.0, (slot - 28.0) / len(series))
    group_w = bw * len(series)

    for gi, g in enumerate(groups):
        gx0 = px + gi * slot + (slot - group_w) / 2.0
        for si, (key, _, col) in enumerate(series):
            val = float(g[key])
            x = gx0 + si * bw
            y = sy(val)
            h = max(0.0, (py + ph) - y)
            els.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw - 2:.1f}" height="{h:.1f}" fill="{col}" rx="1.5"/>')
            if key in ("plain", "arb"):
                els.append(f'<text x="{x + (bw - 2)/2:.1f}" y="{y - 5.0:.1f}" text-anchor="middle" font-size="8.0" font-weight="700" fill="{col}">{val:.1f}%</text>')
        cx = px + gi * slot + slot / 2.0
        els.append(f'<text x="{cx:.1f}" y="{py + ph + 16}" text-anchor="middle" font-size="9.6" font-weight="700" fill="#262a78">{html.escape(g["label"])}</text>')
        els.append(f'<text x="{cx:.1f}" y="{py + ph + 29}" text-anchor="middle" font-size="8.5" fill="#5a5e93">n = {g["n"]:,}</text>')

    # Legend centered at bottom
    lx = 205
    ly = 334
    for _, name, col in series:
        els.append(f'<rect x="{lx}" y="{ly - 9}" width="12" height="10" fill="{col}" rx="1.5"/>')
        els.append(f'<text x="{lx + 17}" y="{ly}" font-size="9.8" fill="#262a78">{html.escape(name)}</text>')
        lx += 165

    els.append("</svg>")
    Path(out_svg).parent.mkdir(parents=True, exist_ok=True)
    Path(out_svg).write_text("\n".join(els))
    print(f"wrote {out_svg}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--json", required=True, help="JSON list of group dicts")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--title", default="100% Automated (0% Human Review) — Untouched TEST Accuracy")
    a = p.parse_args()
    import json
    render_zero_review_svg(json.loads(a.json), a.out, a.title)


if __name__ == "__main__":
    main()
