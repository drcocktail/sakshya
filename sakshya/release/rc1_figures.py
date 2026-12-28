"""Generate clean, zero-matplotlib publication-grade SVG charts for Sakshya RC1 release documentation.

Never reads quarantined exploratory artifacts. Reads ONLY `results/rc1-summary.json` and `results/rc1-folder-eval.json`.
"""

import argparse
import html
import json
from pathlib import Path


def render_public_svg(summary_path, out_svg):
    """Two-panel bar comparison: (Left) Wrong releases per 1,000 inputs; (Right) Whole-document accuracy among automated."""
    data = json.loads(Path(summary_path).read_text())
    cohorts = data.get("cohorts") or {}
    c_pub = cohorts.get("official_public_test_all")
    c_val = cohorts.get("official_public_val_all")
    c_hist = cohorts.get("historical_mixed_gst_stress")
    c_fresh = cohorts.get("fresh_rc1_stress")

    triples = [
        ("Public Test", c_pub),
        ("Public Val", c_val),
        ("Mixed Stress", c_hist),
        ("Fresh H100 Stress", c_fresh),
    ]
    triples = [(n, c) for n, c in triples if c]

    W, H = 1040, 325
    els = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="DejaVu Sans, Helvetica, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#fbfbfa" rx="4"/>',
    ]

    series = [
        ("direct_patram", "Direct Patram", "#8d92a8"),
        ("ask_twice", "Ask twice", "#7c5295"),
        ("sakshya_rc1", "Sakshya RC1 (shipped)", "#0b5d4c"),
        ("ltt_0.01", "RC1 + clean LTT@0.01", "#1d4ed8"),
    ]

    def get_metric(c, skey, kind):
        if skey == "ltt_0.01":
            op = (c.get("operating_curve") or {}).get("ltt_0.01") or {}
            if op.get("tau") is not None:
                return op["observed_by_question"]["wrong_per_1000_inputs"] if kind == "err1k" else 100.0 * (op["observed_by_document"]["acc_among_auto"] or 0.0)
            skey = "sakshya_rc1_calibrated"
        sd = (c.get("systems") or {}).get(skey)
        if not sd:
            return 0.0
        return sd["by_question"]["wrong_per_1000_inputs"] if kind == "err1k" else 100.0 * (sd["by_document"]["acc_among_auto"] or 0.0)

    def draw_panel(px, pw, title, subtitle, kind):
        py, ph = 48, 198
        els.append(f'<text x="{px + pw/2:.1f}" y="22" text-anchor="middle" font-size="11.5" font-weight="700" fill="#262a78">{html.escape(title)}</text>')
        els.append(f'<text x="{px + pw/2:.1f}" y="37" text-anchor="middle" font-size="8.6" fill="#5a5e93">{html.escape(subtitle)}</text>')
        els.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#ffffff" stroke="#d9dce6" stroke-width="1"/>')

        if kind == "err1k":
            # Log-like sqrt or log1p scale so both 418.9 and 2.3 are crisply visible!
            import math
            ymax = math.log10(600.0)
            ticks = [0, 5, 15, 50, 150, 450]
            def sy(v):
                lv = math.log10(max(1.0, v + 1.0))
                return py + ph - (min(lv, ymax) / ymax) * (ph - 14)
        else:
            ticks = [20, 40, 60, 80, 95, 100]
            def sy(v):
                return py + ((105.0 - max(15.0, min(105.0, v))) / 90.0) * ph

        for tv in ticks:
            gy = sy(tv)
            dash = ' stroke-dasharray="3 3"' if (kind != "err1k" and tv in (95, 100)) else ""
            els.append(f'<line x1="{px}" y1="{gy:.1f}" x2="{px + pw}" y2="{gy:.1f}" stroke="#eceef4" stroke-width="1"{dash}/>')
            lbl = f"{tv}" if kind == "err1k" else f"{tv}%"
            els.append(f'<text x="{px - 6}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="9" fill="#5a5e93">{lbl}</text>')

        slot = pw / max(len(triples), 1)
        bw = min(28.0, (slot - 24.0) / len(series))
        gw = bw * len(series)
        for gi, (gname, c) in enumerate(triples):
            gx0 = px + gi * slot + (slot - gw) / 2.0
            for si, (skey, _, col) in enumerate(series):
                val = get_metric(c, skey, kind)
                x = gx0 + si * bw
                y = sy(val)
                h = max(2.0, (py + ph) - y)
                els.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bw - 2:.1f}" height="{h:.1f}" fill="{col}" rx="1.5"/>')
                if si in (0, 2, 3):
                    txt = f"{val:.1f}" if kind == "err1k" else f"{val:.1f}%"
                    # Slight vertical stagger between adjacent RC1 & LTT labels to prevent any touch
                    dy = -11.5 if (si == 3 and kind != "err1k") else -3.5
                    els.append(f'<text x="{x + (bw - 2)/2:.1f}" y="{y + dy:.1f}" text-anchor="middle" font-size="7.6" font-weight="700" fill="{col}">{txt}</text>')
            cx = px + gi * slot + slot / 2.0
            els.append(f'<text x="{cx:.1f}" y="{py + ph + 15}" text-anchor="middle" font-size="8.6" font-weight="700" fill="#262a78">{html.escape(gname)}</text>')
            els.append(f'<text x="{cx:.1f}" y="{py + ph + 26}" text-anchor="middle" font-size="7.3" fill="#5a5e93">{c["n_docs"]:,} docs ({c["n_questions"]:,} qs)</text>')

    draw_panel(58, 434, "Silent Wrong Releases per 1,000 Questions", "Lower is better · log scale · zero test-in-train, zero oracle routing", "err1k")
    draw_panel(568, 434, "Whole-Document Accuracy Among Automated (%)", "Higher is better · disjoint doc-level accounting", "doc_acc")

    lx = 165
    for _, name, col in series:
        els.append(f'<rect x="{lx}" y="297" width="11" height="10" fill="{col}" rx="1.5"/>')
        els.append(f'<text x="{lx + 16}" y="305.5" font-size="9.5" fill="#262a78">{html.escape(name)}</text>')
        lx += 185

    els.append("</svg>")
    Path(out_svg).parent.mkdir(parents=True, exist_ok=True)
    Path(out_svg).write_text("\n".join(els))
    print(f"wrote {out_svg}")


def render_folder_svg(folder_json_path, out_svg):
    f = json.loads(Path(folder_json_path).read_text())
    W, H = 1040, 310
    px, py, pw, ph = 66, 52, 940, 185

    def sy(val):
        return py + ((105.0 - max(0.0, min(105.0, val))) / 105.0) * ph

    n_abs = max(f["n_absent_queries"], 1)
    lex_abs_acc = 100.0 * (1.0 - f["plain_ocr_absent_errors"] / n_abs)
    pat_abs_acc = 100.0 * (1.0 - f["patram_structured_absent_errors"] / n_abs)
    groups = [
        ("Recall@3\n(30 answerable)", 100.0 * f["plain_ocr_lexical_recall_at_3"], 100.0 * f["patram_structured_recall_at_3"]),
        ("Absent-Query\nAccuracy (6 qs)", lex_abs_acc, pat_abs_acc),
        ("Cited Answer\nAccuracy (36 qs)", 0.0, 100.0 * f["patram_cited_answer_accuracy"]),
        ("Workflow Cases\nPassed (18 cases)", 0.0, 100.0 * f["workflow_pass_rate"]),
    ]

    els = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="DejaVu Sans, Helvetica, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#fbfbfa" rx="4"/>',
        f'<text x="{W/2:.1f}" y="26" text-anchor="middle" font-size="12" font-weight="700" fill="#262a78">Messy Supplier Folder Retrieval &amp; Reconciliation ({f["n_distinct_pages"]} H100 Patram Pages, 18 Cases, 36 Queries)</text>',
        f'<text x="{W/2:.1f}" y="42" text-anchor="middle" font-size="9" fill="#5a5e93">Plain OCR + SQLite FTS5 lexical baseline vs. Patram-Structured Sakshya RC1 Ledger (false joins={f["patram_retrieval_false_joins"]}, dup errors={f["workflow_duplicate_errors"]})</text>',
        f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" fill="#ffffff" stroke="#d9dce6" stroke-width="1"/>',
    ]
    for yv in (0, 25, 50, 75, 100):
        gy = sy(yv)
        els.append(f'<line x1="{px}" y1="{gy:.1f}" x2="{px + pw}" y2="{gy:.1f}" stroke="#eceef4" stroke-width="1"/>')
        els.append(f'<text x="{px - 8}" y="{gy + 3.5:.1f}" text-anchor="end" font-size="9.5" fill="#5a5e93">{yv}%</text>')

    slot = pw / len(groups)
    bw = 54.0
    for i, (lbl, v_lex, v_pat) in enumerate(groups):
        cx = px + i * slot + slot / 2.0
        if i < 2:
            y1 = sy(v_lex)
            els.append(f'<rect x="{cx - bw - 4:.1f}" y="{y1:.1f}" width="{bw:.1f}" height="{(py + ph) - y1:.1f}" fill="#8d92a8" rx="2"/>')
            els.append(f'<text x="{cx - bw/2 - 4:.1f}" y="{y1 - 4:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#5a5e93">{v_lex:.1f}%</text>')
        else:
            els.append(f'<text x="{cx - bw/2 - 4:.1f}" y="{py + ph - 8:.1f}" text-anchor="middle" font-size="8.5" fill="#8d92a8">n/a (lexical)</text>')
        y2 = sy(v_pat)
        els.append(f'<rect x="{cx + 4:.1f}" y="{y2:.1f}" width="{bw:.1f}" height="{(py + ph) - y2:.1f}" fill="#0b5d4c" rx="2"/>')
        els.append(f'<text x="{cx + bw/2 + 4:.1f}" y="{y2 - 4:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#0b5d4c">{v_pat:.1f}%</text>')
        for li, line in enumerate(lbl.split("\n")):
            els.append(f'<text x="{cx:.1f}" y="{py + ph + 16 + li * 12:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#262a78">{html.escape(line)}</text>')

    els.append('<rect x="330" y="284" width="12" height="10" fill="#8d92a8" rx="1.5"/>')
    els.append('<text x="347" y="293" font-size="9.5" fill="#262a78">Plain OCR + SQLite FTS5 lexical baseline</text>')
    els.append('<rect x="590" y="284" width="12" height="10" fill="#0b5d4c" rx="1.5"/>')
    els.append('<text x="607" y="293" font-size="9.5" fill="#262a78">Patram-Structured Sakshya RC1 Ledger</text>')
    els.append("</svg>")
    Path(out_svg).parent.mkdir(parents=True, exist_ok=True)
    Path(out_svg).write_text("\n".join(els))
    print(f"wrote {out_svg}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", type=Path)
    p.add_argument("--public-out", type=Path)
    p.add_argument("--folder", type=Path)
    p.add_argument("--folder-out", type=Path)
    a = p.parse_args()
    if a.summary and a.public_out:
        render_public_svg(a.summary, a.public_out)
    if a.folder and a.folder_out:
        render_folder_svg(a.folder, a.folder_out)


if __name__ == "__main__":
    main()
