"""Build a portable single-file offline HTML demo (`results/sakshya-folder-demo.html`) for the Hero Messy Folder."""

import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def export(bundle_path=None, out_path=None):
    out_p = Path(out_path) if out_path else (HERE / "results" / "sakshya-folder-demo.html")
    if bundle_path:
        bundle_p = Path(bundle_path)
        if not bundle_p.exists():
            raise FileNotFoundError(f"Hero bundle missing: {bundle_p}")
        with gzip.open(bundle_p, "rt") as g:
            bundle = json.load(g)
    else:
        from sakshya.folder_api import load_hero_bundle
        bundle = load_hero_bundle()
        if not bundle:
            raise FileNotFoundError("Neither rc1-hero-folder.json.gz nor packet-trial.jsonl.gz is available.")

    html = (HERE / "web" / "folder.html").read_text()
    css = (HERE / "web" / "style.css").read_text()
    js = (HERE / "web" / "folder.js").read_text()

    safe_json = json.dumps(bundle, ensure_ascii=False).replace("</", "<\\/")
    data_tag = f'<script id="saved-folder-bundle" type="application/json">{safe_json}</script>'

    # Inline CSS and JS with zero external dependencies
    html = html.replace('<link rel="stylesheet" href="/web/style.css">', f"<style>{css}</style>")
    html = html.replace('<script src="/web/folder.js"></script>', f"{data_tag}\n<script>{js}</script>")
    # Remove server-only nav links in portable export
    html = html.replace('<a href="/">← Single page</a> · <a href="/web/packet.html">3-doc packet</a> · ', "Sakshya RC1 Portable Offline Demo · ")

    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(html)
    print(f"wrote {out_p} ({out_p.stat().st_size:,} bytes)")
    return out_p


if __name__ == "__main__":
    export()
