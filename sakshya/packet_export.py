"""Make a portable HTML demo from the saved cases. No web server or GPU at viewing time."""
import argparse
import json
from pathlib import Path

from sakshya.packet_trial import CASES

WEB = Path(__file__).resolve().parents[1] / "web"


def build():
    from app import packet_example

    template = (WEB / "packet.html").read_text()
    # Keep the application's rendering and controls. Omit the server-only upload form.
    start = template.index('<details id="upload"')
    end = template.index("</details>", start) + len("</details>")
    template = template[:start] + template[end:]
    template = template.replace('<a href="/">← Sakshya · Single document</a>', '<strong>Sakshya · Offline demo</strong>')
    css = (WEB / "style.css").read_text()
    css = css[css.index(":root {"):].replace("Anek, sans-serif", "system-ui, sans-serif")
    template = template.replace('<link rel="stylesheet" href="/web/style.css">', f"<style>{css}</style>")
    cases = {name: packet_example(name) for name in CASES}
    data = json.dumps(cases, separators=(",", ":")).replace("<", r"\u003c")
    script = (WEB / "packet.js").read_text()
    return template.replace('<script src="/web/packet.js"></script>',
                            f'<script id="saved-packets" type="application/json">{data}</script>\n<script>{script}</script>')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/sakshya-demo.html"))
    args = parser.parse_args()
    args.out.write_text(build())
    print(args.out)
