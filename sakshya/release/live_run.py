"""Live Patram 1.5 CLI runner for a fresh permitted document or unordered messy folder.

Runs the exact same production decision path (`sakshya/policy.py` + `sakshya/document.py` + `sakshya/ledger.py`)
as `app.py` and offline replay.

Usage:
  python -m sakshya.release.live_run path/to/invoice.png --model model --question "What is the total amount payable?"
  python -m sakshya.release.live_run path/to/messy_folder/ --model model --out result.json
"""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

from sakshya import document, ledger, policy
from sakshya.release.build_rc1_suites import FOLDER_SCHEMA


async def run_live(target_path, model_path, question=None, preset="invoice", out_path=None):
    import app as web_app
    from sakshya.fast import Fast

    target = Path(target_path)
    if not target.exists():
        raise FileNotFoundError(f"Input path does not exist: {target}")

    fast = Fast(model_path)

    async def ask(*args, **kwargs):
        return await fast.one(*args, **kwargs)

    try:
        if target.is_dir():
            files = sorted(p for p in target.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".pdf"))
            if not files:
                raise ValueError(f"No PNG/JPG/PDF files found in folder: {target}")
            docs = []
            for idx, fp in enumerate(files, 1):
                raw = fp.read_bytes()
                ch = hashlib.sha256(raw).hexdigest()
                imgs, total = web_app.pages_with_total(raw, limit=10)
                prepared = await asyncio.gather(*(web_app.prepare_page(im) for im in imgs))
                ext = await document.extract_pages(prepared, FOLDER_SCHEMA, ask, web_app.report, pages_total=total, strict=True)
                ocr_text = "\n".join(line[0] for _, lines, _ in prepared for line in lines)
                docs.append({
                    "doc_id": fp.stem,
                    "file_name": fp.name,
                    "content_hash": ch,
                    "ocr_text": ocr_text,
                    "fields": ext["fields"],
                    "notes": ext["notes"],
                    "policy_version": policy.POLICY_VERSION,
                    "authenticity": "not_assessed",
                })
            idx_obj = ledger.FolderIndex(docs, complete_ledger=True)
            result = {
                "mode": "live_folder",
                "model": str(model_path),
                "policy_version": policy.POLICY_VERSION,
                "ledger": idx_obj.ledger,
                "csv": ledger.export_verified_csv(idx_obj.ledger),
            }
        else:
            raw = target.read_bytes()
            imgs, total = web_app.pages_with_total(raw, limit=10)
            prepared = await asyncio.gather(*(web_app.prepare_page(im) for im in imgs))
            if question:
                res = await document.ask_pages(prepared, question, ask, web_app.report, pages_total=total, strict=True)
                result = {"mode": "live_ask", "file": target.name, "model": str(model_path), "policy_version": policy.POLICY_VERSION, "result": res}
            else:
                fields = document.resolve_fields(preset=preset)
                res = await document.extract_pages(prepared, fields, ask, web_app.report, pages_total=total, strict=True)
                result = {"mode": "live_extract", "file": target.name, "preset": preset, "model": str(model_path), "policy_version": policy.POLICY_VERSION, "result": res}
    finally:
        fast.close()

    text = json.dumps(result, indent=2, default=str)
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(text)
    print(text)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, help="Single image/PDF file or unordered messy folder")
    p.add_argument("--model", default="model", help="Path to frozen bharatgenai/Patram1.5-7B weights")
    p.add_argument("--question", help="Optional single question for a single document")
    p.add_argument("--preset", default="invoice", choices=sorted(document.PRESETS))
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    asyncio.run(run_live(a.path, a.model, question=a.question, preset=a.preset, out_path=a.out))


if __name__ == "__main__":
    main()
