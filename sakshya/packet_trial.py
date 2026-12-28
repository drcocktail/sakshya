"""End-to-end constructed packet test using the real upload handler, OCR and Patram."""
import argparse
import asyncio
import base64
import gzip
import io
import json
import threading
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def sheet(role, rows):
    image = Image.new("RGB", (1100, 1320), "white")
    pen = ImageDraw.Draw(image)
    font = lambda n: ImageFont.truetype("fonts/PT_Serif.ttf", n)
    pen.text((80, 90), "DECCAN PAPER COMPANY", fill="#22364a", font=font(34))
    pen.text((80, 190), role.replace("_", " ").upper(), fill="black", font=font(65))
    pen.line((80, 310, 1010, 310), fill="black", width=4)
    for i, (k, v) in enumerate(rows):
        y = 380 + 120*i
        pen.text((80, y), k, fill="black", font=font(34))
        pen.text((670, y), v, fill="black", font=font(36))
        pen.line((80, y+80, 1010, y+80), fill="#cccccc", width=2)
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return dict(role=role, image=base64.b64encode(buf.getvalue()).decode())


def documents(order="PO-8429", receipt="INV-7351", payment="12500.00"):
    return [sheet("invoice", [("Invoice Number", "INV-7351"), ("Purchase Order Number", "PO-8429"),
                              ("Currency", "INR"), ("Invoice Grand Total", "12500.00")]),
            sheet("purchase_order", [("Purchase Order Number", order), ("Currency", "INR"),
                                     ("Purchase Order Total", "12500.00")]),
            sheet("receipt", [("Receipt Number", "RCT-6345"), ("Invoice Number", receipt),
                              ("Currency", "INR"), ("Amount Paid", payment)])]


CASES = {"match": {}, "different_order": {"order": "PO-9326"},
         "different_invoice": {"receipt": "INV-7449"}, "overpaid": {"payment": "18500.00"}}


def replay():
    from sakshya.transaction import reconcile
    path = Path(__file__).resolve().parents[1] / "results" / "packet-trial.jsonl.gz"
    with gzip.open(path, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    if [row["case"] for row in rows] != list(CASES):
        raise ValueError("Packet trial examples are incomplete")
    for row in rows:
        result = row["result"]
        current = reconcile(result["documents"])
        if current["status"] != result["status"] or result["status"] != row["expected"]:
            raise ValueError(f"Packet decision changed on {row['case']}")
        result["reconciliation"] = current
    return rows


async def run(endpoint, path):
    # Each call runs the entire handler again, including unchanged documents.
    with path.open("x") as output:
        for name, edits in CASES.items():
            result = await endpoint({"documents": documents(**edits)})
            row = dict(case=name, expected="consistent" if not edits else "conflict", result=result)
            print(json.dumps(row), file=output, flush=True)
            print(name, result["status"], [[f["answer"] for f in d["fields"]] for d in result["documents"]], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="model")
    p.add_argument("--out", type=Path, help="Run live and write a fresh JSONL. Omit for saved replay.")
    args = p.parse_args()
    if not args.out:
        for row in replay():
            print(row["case"], row["result"]["status"])
        raise SystemExit(0)
    import app
    from sakshya.fast import Fast
    endpoint = next(r.endpoint for r in app.app.routes if r.path == "/packet")
    model = app.model = Fast(args.model)
    worker = threading.Thread(target=model.loop.run_forever, daemon=True)
    worker.start()
    try:
        asyncio.run(run(endpoint, args.out))
    finally:
        model.loop.call_soon_threadsafe(model.loop.stop)
        worker.join()
        model.close()
        app.model = None
        del model
