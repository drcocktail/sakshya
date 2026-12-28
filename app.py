"""The "Fool it" page: change a document, ask a question, compare plain Patram with the checked answer.

  python app.py --model PATH_TO_PATRAM     live, on a machine with a GPU
  python app.py --model PATH --save        read the sample pages again and store the reads
  python app.py                            saved reads for the sample pages, no GPU needed
"""

import argparse
import asyncio
import base64
import hashlib
import io
import json
import math
import tempfile
import threading
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from sakshya import agree, document, folder_api, packet
from sakshya.answer import direct
from sakshya.check import item_for
from sakshya.harness import settle, straighten, sure, tilt
from sakshya.labels import places
from sakshya.real import shrink

HERE = Path(__file__).parent
LIMIT = 20 * 2**20
SAMPLES = json.loads((HERE / "samples/samples.json").read_text())
SAVED = {(hashlib.sha256((HERE / "samples" / s["image"]).read_bytes()).hexdigest(), s["question"]): s for s in SAMPLES}

app = FastAPI(docs_url=None, redoc_url=None)
app.mount("/web", StaticFiles(directory=HERE / "web"))
app.mount("/samples", StaticFiles(directory=HERE / "samples"))
model = None
ocr_lock = threading.Lock()


@app.get("/")
def home():
    return FileResponse(HERE / "web/index.html")


@app.get("/packet/examples/{case}")
def packet_example(case: str):
    from sakshya.packet_trial import CASES, documents, replay
    if case not in CASES:
        raise HTTPException(404, "Unknown packet example")
    row = next(r for r in replay() if r["case"] == case)
    pages = documents(**CASES[case])
    for page in pages:
        page["image"] = "data:image/png;base64," + page["image"]
    return dict(saved=True, documents=pages, result=row["result"])


@app.get("/state")
def state():
    return dict(live=model is not None, samples=[dict(image=s["image"], name=s["name"], question=s["question"]) for s in SAMPLES],
                presets={k: [dict(x) for x in v] for k, v in document.PRESETS.items()})


def pages_with_total(data, limit=10):
    """Return `(rendered_page_images, true_page_count)` so unread pages beyond `limit` are NEVER silently hidden."""
    if data[:5] == b"%PDF-":
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(data)
        total = len(pdf)
        return [pdf[i].render(scale=2).to_pil().convert("RGB") for i in range(min(limit, total))], total
    return [ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")], 1


def pages(data, limit=10):
    """One upload as page images. PDFs give up to `limit` pages."""
    return pages_with_total(data, limit=limit)[0]


def read_text(paths):
    from sakshya.ocr import read

    with ocr_lock:
        return [line for p in paths for line in read(p)]


STEPS = {"first": "Read straight off the page", "reason": "After comparing every candidate", "label": "Together with its printed name"}
LOOKS = {"code": "the GSTIN, one character at a time", "totals": "the summary amounts", "zoom": "a close-up of the answer",
         "claim": "every value that could be meant, and what its label says"}


def unturn(box, angle, before, after):
    """Move a box found on the straightened page back onto the page as it was given."""
    a, (w, h), (W, H) = math.radians(angle), before, after
    at = [(x - W / 2, y - H / 2) for x in box[::2] for y in box[1::2]]
    xs, ys = [math.cos(a) * x - math.sin(a) * y + w / 2 for x, y in at], [math.sin(a) * x + math.cos(a) * y + h / 2 for x, y in at]
    return [min(xs), min(ys), max(xs), max(ys)]


def unquarter(box, turned, size):
    """The same for a page that arrived on its side or upside down."""
    x0, y0, x1, y1 = box
    w, h = size
    return {0: box, 90: [w - y1, x0, w - y0, x1], 180: [w - x1, h - y1, w - x0, h - y0], 270: [y0, h - x1, y1, h - x0]}[turned]


def set_upright(image, path):
    from sakshya.ocr import upright

    with ocr_lock:
        return upright(image, path)


async def prepare_page(image):
    """Straighten, orient and OCR one page once, returning (rgb_image, ocr_lines, geometry_meta)."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "page.jpg"
        up, lines = await asyncio.to_thread(set_upright, image, path)
        angle, flat = await asyncio.to_thread(tilt, up), up
        if angle:
            flat = await asyncio.to_thread(straighten, up)
            flat.save(path, quality=95)
            lines = await asyncio.to_thread(read_text, [path])
        with Image.open(path) as page:
            page = page.convert("RGB")
    return page, lines, dict(angle=angle, before=up.size, after=flat.size, turned=up.info.get("turned", 0), given=image.size)


async def check(image, question, ask):
    """Everything the page needs to judge again later: what was read, in which order, and how the page was turned."""
    page, lines, meta = await prepare_page(image)
    calls = await agree.look(ask, question, lines, page)
    calls = {k: dict(raw=v["raw"]) for k, v in (await agree.look_again(ask, question, calls, lines, page)).items()}
    return dict(ocr=lines, calls=calls, **meta)


def report(question, seen):
    """What the page shows. Settled from the reads alone, so saved reads and live reads go through the same code."""
    calls, lines = seen["calls"], seen["ocr"]
    back = lambda b: unquarter(unturn(b, seen["angle"], seen["before"], seen["after"]), seen.get("turned", 0), seen.get("given", seen["before"]))
    if "first" in calls:
        status, value, why = agree.settle(calls, lines)
        plain = agree.given(calls["first"]["raw"])
        state = "answered" if plain is not None else "absent" if "answer" in agree.last_json(calls["first"]["raw"]) else "unreadable"
        shown = value if status == "answered" else plain
        # A corrected tax number stands where the misread one was found.
        boxes = next((b for x in (shown, plain) if x is not None and (b := [line for _, line in agree.spots(lines, x)][:3])), [])
        steps = [dict(name=n, said=agree.given(calls[k]["raw"])) for k, n in STEPS.items() if k in calls]
        return dict(status=status, decision=document.decision_for(status), answer=value if status == "answered" else None, why=why, looked=[],
                    plain=plain, plain_state=state, reads=steps, named=agree.named(calls), evidence=[back(b) for b in boxes])
    # Sample pages saved before the present harness are settled by the rules they were read with.
    item = item_for(question, lines, ["page.jpg"])
    looked = [LOOKS[k] for k in LOOKS if k in calls]
    status, value, why = (sure(item, calls, lines) if not looked else None) or settle(item, calls, lines)
    state, plain, _ = direct(calls["direct"]["raw"])
    boxes = [line[2] for line, _, _ in places(lines, value if status == "answered" else plain)][:3] if state == "answered" or status == "answered" else []
    return dict(status=status, decision=document.decision_for(status), answer=value if status == "answered" else None, why=why, looked=looked,
                plain=plain, plain_state=state, evidence=[back(b) for b in boxes])


def decode_pages(body):
    """Decode one or more page images (or a multi-page PDF), returning `(rendered_images, true_pages_total)`."""
    if body.get("images"):
        imgs, total = [], 0
        for item in body["images"]:
            data = base64.b64decode(str(item).split(",")[-1])
            got, n = pages_with_total(data, limit=max(0, 10 - len(imgs)))
            total += n
            imgs.extend(got)
        declared = body.get("pages_total")
        return imgs, max(total, int(declared)) if isinstance(declared, int) else total
    data = base64.b64decode(str(body.get("image", "")).split(",")[-1])
    return pages_with_total(data, limit=10)


@app.post("/page")
async def first_page(request: Request):
    """Turn an uploaded photo or PDF into page images shown on the desk (up to 10 pages, reporting true `total_pages`)."""
    data = await request.body()
    if len(data) > LIMIT:
        raise HTTPException(413, "The file is larger than 20 MB. Upload a smaller one.")
    try:
        rendered, total_pages = await asyncio.to_thread(pages_with_total, data, 10)
    except Exception:
        raise HTTPException(400, "This file could not be opened. Upload a JPG, PNG or PDF.")
    urls = []
    for image in rendered:
        out = io.BytesIO()
        shrink(image, 2400).save(out, "PNG")
        urls.append("data:image/png;base64," + base64.b64encode(out.getvalue()).decode())
    return dict(image=urls[0], pages=urls, count=len(urls), pages_total=total_pages, truncated=total_pages > len(urls))


def _live_reader():
    if model is None:
        raise HTTPException(409, "Live extraction requires Patram on a GPU.")
    async def reader(*job):
        return await asyncio.wrap_future(asyncio.run_coroutine_threadsafe(model.one(*job), model.loop))
    return reader


packet.install(app, decode_pages, prepare_page, _live_reader, report)
folder_api.install(app, decode_pages, prepare_page, _live_reader, report)


@app.post("/ask")
async def ask(request: Request):
    raw = await request.body()
    if len(raw) > LIMIT * 4:
        raise HTTPException(413, "The upload is too large. Upload a smaller one.")
    body = json.loads(raw)
    question = str(body.get("question", "")).strip()[:400]
    if not question:
        raise HTTPException(400, "Type a question about the page.")
    if body.get("sample"):  # an untouched sample page
        path = HERE / "samples" / Path(str(body["sample"])).name
        if not path.is_file():
            raise HTTPException(404, "That sample page does not exist.")
        data = path.read_bytes()
        saved = SAVED.get((hashlib.sha256(data).hexdigest(), question))
        if saved and model is None:
            rep = report(question, saved)
            return document.reconcile_pages([dict(rep, calls=saved["calls"], lines=saved["ocr"])], pages_total=1, question=question) | dict(saved=True)
        imgs, total_pages = await asyncio.to_thread(pages_with_total, data, 10)
    else:
        if model is None:
            raise HTTPException(409, "Patram is not running here, so only unchanged sample pages with their own question can be checked."
                                     " To test your own changes, start app.py on a GPU machine as the README describes.")
        try:
            imgs, total_pages = await asyncio.to_thread(decode_pages, body)
        except Exception:
            raise HTTPException(400, "This page could not be opened.")
    if model is None:
        raise HTTPException(409, "Patram is not running here, so only unchanged sample pages with their own question can be checked."
                                 " To test your own changes, start app.py on a GPU machine as the README describes.")
    prepared = await asyncio.gather(*(prepare_page(im) for im in imgs))
    out = await document.ask_pages(prepared, question, _live_reader(), report, zero_guard=bool(body.get("zero_guard", True)), pages_total=total_pages, active=body.get("active") is True,
                                     strict=body.get("strict", True) is not False, filing=body.get("filing") is True)
    return out | dict(saved=False)


@app.post("/extract")
async def extract(request: Request):
    """Extract and verify multiple fields across all pages of an image or multi-page PDF."""
    raw = await request.body()
    if len(raw) > LIMIT * 4:
        raise HTTPException(413, "The upload is too large. Upload a smaller one.")
    body = json.loads(raw)
    fields = document.resolve_fields(body.get("preset"), body.get("fields"))
    if not fields:
        raise HTTPException(400, "Provide a preset or at least one field question.")
    if body.get("sample") and model is None:
        path = HERE / "samples" / Path(str(body["sample"])).name
        if not path.is_file():
            raise HTTPException(404, "That sample page does not exist.")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        matched = [s for (h, _), s in SAVED.items() if h == digest]
        if not matched:
            raise HTTPException(409, "No saved reads for this sample. Start app.py --model to extract live.")
        s = matched[0]
        rep = report(s["question"], s)
        one = document.reconcile_pages([dict(rep, calls=s["calls"], lines=s["ocr"])], pages_total=1, question=s["question"]) | dict(name="sample_field", question=s["question"])
        checked, notes = document.cross_check([one])
        return document.summarize_document(checked, notes) | dict(pages_checked=1, pages_total=1, fields=checked, saved=True)
    if model is None:
        raise HTTPException(409, "Patram is not running here. Start app.py --model on a GPU machine to extract all fields.")
    try:
        if body.get("sample"):
            path = HERE / "samples" / Path(str(body["sample"])).name
            imgs, total_pages = await asyncio.to_thread(pages_with_total, path.read_bytes(), 10)
        else:
            imgs, total_pages = await asyncio.to_thread(decode_pages, body)
    except Exception:
        raise HTTPException(400, "This document could not be opened.")
    prepared = await asyncio.gather(*(prepare_page(im) for im in imgs))
    out = await document.extract_pages(prepared, fields, _live_reader(), report, zero_guard=bool(body.get("zero_guard", True)), pages_total=total_pages, active=body.get("active") is True,
                                     strict=body.get("strict", True) is not False, filing=body.get("filing") is True)
    return out | dict(saved=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model")
    p.add_argument("--save", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    if a.model:
        from sakshya.fast import Fast

        model = Fast(a.model)
        if a.save:
            for s in SAMPLES:
                page = pages((HERE / "samples" / s["image"]).read_bytes())[0]
                s.pop("ocr", None), s.pop("calls", None)
                s.update(model.loop.run_until_complete(check(page, s["question"], model.one)))
                print(s["name"], report(s["question"], s), flush=True)
            (HERE / "samples/samples.json").write_text(json.dumps(SAMPLES, ensure_ascii=False, indent=1))
            model.close()
            raise SystemExit
        threading.Thread(target=model.loop.run_forever, daemon=True).start()
    uvicorn.run(app, host=a.host, port=a.port)
