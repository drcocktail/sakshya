import asyncio
import json

import pytest

pytest.importorskip("fastapi")
from PIL import Image

import app


def test_a_live_answer_goes_through_the_three_reads(monkeypatch):
    lines = [["Invoice No.: GTI/11552", 0.9, [10, 10, 300, 30]]]
    monkeypatch.setattr(app, "read_text", lambda paths: lines)
    monkeypatch.setattr(app, "set_upright", lambda image, path: (image.save(path), (image, lines))[1])
    monkeypatch.setattr(app, "tilt", lambda image: 0)

    async def ask(images, prompt, limit):
        if prompt.startswith("Copy out"):
            return dict(raw="Invoice No.: GTI/11552")
        return dict(raw=json.dumps({"answer": "GTI/11552", "label": "Invoice No.", "is": "what was asked"}))

    seen = asyncio.run(app.check(Image.new("RGB", (400, 200), "white"), "What is the invoice number?", ask))
    r = app.report("What is the invoice number?", seen)
    assert (r["status"], r["answer"], r["plain"], r["named"]) == ("answered", "GTI/11552", "GTI/11552", "Invoice No.")
    assert len(r["reads"]) == 3 and len(r["evidence"]) == 1


def test_the_samples():
    """The saved reads of the sample pages, through the call the page makes and the one the evaluation makes."""
    want = ["answered", "answered", "person", "person", "person", "absent", "answered", "faulty"]
    for s, status in zip(app.SAMPLES, want, strict=True):
        shown = app.report(s["question"], s)
        assert shown["status"] == status == app.agree.settle(s["calls"], s["ocr"])[0], s["name"]
    fixed = app.report(app.SAMPLES[6]["question"], app.SAMPLES[6])
    assert (fixed["plain"], fixed["answer"]) == ("09PDJAY7870B1Z6", "09PDJAY7870B1ZG") and len(fixed["evidence"]) == 1
    assert "words" in app.report(app.SAMPLES[2]["question"], app.SAMPLES[2])["why"]
