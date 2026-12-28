"""A second reader that is not a language model. It never supplies an answer, it can only confirm one."""

import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sakshya.answer import number

_engine = None


def read(path):
    """Text lines on a page as [text, confidence, [x0, y0, x1, y1]]."""
    global _engine
    if _engine is None:
        from rapidocr import RapidOCR

        params = {"EngineConfig.onnxruntime.intra_op_num_threads": 2, "Global.log_level": "error"}
        # An old Linux needs an old onnxruntime, which reads these models only after their format label is lowered from 10 to 9.
        if own := os.environ.get("SAKSHYA_OCR_MODELS"):
            params |= {"Det.model_path": f"{own}/PP-OCRv6_det_small.onnx", "Rec.model_path": f"{own}/PP-OCRv6_rec_small.onnx"}
        _engine = RapidOCR(params=params)
    # Left on, the reader turns single lines over by itself, and an upside-down page looks normal to everything after it.
    r = _engine(str(path), use_cls=False)
    if r.txts is None:
        return []
    return [
        [t, round(float(s), 4), [int(b[:, 0].min()), int(b[:, 1].min()), int(b[:, 0].max()), int(b[:, 1].max())]]
        for t, s, b in zip(r.txts, r.scores, r.boxes)
    ]


def sideways(lines):
    """Most of the writing runs up or down the page."""
    size = lambda up: sum(len(t) for t, _, (x0, y0, x1, y1) in lines if len(t) >= 4 and (y1 - y0 > x1 - x0) == up)
    return size(True) > size(False)


def clearness(lines):
    """How sure the reader is, letter by letter. Upright pages score about 0.86 to 0.99, and the same pages upside down 0.67 to 0.76."""
    return sum(len(t) * s for t, s, _ in lines) / max(sum(len(t) for t, _, _ in lines), 1)


def upright(image, path):
    """Save the page the way it is meant to be read and return (page, lines). Scans often arrive on their side or upside down."""
    image.save(path, quality=95)
    lines = read(path)
    angles = (90, 270) if sideways(lines) else (180,) if clearness(lines) < 0.9 else ()
    tries = [] if sideways(lines) else [(image, lines)]
    for angle in angles:
        page = image.rotate(angle, expand=True)
        page.info["turned"] = angle
        page.save(path, quality=95)
        tries.append((page, read(path)))
    page, lines = max(tries, key=lambda t: clearness(t[1]))
    if angles:
        page.save(path, quality=95)
    return page, lines


def confirms(lines, answer, kind):
    """True when the answer is printed on the page, whole, according to OCR.

    This only shows that the text is there. It says nothing about whether it answers the question.
    """
    if kind == "number":
        n = number(answer)
        return n is not None and any(number(t) == n for l in lines for t in re.findall(r"\d[\d,]*(?:\.\d+)?", l[0]))
    parts = re.findall(r"\w+", str(answer))
    whole = r"(?<!\w)" + r"[\W_]*".join(map(re.escape, parts)) + r"(?!\w)"
    return bool(parts) and any(re.search(whole, l[0], re.I) for l in lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifests", nargs="+", type=Path)
    p.add_argument("--images", type=Path, default=Path("images"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    names = sorted({n for m in a.manifests for l in m.read_text().splitlines() for n in json.loads(l)["images"]})
    done = {json.loads(l)["image"] for l in a.out.read_text().splitlines()} if a.out.exists() else set()
    names = [n for n in names if n not in done]
    with ProcessPoolExecutor(a.workers) as pool, a.out.open("a") as f:
        for n, lines in zip(names, pool.map(read, [a.images / n for n in names])):
            f.write(json.dumps(dict(image=n, lines=lines), ensure_ascii=False) + "\n")
            f.flush()
    print(a.out, len(names), "pages read")


if __name__ == "__main__":
    main()
