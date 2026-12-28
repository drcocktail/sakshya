"""Starshot high-throughput Patram 1.5 reader with token logprobs and multi-view probes.

Runs completely on frozen bharatgenai/Patram1.5-7B via vLLM AsyncLLM:
  1. Standard Sakshya first/second round (agree.look + agree.look_again), saving compact
     top-5 logprob uncertainty summaries (chosen logp, best-alternative logp, top-5 entropy)
     for every single call at zero extra forward passes.
  2. Question-independent full-page field inventory (`inv`) computed ONCE per page and cached
     across every question on that page.
  3. Blind reverse-label check (`role_rev`) on a horizontally padded crop of the candidate box
     so swapped labels / cash-vs-total / PO-vs-invoice errors are caught independently.
  4. High-resolution enhanced crop (`close_hi`): 3x LANCZOS grayscale autocontrast + unsharp
     blind transcription (no answer hint) to catch 6/C, 7/1, O/0, and faint-scan digits.
"""

import argparse
import asyncio
import json
import math
import os
import time
from concurrent.futures import FIRST_COMPLETED, wait
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from sakshya import agree, together
from sakshya.active import INVENTORY
from sakshya.pack import save
from sakshya.scale import claimed, page_states, rank
from sakshya.solver import solve_single_field

REV_LABEL = (
    'Look at this cropped region of a document containing the value "{v}". '
    "Copy ONLY the exact printed field label or heading that names this value. "
    "If the value sits inside a sentence/instruction/note, reply NONE_INSTRUCTION. "
    "If it is cancelled/old/superseded/draft, reply NONE_CANCELLED. "
    'If no label is visible, reply NONE. Return only JSON {{"label": "..."}}.'
)


def _lp_summary(tok, token_ids, logprobs, max_pieces=64):
    """Compress vLLM top-k logprobs into exact per-token uncertainty stats.

    Keeps the TAIL `max_pieces` tokens because every Sakshya prompt (especially `reason`
    and `pick`) ends with the final JSON answer.
    """
    pieces, logp, top2, ent = [], [], [], []
    if not logprobs:
        return {}
    pairs = list(zip(token_ids, logprobs))
    if len(pairs) > max_pieces:
        pairs = pairs[-max_pieces:]
    for tid, step in pairs:
        if not step:
            continue
        chosen_obj = step.get(tid)
        chosen = float(chosen_obj.logprob) if chosen_obj is not None else max(float(v.logprob) for v in step.values())
        vals = sorted((float(v.logprob) for v in step.values()), reverse=True)
        # Best *other* token logprob (if chosen isn't top-1, rival is vals[0]; otherwise vals[1]).
        rival = vals[1] if (len(vals) > 1 and abs(vals[0] - chosen) < 1e-6) else (vals[0] if abs(vals[0] - chosen) >= 1e-6 else -20.0)
        # Entropy over returned top-k (normalized to sum <= 1; residual mass folded softly if > 0).
        ps = [math.exp(max(-40.0, min(0.0, lv))) for lv in vals]
        rem = max(0.0, 1.0 - sum(ps))
        h = -sum(p * math.log(max(p, 1e-12)) for p in ps)
        if rem > 1e-6:
            h -= rem * math.log(rem)
        pieces.append(tok.decode([tid]))
        logp.append(round(chosen, 4))
        top2.append(round(rival, 4))
        ent.append(round(h, 4))
    if not logp:
        return {}
    return {"pieces": pieces, "logp": logp, "top2": top2, "ent": ent}


def _padded_label_crop(image, box):
    """Horizontally padded crop showing the value AND its neighboring label to the left/above."""
    x0, y0, x1, y1 = box
    w, h = image.size
    bh = max(y1 - y0, 12)
    bw = max(x1 - x0, 24)
    left = max(0, x0 - int(max(3.5 * bw, 0.35 * w)))
    right = min(w, x1 + int(max(1.2 * bw, 0.08 * w)))
    top = max(0, y0 - int(max(2.2 * bh, 0.04 * h)))
    bot = min(h, y1 + int(max(0.8 * bh, 0.02 * h)))
    cut = image.crop((int(left), int(top), int(right), int(bot)))
    k = max(1.0, min(2.5, 1100 / max(cut.width, 1)))
    return cut.resize((max(32, round(cut.width * k)), max(28, round(cut.height * k))), Image.LANCZOS) if k != 1.0 else cut


def _enhanced_crop(image, box):
    """3x grayscale autocontrast + light sharpen crop for faint/ambiguous glyph disambiguation."""
    x0, y0, x1, y1 = box
    w, h = image.size
    bh = max(y1 - y0, 10)
    cut = image.crop((int(max(0, x0 - bh)), int(max(0, y0 - 0.35 * bh)), int(min(w, x1 + bh)), int(min(h, y1 + 0.35 * bh))))
    k = max(1.5, min(5.0, 150 / max(bh, 1)))
    cut = cut.resize((max(32, round(cut.width * k)), max(32, round(cut.height * k))), Image.LANCZOS)
    gray = ImageOps.grayscale(cut)
    gray = ImageOps.autocontrast(gray, cutoff=1)
    gray = ImageEnhance.Contrast(gray).enhance(1.35)
    gray = gray.filter(ImageFilter.UnsharpMask(radius=1.2, percent=120, threshold=2))
    return gray.convert("RGB")


class StarshotFast:
    def __init__(self, path, memory=0.86, workers=16, prefix_cache=True, logprobs_k=5, **engine):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        self.count = 0
        self.logprobs_k = logprobs_k
        self.loop = asyncio.new_event_loop()
        args = dict(
            model=path, dtype="bfloat16", max_model_len=16384, gpu_memory_utilization=memory,
            limit_mm_per_prompt={"image": 5, "video": 0}, trust_remote_code=True, seed=0,
            renderer_num_workers=workers, max_num_batched_tokens=20480, max_num_seqs=384,
            mm_processor_cache_gb=0,
            enable_prefix_caching=prefix_cache,
        ) | engine
        self.llm = self.loop.run_until_complete(self.start(args))

    async def start(self, args):
        from vllm import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        return AsyncLLM.from_engine_args(AsyncEngineArgs(**args))

    async def one(self, images, prompt, limit, confidence=False, heat=0, seed=None):
        from vllm import SamplingParams
        from vllm.sampling_params import RequestOutputKind

        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        chat = self.tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        request = {"prompt": chat} | ({"multi_modal_data": {"image": list(images)}} if images else {})
        k = self.logprobs_k if (confidence or self.logprobs_k > 0) else None
        params = SamplingParams(
            temperature=heat, seed=seed, max_tokens=limit, skip_special_tokens=False,
            output_kind=RequestOutputKind.FINAL_ONLY, logprobs=k,
        )
        last = None
        reason = "none"
        for attempt in range(3):
            self.count += 1
            async for out in self.llm.generate(request, params, request_id=f"s{self.count}"):
                last = out
            reason = last.outputs[0].finish_reason
            if reason in ("stop", "length"):
                return self.unpack(last)
            print(f"read failed ({reason}), attempt {attempt + 1}", flush=True)
        raise RuntimeError(f"Patram read failed three times: {reason}")

    def unpack(self, out):
        gen = out.outputs[0]
        raw = self.tok.decode(gen.token_ids, skip_special_tokens=False)
        row = dict(
            raw=raw.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip(),
            prompt_tokens=len(out.prompt_token_ids),
            output_tokens=len(gen.token_ids),
        )
        if gen.logprobs:
            row.update(_lp_summary(self.tok, gen.token_ids, gen.logprobs))
        return row

    def close(self):
        async def finish():
            self.llm.shutdown()
            rest = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            for t in rest:
                t.cancel()
            await asyncio.gather(*rest, return_exceptions=True)

        self.loop.run_until_complete(finish())


def _compact(v):
    keep = ("raw", "pieces", "logp", "top2", "ent", "prompt_tokens", "output_tokens")
    return {k: v[k] for k in keep if k in v}


def run_read(folder, model_path, at_once=128, prefix_cache=True, logprobs_k=5, multiview=True, inventory=True, max_chunks=0, max_docs=24):
    t0 = time.monotonic()
    model = StarshotFast(model_path, prefix_cache=prefix_cache, logprobs_k=logprobs_k)
    print(f"model loaded in {time.monotonic() - t0:.1f}s (prefix_cache={prefix_cache}, logprobs_k={logprobs_k})", flush=True)
    out = folder / "out"
    out.mkdir(exist_ok=True)

    async def probe_extra(gate, inv_cache, im_path, im, lines, question, calls):
        extra = {}
        heard, _ = agree.hear(calls, lines)
        value, agreed, _ = agree.reads(heard)
        if inventory:
            if im_path not in inv_cache:
                async def get_inv():
                    async with gate:
                        return await model.one([im], INVENTORY, 220)
                inv_cache[im_path] = asyncio.create_task(get_inv())
            extra["inv"] = await inv_cache[im_path]
        if multiview and value is not None and len(agreed) >= 1 and not agree.broken(value):
            at = await asyncio.to_thread(agree.spots, lines, value)
            box = at[0][1] if at else (agree.lookalike(lines, value) or (None, None))[1]
            if box is not None:
                hi_cut, rev_cut = await asyncio.to_thread(lambda: (_enhanced_crop(im, box), _padded_label_crop(im, box)))
                async def run_hi():
                    async with gate:
                        return await model.one([hi_cut], agree.CLOSE, 60)
                async def run_rev():
                    async with gate:
                        return await model.one([rev_cut], REV_LABEL.format(v=value), 40)
                hi_res, rev_res = await asyncio.gather(run_hi(), run_rev())
                extra["close_hi"] = hi_res
                extra["role_rev"] = rev_res
        return extra

    async def one(gate, inv_cache, chunk, text, d, f):
        async def page(name):
            im_path = chunk / "pages" / name
            im = await asyncio.to_thread(lambda: Image.open(im_path).convert("RGB"))
            # Run agree.look + agree.look_again under gate per call so batch stays saturated.
            async def gated(*args, **kwargs):
                async with gate:
                    return await model.one(*args, **kwargs)
            calls = await agree.look(gated, f["question"], text[name], im)
            calls = await agree.look_again(gated, f["question"], calls, text[name], im)
            extra = await probe_extra(gate, inv_cache, str(im_path), im, text[name], f["question"], calls)
            calls_all = {k: _compact(v) for k, v in (calls | extra).items()}
            return dict(image=name, calls=calls_all)

        t_doc = time.monotonic()
        pages_out = await asyncio.gather(*map(page, d["images"]))
        row = dict(
            chunk=chunk.name,
            **{k: v for k, v in d.items() if k not in ("fields", "images")},
            field=f,
            pages=pages_out,
        )
        # Joint multi-page read when numbered pages disagree.
        states, names, q = page_states(row, text), [p["image"] for p in row["pages"]], f["question"]
        numbers = [together.page_number(text[n]) for n in names]
        if solve_single_field(states, row["pages_total"], q)["status"] == "person" and together.worth_asking(states, row["pages_total"], numbers):
            async def gated(*args, **kwargs):
                async with gate:
                    return await model.one(*args, **kwargs)
            ims = await asyncio.to_thread(lambda: [Image.open(chunk / "pages" / n).convert("RGB") for n in names])
            tg = await together.look(gated, q, states, [(im, text[n]) for im, n in zip(ims, names)])
            row["together"] = tg
        row["wall_s"] = round(time.monotonic() - t_doc, 3)
        return row

    async def everything(gate, doc_gate, chunk):
        text = json.loads((chunk / "ocr.json").read_text())
        inv_cache = {}
        manifest = json.loads((chunk / "manifest.json").read_text())
        # Keep all fields of one document grouped together so every prompt/field on a page
        # hits the hot multimodal KV prefix cache instead of thrashing across 400 pages.
        async def one_doc(d):
            async with doc_gate:
                return [x for x in await asyncio.gather(*(one(gate, inv_cache, chunk, text, d, f) for f in d["fields"]))]
        groups = await asyncio.gather(*(one_doc(d) for d in manifest))
        return [r for grp in groups for r in grp]

    began, pages_done, docs_done, chunks_done = time.monotonic(), 0, 0, 0

    async def readers():
        gate = asyncio.Semaphore(at_once)
        # Keep <= max_docs_in_flight pages active so ~2k-token page prefixes stay resident in the ~97k KV cache.
        doc_gate = asyncio.Semaphore(max_docs)
        claim_lock = asyncio.Lock()
        gen = claimed(folder)

        async def next_chunk():
            async with claim_lock:
                return await asyncio.to_thread(next, gen, None)

        async def worker():
            nonlocal pages_done, docs_done, chunks_done
            while True:
                if max_chunks and chunks_done >= max_chunks:
                    return
                chunk = await next_chunk()
                if chunk is None:
                    return
                try:
                    rows = await everything(gate, doc_gate, chunk)
                except BaseException:
                    try:
                        (folder / "claims" / chunk.name).rmdir()
                    except OSError:
                        pass
                    raise
                part = out / f"{chunk.name}.part.gz"
                save(part, rows)
                os.replace(part, out / f"{chunk.name}.jsonl.gz")
                npages = sum(len(r["pages"]) for r in rows)
                ndocs = len({r["doc"] for r in rows})
                pages_done += npages
                docs_done += ndocs
                chunks_done += 1
                elapsed = max(0.001, time.monotonic() - began)
                print(
                    f"{chunk.name:18} {ndocs:>4} docs {len(rows):>4} qs {npages:>4} pg | "
                    f"tot {docs_done:>6,} docs {pages_done:>7,} pg | {60*pages_done/elapsed:>6.0f} pg/min {elapsed:>6.0f}s",
                    flush=True,
                )

        await asyncio.gather(*(worker() for _ in range(2)))

    try:
        model.loop.run_until_complete(readers())
    finally:
        model.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--model", default="model")
    p.add_argument("--at-once", type=int, default=128)
    p.add_argument("--no-prefix-cache", action="store_true")
    p.add_argument("--logprobs-k", type=int, default=5)
    p.add_argument("--no-multiview", action="store_true")
    p.add_argument("--no-inventory", action="store_true")
    p.add_argument("--max-chunks", type=int, default=0)
    p.add_argument("--max-docs", type=int, default=24)
    a = p.parse_args()
    run_read(
        a.folder, a.model, at_once=a.at_once,
        prefix_cache=not a.no_prefix_cache,
        logprobs_k=a.logprobs_k,
        multiview=not a.no_multiview,
        inventory=not a.no_inventory,
        max_chunks=a.max_chunks,
        max_docs=a.max_docs,
    )


if __name__ == "__main__":
    main()
