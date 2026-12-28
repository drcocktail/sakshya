"""Batched Patram reads on vLLM. Same prompts and views as signals.py.

The async engine prepares pages on several threads while the GPU generates, and each follow-up starts
as soon as the read it needs is done. The offline LLM class prepares pages one at a time.
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

from PIL import Image

from sakshya.check import item_for
from sakshya.signals import pick_prompt, plan


class Fast:
    def __init__(self, path, memory=0.9, workers=12, **engine):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        self.count = 0
        self.loop = asyncio.new_event_loop()
        args = dict(
            model=path, dtype="bfloat16", max_model_len=32768, gpu_memory_utilization=memory,
            limit_mm_per_prompt={"image": 5, "video": 0}, trust_remote_code=True, seed=0,
            renderer_num_workers=workers, max_num_batched_tokens=16384, max_num_seqs=256,
            mm_processor_cache_gb=0,  # with several threads the shared cache made reads fail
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
        params = SamplingParams(temperature=heat, seed=seed, max_tokens=limit, skip_special_tokens=False, output_kind=RequestOutputKind.FINAL_ONLY,
                                logprobs=0 if confidence else None)
        for attempt in range(3):
            self.count += 1
            async for out in self.llm.generate(request, params, request_id=f"r{self.count}"):
                last = out
            reason = last.outputs[0].finish_reason
            if reason in ("stop", "length"):
                return self.unpack(last)
            print(f"read failed ({reason}), attempt {attempt + 1}", flush=True)
        # An empty answer would look like "not on the page", so a failed read must never be passed on.
        raise RuntimeError(f"Patram read failed three times: {reason}")

    def ask(self, jobs):
        """jobs is a list of (images, prompt, limit). Results come back in the same order."""

        async def everything():
            return await asyncio.gather(*(self.one(*j) for j in jobs))

        return self.loop.run_until_complete(everything())

    def unpack(self, out):
        gen = out.outputs[0]
        raw = self.tok.decode(gen.token_ids, skip_special_tokens=False)
        row = dict(raw=raw.replace("<|im_end|>", "").replace("<|endoftext|>", "").strip(),
                   prompt_tokens=len(out.prompt_token_ids), output_tokens=len(gen.token_ids))
        if gen.logprobs:
            # Patram's own confidence. No decision uses it: it is the baseline the evaluation compares against.
            row["pieces"] = [self.tok.decode([t]) for t in gen.token_ids]
            row["logp"] = [round(step[t].logprob, 4) for step, t in zip(gen.logprobs, gen.token_ids)]
        return row

    def close(self):
        async def finish():
            self.llm.shutdown()
            rest = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            for t in rest:
                t.cancel()
            await asyncio.gather(*rest, return_exceptions=True)

        self.loop.run_until_complete(finish())

    async def read(self, item, folder):
        """Every read for one question."""
        images = await asyncio.to_thread(lambda: [Image.open(folder / i).convert("RGB") for i in item["images"]])
        jobs = await asyncio.to_thread(plan, item, images)
        results = await asyncio.gather(*(self.one(*job, confidence=name == "direct") for name, *job in jobs))
        calls = {name: r for (name, *_), r in zip(jobs, results)}
        if "list" in calls:
            calls["pick"] = await self.one([], pick_prompt(item, calls["list"]), 220)
        return calls


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    p.add_argument("--images", type=Path, default=Path("images"))
    p.add_argument("--model", default="model")
    p.add_argument("--ocr", type=Path, help="OCR lines, used to tell invoices from other pages as app.py does")
    p.add_argument("--open", type=int, default=64, help="questions in flight")
    p.add_argument("--workers", type=int, default=12, help="page preparation threads")
    p.add_argument("--limit", type=int)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    items = [json.loads(x) for x in a.manifest.read_text().splitlines()][: a.limit]
    done = {json.loads(x)["id"] for x in a.out.read_text().splitlines()} if a.out.exists() else set()
    items = [i for i in items if i["id"] not in done]
    if a.ocr:
        # Only the typed question and the page decide how a question is handled, never its field name.
        ocr = {r["image"]: r["lines"] for r in map(json.loads, a.ocr.read_text().splitlines())}
        items = [item_for(i["question"], [l for n in i["images"] for l in ocr[n]], i["images"]) | dict(id=i["id"]) for i in items]
    start = time.monotonic()
    model = Fast(a.model, workers=a.workers)
    print(f"load {time.monotonic() - start:.0f}s", flush=True)

    async def run(f):
        gate, start, n = asyncio.Semaphore(a.open), time.monotonic(), 0

        async def job(item):
            async with gate:
                # Only the question, page and document family reach the model, never the gold answer.
                calls = await model.read({x: item[x] for x in ("images", "question", "set")}, a.images)
            return item["id"], calls

        for task in asyncio.as_completed([job(i) for i in items]):
            name, calls = await task
            print(json.dumps(dict(id=name, calls=calls), ensure_ascii=False), file=f, flush=True)
            n += 1
            if n % 100 == 0 or n == len(items):
                took = time.monotonic() - start
                print(f"{n} questions in {took:.0f}s, {took / n:.3f} s each", flush=True)

    with a.out.open("a") as f:
        model.loop.run_until_complete(run(f))
    model.close()


if __name__ == "__main__":
    main()
