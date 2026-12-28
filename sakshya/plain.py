"""Patram without vLLM, for a single 16 GB card such as a V100. The same `one(images, prompt, limit)` as fast.py, one read at a time.

The word tables at both ends of the model stay in ordinary memory and everything between them goes on the card. Nothing is
compressed. The card has no bfloat16, so the model runs in float16: do not mix its answers with those from fast.py in one comparison.
"""

import asyncio


class Plain:
    def __init__(self, path, device="cuda:0"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch, self.device, self.loop, self.gate = torch, device, asyncio.new_event_loop(), None
        self.proc = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(path, trust_remote_code=True, torch_dtype=torch.float16, attn_implementation="sdpa").eval()
        words, head = model.model.language_model.embed_tokens, model.lm_head
        model.model.language_model.embed_tokens = model.lm_head = torch.nn.Identity()
        model.to(device)
        model.model.language_model.embed_tokens, model.lm_head = words, head.float()
        look, score = words.forward, head.forward
        words.forward = lambda ids, *a, **k: look(ids.cpu(), *a, **k).to(device)
        head.forward = lambda h: score(h.cpu().float()).to(device)
        self.model = model

    def read(self, images, prompt, limit):
        torch = self.torch
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        text = self.proc.tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
        x = self.proc(text=text, return_tensors="pt", **({"images": list(images)} if images else {}))
        x = {k: v.to(self.device, torch.float16 if torch.is_floating_point(v) else None) for k, v in x.items() if torch.is_tensor(v)}
        with torch.inference_mode():
            out = self.model.generate(**x, max_new_tokens=limit, do_sample=False)[0, x["input_ids"].shape[1]:]
        raw = self.proc.tokenizer.decode(out, skip_special_tokens=True).strip()
        return dict(raw=raw, prompt_tokens=x["input_ids"].shape[1], output_tokens=len(out))

    async def one(self, images, prompt, limit):
        self.gate = self.gate or asyncio.Lock()
        async with self.gate:
            return await asyncio.to_thread(self.read, images, prompt, limit)

    def close(self):
        self.loop.close()
