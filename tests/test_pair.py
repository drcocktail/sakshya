"""The two-card engine against Hugging Face generate, on a tiny Patram with random weights. No GPU.

Needs torch and a folder holding Patram's code, processor and tokenizer (no weights): PATRAM_CODE, by default runtime/snapshot.
"""

import asyncio
import json
import os
import shutil
import socket
import threading
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
CODE = Path(os.environ.get("PATRAM_CODE", Path(__file__).parents[1] / "runtime" / "snapshot"))
pytestmark = pytest.mark.skipif(not (CODE / "modeling_patram15.py").exists(), reason="Patram's code is not here")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from transformers import AutoConfig, AutoModelForImageTextToText

    folder = tmp_path_factory.mktemp("tiny")
    for f in CODE.iterdir():
        if f.suffix in (".py", ".json", ".txt", ".jinja") and "index" not in f.name:
            shutil.copy(f, folder / f.name)
    c = json.loads((folder / "config.json").read_text())
    c["text_config"].update(hidden_size=64, intermediate_size=96, num_hidden_layers=6, num_attention_heads=4, num_key_value_heads=4,
                            head_dim=16, rope_scaling_layers=[0, 1, 4], initializer_range=0.2)
    c["vision_config"].update(hidden_size=32, intermediate_size=48, num_hidden_layers=10, num_attention_heads=2, head_dim=16)
    c["adapter_config"].update(hidden_size=32, intermediate_size=48, num_attention_heads=2, head_dim=16, text_hidden_size=64)
    c["dtype"] = "float32"
    (folder / "config.json").write_text(json.dumps(c))
    torch.manual_seed(0)
    config = AutoConfig.from_pretrained(folder, trust_remote_code=True)
    AutoModelForImageTextToText.from_config(config, trust_remote_code=True).save_pretrained(folder)
    shutil.copy(CODE / "generation_config.json", folder)
    return folder


def picture(seed, size=(300, 420)):
    from PIL import Image, ImageDraw

    im = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(im)
    for i in range(12):
        draw.text((10 + (seed * 37 + i * 13) % 100, 10 + i * 30), f"line {seed} {i * seed}", fill="black")
    return im


def engines(folder):
    """A Pair with both halves in this process, and the plain model to compare with."""
    from sakshya.pair import Pair, Wire, load, second_half
    from transformers import AutoModelForImageTextToText, AutoProcessor

    import sakshya.pair

    sakshya.pair.ATONCE = 100  # smaller than a page here, so the parts are tested too
    a, b = socket.socketpair()
    first, model = load(folder, True, 0.5, "cpu", torch.float32)
    second, _ = load(folder, False, 0.5, "cpu", torch.float32)
    threading.Thread(target=second_half, args=(Wire(b), second, lambda s: None), daemon=True).start()
    pair = Pair(Wire(a), first, model, folder, long=160, short=96)
    whole = AutoModelForImageTextToText.from_pretrained(folder, trust_remote_code=True, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
    return pair, whole, AutoProcessor.from_pretrained(folder, trust_remote_code=True)


def expected(model, proc, images, prompt, limit):
    content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
    text = proc.tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    x = proc(text=text, return_tensors="pt", **({"images": list(images)} if images else {}))
    x = {k: v for k, v in x.items() if torch.is_tensor(v)}
    with torch.inference_mode():
        out = model.generate(**x, max_new_tokens=limit, do_sample=False)[0, x["input_ids"].shape[1]:]
    return dict(raw=proc.tokenizer.decode(out, skip_special_tokens=True).strip(), prompt_tokens=x["input_ids"].shape[1], output_tokens=len(out))


def test_same_words_as_generate(tiny):
    """Shared pages, text only, two pictures, mixed lengths, rows starting and finishing at different times, room reused."""
    pair, whole, proc = engines(tiny)
    pages = [picture(i) for i in range(1, 8)]
    crop = picture(9, (200, 60))
    reads = []
    for i, page in enumerate(pages):
        reads += [([page], f"Question {i}: what is the total? " + "Say why. " * (i % 3), 40 if i % 2 else 9),
                  ([page], f"And the date of {i}?", 7), ([], f"Does {i} answer it? " * (1 + i % 2), 12)]
    reads += [([crop], "What is this?", 15), ([crop, pages[0]], "Which piece? Image 1 or 2.", 25), ([pages[0]], "Again, the total?", 6)]

    async def all_at_once():
        return await asyncio.gather(*(pair.one(*r) for r in reads))

    async def in_waves():
        first = [asyncio.create_task(pair.one(*r)) for r in reads[:5]]
        await asyncio.sleep(0.5)
        return await asyncio.gather(*first, *(pair.one(*r) for r in reads[5:]))

    got = pair.loop.run_until_complete(all_at_once())
    again = pair.loop.run_until_complete(in_waves())
    want = [expected(whole, proc, *r) for r in reads]
    pair.close()
    assert len({w["raw"] for w in want}) > len(reads) // 2, "the tiny model should not say the same thing to everything"
    assert got == want
    assert again == want
    assert pair.n["shared"] > 0 and pair.n["pages"] > len(pages), "pages were shared, and read again after making room"


def test_layout_uses_the_room():
    from sakshya.pair import layout

    arena, (long, short) = layout(23000, 1024, 384)
    assert arena >= 8000 and long >= 2 and short >= long
    assert arena + 2 * (long * 1024 + short * 384) == 23000


def test_two_runs_divide_the_pages(tmp_path):
    from sakshya.trial import finished, queue_of

    items = [dict(set="s", id=i, images=[f"p{i // 3}.jpg"]) for i in range(12)]
    a, b = queue_of(items, tmp_path), queue_of(items, tmp_path)
    got = [[], []]
    for k, q in [(0, a), (1, b)] * 12:
        if (x := next(q, None)) is not None:
            got[k].append(x["id"])
    assert sorted(got[0] + got[1]) == list(range(12))
    assert not {i // 3 for i in got[0]} & {i // 3 for i in got[1]}

    out = tmp_path / "rows.jsonl"
    out.write_text('{"key": ["s", 1]}\n{"key": ["s", 2')
    assert finished([out, tmp_path / "none.jsonl"]) == {("s", 1)}
