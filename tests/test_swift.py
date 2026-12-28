"""The fast engine against Hugging Face generate, on a tiny Patram with random weights, and its kernels against plain PyTorch where there is a card."""

import asyncio
import random
import socket
import threading

import pytest

torch = pytest.importorskip("torch")
from tests.test_pair import expected, picture, pytestmark, tiny  # noqa: E402, F401


def engine(folder, **options):
    from sakshya.pair import Wire, load
    from sakshya.swift import Engine, Swift, second_half

    a, b = socket.socketpair()
    first, model = load(folder, True, 0.5, "cpu", torch.float32, Swift)
    second, _ = load(folder, False, 0.5, "cpu", torch.float32, Swift)
    threading.Thread(target=second_half, args=(Wire(b), second, lambda s: None), daemon=True).start()
    return Engine(Wire(a), first, model, folder, **options)


@pytest.fixture(scope="module")
def reads(tiny):  # noqa: F811
    from transformers import AutoModelForImageTextToText, AutoProcessor

    pages, crop = [picture(i) for i in range(1, 8)], picture(9, (200, 60))
    asked = []
    for i, page in enumerate(pages):
        asked += [([page], f"Question {i}: what is the total? " + "Say why. " * (i % 3), 40 if i % 2 else 9),
                  ([page], f"And the date of {i}?", 7), ([], f"Does {i} answer it? " * (1 + i % 2), 12)]
    asked += [([crop], "What is this?", 15), ([crop, pages[0]], "Which piece? Image 1 or 2.", 25), ([pages[0]], "Again, the total?", 60)]
    whole = AutoModelForImageTextToText.from_pretrained(tiny, trust_remote_code=True, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
    proc = AutoProcessor.from_pretrained(tiny, trust_remote_code=True)
    return asked, [expected(whole, proc, *r) for r in asked]


@pytest.mark.parametrize("guess, first, arena, more", [(0, 320, 2600, {}), (4, 12, 2600, {}), (3, 8, 1700, dict(blanks=-9, skip=True))])
def test_same_words_as_generate(tiny, reads, guess, first, arena, more):  # noqa: F811
    """Shared pages, guesses, replies that outgrow their rows, pages forgotten and read again: the words stay the same."""
    asked, want = reads
    e = engine(tiny, guess=guess, first=first, arena=arena, rows=6, **more)

    async def all_at_once():
        return await asyncio.gather(*(e.one(*r) for r in asked))

    got = e.loop.run_until_complete(asyncio.wait_for(all_at_once(), 120))
    again = e.loop.run_until_complete(asyncio.wait_for(all_at_once(), 120))
    e.close()
    assert got == want
    assert again == want
    assert e.n["shared"] > 0
    if first < 20:
        assert e.n["moved"] > 0, "some replies should have outgrown their rows"
    if guess:
        assert e.n["guessed right"] > 0, "the second time round, every reply has been seen before"


@pytest.mark.parametrize("skip", [False, True])
def test_long_questions_two_pictures_and_pages_too_large(tiny, skip):  # noqa: F811
    """A question longer than one step, a long reply beside it, two pictures of different sizes, and a page there can never be room for."""
    from transformers import AutoModelForImageTextToText, AutoProcessor

    small, page = picture(9, (200, 60)), picture(3)
    asked = [([page], "Which of these is it? " + "One more thing to keep in mind. " * 60, 30), ([page], "The total?", 40), ([small, page], "Image 1 or 2?", 25), ([page, small], "Image 2 or 1?", 25)]
    whole = AutoModelForImageTextToText.from_pretrained(tiny, trust_remote_code=True, torch_dtype=torch.float32, attn_implementation="sdpa").eval()
    proc = AutoProcessor.from_pretrained(tiny, trust_remote_code=True)
    want = [expected(whole, proc, *r) for r in asked]
    assert want[0]["prompt_tokens"] - want[1]["prompt_tokens"] > 256
    e = engine(tiny, arena=4000, rows=6, blanks=-9 if skip else 0.0, skip=skip)

    async def all_at_once():
        return await asyncio.gather(*(e.one(*r) for r in asked))

    assert e.loop.run_until_complete(asyncio.wait_for(all_at_once(), 120)) == want
    e.close()
    e = engine(tiny, arena=want[1]["prompt_tokens"] + 150, rows=6)
    with pytest.raises(ValueError, match="room for"):
        e.loop.run_until_complete(asyncio.wait_for(e.one([page], "The total?", 400), 60))
    e.close()


def test_blank_paper_is_left_out(tiny, reads):  # noqa: F811
    """The tiny model's words mean nothing, so this checks only that the bookkeeping holds and that room is saved."""
    asked, _ = reads
    for skip in (False, True):
        e = engine(tiny, blanks=0.05, skip=skip, arena=2600, rows=6)

        async def all_at_once():
            return await asyncio.gather(*(e.one(*r) for r in asked))

        got = e.loop.run_until_complete(asyncio.wait_for(all_at_once(), 120))
        e.close()
        assert all(g["output_tokens"] > 0 for g in got)
        assert e.n["page words kept"] < 0.9 * e.n["page words"]


def test_plan_covers_every_word_once():
    from sakshya.swift import CHUNK, MOST, plan

    rng = random.Random(1)
    entries = sorted((rng.choice([0, 3000]), 2863, 2863, 9000 + 700 * i, rng.randrange(1, 600), rng.choice([1, 1, 5, 70])) for i in range(9))
    pos, where, stop, items, pieces = plan(entries, 20000)
    q = 0
    for off, kept, base, row, held, n in entries:
        for j in range(n):
            seen = []
            for p in pieces[q]:
                w0, k, a, some, own, *_ = items[p // MOST]
                assert k <= CHUNK and a + p % MOST == q and p % MOST < some
                seen += [w for w in range(w0, w0 + k) if not own or w < stop[q]]
            assert sorted(seen) == [*range(off, off + kept), *range(row, row + held + j + 1)]
            assert pos[q] == base + held + j and where[q] == row + held + j
            q += 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a card")
@pytest.mark.parametrize("bits, most", [(16, 0.004), (8, 0.01), (84, 0.03), (4, 0.05)])
def test_kernels_against_plain(bits, most):
    """Two layers of Patram's size with random weights: a step by our kernels, recorded and replayed, against the same step in float32."""
    from types import SimpleNamespace as S

    from sakshya.swift import Swift, kv_bits, rounded

    torch.manual_seed(0)
    D, H, d, inner = 4096, 32, 128, 11008

    class Norm(torch.nn.Module):
        def __init__(self, n):
            super().__init__()
            self.weight, self.eps = torch.nn.Parameter(torch.rand(n) + 0.5), 1e-6

        def forward(self, x):
            return (self.weight.float() * x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype)

    linear = lambda a, b: torch.nn.Linear(a, b, bias=False)

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn.qkv_proj, self.self_attn.o_proj, self.self_attn.q_norm, self.self_attn.k_norm = linear(D, 3 * D), linear(D, D), Norm(D), Norm(D)
            self.self_attn.head_dim, self.self_attn.scaling, self.self_attn.split_sizes = d, d**-0.5, (D, D, D)
            self.mlp = torch.nn.Module()
            self.mlp.up_gate_proj, self.mlp.down_proj = linear(D, 2 * inner), linear(inner, D)
            self.mlp.forward = lambda x: (lambda u, g: self.mlp.down_proj(torch.nn.functional.silu(g) * u))(*self.mlp.up_gate_proj(x).chunk(2, -1))
            self.post_attn_norm, self.post_mlp_norm = Norm(D), Norm(D)

    class Rope(torch.nn.Module):
        def forward(self, x, pos):
            f = pos[..., None].float() / 10000 ** (torch.arange(64, device=pos.device) / 64)
            f = torch.cat((f, f), -1)
            return f.cos(), f.sin()

    layers = torch.nn.ModuleList([Layer(), Layer()])
    text = lambda: S(layers=layers, rotary_embs=torch.nn.ModuleDict({"a": Rope()}), layer_rope=["a", "a"])
    plain = Swift(text(), 0, 2, "cpu", torch.float32)
    plain.room(9000, bits)
    import copy

    layers = copy.deepcopy(layers).half()
    card = Swift(text(), 0, 2, "cuda:0", torch.float16)
    card.room(9000, bits)
    kb, vb = kv_bits(bits)
    for i in range(2):
        k, v = torch.randn(H, 9001, d) * torch.rand(H, 9001, 1) * 2, torch.randn(H, 9001, d)
        k, v = k.half(), v.half()
        plain.K[i][:], plain.V[i][:] = rounded(k, kb), rounded(v, vb)  # the same loss on both sides, so what differs is a mistake
        card.store(i, 0, k.cuda(), v.cuda())
    entries = [(0, 2863, 2863, 6000, 90, 1), (0, 2863, 2863, 6500, 300, 5), (2900, 900, 2863, 7000, 0, 40), (3900, 300, 300, 7500, 511, 1), (0, 0, 0, 8300, 20, 3)]
    for again in range(3):
        h = torch.randn(50, D)
        want, got = plain.step(entries, h=h), card.step(entries, h=h.half()).float()
        off = ((got - want).norm(dim=-1) / want.norm(dim=-1)).max().item()
        print(f"{bits} bits: at most {off:.4f} from float32")
        assert off < most, f"{bits} bits: {off:.4f} away"
