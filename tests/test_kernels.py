"""The source of our CUDA kernels, run on the processor (card.cpp), against the same sums in PyTorch. No card needed."""

import ctypes
import shutil
import subprocess
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
HERE, H, D = Path(__file__).parent, 32, 128


@pytest.fixture(scope="module")
def card(tmp_path_factory):
    cxx = shutil.which("clang++") or shutil.which("g++")
    if not cxx:
        pytest.skip("no C++ compiler")
    folder = tmp_path_factory.mktemp("card")
    (folder / "attend.cu").write_text((HERE.parent / "sakshya" / "attend.cu").read_text().replace("#include <cuda_fp16.h>", ""))
    made = subprocess.run([cxx, "-O2", "-std=c++20", "-shared", "-fPIC", "-pthread", "-Wno-everything", "-include", "memory", f"-I{folder}", str(HERE / "card.cpp"), "-o", str(folder / "card.so")],
                          capture_output=True, text=True)
    if made.returncode:
        pytest.fail(made.stderr[-3000:])
    return ctypes.CDLL(str(folder / "card.so"))


def run(f, *args):
    f(*(ctypes.c_void_p(a.data_ptr()) if torch.is_tensor(a) else ctypes.c_float(a) if isinstance(a, float) else ctypes.c_int(a) for a in args))


def memory(bits, W, H=H):
    """An arena filled through Swift.store, as pages are, and what it holds as plain numbers."""
    from sakshya.swift import Swift, kv_bits

    half = Swift.__new__(Swift)
    half.card, half.bits, half.dtype = True, bits, torch.float16
    kb, vb = kv_bits(bits)
    k, v = (torch.randn(H, W, D) * (0.2 + 3 * torch.rand(H, W, 1)) for _ in range(2))
    make = lambda b: [torch.zeros(H, W, D // 2 if b == 4 else D, dtype=torch.int8 if b < 16 else torch.float16)]
    scales = lambda b: [torch.ones(H, W, 8 if b == 4 else 4, dtype=torch.float16)]
    half.K, half.V, half.Ks, half.Vs = make(kb), make(vb), scales(kb), scales(vb)
    half.store(0, 0, k.half(), v.half())
    return half, plain(half.K[0], half.Ks[0], kb), plain(half.V[0], half.Vs[0], vb), k, v


def plain(x, s, bits):
    if bits == 16:
        return x.float()
    if bits == 8:
        return (x.float().unflatten(-1, (4, 32)) * s.float()[..., None]).flatten(-2)
    u = x.view(torch.uint8)
    q = torch.stack((u & 15, u >> 4), -1).flatten(-2).float().unflatten(-1, (4, 32))
    sc, lo = s[..., 0::2].float()[..., None], s[..., 1::2].float()[..., None]
    return (q * sc + lo).flatten(-2)


@pytest.mark.parametrize("bits, rough", [(16, 0.001), (8, 0.02), (84, 0.16), (4, 0.16)])
def test_attention(card, bits, rough):
    """Reads that share a page, a page that is not a round number of words, rows of several words that must not look ahead."""
    from sakshya.swift import MOST, plan

    torch.manual_seed(bits)
    W, H = 900, 4  # each head is worked out by itself, so four show as much as 32
    half, k, v, k0, v0 = memory(bits, W, H)
    assert (k - k0).norm() / k0.norm() < rough and (v - v0).norm() / v0.norm() < rough, "what is kept is close to what was given"
    entries = [(0, 300, 300, 500, 20, 1), (0, 300, 300, 560, 0, 9), (0, 0, 0, 800, 7, 1), (310, 170, 170, 600, 140, 3)]
    pos, where, stop, items, pieces = plan(entries, W - 1)
    Q, N = len(pos), len(items)
    q = torch.randn(Q, H, D) * D**-0.5
    ints = lambda x: torch.tensor(x, dtype=torch.int32)
    # A recorded step has a fixed size: what is left over is filled with empty items and words, which must stay harmless.
    items, pieces, stop, real, N, Q = items + [(0,) * 8] * 3, pieces + [[]] * 2, stop + [0] * 2, Q, N + 3, Q + 2
    q = torch.cat((q, torch.randn(2, H, D)))
    acc, top, sum_ = torch.zeros(N * MOST, H, D), torch.zeros(N * MOST, H), torch.zeros(N * MOST, H)
    run(card.attend, N * H, bits, half.K[0], half.V[0], half.Ks[0], half.Vs[0], W, H, q, ints(items), ints(stop), acc, top, sum_)
    begin, n = [], 0
    for p in pieces:
        begin.append(n)
        n += len(p)
    out = torch.zeros(Q, H, D, dtype=torch.float16)
    run(card.combine, Q * H, acc, top, sum_, ints(begin), ints([len(p) for p in pieces]), ints([x for p in pieces for x in p]), H, out)
    assert not out[real:].any() and not acc[(N - 3) * MOST:].any()
    j = 0
    for off, kept, _, row, held, n in entries:
        for i in range(n):
            seen = [*range(off, off + kept), *range(row, row + held + i + 1)]
            w = (k[:, seen] @ q[j][:, :, None])[..., 0].softmax(-1)
            want = (w[:, None] @ v[:, seen])[:, 0]
            assert torch.allclose(out[j].float(), want, atol=3e-3, rtol=3e-3), (bits, j)
            j += 1


@pytest.mark.parametrize("bits, rough", [(16, 0.002), (8, 0.02), (84, 0.16), (4, 0.16)])
def test_prepare(card, bits, rough):
    from sakshya.swift import kv_bits, rotate

    torch.manual_seed(bits)
    W, Q = 40, 6
    kb, vb = kv_bits(bits)
    half, before_k, before_v, *_ = memory(bits, W)
    qkv, qw, kw = torch.randn(Q, 3 * H * D).half(), torch.rand(H * D).half() + 0.5, torch.rand(H * D).half() + 0.5
    angle = torch.arange(60)[:, None] / 100 ** (torch.arange(64) / 64)
    turns = torch.stack((angle.cos(), angle.sin()), -1).flatten(1).contiguous()
    pos, where = torch.tensor([3, 4, 5, 50, 59, 0], dtype=torch.int32), torch.tensor([7, 8, 9, 30, 0, 39], dtype=torch.int32)  # the last one idles
    q = torch.zeros(Q, H, D)
    run(card.prepare, Q, bits, qkv, qw, kw, turns, pos, where, H, W, 1e-6, D**-0.5, q, half.K[0], half.V[0], half.Ks[0], half.Vs[0])
    a, b, c = qkv.float().split(H * D, -1)
    norm = lambda x, w: (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w.float()).view(Q, H, D)
    turn = turns[pos.long()].view(Q, 1, 64, 2)
    assert torch.allclose(q, rotate(norm(a, qw), turn) * D**-0.5, atol=1e-4)
    k, v = plain(half.K[0], half.Ks[0], kb), plain(half.V[0], half.Vs[0], vb)
    want = rotate(norm(b, kw), turn)
    assert (k[:, where.long()].transpose(0, 1) - want).norm() / want.norm() < rough
    assert (v[:, where.long()].transpose(0, 1) - c.view(Q, H, D)).norm() / c.norm() < rough
    rest = [w for w in range(W) if w not in where.tolist()]
    assert torch.equal(k[:, rest], before_k[:, rest]) and torch.equal(v[:, rest], before_v[:, rest]), "nothing else was touched"


def test_norm_and_gate(card):
    h, x, w, out = torch.randn(3, 4096).half(), torch.randn(3, 4096).half(), torch.rand(4096).half(), torch.zeros(3, 4096).half()
    run(card.add_norm, 3, h, x, w, 4096, 1e-6, out)
    f = x.float()
    assert torch.allclose(out.float(), h.float() + w.float() * f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + 1e-6), atol=3e-3)
    x, out = torch.randn(3, 2 * 11008).half() * 3, torch.zeros(3, 11008).half()
    run(card.gate, (3 * 11008 + 255) // 256, x, 11008, 3, out)
    up, g = x.float().chunk(2, -1)
    assert torch.allclose(out.float(), torch.nn.functional.silu(g) * up, atol=1e-2, rtol=2e-3)
