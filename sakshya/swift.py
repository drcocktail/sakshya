"""The fast engine: Patram on two 16 GB cards, writing for as many reads at once as memory allows.

What makes it fast, next to pair.py, which it replaces and is checked against:

  one arena   Keys and values of pages and of rows are stretches of one long memory, in 4, 8 or 16 bits. Page memory, not computing, is what
              limited how many reads could be written at once.
  no blanks   About half the words of a real page cover plain paper. They need not be kept once the page is read, or need not be read at all: the
              rest keep their positions, so nothing else moves. Tiles of the picture that are all blank skip the vision encoder too.
  any words   A step takes a list of words from many reads: the next word of one, the whole question of another, a few guessed words of a third.
  one launch  Our kernels (attend.cu) read where everything lies from card memory, so a step has a fixed shape and is recorded once and replayed.
  guesses     Short runs of words that followed the same words before are tried along with the next word. Patram's own choice decides at every
              word, so a wrong guess costs nothing and a right one saves a step.
"""

import asyncio
import collections
import json
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from sakshya import pair
from sakshya.pair import Pair, facts, free, load, meet, peak, used

CHUNK, MOST = 256, 8  # words of the arena in one item, and queries that share it: as in attend.cu
WORDS = (32, 64, 128, 256)  # a step is rounded up to one of these many words. On a V100 the multiplies take 9.7, 17.7, 18.6 and 24.4 ms: 1 word costs as much as 32
ITEMS = (96, 192, 384, 768)
ASKED = 96  # words a step may be asked to choose


def at_least(sizes, n):
    return next(s for s in sizes if s >= n)


def plan(entries, trash):
    """What each word of a step reads. entries: (page start, words kept, position of the row's first word, row start, words held, new words).

    Returns lists: position and place in the arena for each new word, where its own row ends, the items, and which pieces make up each word."""
    pos, where, stop, items, pieces = [], [], [], [], []
    pages = collections.OrderedDict()
    for off, kept, base, row, held, n in entries:
        q0 = len(pos)
        for j in range(n):
            pos.append(base + held + j)
            where.append(row + held + j)
            stop.append(row + held + j + 1)
            pieces.append([])
        if kept:
            pages.setdefault((off, kept), []).extend(range(q0, q0 + n))
        for a in range(q0, q0 + n, MOST):
            some = min(MOST, q0 + n - a)
            for w in range(row, stop[a + some - 1], CHUNK):
                for s in range(some):
                    if w < stop[a + s]:
                        pieces[a + s].append(len(items) * MOST + s)
                items.append((w, min(CHUNK, stop[a + some - 1] - w), a, some, 1, 0, 0, 0))
    for (off, kept), qs in pages.items():
        # The words of a page's reads follow each other when the entries are sorted by page.
        for i in range(0, len(qs), MOST):
            some = qs[i:i + MOST]
            if some[-1] - some[0] != len(some) - 1:
                raise ValueError("a page's reads must stand together in a step")
            for w in range(off, off + kept, CHUNK):
                for s, q in enumerate(some):
                    pieces[q].append(len(items) * MOST + s)
                items.append((w, min(CHUNK, off + kept - w), some[0], len(some), 0, 0, 0, 0))
    return pos, where, stop, items, pieces


def kv_bits(bits):
    """(key bits, value bits): 16, 8, 84 (8-bit keys with 4-bit asymmetric values) or 4."""
    return {16: (16, 16), 8: (8, 8), 84: (8, 4), 4: (4, 4)}[bits]


class Swift(pair.Half):
    """Some consecutive layers of Patram, with one arena for everything it must remember."""

    def __init__(self, text, first, last, device, dtype):
        super().__init__(text, first, last, device, dtype)
        self.eps = self.layers[0].post_attn_norm.eps
        self.card = str(device).startswith("cuda")
        self.norm = self.head = self.embed = None

    def bits_bytes(self, bits):
        """Memory for one word kept in every layer: numbers and their scales, for keys and for values."""
        if not self.card:
            return 2 * len(self.layers) * self.heads * (self.dim * torch.finfo(self.dtype).bits // 8)
        one = lambda b: self.dim * b // 8 + (0 if b == 16 else 8 if b == 8 else 16)
        kb, vb = kv_bits(bits)
        return len(self.layers) * self.heads * (one(kb) + one(vb))

    def room(self, arena, bits, longest=24000):
        self.bits, self.W = bits, arena + 1  # the last word is where idle words write
        H, W, d = self.heads, self.W, self.dim
        kb, vb = kv_bits(bits)
        if self.card:
            make = lambda b: [torch.zeros(H, W, d // 2 if b == 4 else d, device=self.device, dtype=torch.int8 if b < 16 else self.dtype) for _ in self.layers]
            scales = lambda b: [torch.ones(H, W, 8 if b == 4 else 4, device=self.device, dtype=torch.float16) if b < 16 else torch.ones(1, device=self.device, dtype=torch.float16) for _ in self.layers]
            self.K, self.V, self.Ks, self.Vs = make(kb), make(vb), scales(kb), scales(vb)
        else:
            self.K, self.V = ([torch.zeros(H, W, d, dtype=self.dtype) for _ in self.layers] for _ in range(2))
        self.turns = {}
        for name in set(self.names):
            cos, sin = self.ropes[name](torch.zeros(1, device=self.device), torch.arange(longest, device=self.device)[None])
            self.turns[name] = torch.stack((cos[0, :, :d // 2], sin[0, :, :d // 2]), -1).float().flatten(1).contiguous()
        if not self.card:
            return
        from sakshya.kernels import Kernels

        if H != 32 or d != 128:
            raise ValueError(f"the kernels are written for 32 heads of 128, not {H} of {d}")
        self.kernels, self.recorded, self.pool = getattr(self, "kernels", None) or Kernels(self.device), {}, None
        # Everything a step is told, side by side in one stretch, so that it takes one copy to the card.
        sizes = dict(ids=WORDS[-1], pos=WORDS[-1], where=WORDS[-1], stop=WORDS[-1], begin=WORDS[-1], count=WORDS[-1], want=ASKED,
                     items=8 * ITEMS[-1], index=MOST * ITEMS[-1])
        self.told = torch.zeros(sum(sizes.values()), dtype=torch.int32, pin_memory=True)
        self.tell = torch.zeros_like(self.told, device=self.device)
        self.at, o = {}, 0
        for k, n in sizes.items():
            self.at[k] = slice(o, o + n)
            o += n
        self.numbers = self.told.numpy()
        f = lambda *s: torch.zeros(*s, device=self.device, dtype=torch.float32)
        self.qs = f(WORDS[-1], H * d)
        self.acc, self.top, self.sum = f(ITEMS[-1] * MOST, H, d), f(ITEMS[-1] * MOST, H), f(ITEMS[-1] * MOST, H)
        self.h_in = torch.zeros(WORDS[-1], H * d, device=self.device, dtype=self.dtype)
        self.h_out = torch.zeros(WORDS[-1], H * d, dtype=self.dtype, pin_memory=True)
        self.h_from = torch.zeros_like(self.h_out, pin_memory=True)

    # ---- one step on the card

    def layers_once(self, Q, N):
        """All the layers for Q words and N items, with our kernels. Only card work: this is what gets recorded."""
        go, t, H, D = self.kernels.run, lambda k: self.tell[self.at[k]], self.heads, self.heads * self.dim
        kb, vb = kv_bits(self.bits)
        h = self.embed(t("ids")[:Q].long()) if self.embed else self.h_in[:Q].clone()
        for i, layer in enumerate(self.layers):
            a = layer.self_attn
            qkv = a.qkv_proj(h)
            go(f"prepare_k<{kb},{vb}>", Q, 256, qkv, a.q_norm.weight, a.k_norm.weight, self.turns[self.names[i]], t("pos"), t("where"), H, self.W,
               float(a.q_norm.eps), float(self.scale), self.qs, self.K[i], self.V[i], self.Ks[i], self.Vs[i])
            go(f"attend_k<{kb},{vb}>", N * H, CHUNK, self.K[i], self.V[i], self.Ks[i], self.Vs[i], self.W, H, self.qs, t("items"), t("stop"),
               self.acc, self.top, self.sum)
            out = torch.empty_like(h)
            go("combine_k", Q * H, self.dim, self.acc, self.top, self.sum, t("begin"), t("count"), t("index"), H, out)
            x, h1 = a.o_proj(out), torch.empty_like(h)
            go("add_norm_k", Q, 256, h, x, layer.post_attn_norm.weight, D, float(self.eps), h1)
            both = layer.mlp.up_gate_proj(h1)
            I = both.shape[1] // 2
            mixed = torch.empty(Q, I, device=self.device, dtype=self.dtype)
            go("gate_k", (Q * I + 255) // 256, 256, both, I, Q, mixed)
            x, h = layer.mlp.down_proj(mixed), torch.empty_like(h1)
            go("add_norm_k", Q, 256, h1, x, layer.post_mlp_norm.weight, D, float(self.eps), h)
        return best(self, self.norm(h[t("want")[:min(Q, ASKED)].long()])) if self.head else h

    @torch.inference_mode()
    def step(self, entries, want=(), ids=None, h=None):
        """The words of `entries` through these layers. The second half returns the words chosen at the places in `want`."""
        made = plan(entries, self.W - 1)
        if not self.card:
            return self.plainly(made, want, ids, h)
        pos, where, stop, items, pieces = made
        Q, N, idle = at_least(WORDS, len(pos)), at_least(ITEMS, len(items)), self.W - 1
        x, at = self.numbers, self.at

        def put(k, values, blank=0):
            s = at[k]
            if len(values) > s.stop - s.start:
                raise ValueError(f"{len(values)} {k} in one step, more than the {s.stop - s.start} there is room for")
            x[s.start:s.start + len(values)] = values
            x[s.start + len(values):s.stop] = blank

        put("pos", pos), put("where", where, idle), put("stop", stop), put("want", list(want)), put("ids", ids or [])
        put("items", [v for it in items for v in it])
        put("count", [len(p) for p in pieces])
        begin, n = [], 0
        for p in pieces:
            begin.append(n)
            n += len(p)
        put("begin", begin), put("index", [v for p in pieces for v in p])
        if h is not None:
            self.h_from[:len(pos)] = h
        with torch.cuda.device(self.device):
            self.tell.copy_(self.told, non_blocking=True)
            if h is not None:
                self.h_in[:Q].copy_(self.h_from[:Q], non_blocking=True)
            key = (Q, N)
            if key not in self.recorded:
                self.layers_once(Q, N)  # once by hand, so that whatever is set up on first use is not recorded
                torch.cuda.synchronize()
                if self.pool is None:
                    self.pool = torch.cuda.graph_pool_handle()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self.pool):
                    out = self.layers_once(Q, N)
                self.recorded[key] = g, out
            g, out = self.recorded[key]
            g.replay()
            if self.head:
                return out[:len(want)].tolist()
            self.h_out[:Q].copy_(out[:Q], non_blocking=True)
            torch.cuda.synchronize()
            return self.h_out[:len(pos)]

    def plainly(self, made, want, ids, h):
        """The same step in plain PyTorch, without a card: for the tests, and to compare the kernels with."""
        pos, where, _, items, pieces = made
        pos, where = torch.tensor(pos), torch.tensor(where)
        h = self.embed(torch.tensor(ids)) if self.embed else h.to(self.dtype)
        for i, (layer, name) in enumerate(zip(self.layers, self.names)):
            a = layer.self_attn
            q, k, v = (x.view(len(pos), self.heads, self.dim) for x in self.split_norm(a, h))
            turn = self.turns[name][pos].view(len(pos), 1, self.dim // 2, 2)
            q, k = rotate(q, turn), rotate(k, turn)
            kb, vb = kv_bits(self.bits)
            self.K[i][:, where], self.V[i][:, where] = rounded(k.transpose(0, 1), kb).to(self.dtype), rounded(v.transpose(0, 1), vb).to(self.dtype)
            out = torch.zeros(len(pos), self.heads, self.dim, dtype=self.dtype)
            for j, mine in enumerate(pieces):
                seen = []
                for p in mine:
                    w0, n, _, _, own, *_ = items[p // MOST]
                    seen += [w for w in range(w0, w0 + n) if not own or w < made[2][j]]
                s = (self.K[i][:, seen] @ q[j][:, :, None].to(self.dtype))[..., 0] * self.scale
                out[j] = (s.softmax(-1)[:, None] @ self.V[i][:, seen])[:, 0]
            h = h + layer.post_attn_norm(a.o_proj(out.flatten(1)))
            h = h + layer.post_mlp_norm(layer.mlp(h))
        return best(self, self.norm(h[list(want)])).tolist() if self.head else h

    def split_norm(self, a, h):
        q, k, v = a.qkv_proj(h).split(self.split, -1)
        return a.q_norm(q), a.k_norm(k), v

    # ---- pages, and moving

    @torch.inference_mode()
    def fill(self, h, off, seen, at, keep):
        """Read words of a page [1, n, D] that stand at positions `at`. Those numbered in `keep` are remembered, from `off` on."""
        h, n = h.to(self.device), h.shape[1]
        s, kept = seen.to(self.device).bool(), torch.tensor(keep, device=self.device)
        mask = torch.ones(n, n, dtype=torch.bool, device=self.device).tril() | (s[:, None] & s[None])

        def attend(i, q, k, v):
            self.store(i, off, k[0, :, kept], v[0, :, kept])
            return pair.attend_in_parts(q, k, v, mask)

        return self.run(h, torch.tensor(at, device=self.device)[None], attend)

    def store(self, i, off, k, v):
        n = k.shape[1]
        if not self.card:
            self.K[i][:, off:off + n], self.V[i][:, off:off + n] = k, v
            return
        kb, vb = kv_bits(self.bits)
        for b, x, to, scales in ((kb, k, self.K[i], self.Ks[i]), (vb, v, self.V[i], self.Vs[i])):
            if b == 16:
                to[:, off:off + n] = x
                continue
            q, s = small(x, b)
            if b == 8:
                to[:, off:off + n], scales[:, off:off + n] = q.flatten(-2).to(torch.int8), s
            else:
                u = q.flatten(-2).to(torch.uint8)
                to[:, off:off + n] = ((u[..., 0::2] & 15) | (u[..., 1::2] << 4)).view(torch.int8)
                scales[:, off:off + n] = s

    @torch.inference_mode()
    def move(self, old, new, n):
        kb, vb = kv_bits(self.bits)
        extra = (*(self.Ks if self.card and kb < 16 else ()), *(self.Vs if self.card and vb < 16 else ()))
        for x in (*self.K, *self.V, *extra):
            x[:, new:new + n] = x[:, old:old + n].clone()


def small(x, bits):
    """(whole numbers of so many bits, in stretches of 32, and the scale/min of each stretch)."""
    x = x.float().unflatten(-1, (4, 32))
    if bits == 8:
        s = (x.abs().amax(-1) / 127).half()
        s = torch.where(s > 0, s, 1)
        return (x / s[..., None].float()).round().clamp(-127, 127), s
    lo = x.amin(-1).half()
    span = (x.amax(-1) - lo.float()).clamp(min=0)
    s = (span / 15).half()
    s = torch.where(s > 0, s, 1)
    q = ((x - lo[..., None].float()) / s[..., None].float()).round().clamp(0, 15)
    return q, torch.stack((s, lo), -1).flatten(-2)


def rounded(x, bits):
    """What is left of x once it has been kept in so many bits."""
    if bits == 16:
        return x
    q, s = small(x, bits)
    if bits == 8:
        return (q * s[..., None].float()).flatten(-2)
    s, lo = s[..., 0::2].float(), s[..., 1::2].float()
    return (q * s[..., None] + lo[..., None]).flatten(-2)


def rotate(x, turn):
    a, b, c, s = x[..., :x.shape[-1] // 2], x[..., x.shape[-1] // 2:], turn[..., 0], turn[..., 1]
    return torch.cat((a * c - b * s, b * c + a * s), -1)


def best(half, h):
    """The next word for each row. The eight best in float16 are compared again in float32, where near ties do not collapse."""
    top = half.head(h).topk(8, -1).indices
    exact = (h.float()[:, None] * half.head.weight[top].float()).sum(-1)
    return top.gather(1, exact.argmax(-1, keepdim=True))[:, 0]


def second_half(wire, half, say=lambda s: print(s, flush=True)):
    """Do as told until the first half hangs up."""
    wire.send({"free": free(half.device), "word": {b: half.bits_bytes(b) for b in (4, 8, 16, 84)}})
    told, _ = wire.recv()
    half.room(told["arena"], told["bits"])
    start = last = time.monotonic()
    busy, n = collections.Counter(), collections.Counter()
    while True:
        head, h = wire.recv(half.dtype)
        t = time.monotonic()
        if head["do"] == "stop":
            say(f"[second half] finished: {n['step']} steps of {1000 * busy['step'] / max(n['step'], 1):.1f} ms, {n['page']} pages of "
                f"{1000 * busy['page'] / max(n['page'], 1):.0f} ms, busy {sum(busy.values()):.0f} s of {t - start:.0f} s")
            return
        if head["do"] == "page":
            half.fill(h, head["off"], torch.tensor(head["seen"]), head["at"], head["keep"])
            if half.card:
                torch.cuda.synchronize()
        elif head["do"] == "move":
            half.move(*head["what"])
        else:
            wire.send({"next": half.step(head["entries"], head["want"], h=h)})
        now = time.monotonic()
        busy[head["do"]] += now - t
        n[head["do"]] += 1
        if now - last > 15:
            say(f"[second half] {time.strftime('%H:%M:%S')} {n['step']} steps of {1000 * busy['step'] / max(n['step'], 1):.1f} ms, {n['page']} pages | "
                f"busy {100 * sum(busy.values()) / (now - start):.0f}% of the time | card {used(half.device)}, peak {peak(half.device)}")
            last = now


class Engine(Pair):
    """The first half: takes reads from many questions at once and keeps both cards full. Used like Pair."""

    def __init__(self, wire, half, model, path, bits=16, guess=7, blanks=0.0, skip=False, rows=32, workers=6, reserve=1700 << 20, first=320, arena=None):
        """bits: 8 or 4 make the memory smaller and can change an answer, so they are asked for by name. blanks: words of a page whose pieces of picture vary by less than this (white to black is 2) are not kept; 0 keeps all.
        skip: they are not even read. first: words of a reply to make room for at first."""
        from transformers import AutoProcessor, AutoTokenizer

        self.wire, self.half, self.model, self.device = wire, half, model, half.device
        self.proc = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        self.tok = self.proc.tokenizer
        self.speller = AutoTokenizer.from_pretrained(path)
        ends = json.loads((Path(path) / "generation_config.json").read_text())["eos_token_id"]
        self.ends = set(ends if isinstance(ends, list) else [ends])
        other = wire.recv()[0]
        if arena is None:
            spare = min(free(self.device) - reserve, other["free"] - reserve)
            arena = int(spare // (1.01 * max(half.bits_bytes(bits), other["word"][str(bits)])))
        half.embed = model.model.language_model.embed_tokens
        half.room(arena, bits)
        wire.send(dict(arena=arena, bits=bits))
        self.arena, self.bits, self.guess, self.blanks, self.skip, self.most, self.first = arena, bits, guess, blanks, skip, rows, first
        self.longest = min(1024, arena // 4)  # the longest question with its reply
        self.spare_row = arena - self.longest  # kept free for a reply that has outgrown its row when nothing else is free
        self.pages, self.reads = {}, [[], []]
        self.pool, self.loop = ThreadPoolExecutor(workers), asyncio.new_event_loop()
        self.ready, self.waiting, self.prepared = queue.SimpleQueue(), [], collections.OrderedDict()
        self.guard, self.one_processor, self.dead, self.stop = threading.Lock(), threading.Lock(), None, False
        self.n, self.spent, self.after = collections.Counter(), collections.Counter(), {}
        self.flying = [None, None]
        self.order = collections.deque()
        self.length = [self.longest]  # what Pair.prepare checks a question against
        self.thread = threading.Thread(target=self.work, daemon=True)
        self.thread.start()

    def room(self):
        return f"room for {self.arena} words in {self.bits} bits, up to {2 * self.most} reads at once"

    # ---- room in the arena

    def alloc(self, n, low=True):
        """Where n words can go, forgetting pages nobody is reading, oldest first. Pages fill from the bottom, rows from the top."""
        while True:
            spans = sorted([(p["off"], p["size"]) for p in self.pages.values()] + [(r["row"], r["size"]) for g in self.reads for r in g if r["row"] < self.spare_row])
            at, gaps = 0, []
            for off, size in spans + [(self.spare_row, 0)]:
                if off - at >= n:
                    gaps.append((at, off))
                at = max(at, off + size)
            if gaps:
                return gaps[0][0] if low else gaps[-1][1] - n
            idle = [k for k, p in self.pages.items() if not p["users"]]
            if not idle:
                return None
            wanted = {w["key"] for w in self.waiting}
            del self.pages[min(idle, key=lambda k: (k in wanted, self.pages[k]["used"]))]

    def pieces(self, x):
        """(tiles, which patches each picture word covers), counted over all the pictures of the prompt together, as the model does."""
        pixels, pooling = self.model.model._group_images(*(x[k] for k in ("input_ids", "pixel_values", "image_token_pooling", "image_grids", "image_num_crops")))
        return pixels[0], pooling[0][(pooling[0] >= 0).any(-1)]

    def keep(self, x, n):
        """The words of a page worth keeping: all but those whose piece of the picture is plain."""
        if not self.blanks:
            return list(range(n))
        pixels, pooling = self.pieces(x)
        patches = pixels.reshape(-1, pixels.shape[-1]).float()
        # How much each patch varies in brightness, and how far its middle is from its neighbour's in the same word.
        low, high = patches.amin(-1), patches.amax(-1)
        valid = pooling >= 0
        pick = pooling.clamp(min=0)
        spread = high[pick].masked_fill(~valid, -9).amax(-1) - low[pick].masked_fill(~valid, 9).amin(-1)
        words = (x["input_ids"][0] == self.model.config.image_patch_token_id).nonzero()[:, 0]
        if len(words) != len(spread):
            raise ValueError(f"{len(words)} picture words for {len(spread)} pieces of picture")
        # Always keep the global low-res view (even <im_end> count); only drop blank paper from high-res crops.
        high_res = (torch.cumsum(x["input_ids"][0] == self.model.config.image_end_token_id, 0) % 2 == 1)[words]
        plain = set(words[(spread < self.blanks) & high_res].tolist())
        return [i for i in range(n) if i not in plain]

    def pictures(self, x, keep):
        """The words `keep` of a page, with their pieces of the picture put in. Tiles that none of them needs are left out."""
        m = self.model.model
        pixels, pooling = self.pieces(x)
        ids = x["input_ids"][0]
        slot = ids == self.model.config.image_patch_token_id
        number = torch.cumsum(slot, 0) - 1  # which piece of the picture a word stands for
        ids, mine = ids[keep], number[keep][slot[keep]]
        pooling, each = pooling[mine], pixels.shape[1]
        tiles = torch.unique(pooling[pooling >= 0] // each)
        place = torch.zeros(len(pixels), dtype=torch.long)
        place[tiles] = torch.arange(len(tiles))
        pooling = torch.where(pooling >= 0, place[pooling.clamp(min=0) // each] * each + pooling % each, -1)
        h = m.language_model.embed_tokens(ids.to(self.device))
        if len(mine):
            h[slot[keep].to(self.device)] += m.get_visual_features(pixels[tiles][None], pooling[None].to(self.device)).to(h.dtype)
        self.n["tiles"] += len(tiles)
        self.n["all tiles"] += len(pixels)
        return h[None]

    def place(self, read):
        """Give a read a row, reading its page first if it is not held. None when done, else what there is no room for: "row" or "page"."""
        size = len(read["words"]) + min(read["limit"], self.first)
        page = self.pages.get(read["key"]) if read["key"] else None
        busy = [len(g) for g in self.reads]
        if min(busy) >= self.most:
            return "row"
        # Reads of one page do best in one group, where the page is fetched once for all of them, as long as the groups stay even.
        near = [sum(r["key"] == read["key"] for r in g) if read["key"] else 0 for g in self.reads]
        group = min((0, 1), key=lambda g: (busy[g] >= self.most, busy[g] - 3 * min(near[g], 1)))
        if page is None and read["key"]:
            x, seen = read["page"]
            keep = self.keep(x, read["before"])
            if len(keep) + size > self.spare_row:
                self.fail(read, f"the page takes {len(keep)} words, more than the {self.spare_row - size} there is room for")
                return None
            off = self.alloc(len(keep))
            if off is None:
                return "page"
            # The row must fit as well, or the page would be read for nobody.
            page = self.pages[read["key"]] = dict(off=off, size=len(keep), users=1, used=time.monotonic())
            row = self.alloc(size, low=False)
            page["users"] = 0
            if row is None:
                del self.pages[read["key"]]
                return "row"
            t = time.monotonic()
            with torch.inference_mode():
                h = self.pictures(x, keep) if self.skip else self.embed(x)
            if self.half.card:
                torch.cuda.synchronize()
            t = self.timed("eyes", t)
            what = (keep, list(range(len(keep)))) if self.skip else (list(range(read["before"])), keep)
            seen = seen[keep] if self.skip else seen
            h = self.half.fill(h, off, seen, *what)
            self.wire.send(dict(do="page", off=off, seen=seen.tolist(), at=what[0], keep=what[1]), h)
            self.timed("pages", t)
            self.n["pages"] += 1
            self.n["page words"] += read["before"]
            self.n["page words kept"] += len(keep)
        else:
            if page:
                page["users"] += 1  # not to be forgotten while room is made for its own reader
            row = self.alloc(size, low=False)
            if page:
                page["users"] -= 1
            if row is None:
                return "row"
            self.n["shared"] += bool(page)
        if page:
            page["users"] += 1
            page["used"] = time.monotonic()
        read |= dict(row=row, size=size, held=0, off=page["off"] if page else 0, kept=page["size"] if page else 0, began=time.monotonic(), seen_after={})
        for i in range(2, len(read["words"])):
            read["seen_after"][tuple(read["words"][i - 2:i])] = read["words"][i:i + self.guess]
        self.reads[group].append(read)
        return None

    def fail(self, read, why):
        done = read["done"]
        done.get_loop().call_soon_threadsafe(lambda: done.done() or done.set_exception(ValueError(why)))

    def grow(self, read):
        """More room for a reply that is longer than most. False when there is none yet: the read then sits out a step."""
        size = len(read["words"]) + read["limit"]
        new = self.alloc(size, low=False)
        if new is None:
            if any(r["row"] >= self.spare_row for g in self.reads for r in g):
                return False
            new = self.spare_row
        what = [read["row"], new, read["held"]]
        self.half.move(*what)
        self.wire.send(dict(do="move", what=what))
        read |= dict(row=new, size=size)
        self.n["moved"] += 1
        return True

    # ---- steps

    def ahead(self, read):
        """Words that may well come next: what followed the last two words before, in this read or in any other."""
        if not self.guess or len(read["out"]) < 2:
            return []
        out, last = [], tuple(read["out"][-2:])
        while len(out) < self.guess:
            more = read["seen_after"].get(last) or self.after.get(last)
            if not more:
                break
            out += more
            last = (*last, *more)[-2:]
        return out[:min(self.guess, read["limit"] - len(read["out"]) - 1)]

    @staticmethod
    def cost(read, n):
        """The most items n words of a read can take: its page and its own row, once for every eight words."""
        return -(-n // MOST) * (-(-read["kept"] // CHUNK) - (-(read["held"] + n) // CHUNK))

    def send_step(self, group):
        t = time.monotonic()
        entries, want, ids, sent, items = [], [], [], [], 0
        writing = [r for r in self.reads[group] if r["out"]]
        # Replies under way go first, then questions, in parts if they must. The step is as large as that needs, and the places left over in it cost
        # nothing, so they are filled with guesses, the first guess of every reply before the second of any.
        asking = sum(len(r["words"]) - r["held"] for r in self.reads[group] if not r["out"])
        size = next((n for n in WORDS if n >= len(writing) + asking), WORDS[-1])
        left = min(asking, size - len(writing))
        room = min(size - left, ASKED - (len(self.reads[group]) - len(writing))) - len(writing)
        ahead, guesses = {id(r): self.ahead(r) for r in writing}, collections.Counter()
        for i in range(self.guess):
            for r in writing:
                if room > 0 and len(ahead[id(r)]) > i:
                    guesses[id(r)] += 1
                    room -= 1
        spare = ITEMS[-1] - sum(self.cost(r, 1 + self.guess) for r in writing)
        for read in sorted(self.reads[group], key=lambda r: (r["off"], r["kept"])):
            if read["out"]:
                if read["held"] + 1 > read["size"] and not self.grow(read):
                    continue
                feed = [read["out"][-1], *ahead[id(read)][:guesses[id(read)]]][:read["size"] - read["held"]]
                asked = len(feed)
                if len(ids) + len(feed) > WORDS[-1] or items + self.cost(read, len(feed)) > ITEMS[-1] or len(want) + asked > ASKED:
                    continue
            else:
                n = min(len(read["words"]) - read["held"], left, spare // self.cost(read, 1) * MOST)
                while n > 0 and (self.cost(read, n) > spare or items + self.cost(read, n) > ITEMS[-1]):
                    n = min(n - 1, ((n - 1) // MOST) * MOST) if n > MOST else n - 1
                if n <= 0 or len(want) >= ASKED:
                    continue
                feed = read["words"][read["held"]:read["held"] + n]
                asked = int(read["held"] + n == len(read["words"]))
                left -= n
                spare -= self.cost(read, n)
            items += self.cost(read, len(feed))
            entries.append((read["off"], read["kept"], read["before"], read["row"], read["held"], len(feed)))
            ids += feed
            want += range(len(ids) - asked, len(ids))
            sent.append((read, feed, asked))
        if not sent:
            return False
        h = self.half.step(entries, ids=ids)
        self.wire.send(dict(do="step", entries=entries, want=want), h)
        self.timed("steps", t)
        self.flying[group] = sent
        self.order.append(group)
        self.n["steps"] += 1
        self.n["step rows"] += len(sent)
        self.n["step words"] += len(ids)
        return True

    def take_reply(self):
        group = self.order.popleft()
        t = time.monotonic()
        words = self.wire.recv()[0]["next"]
        self.timed("waiting for the second half", t)
        sent, self.flying[group], i = self.flying[group], None, 0
        for read, feed, asked in sent:
            chosen = words[i:i + asked]
            i += asked
            if read["out"]:
                # The word fed first was already Patram's. Each guess counts only if it is the word Patram chose just before it.
                right = 0
                while right < asked - 1 and feed[right + 1] == chosen[right]:
                    right += 1
                chosen = chosen[:right + 1]
                read["held"] += right + 1
                self.n["guessed"] += asked - 1
                self.n["guessed right"] += right
            else:
                read["held"] += len(feed)
            for w in chosen:
                self.n["words"] += 1
                read["out"].append(w)
                if len(read["out"]) >= 3:
                    read["seen_after"][tuple(read["out"][-3:-1])] = [w]
                if w in self.ends or len(read["out"]) >= read["limit"]:
                    self.finish(group, read)
                    break

    def finish(self, group, read):
        self.reads[group].remove(read)
        if read["key"]:
            self.pages[read["key"]]["users"] -= 1
        self.n["reads"] += 1
        out = read["out"]
        if self.guess and len(self.after) < 400000:
            for i in range(2, len(out)):
                self.after[tuple(out[i - 2:i])] = out[i:i + self.guess]
        raw = self.speller.decode(out, skip_special_tokens=True).strip()
        made = dict(raw=raw, prompt_tokens=read["before"] + len(read["words"]), output_tokens=len(out))
        done = read["done"]
        done.get_loop().call_soon_threadsafe(lambda: done.done() or done.set_result(made))

    def work(self):
        import os
        import traceback

        self.start = self.last = time.monotonic()
        self.was, self.spent_was = collections.Counter(), collections.Counter()
        try:
            while not self.stop:
                idle = not self.order and not self.waiting and not any(self.reads)
                try:
                    while True:
                        self.waiting.append(self.ready.get(timeout=0.2) if idle else self.ready.get_nowait())
                        idle = False
                except queue.Empty:
                    pass
                self.admit()
                for group in (0, 1):
                    if self.flying[group] is None and self.reads[group]:
                        self.send_step(group)
                if self.order:
                    self.take_reply()
                elif any(self.reads):
                    time.sleep(0.005)
                if time.monotonic() - self.last > 12:
                    self.say()
            self.wire.send({"do": "stop"})
        except BaseException as e:
            self.dead = f"the engine stopped: {type(e).__name__} {e}"
            print(f"[engine] ERROR {self.dead}", flush=True)
            traceback.print_exc()
            os._exit(3)  # nothing half done may look finished; every finished question is already on disk

    def line(self, n, spent, s):
        split = " ".join(f"{k} {100 * spent[k] / s:.0f}%" for k in ("eyes", "pages", "steps", "waiting for the second half"))
        steps = max(n["steps"], 1)
        return (f"{n['words'] / s:.0f} words/s, {60 * n['reads'] / s:.0f} reads/min | {steps / s:.1f} steps/s of {n['step rows'] / steps:.1f} reads,"
                f" {n['step words'] / steps:.0f} words in | guesses {n['guessed right']} right of {n['guessed']} | {n['pages']} pages read"
                f" ({n['page words kept'] / max(n['page words'], 1):.0%} of words kept), {n['shared']} shared, {n['moved']} moved | {split}")

    def say(self):
        now = time.monotonic()
        minus = lambda a, b: collections.Counter({k: a[k] - b[k] for k in a})
        print(f"[engine] {time.strftime('%H:%M:%S')} {self.line(minus(self.n, self.was), minus(self.spent, self.spent_was), now - self.last)}"
              f" | {len(self.waiting)} waiting | card {used(self.device)}, peak {peak(self.device)}", flush=True)
        self.was, self.spent_was, self.last = self.n.copy(), self.spent.copy(), now

    def close(self):
        self.stop = True
        self.thread.join(60)
        self.pool.shutdown()
        s = time.monotonic() - self.start
        print(f"[engine] total: {self.n['reads']} reads, {self.n['words']} words in {s:.0f} s: {self.line(self.n, self.spent, s)}", flush=True)
        self.loop.close()


def connect(path, folder, device="cuda:0", dtype=torch.float16, share=15 / 32, **options):
    """The first half gets an Engine to ask. The second half works until the first is finished, then this returns None."""
    say = lambda s: print(s, flush=True)
    say(facts(device))
    first, wire = meet(Path(folder), say)
    t = time.monotonic()
    half, model = load(path, first, share, device, dtype, Swift)
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    say(f"{'first' if first else 'second'} half: {len(half.layers)} layers, loaded in {time.monotonic() - t:.0f} s, card {used(device)}")
    if not first:
        second_half(wire, half, say)
        return None
    engine = Engine(wire, half, model, path, **options)
    say(engine.room())
    return engine
