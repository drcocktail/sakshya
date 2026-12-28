"""Patram on two 16 GB cards that may sit in different machines. The same `one(images, prompt, limit)` as fast.py.

One V100 holds Patram and a single page, so reads queue up behind each other, and each one reads its page again. Two cards hold
half of Patram each and have about 7 GB left for reading, and a scheduler hands out two single cards much sooner than one
machine with two free.

  first half   prepares and encodes pages, runs the early layers, decides which read goes where
  second half  runs the late layers and picks the next word

A page is read once and stays in a shared memory of pages. Every question about it is a row that looks back at it, so five reads
of a page cost one. Rows are written together, one word each per step. They form two groups, so that while one card works on a
group the other has the next. Greedy choices; float16, with attention weights and the last comparison of words in float32.
"""

import asyncio
import collections
import hashlib
import json
import os
import queue
import secrets
import socket
import struct
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F

ATONCE = 256  # words of a page or a new row that work out their attention together: all at once takes gigabytes
END = "<|image|>"  # the processor turns each into the words of one picture, ahead of the question


class Wire:
    """Messages between the halves: a small JSON header, then the raw bytes of at most one tensor."""

    def __init__(self, sock):
        if sock.family != getattr(socket, "AF_UNIX", None):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.sock, self.waited = sock, 0.0

    def send(self, head, tensor=None):
        body = b""
        if tensor is not None:
            flat = tensor.detach().cpu().contiguous()
            head = head | {"shape": list(flat.shape)}
            body = memoryview(flat.view(torch.uint8).numpy()).cast("B")
        text = json.dumps(head).encode()
        self.sock.sendall(struct.pack("!IQ", len(text), len(body)) + text)
        self.sock.sendall(body)

    def exactly(self, n):
        buf, at = bytearray(n), 0
        view = memoryview(buf)
        while at < n:
            got = self.sock.recv_into(view[at:])
            if not got:
                raise ConnectionError("the other half has gone")
            at += got
        return buf

    def recv(self, dtype=None):
        start = time.monotonic()
        a, b = struct.unpack("!IQ", self.exactly(12))
        head = json.loads(self.exactly(a))
        body = self.exactly(b)
        self.waited += time.monotonic() - start
        return head, torch.frombuffer(body, dtype=dtype).view(head["shape"]) if b else None


def address():
    """The address other nodes should use: the InfiniBand one where there is one (fifteen times as fast as the Ethernet)."""
    try:
        import fcntl

        with socket.socket() as s:
            return socket.inet_ntoa(fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", b"ib0"))[20:24])
    except (OSError, ImportError):
        return socket.gethostname()


def meet(folder, log=print, patience=3600):
    """Pair up with whichever job is waiting, or wait for one. Returns (am I the first half, wire)."""
    folder.mkdir(parents=True, exist_ok=True)
    lock = folder / "lock"
    while True:
        try:
            lock.mkdir()
            break
        except FileExistsError:
            time.sleep(0.2)
    try:
        for offer in sorted(folder.glob("offer-*.json")):
            there = json.loads(offer.read_text())
            offer.unlink()
            try:
                sock = socket.create_connection((there["host"], there["port"]), timeout=30)
            except OSError as e:  # left behind by a job that is gone
                log(f"the job waiting at {there['name']} does not answer ({e}); dropping its offer")
                continue
            sock.settimeout(None)
            sock.sendall(there["word"].encode())
            log(f"joined {there['name']}: this is the first half")
            return True, Wire(sock)
        server = socket.create_server(("", 0))
        word = secrets.token_hex(16)
        mine = folder / f"offer-{time.time():.3f}.json"
        fd = os.open(mine, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        os.write(fd, json.dumps(dict(host=address(), name=socket.gethostname(), port=server.getsockname()[1], word=word)).encode())
        os.close(fd)
    finally:
        lock.rmdir()
    log(f"waiting on {socket.gethostname()} for a second card (this is the second half)")
    server.settimeout(patience)
    try:
        while True:
            sock, _ = server.accept()
            sock.settimeout(60)
            wire = Wire(sock)
            if secrets.compare_digest(bytes(wire.exactly(32)), word.encode()):
                sock.settimeout(None)
                return False, wire
            sock.close()
    finally:
        mine.unlink(missing_ok=True)


def attend_in_parts(q, k, v, mask):
    """Attention a few hundred words at a time. Each word's weights depend on its own query only, so the result is the same."""
    return torch.cat([F.scaled_dot_product_attention(q[:, :, i:i + ATONCE], k, v, attn_mask=mask[None, None, i:i + ATONCE])
                      for i in range(0, q.shape[2], ATONCE)], 2)


class Half:
    """Some consecutive layers of Patram, with room for pages and rows.

    A group has two banks of rows: long ones for reasoning replies and short ones for the rest. Both halves number the rows the
    same way: group 0's long rows, its short rows, then group 1's.
    """

    def __init__(self, text, first, last, device, dtype):
        self.layers, self.device, self.dtype = text.layers[first:last].to(device), device, dtype
        self.ropes, self.names = text.rotary_embs.to(device), list(text.layer_rope)[first:last]
        at = self.layers[0].self_attn
        self.dim, self.scale, self.split = at.head_dim, at.scaling, at.split_sizes
        self.heads = self.split[0] // self.dim
        if self.split[1] != self.split[0]:
            raise ValueError("this engine expects as many key heads as query heads")

    def word_bytes(self):
        """Memory for one word kept in every layer."""
        return 2 * len(self.layers) * self.heads * self.dim * torch.finfo(self.dtype).bits // 8

    def room(self, arena, count, length):
        """arena: words of pages. count and length: rows of each bank in a group, and the words each can hold."""
        self.count, self.length = count, length
        make = lambda n, words: [torch.zeros(n, self.heads, words, self.dim, device=self.device, dtype=self.dtype) for _ in self.layers]
        self.pk, self.pv = make(1, arena), make(1, arena)
        self.rk, self.rv = [make(2 * n, words) for n, words in zip(count, length)], [make(2 * n, words) for n, words in zip(count, length)]

    def where(self, row):
        """A row's group, bank, and place in that bank's memory."""
        group, k = divmod(row, sum(self.count))
        bank = 0 if k < self.count[0] else 1
        return group, bank, group * self.count[bank] + k - bank * self.count[0]

    def qkv(self, layer, h, rope):
        a = layer.self_attn
        q, k, v = a.qkv_proj(h).split(self.split, -1)
        q, k = a.q_norm(q), a.k_norm(k)
        q, k, v = (x.view(*h.shape[:2], self.heads, self.dim).transpose(1, 2) for x in (q, k, v))
        cos, sin = (r[:, None] for r in rope)
        turn = lambda x: x * cos + torch.cat((-x[..., self.dim // 2:], x[..., : self.dim // 2]), -1) * sin
        return turn(q), turn(k), v

    def rest(self, layer, h, out):
        h = h + layer.post_attn_norm(layer.self_attn.o_proj(out))
        return h + layer.post_mlp_norm(layer.mlp(h))

    def rope(self, h, pos):
        return {n: self.ropes[n](h, pos) for n in set(self.names)}

    def run(self, h, pos, attend):
        """All the layers. attend(i, q, k, v) keeps what must be kept and returns [B, H, words, d]."""
        rope = self.rope(h, pos)
        for i, (layer, name) in enumerate(zip(self.layers, self.names)):
            q, k, v = self.qkv(layer, h, rope[name])
            out = attend(i, q, k, v)
            h = self.rest(layer, h, out.transpose(1, 2).reshape(*h.shape[:2], -1))
        return h

    @torch.inference_mode()
    def fill_page(self, h, off, seen):
        """Read a page [1, n, D] and keep it from `off` on. seen marks picture words, which see each other in both directions."""
        h, n = h.to(self.device), h.shape[1]
        s = seen.to(self.device).bool()
        mask = torch.ones(n, n, dtype=torch.bool, device=self.device).tril() | (s[:, None] & s[None])

        def attend(i, q, k, v):
            self.pk[i][0, :, off:off + n], self.pv[i][0, :, off:off + n] = k[0], v[0]
            return attend_in_parts(q, k, v, mask)

        return self.run(h, torch.arange(n, device=self.device)[None], attend)

    @torch.inference_mode()
    def fill_row(self, h, row, off, before):
        """Read the words [1, n, D] a row starts with. It sees `before` words of the page kept from `off` on."""
        h, n = h.to(self.device), h.shape[1]
        _, bank, at = self.where(row)
        mask = torch.ones(n, before + n, dtype=torch.bool, device=self.device).tril(before)

        def attend(i, q, k, v):
            self.rk[bank][i][at, :, :n], self.rv[bank][i][at, :, :n] = k[0], v[0]
            if before:  # one layer of a page's keys is small enough to copy next to the row's
                k = torch.cat((self.pk[i][:, :, off:off + before], k), 2)
                v = torch.cat((self.pv[i][:, :, off:off + before], v), 2)
            return attend_in_parts(q, k, v, mask)

        return self.run(h, torch.arange(before, before + n, device=self.device)[None], attend)

    @torch.inference_mode()
    def step(self, h, group, rows):
        """One word [G, 1, D] for every row of a group. rows: (page offset, page words, words the row holds; -1 when idle)."""
        h = h.to(self.device)
        G, H, d, dev = sum(self.count), self.heads, self.dim, self.device
        pos = torch.tensor([p + u if u >= 0 else 0 for _, p, u in rows], device=dev)[:, None]
        plan, longest = [], max((u + 1 for *_, u in rows if u >= 0), default=1)
        for bank, n in enumerate(self.count):
            first = bank * self.count[0]
            on = [j for j, r in enumerate(rows[first:first + n]) if r[2] >= 0]
            if on:
                at = torch.tensor([rows[first + j][2] for j in on], device=dev)
                plan.append((bank, first, n, int(max(rows[first + j][2] for j in on)) + 1, torch.tensor(on, device=dev), at))
        held = torch.tensor([u for *_, u in rows], device=dev)[:, None]
        blind = torch.arange(longest, device=dev)[None] > held
        # Every row looks at the whole stretch of pages in use, and what is not its own page is masked. One multiplication for all
        # pages costs less than one small one for each: launching work, not doing it, is what takes the time in a step.
        paged = [(off, p) for off, p, u in rows if p and u >= 0]
        lo, hi = (min(off for off, _ in paged), max(off + p for off, p in paged)) if paged else (0, 0)
        if paged:
            where = torch.arange(lo, hi, device=dev)[None]
            span = torch.tensor([(off, off + p) if u >= 0 else (0, 0) for off, p, u in rows], device=dev)
            blind = torch.cat(((where < span[:, :1]) | (where >= span[:, 1:]), blind), 1)
        idle = held < 0
        blind = (blind & ~idle)[:, None, None]  # an idle row's result is thrown away; it must only not be NaN

        def attend(i, q, k, v):
            q = q * self.scale
            score = torch.zeros(G, H, 1, longest, device=dev, dtype=self.dtype)
            for bank, first, n, L, on, at in plan:
                rk, to = self.rk[bank][i], group * n + on
                rk[to, :, at], self.rv[bank][i][to, :, at] = k[first + on, :, 0], v[first + on, :, 0]
                score[first:first + n, :, :, :L] = q[first:first + n] @ rk[group * n:(group + 1) * n, :, :L].transpose(-1, -2)
            if paged:
                pages = q[:, :, 0].transpose(0, 1) @ self.pk[i][0, :, lo:hi].transpose(-1, -2)
                score = torch.cat((pages.transpose(0, 1)[:, :, None], score), -1)
            w = score.float().masked_fill_(blind, float("-inf")).softmax(-1).to(self.dtype)
            out = torch.zeros(G, H, 1, d, device=dev, dtype=self.dtype)
            if paged:
                out += (w[:, :, 0, :hi - lo].transpose(0, 1) @ self.pv[i][0, :, lo:hi]).transpose(0, 1)[:, :, None]
            for bank, first, n, L, on, at in plan:
                out[first:first + n] += w[first:first + n, :, :, hi - lo:hi - lo + L] @ self.rv[bank][i][group * n:(group + 1) * n, :, :L]
            return out

        return self.run(h, pos, attend)


def keep_what_is_read(tower, layers):
    """The image encoder hands back every layer's output, about 1 GB a page. Only two are read, so keep only those."""

    def forward(patches, grid=None):
        x = tower.patch_embedding(patches)
        x = x + tower._positions(grid or tower.config.grid_size)[None].to(x.dtype)
        kept = [None] * len(tower.layers)
        for i, layer in enumerate(tower.layers):
            x = layer(x)
            if i in layers:
                kept[i] = x
        return kept

    tower.forward = forward


def load(path, first, share, device, dtype, kind=None):
    """This half's layers, and for the first half also what comes before them."""
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(path, trust_remote_code=True, torch_dtype=dtype, attn_implementation="sdpa").eval()
    text = model.model.language_model
    cut = round(len(text.layers) * share)
    half = (kind or Half)(text, *((0, cut) if first else (cut, len(text.layers))), device, dtype)
    if first:
        text.embed_tokens.to(device), model.model.vision_tower.to(device), model.model.adapter.to(device)
        keep_what_is_read(model.model.vision_tower, set(model.model.vision_layer_ids))
    else:
        half.norm, half.head = text.norm.to(device), model.lm_head.to(device)
    text.layers = torch.nn.ModuleList()  # the other half's layers are not needed here
    return half, model if first else None


def free(device):
    return torch.cuda.mem_get_info(device)[0] if str(device).startswith("cuda") else 0


def peak(device):
    return f"{torch.cuda.max_memory_allocated(device) / 2**30:.1f} GB" if str(device).startswith("cuda") else "-"


def used(device):
    if not str(device).startswith("cuda"):
        return ""
    total = torch.cuda.mem_get_info(device)[1]
    return f"{(total - free(device)) / 2**30:.1f}/{total / 2**30:.1f} GB"


def pick(half, h):
    """The next word for each row. The eight best in float16 are compared again in float32, where near ties do not collapse."""
    best = half.head(h).topk(8, -1).indices
    exact = (h.float()[:, None] * half.head.weight[best].float()).sum(-1)
    return best.gather(1, exact.argmax(-1, keepdim=True))[:, 0].tolist()


def layout(words, long, short):
    """How to share out room for `words`: (words of pages, rows of each bank in a group)."""
    # Measured: with a third of the room for pages, two rows in three stood empty while reads waited for a page.
    arena = int(words * 0.55)
    n, m = 1, 1
    while True:
        add = (1, 0) if m >= n else (0, 1)
        if 2 * ((n + add[0]) * long + (m + add[1]) * short) > words - arena:
            break
        n, m = n + add[0], m + add[1]
    return words - 2 * (n * long + m * short), [n, m]


def second_half(wire, half, say=lambda s: print(s, flush=True)):
    """Do as told until the first half hangs up."""
    wire.send({"free": free(half.device), "word": half.word_bytes()})
    plan, _ = wire.recv()
    half.room(plan["arena"], plan["count"], plan["length"])
    start = last = time.monotonic()
    busy, n = 0.0, collections.Counter()
    with torch.inference_mode():
        while True:
            head, h = wire.recv(half.dtype)
            if head["do"] == "stop":
                say(f"[second half] finished: {n['words']} words picked, busy {busy:.0f} s of {time.monotonic() - start:.0f} s")
                return
            t = time.monotonic()
            if head["do"] == "page":
                half.fill_page(h, head["off"], torch.tensor(head["seen"]))
                n["pages"] += 1
            else:
                if head["do"] == "row":
                    h = half.fill_row(h, head["row"], head["off"], head["before"])
                else:
                    h = half.step(h, head["group"], head["rows"])
                    n["steps"] += 1
                words = pick(half, half.norm(h[:, -1]))
                n["words"] += 1 if head["do"] == "row" else sum(r[2] >= 0 for r in head["rows"])
                wire.send({"next": words})
            busy += time.monotonic() - t
            now = time.monotonic()
            if now - last > 15:
                say(f"[second half] {time.strftime('%H:%M:%S')} {n['words']} words, {n['steps']} steps, {n['pages']} pages |"
                    f" busy {100 * busy / (now - start):.0f}% of the time | card {used(half.device)}, peak {peak(half.device)}")
                last = now


class Pair:
    """The first half: takes reads from many questions at once and keeps both cards full."""

    def __init__(self, wire, half, model, path, long=960, short=384, workers=6, reserve=1200 << 20):
        from transformers import AutoProcessor, AutoTokenizer

        self.wire, self.half, self.model, self.device = wire, half, model, half.device
        self.proc = AutoProcessor.from_pretrained(path, trust_remote_code=True)
        self.tok = self.proc.tokenizer
        self.speller = AutoTokenizer.from_pretrained(path)  # for the engine thread, while other threads use the processor's
        ends = json.loads((Path(path) / "generation_config.json").read_text())["eos_token_id"]
        self.ends = set(ends if isinstance(ends, list) else [ends])
        other = wire.recv()[0]
        if str(self.device).startswith("cuda"):
            spare = min(free(self.device) - reserve, other["free"] - reserve // 2)
            words = int(spare // (1.02 * max(half.word_bytes(), other["word"])))
            arena, count = layout(words, long, short)
        else:  # tests
            arena, count = 1500, [2, 2]
        half.room(arena, count, [long, short])
        wire.send(dict(arena=arena, count=count, length=[long, short]))
        self.G = sum(count)
        self.arena, self.length, self.rows, self.pages = arena, [long, short], [None] * (2 * self.G), {}
        self.pool, self.loop = ThreadPoolExecutor(workers), asyncio.new_event_loop()
        self.ready, self.waiting, self.prepared = queue.SimpleQueue(), [], collections.OrderedDict()
        self.guard, self.one_processor, self.dead, self.stop = threading.Lock(), threading.Lock(), None, False
        self.n, self.spent = collections.Counter(), collections.Counter()
        self.replies, self.flying = collections.deque(), [False, False]
        self.thread = threading.Thread(target=self.work, daemon=True)
        self.thread.start()

    def room(self):
        n, m = self.half.count
        return (f"room for {self.arena} words of pages and {2 * (n + m)} reads at once"
                f" ({2 * n} of up to {self.length[0]} words, {2 * m} of up to {self.length[1]})")

    # ---- preparing a read, on several threads

    def page(self, images):
        """What the model needs for the pictures, made once per set of pictures. The key is their content."""
        key = hashlib.sha256()
        for im in images:
            key.update(f"{im.mode}{im.size}".encode())
            key.update(im.tobytes())
        key = key.hexdigest()
        with self.guard:
            made = self.prepared.get(key)
            mine = made is None
            if mine:
                made = self.prepared[key] = _Later()
                while len(self.prepared) > 48:
                    self.prepared.popitem(last=False)
            else:
                self.prepared.move_to_end(key)
        if mine:
            try:
                chat = self.chat(images, "")
                head = chat[: chat.rindex(END) + len(END)]
                with self.one_processor:
                    t = time.monotonic()
                    x = self.proc(text=head, images=list(images), return_tensors="pt")
                    self.spent["images"] += time.monotonic() - t
                made.set((x, x["token_type_ids"][0]))
            except BaseException as e:
                made.set(e)
                raise
        got = made.get()
        if isinstance(got, BaseException):
            raise got
        return key, got

    def chat(self, images, prompt):
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": prompt}]
        return self.tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)

    def prepare(self, read):
        chat = self.chat(read["images"], read["prompt"])
        if read["images"]:
            read["key"], read["page"] = self.page(read["images"])
            read["before"] = len(read["page"][1])
            if read["before"] > self.arena:
                raise ValueError(f"the page takes {read['before']} words, more than the {self.arena} there is room for")
            tail = chat[chat.rindex(END) + len(END):]
            with self.one_processor:
                read["words"] = self.tok(tail, add_special_tokens=False)["input_ids"]
        else:
            read["key"], read["page"], read["before"] = None, None, 0
            with self.one_processor:  # the processor puts a start word in front, which the tokenizer alone would not
                read["words"] = self.proc(text=chat)["input_ids"][0]
        longest = max(self.length)
        if len(read["words"]) + read["limit"] > longest:
            read["limit"] = longest - len(read["words"])
            if read["limit"] < 16:
                raise ValueError(f"the question takes {len(read['words'])} words, more than there is room for")
            print(f"[engine] warning: a long question, its reply is limited to {read['limit']} words", flush=True)
        read["images"] = None
        return read

    async def one(self, images, prompt, limit):
        if self.dead:
            raise RuntimeError(self.dead)
        read = dict(images=list(images), prompt=prompt, limit=limit, out=[], done=asyncio.get_running_loop().create_future())
        read = await asyncio.get_running_loop().run_in_executor(self.pool, self.prepare, read)
        read["asked"] = time.monotonic()
        self.ready.put(read)
        return await read["done"]

    # ---- the work itself, on one thread

    def timed(self, what, since):
        now = time.monotonic()
        self.spent[what] += now - since
        return now

    def embed(self, x):
        m = self.model.model
        on = lambda k: x[k].to(self.device, self.half.dtype if torch.is_floating_point(x[k]) else None)
        ids = on("input_ids")
        patches, pooling = m._group_images(ids, on("pixel_values"), on("image_token_pooling"), on("image_grids"), on("image_num_crops"))
        return m.build_inputs_embeds(ids, patches, pooling)[0]

    def words(self, ids):
        return self.model.model.language_model.embed_tokens(torch.tensor(ids, device=self.device))

    def alloc(self, n):
        """Where n words of a page can go, forgetting pages nobody is reading, oldest first. None when they cannot yet."""
        while True:
            at = 0
            for off, size in sorted((p["off"], p["n"]) for p in self.pages.values()):
                if off - at >= n:
                    return at
                at = off + size
            if self.arena - at >= n:
                return at
            idle = [k for k, p in self.pages.items() if not p["users"]]
            if not idle:
                return None
            wanted = {w["key"] for w in self.waiting}
            del self.pages[min(idle, key=lambda k: (k in wanted, self.pages[k]["used"]))]

    def place(self, read):
        """Give a read a row, reading its page first if it is not held. False when there is no room yet: "row" or "page"."""
        need = len(read["words"]) + read["limit"]
        free_rows = [r for r in range(2 * self.G) if self.rows[r] is None and self.length[self.half.where(r)[1]] >= need]
        if not free_rows:
            return "row"
        busy = [sum(x is not None for x in self.rows[g * self.G:(g + 1) * self.G]) for g in (0, 1)]
        row = min(free_rows, key=lambda r: (self.length[self.half.where(r)[1]], busy[self.half.where(r)[0]]))
        off, before = 0, read["before"]
        if read["key"]:
            page = self.pages.get(read["key"])
            if page is None:
                off = self.alloc(before)
                if off is None:
                    return "page"
                x, seen = read["page"]
                page = self.pages[read["key"]] = dict(off=off, n=before, users=0, used=0)
                t = time.monotonic()
                with torch.inference_mode():
                    h = self.embed(x)
                if str(self.device).startswith("cuda"):
                    torch.cuda.synchronize()
                t = self.timed("eyes", t)
                h = self.half.fill_page(h, off, seen)
                self.wire.send(dict(do="page", off=off, seen=seen.tolist()), h)
                self.timed("pages", t)
                self.n["pages"] += 1
                self.n["page words"] += before
            else:
                self.n["shared"] += 1
            off = page["off"]
            page["users"] += 1
            page["used"] = time.monotonic()
        t = time.monotonic()
        read |= dict(off=off, held=len(read["words"]), began=t)
        self.rows[row] = read
        with torch.inference_mode():
            h = self.words([read["words"]])
        h = self.half.fill_row(h, row, off, before)
        self.wire.send(dict(do="row", row=row, off=off, before=before), h)
        self.timed("row starts", t)
        self.replies.append((None, {row: read}))
        return None

    def admit(self):
        """Place what can be placed. A page that has waited long stops younger pages from taking room ahead of it."""
        left, hold = [], False
        for read in self.waiting:
            new = read["key"] and read["key"] not in self.pages
            why = "page" if hold and new else self.place(read)
            if why:
                left.append(read)
                hold = hold or (why == "page" and time.monotonic() - read["asked"] > 10)
        self.waiting = left

    def send_step(self, group):
        ids = range(group * self.G, (group + 1) * self.G)
        on = {r: self.rows[r] for r in ids if self.rows[r] and self.rows[r]["out"]}
        if not on:
            return
        t = time.monotonic()
        rows = [(on[r]["off"], on[r]["before"], on[r]["held"]) if r in on else (0, 0, -1) for r in ids]
        with torch.inference_mode():
            h = self.words([[on[r]["out"][-1] if r in on else 0] for r in ids])
        h = self.half.step(h, group, rows)
        self.wire.send(dict(do="step", group=group, rows=rows), h)
        for r in on:
            on[r]["held"] += 1
        self.timed("steps", t)
        self.flying[group] = True
        self.n["steps"] += 1
        self.n["step rows"] += len(on)
        self.replies.append((group, on))

    def take_reply(self):
        """One answer from the second half. True when it was a step's."""
        group, rows = self.replies.popleft()
        t = time.monotonic()
        words = self.wire.recv()[0]["next"]
        self.timed("waiting for the second half", t)
        if group is not None:
            self.flying[group] = False
        for r, read in rows.items():
            w = words[0] if group is None else words[r - group * self.G]
            self.n["words"] += 1
            read["out"].append(w)
            if w in self.ends or len(read["out"]) >= read["limit"]:
                self.finish(r, read)
        return group is not None

    def finish(self, r, read):
        self.rows[r] = None
        if read["key"]:
            self.pages[read["key"]]["users"] -= 1
        self.n["reads"] += 1
        raw = self.speller.decode(read["out"], skip_special_tokens=True).strip()
        made = dict(raw=raw, prompt_tokens=read["before"] + len(read["words"]), output_tokens=len(read["out"]))
        done = read["done"]
        done.get_loop().call_soon_threadsafe(lambda: done.done() or done.set_result(made))

    def work(self):
        self.start = self.last = time.monotonic()
        self.was, self.spent_was = collections.Counter(), collections.Counter()
        try:
            while not self.stop:
                idle = not self.replies and not self.waiting
                try:
                    while True:
                        self.waiting.append(self.ready.get(timeout=0.2) if idle else self.ready.get_nowait())
                        idle = False
                except queue.Empty:
                    pass
                self.admit()
                for group in (0, 1):
                    if not self.flying[group]:
                        self.send_step(group)
                while self.replies and not self.take_reply():
                    pass
                if time.monotonic() - self.last > 12:
                    self.say()
            self.wire.send({"do": "stop"})
        except BaseException as e:
            self.dead = f"the engine stopped: {type(e).__name__} {e}"
            print(f"[engine] ERROR {self.dead}", flush=True)
            traceback.print_exc()
            os._exit(3)  # nothing half done may look finished; every finished question is already on disk

    def say(self):
        now = time.monotonic()
        d = {k: self.n[k] - self.was[k] for k in self.n}
        d, s = collections.Counter(d), now - self.last
        split = " ".join(f"{k} {100 * (self.spent[k] - self.spent_was[k]) / s:.0f}%" for k in ("eyes", "pages", "row starts", "steps", "waiting for the second half"))
        print(f"[engine] {time.strftime('%H:%M:%S')} {d['words'] / s:.0f} words/s | {d['step rows'] / max(d['steps'], 1):.1f} rows a step of {self.G}"
              f" | {len(self.waiting)} waiting for room | {d['pages']} pages read, {d['shared']} reads shared one | {split}"
              f" | preparing pictures {100 * (self.spent['images'] - self.spent_was['images']) / s:.0f}% | {d['reads']} reads | card {used(self.device)}, peak {peak(self.device)}", flush=True)
        self.was, self.spent_was, self.last = self.n.copy(), self.spent.copy(), now

    def close(self):
        self.stop = True
        self.thread.join(60)
        n, s = self.n, time.monotonic() - self.start
        print(f"[engine] total: {n['reads']} reads, {n['words']} words in {s:.0f} s ({n['words'] / s:.0f} words/s),"
              f" {n['pages']} pages read, {n['shared']} reads shared one, {n['step rows'] / max(n['steps'], 1):.1f} rows a step | "
              + " ".join(f"{k} {v:.0f}s" for k, v in self.spent.items()), flush=True)
        self.loop.close()


class _Later:
    """A value one thread makes and others wait for."""

    def __init__(self):
        self.event = threading.Event()

    def set(self, value):
        self.value = value
        self.event.set()

    def get(self):
        self.event.wait()
        return self.value


def facts(device):
    """Where this is running and with what."""
    import transformers

    cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    card = f"{torch.cuda.get_device_name(device)}, {free(device) / 2**30:.1f} GB free" if str(device).startswith("cuda") else "no card"
    return (f"node {socket.gethostname()} | job {os.environ.get('SLURM_JOB_ID', '-')} | {card} | {cpus} processors |"
            f" torch {torch.__version__} | transformers {transformers.__version__}")


def connect(path, folder, device="cuda:0", dtype=torch.float16, share=15 / 32, long=960):
    """The first half gets a Pair to ask. The second half works until the first is finished, then this returns None."""
    say = lambda s: print(s, flush=True)
    say(facts(device))
    first, wire = meet(Path(folder), say)
    t = time.monotonic()
    half, model = load(path, first, share, device, dtype)
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    say(f"{'first' if first else 'second'} half: {len(half.layers)} layers, loaded in {time.monotonic() - t:.0f} s, card {used(device)}")
    if not first:
        second_half(wire, half, say)
        return None
    pair = Pair(wire, half, model, path, long=long)
    say(pair.room())
    return pair
