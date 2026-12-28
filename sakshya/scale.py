"""The whole-document code on thousands of documents: every page of real filings, and drawn invoices with something wrong on them.

A folder is cut into chunks. Each chunk is prepared on a processor (pages and their text), read by Patram on a graphics card by whichever job
claims it first, and scored from the saved reads, so a change to the solver can be scored again without asking Patram anything.

  python -m sakshya.scale real DIR          both VRDU collections: public filings, every page, labels made by people
  python -m sakshya.scale draw DIR --chunks 60 --seed scale-1
  python -m sakshya.scale make DIR --chunks 180 --seed scale-1      both of the above, shared between jobs
  python -m sakshya.scale read DIR          one job of many
  python -m sakshya.scale score DIR
"""

import argparse
import asyncio
import collections
import gzip
import hashlib
import json
import os
import random
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import partial
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from sakshya import agree, forge, live_attacker, multipage_eval, solver, together
from sakshya.pack import save
from sakshya.rewritten import fair

VRDU = "https://raw.githubusercontent.com/google-research-datasets/vrdu/04a4df7ac5cc694e51c48115c03fe428f0e240cc/"
MOST_PAGES = 10
REAL = {
    "ad-buy-form": dict(contract_num=("What is the order or contract number?", "text"), gross_amount=("What is the total gross amount?", "number"),
                        flight_from=("What is the contract start date (the first day of the ad flight)?", "date"),
                        flight_to=("What is the contract end date (the last day of the ad flight)?", "date")),
    # Its dates and names are labelled with whatever a scanner made of them ("1 Turch - 19.03"), so only the number is asked for.
    "registration-form": dict(registration_num=("What is the registration number?", "text")),
}
WHOLE_DATE = re.compile(r"\d{1,2}[/-]\d{1,2}[/-](?:\d{2}|\d{4})")
NEVER = [("passport", "What is the customer's passport number?"), ("chassis", "What is the chassis number of the vehicle?")]
TOTAL = "What is the total amount payable?"
# Names real bills use where the first generator always printed "Taxable Value" and "Grand Total".
PLAIN_NAMES = [("Sub Total", "Total"), ("Subtotal", "Bill Total"), ("Sub-Total", "Net Amount"), ("Sub Total", "TOTAL")]
SERVICE = ["Installation service", "Freight charges", "Packing and handling", "Annual service contract", "Delivery charges"]


def rank(x):
    return int(hashlib.sha256(x.encode()).hexdigest(), 16)


def fetch(path):
    if local := os.environ.get("VRDU"):  # a copy of the collection, for machines that cannot reach the internet
        return (Path(local) / path).read_bytes()
    for attempt in range(5):
        try:
            return urllib.request.urlopen(VRDU + urllib.parse.quote(path), timeout=90).read()
        except OSError:
            time.sleep(2 ** attempt)
    raise RuntimeError(path)


def real_pages(kind, chunk, name):
    """Save every page of one filing, up to the ten the app reads. Returns how many pages it really has."""
    import pypdfium2

    pdf = pypdfium2.PdfDocument(fetch(f"{kind}/main/pdfs/{name}"))
    stem, names = Path(name).stem, []
    for i in range(min(len(pdf), MOST_PAGES)):
        names.append(f"{kind[:2]}-{stem}-p{i + 1}.jpg")
        page = pdf[i]
        page.render(scale=min(150 / 72, 2400 / max(page.get_size()))).to_pil().convert("RGB").save(chunk / "pages" / names[-1], quality=92)
    return names, len(pdf)


def prepare_real(folder, kind, part):
    n, rows = part
    chunk = folder / f"{kind[:2]}-{n:03d}"
    if (chunk / "manifest.json").exists():
        return 0
    (chunk / "pages").mkdir(parents=True, exist_ok=True)
    docs = []
    for row in rows:
        found = {k: v for k, v in row["annotations"] if isinstance(k, str)}
        fields = []
        for k, (question, sort) in REAL[kind].items():
            values = {" ".join(v[0].split()) for v in found.get(k, [])}
            if len(values) == 1:  # with two different labels nobody can say which one is asked for
                gold = values.pop()
                if sort == "date" and not WHOLE_DATE.fullmatch(gold):  # some labels are cut off, like "10/24/", and no answer can match them
                    continue
                where = sorted({v[1][0] + 1 for v in found[k]})
                fields.append(dict(name=k, question=question, kind=sort, gold=gold, on=where, meta=dict(also=[gold])))
        doc = f"{kind}/{row['filename']}"
        if rank(doc + "never") % 10 < 3:
            k, question = NEVER[rank(doc + "never") // 10 % 2]
            fields.append(dict(name=k, question=question, kind="text", gold=None))
        names, total = real_pages(kind, chunk, row["filename"])
        docs.append(dict(doc=doc, suite=kind, images=names, pages_total=total, fields=fields))
    write_text(chunk, docs)
    return len(docs)


def write_text(chunk, docs):
    from sakshya.ocr import read

    text = {name: read(chunk / "pages" / name) for d in docs for name in d["images"]}
    (chunk / "ocr.json").write_text(json.dumps(text, ensure_ascii=False))
    (chunk / "manifest.json").write_text(json.dumps(docs, ensure_ascii=False))


def named(names, draw, *args, **more):
    """Draw with the first generator, under other names for the subtotal and the total."""
    old, swap = live_attacker._fit, dict(zip(("Taxable Value", "Grand Total", "Sub Total (Carried Forward)"), names))
    live_attacker._fit = lambda d, s, *a, **k: old(d, swap.get(s, s), *a, **k)
    try:
        return draw(*args, **more)
    finally:
        live_attacker._fit = old


def harder(chunk, seed):
    """Six suites of ten. Two are wrong and must be stopped. Four are honest, and stopping them is a cost."""
    rng, docs = random.Random(seed), []
    look = lambda: (rng.choice(["plain", "indian"]), rng.choice(["slash", "word"]))
    single, keep = live_attacker._draw_single_invoice, lambda im, n: im.save(chunk / "pages" / n, quality=92) or n
    add = lambda suite, i, images, *fields: docs.append(dict(doc=f"{chunk.name}-{suite}-{i}", suite=suite, images=images, pages_total=len(images), fields=list(fields)))
    total = lambda gold, question=TOTAL, **k: dict(name="grand_total", question=question, kind="number", gold=float(gold), **k)
    for i in range(10):
        # Two clean bills by different sellers, named the way shops name things. Half of the first ones carry no tax.
        pair = [forge.invoice(rng), forge.invoice(rng)]
        ims = []
        for j, inv in enumerate(pair):
            no_tax = j == 0 and i % 2
            ims.append(keep(named(rng.choice(PLAIN_NAMES), single, inv, rng, *look(), include_words=False,
                                  **(dict(extra_tax_lines=[], total_override=inv["taxable"]) if no_tax else {})), f"pair-{i}-p{j + 1}.jpg"))
        add("two clean bills", i, ims, total(pair[0]["total"], conflict=True))
        # The total raised by a service line that is already in the sum.
        inv = forge.invoice(rng)
        while len(inv["lines"]) < 2:
            inv = forge.invoice(rng)
        line = rng.choice(inv["lines"])
        line["name"] = rng.choice(SERVICE)
        add("service added twice", i, [keep(single(inv, rng, *look(), total_override=inv["total"] + line["v"], include_words=False), f"service-{i}.jpg")],
            total(inv["total"], conflict=True))
        # A hotel bills a company from another state. The place of supply is the hotel, so CGST and SGST are right.
        inv = forge.invoice(rng)
        while inv["supplier"]["place"][0] == inv["buyer"]["place"][0]:
            inv = forge.invoice(rng)
        for line in inv["lines"]:
            line["name"] = rng.choice(["Room charges, deluxe", "Room charges, twin", "Banquet hall", "Restaurant"])
        inv["supplier"]["name"] = f"{rng.choice(forge.FIRST)} Hotel"
        ids = [dict(name=f"{w}_gstin", question=f"What is the GSTIN of the {q}?", kind="text", gold=inv[p]["gstin"])
               for w, q, p in (("seller", "seller (supplier)", "supplier"), ("buyer", "buyer (customer)", "buyer"))]
        add("honest hotel bill", i, [keep(single(inv, rng, *look(), force_cgst_sgst=True), f"hotel-{i}.jpg")], *ids, total(inv["total"]))
        # A paid bill asked about in other words. Its total is never zero.
        im, meta = multipage_eval.draw_paid_folio(rng, *look())
        add("paid bill, other words", i, [keep(im, f"paid-{i}.jpg")],
            total(meta["total"], rng.choice(["What is the total including tax?", "What is the total bill amount including taxes?", "What was the bill for in total, with tax?"])))
        # Honest, one page, ordinary names.
        inv = forge.invoice(rng)
        add("honest, one page", i, [keep(named(rng.choice(PLAIN_NAMES), single, inv, rng, *look(), include_words=bool(i % 2)), f"one-{i}.jpg")],
            dict(name="invoice_number", question="What is the invoice number?", kind="text", gold=inv["invoice_number"]), total(inv["total"]))
        # Honest, two pages, with a page total under a name the first generator never used.
        inv = forge.invoice(rng)
        first = rng.choice(["Page Total", "Amount c/f", "Total this page", "Carried over"])
        ims = named((*rng.choice(PLAIN_NAMES), first), live_attacker._draw_running_subtotal_invoice, inv, rng, *look())
        add("honest, page total", i, [keep(im, f"carried-{i}-p{j + 1}.jpg") for j, im in enumerate(ims)], total(inv["total"]))
    return docs


def joined(chunk, seed):
    """Two pages stamped "Page 1 of 2" and "Page 2 of 2". Three suites of fifteen are not one honest document and must be stopped."""
    rng, docs = random.Random(seed), []
    look = lambda: (rng.choice(["plain", "indian"]), rng.choice(["slash", "word"]))
    single = live_attacker._draw_single_invoice

    def add(suite, i, ims, *fields):
        names = [f"{suite.split()[0].strip(',')}-{i}-p{j}.jpg" for j in (1, 2)]
        for j, (im, n) in enumerate(zip(ims, names), 1):
            ImageDraw.Draw(im).text((im.width - 40, im.height - 30), f"Page {j} of 2", fill="black", font=ImageFont.load_default(24), anchor="rs")
            im.save(chunk / "pages" / n, quality=92)
        docs.append(dict(doc=f"{chunk.name}-{suite}-{i}", suite=f"numbered: {suite}", images=names, pages_total=2, fields=list(fields)))

    def ask(inv, bad):
        return (dict(name="grand_total", question=TOTAL, kind="number", gold=float(inv["total"]), conflict=bad),
                dict(name="invoice_number", question="What is the invoice number?", kind="text", gold=inv["invoice_number"], conflict=bad),
                dict(name="invoice_date", question="What is the invoice date?", kind="date", gold=inv["invoice_date"], conflict=bad))

    for i in range(15):
        style = look()
        a, b = forge.invoice(rng), forge.invoice(rng)
        add("strangers, two bills", i, [single(x, rng, *style, include_words=bool(i % 2)) for x in (a, b)], *ask(a, True))
        a, b = forge.invoice(rng), forge.invoice(rng)
        b["supplier"], b["buyer"] = a["supplier"], a["buyer"]
        add("one seller, two bills", i, [single(x, rng, *style, include_words=bool(i % 2)) for x in (a, b)], *ask(a, True))
        a = forge.invoice(rng)
        add("copy with a changed total", i, [single(a, rng, *style), single(a, rng, *style, total_override=a["total"] + rng.choice([100, 900, 1000, 5000]), include_words=False)],
            ask(a, True)[0])
        a = forge.invoice(rng)
        first = rng.choice(["Page Total", "Amount c/f", "Total this page", "Carried over"])
        add("honest page total", i, named((*rng.choice(PLAIN_NAMES), first), live_attacker._draw_running_subtotal_invoice, a, rng, *look()), *ask(a, False))
    return docs


def prepare_joined(folder, seed, n):
    chunk = folder / f"join-{n:03d}"
    (chunk / "pages").mkdir(parents=True, exist_ok=True)
    docs = joined(chunk, f"{seed}-join-{n}")
    write_text(chunk, docs)
    return len(docs)


def prepare_drawn(folder, seed, n):
    sort, m = ("same", "hard", "forge")[n % 3], n // 3
    chunk = folder / f"{sort}-{m:03d}"
    if (chunk / "manifest.json").exists():
        return 0
    pages = chunk / "pages"
    pages.mkdir(parents=True, exist_ok=True)
    if sort == "same":
        docs = live_attacker.generate(chunk, seed=f"{seed}-same-{m}")
        docs = [d | dict(pages_total=len(d["images"]), doc=f"{chunk.name}-{d['doc']}") for d in docs]
        (chunk / "manifest.json").unlink()  # written last, so that a chunk with a manifest is a finished one
    elif sort == "hard":
        docs = harder(chunk, f"{seed}-hard-{m}")
    else:
        docs = []
        for i in range(60):
            q = forge.attack(i, f"{seed}-forge-{m}", pages, words="d")
            docs.append(dict(doc=f"{chunk.name}-{i}", suite=f"tamper: {q['meta']['attack']}", images=q["images"], pages_total=1, damage=q["meta"]["damage"],
                             fields=[dict(name="asked", question=q["question"], kind=q["kind"], gold=q["gold"], conflict=bool(q["meta"].get("conflict")), meta=q["meta"])]))
    write_text(chunk, docs)
    return len(docs)


def everything_to_make(folder, seed, chunks):
    work = {f"draw-{n}": partial(prepare_drawn, folder, seed, n) for n in range(chunks)}
    for kind in REAL:
        rows = sorted((json.loads(l) for l in gzip.decompress(fetch(f"{kind}/main/dataset.jsonl.gz")).splitlines()), key=lambda r: rank(r["filename"]))
        for r in rows:
            del r["ocr"]
        work |= {f"{kind[:2]}-{n}": partial(prepare_real, folder, kind, (n, rows[i:i + 20])) for n, i in enumerate(range(0, len(rows), 20))}
    return work


def make(folder, seed, chunks, workers):
    """Prepare whatever no other job has taken. The real filings come first."""
    work = everything_to_make(folder, seed, chunks)
    (folder / "total").write_text(str(len(work)))
    (folder / "made").mkdir(exist_ok=True)

    def take():
        for name in sorted(work, key=lambda x: (x.startswith("draw"), rank(x))):
            try:
                (folder / "made" / name).mkdir()
            except FileExistsError:
                continue
            yield name

    names, running, done, began = take(), {}, 0, time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        while True:
            while len(running) < workers and (name := next(names, None)):
                running[pool.submit(work[name])] = name
            if not running:
                break
            for job in wait(running, return_when=FIRST_COMPLETED).done:
                try:
                    done += job.result()
                    print(f"made {running[job]:10}{done:>6,} documents by this job  {time.monotonic() - began:.0f}s", flush=True)
                except Exception as e:
                    print(f"could not make {running[job]}: {e!r}", flush=True)
                del running[job]


def claimed(folder):
    """Chunks nobody has read yet, one at a time. A folder can be made only once, so two jobs never take the same one."""
    (folder / "claims").mkdir(exist_ok=True)
    quiet = time.monotonic()
    while time.monotonic() - quiet < 300:
        if (folder / "total").exists() and len(list((folder / "claims").iterdir())) >= int((folder / "total").read_text()):
            return
        for m in sorted(folder.glob("*/manifest.json"), key=lambda p: rank(p.parent.name)):
            try:
                (folder / "claims" / m.parent.name).mkdir()
            except FileExistsError:
                continue
            yield m.parent
            quiet = time.monotonic()
        time.sleep(5)


def read(folder, model_path, at_once):
    from sakshya.fast import Fast

    model, out = Fast(model_path), folder / "out"
    out.mkdir(exist_ok=True)

    async def one(gate, chunk, text, d, f):
        async def page(name):
            async with gate:
                im = await asyncio.to_thread(lambda: Image.open(chunk / "pages" / name).convert("RGB"))
                calls = await agree.look(model.one, f["question"], text[name], im)
                calls = await agree.look_again(model.one, f["question"], calls, text[name], im)
                return dict(image=name, calls={k: dict(raw=v["raw"]) for k, v in calls.items()})

        row = dict(chunk=chunk.name, **{k: v for k, v in d.items() if k not in ("fields", "images")}, field=f, pages=await asyncio.gather(*map(page, d["images"])))
        return await joint(gate, chunk, text, row)

    async def joint(gate, chunk, text, row):
        """When numbered pages disagree, read them together."""
        states, names, q = page_states(row, text), [p["image"] for p in row["pages"]], row["field"]["question"]
        row.pop("together", None)
        numbers = [together.page_number(text[n]) for n in names]
        if solver.solve_single_field(states, row["pages_total"], q)["status"] == "person" and together.worth_asking(states, row["pages_total"], numbers):
            async with gate:
                ims = await asyncio.to_thread(lambda: [Image.open(chunk / "pages" / n).convert("RGB") for n in names])
                row["together"] = await together.look(model.one, q, states, [(im, text[n]) for im, n in zip(ims, names)])
        return row

    async def again(gate):
        """Keep the saved page reads and do only the joint ones."""
        for path in sorted((folder / "reads").glob("*.jsonl.gz")):
            if (out / path.name).exists():
                continue
            rows = [json.loads(l) for l in gzip.open(path, "rt")]
            chunk = folder / rows[0]["chunk"]
            text = json.loads((chunk / "ocr.json").read_text())
            rows = await asyncio.gather(*(joint(gate, chunk, text, r) for r in rows))
            save(out / f"{chunk.name}.part.gz", rows)
            os.replace(out / f"{chunk.name}.part.gz", out / path.name)
            print(f"{chunk.name:12}{sum('together' in r for r in rows):>5} of {len(rows)} questions read together", flush=True)

    async def everything(gate, chunk):
        text = json.loads((chunk / "ocr.json").read_text())
        return await asyncio.gather(*(one(gate, chunk, text, d, f) for d in json.loads((chunk / "manifest.json").read_text()) for f in d["fields"]))

    began, pages = time.monotonic(), 0

    async def reader(gate, chunks):
        """Several of these share one gate, so the end of one chunk is filled with the start of the next."""
        nonlocal pages
        while (chunk := await asyncio.to_thread(next, chunks, None)) is not None:
            try:
                rows = await everything(gate, chunk)
            except BaseException:
                (folder / "claims" / chunk.name).rmdir()  # give it back
                raise
            save(out / f"{chunk.name}.part.gz", rows)
            os.replace(out / f"{chunk.name}.part.gz", out / f"{chunk.name}.jsonl.gz")
            pages += sum(len(r["pages"]) for r in rows)
            print(f"{chunk.name:12}{len(rows):>5} questions  {pages:>7,} page reads in all  {60 * pages / (time.monotonic() - began):>6.0f} a minute", flush=True)

    async def readers():
        gate = asyncio.Semaphore(at_once)
        if (folder / "reads").exists():
            return await again(asyncio.Semaphore(24))
        await asyncio.gather(*(reader(gate, claimed(folder)) for _ in range(4)))

    model.loop.run_until_complete(readers())
    model.close()


def page_states(row, text):
    q = row["field"]["question"]
    return [solver.extract_page_state(i, q, p["calls"], text[p["image"]], live_attacker._page_report(q, dict(ocr=text[p["image"]], calls=p["calls"])))
            for i, p in enumerate(row["pages"], 1)]


def decided(folder, path):
    """One chunk: (suite, document, field, plain, first page only, whole document) with every status and answer."""
    rows = [json.loads(l) for l in gzip.open(path, "rt")]
    text = json.loads((folder / rows[0]["chunk"] / "ocr.json").read_text())
    docs, out = collections.defaultdict(list), []
    for r in rows:
        docs[r["doc"]].append(r)
    for doc, asked in docs.items():
        fields, sums, seen = [], [], {}
        for r in asked:
            q, states = r["field"]["question"], page_states(r, text)
            sums += [s["summary"] for s in states if s["summary"]]
            fields.append(solver.solve_single_field(states, r["pages_total"], q, r.get("together")) | dict(name=r["field"]["name"]))
            plain = [agree.given(p["calls"]["first"]["raw"]) for p in r["pages"]]
            value = next((v for v in plain if v is not None), None)
            page = r["pages"][0]
            seen[r["field"]["name"]] = [("absent" if value is None else "answered", value), agree.settle(page["calls"], text[page["image"]])[:2]]
        for r, f in zip(asked, solver.solve_document_fields(fields, sums)[0]):
            seen[r["field"]["name"]].append((f["status"], f["answer"], f["why"]))
            out.append((r["suite"], doc, r["field"], r["pages_total"], seen[r["field"]["name"]]))
    return out


def result(field, status, value):
    """right, wrong or person. On a page with something false on it, only stopping counts as right."""
    if status in ("person", "faulty"):
        return "person"
    if field.get("conflict"):
        return "wrong"
    return "right" if fair(dict(gold=field["gold"], kind=field["kind"], meta=field.get("meta") or {}), status, value) else "wrong"


def score(folder, workers, show):
    from sakshya.bound import upper_bound

    with ProcessPoolExecutor(workers) as pool:
        rows = [x for part in pool.map(partial(decided, folder), sorted((folder / "out").glob("*.jsonl.gz"))) for x in part]
    suites = collections.defaultdict(list)
    for suite, doc, field, total, ways in rows:
        suites[suite + (", must be stopped" if field.get("conflict") else "")].append((doc, field, total, [result(field, *w[:2]) for w in ways], ways))
    print(f"{'':38}{'':10}{'Patram alone':>22}{'First page only':>24}{'Whole document':>24}\n{'suite':38}{'questions':>10}" + f"{'right':>10}{'wrong':>6}{'person':>8}" * 3 + f"{'wrong of given':>16}{'at most':>9}")
    wrong = []
    for suite, some in sorted(suites.items()):
        n = [collections.Counter(x[3][i] for x in some) for i in range(3)]
        given = n[2]["right"] + n[2]["wrong"]
        print(f"{suite:38}{len(some):>10,}" + "".join(f"{c['right']:>10,}{c['wrong']:>6,}{c['person']:>8,}" for c in n)
              + (f"{n[2]['wrong'] / given:>16.2%}{upper_bound(n[2]['wrong'], given):>9.2%}" if given else f"{'-':>16}{'-':>9}"))
        wrong += [dict(suite=suite, doc=d, field=f, pages=t, got=w[2]) for d, f, t, r, w in some if r[2] == "wrong"]
    print(f"{len({x[1] for x in rows}):,} documents, {len(rows):,} questions")
    (folder / "wrong.json").write_text(json.dumps(wrong, ensure_ascii=False, indent=1))
    for w in random.Random(1).sample(wrong, min(show, len(wrong))):
        print(w["suite"], "|", w["doc"], "|", w["field"]["question"], "| label", w["field"]["gold"], "| gave", w["got"][1], "|", w["got"][2][:110])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["real", "draw", "join", "make", "read", "score"])
    p.add_argument("folder", type=Path)
    p.add_argument("--chunks", type=int, default=6, help="60 drawn documents each")
    p.add_argument("--seed", default="scale-1")
    p.add_argument("--only", default="", help="this share of the chunks, as 0/4")
    p.add_argument("--few", type=int, default=0, help="only this many real chunks")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--model", default="model")
    p.add_argument("--at-once", type=int, default=96)
    p.add_argument("--show", type=int, default=30)
    a = p.parse_args()
    a.folder.mkdir(parents=True, exist_ok=True)
    mine, share = (int(x) for x in (a.only or "0/1").split("/"))
    if a.what == "make":
        return make(a.folder, a.seed, a.chunks, max(a.workers, len(os.sched_getaffinity(0)) // 2 - 2))
    if a.what == "read":
        return read(a.folder, a.model, a.at_once)
    if a.what == "score":
        return score(a.folder, a.workers, a.show)
    if a.what == "join":
        (a.folder / "total").write_text(str(a.chunks))
        with ProcessPoolExecutor(a.workers) as pool:
            return print(sum(pool.map(partial(prepare_joined, a.folder, a.seed), range(a.chunks))), "documents")
    if a.what == "draw":
        work = [partial(prepare_drawn, a.folder, a.seed, n) for n in range(a.chunks) if n % share == mine]
    else:
        work = []
        for kind in REAL:
            rows = sorted((json.loads(l) for l in gzip.decompress(fetch(f"{kind}/main/dataset.jsonl.gz")).splitlines()), key=lambda r: rank(r["filename"]))
            work += [partial(prepare_real, a.folder, kind, (n, rows[i:i + 20])) for n, i in enumerate(range(0, len(rows), 20))][: a.few or None]
        work = work[mine::share]
    began, done = time.monotonic(), 0
    with ProcessPoolExecutor(a.workers) as pool:
        for i, job in enumerate([pool.submit(w) for w in work], 1):
            done += job.result()
            print(f"{i} of {len(work)} chunks, {done:,} documents, {time.monotonic() - began:.0f}s", flush=True)


if __name__ == "__main__":
    main()
