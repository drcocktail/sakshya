"""Fresh unseen evaluation for post-exam3 capabilities (`sakshya/document.py`), completely separate from frozen `exam3`:

  1. 20 clean 2-page GST invoices (5 fields each = 100 multi-page extractions): compares page-1-only vs full multi-page reconciliation,
     and measures real 5-field vs 1-field throughput on `swift.py`.
  2. 10 tampered 2-page GST invoices (5 cross-page total conflicts, 5 impossible GSTINs): tests cross-page conflict escalation & `faulty` rejection.
  3. 15 fresh paid-balance folios (`Total Charges` + `Amount Paid` + `Balance Due: 0.00`): tests the opt-in post-exam3 zero-balance guard.

Usage:
  python -m sakshya.multipage_eval --generate DIR                       # draw all 45 synthetic docs (75 pages) + manifest
  python -m sakshya.multipage_eval --run DIR --out OUT.jsonl.gz --pair MEET --model model   # run OCR + Patram (2x V100 swift.py)
  python -m sakshya.multipage_eval --score OUT.jsonl.gz                 # reproduce all tables on CPU
"""

import argparse
import asyncio
import gzip
import json
import random
import time
from decimal import Decimal
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from sakshya import agree, document, forge, real
from sakshya.damage import DAMAGE
from sakshya.pack import save
from sakshya.proofs import ALPHABET
from sakshya.rewritten import fair

SEED = "multipage-v1"
CLEAN_N = 20
CONFLICT_N = 5
BAD_GSTIN_N = 5
FOLIO_N = 15

FOLIO_ITEMS = [
    "Deluxe Room (3 Nights)", "Airport Pickup Transfer", "Conference Hall Rental", "Restaurant & Room Service",
    "Laundry & Pressing", "Equipment Lease (2 Days)", "Express Courier Dispatch", "High-Speed Business Wi-Fi",
]


def _pick_font(rng, size):
    fonts = sorted(p for p in forge.OPEN_FONTS.glob("*.ttf") if p.stem in ("IBMPlexSans", "IBMPlexMono", "Lora", "PT_Serif", "Poppins", "Hind", "EBGaramond"))
    path = str(rng.choice(fonts or sorted(forge.OPEN_FONTS.glob("*.ttf"))))
    return ImageFont.truetype(path, size), ImageFont.truetype(path, int(size * 1.65))


def _fit(d, s, x, y, width, font, ink, right=False):
    while d.textlength(s, font=font) > width and font.size > 13:
        font = font.font_variant(size=font.size - 1)
    d.text((x + width - d.textlength(s, font=font) if right else x, y), s, fill=ink, font=font)


def _break_gstin(code, rng):
    i = rng.choice([2, 3, 4, 7, 8, 9, 10])
    alt = rng.choice([c for c in ("0123456789" if code[i].isdigit() else "ABCDEFGHIJKLMNOPQRSTUVWXYZ") if c != code[i]])
    bad = code[:i] + alt + code[i + 1:]
    return bad if agree.broken(bad) else code[:-1] + ALPHABET[(ALPHABET.index(code[-1]) + 1) % 36]


def draw_two_page_invoice(inv, rng, style, ds, extra_p1_total=None, bad_seller_gstin=None):
    """Draw a realistic 2-page GST invoice: Page 1 has header/GSTINs/invoice details + first items; Page 2 has remaining items + tax summary + grand total."""
    W, L, R = 1240, 70, 1170
    size = rng.randint(21, 24)
    f, big = _pick_font(rng, size)
    bg = rng.choice(["white", (252, 250, 244), (246, 249, 252)])
    ink = rng.choice([(20, 20, 20), (25, 30, 75), (45, 45, 45)])
    step = int(size * 1.55)
    money = lambda x: forge.group(x, style)
    seller_gst = bad_seller_gstin or inv["supplier"]["gstin"]

    # Ensure at least 4 line items so both pages look full
    lines = list(inv["lines"])
    while len(lines) < 5:
        g = rng.choice(forge.GOODS)
        q = rng.randint(2, 15)
        r = Decimal(rng.randint(150, 2500)).quantize(Decimal("0.01"))
        lines.append(dict(name=g, q=q, r=r, v=forge.cents(q * r), g=18))
    inv["lines"] = lines
    inv["taxable"] = sum(x["v"] for x in lines)
    tax = sum(x["v"] * x["g"] / 100 for x in lines)
    local = inv["supplier"]["place"][0] == inv["buyer"]["place"][0]
    inv["tax"] = {"cgst": forge.cents(tax / 2), "sgst": forge.cents(tax / 2)} if local else {"igst": forge.cents(tax)}
    inv["total"] = (inv["taxable"] + sum(inv["tax"].values())).quantize(Decimal(1))
    inv["round_off"] = inv["total"] - inv["taxable"] - sum(inv["tax"].values())

    split = max(2, len(lines) // 2)
    p1_lines, p2_lines = lines[:split], lines[split:]

    def draw_table(d, y, items):
        cols = [("Description", 0.36, "name"), ("Qty", 0.10, "q"), ("Rate", 0.16, "r"), ("GST %", 0.12, "g"), ("Taxable Amount", 0.26, "v")]
        rows = [{k: h for h, _, k in cols}] + [
            dict(name=x["name"], q=str(x["q"]), r=money(x["r"]), g=f"{x['g']}%", v=money(x["v"])) for x in items
        ]
        for row in rows:
            x = L
            for _, share, k in cols:
                _fit(d, row[k], x + 8, y + 6, (R - L) * share - 16, f, ink, right=k in "qrgv")
                x += (R - L) * share
            d.line((L, y, R, y), fill=ink)
            y += step + 8
        d.line((L, y, R, y), fill=ink)
        return y

    # --- PAGE 1 ---
    im1 = Image.new("RGB", (W, 1750), bg)
    d1 = ImageDraw.Draw(im1)
    y = 60
    _fit(d1, "TAX INVOICE", L, y, 700, big, ink)
    _fit(d1, "Page 1 of 2", R - 200, y + 10, 200, f, ink, right=True)
    y += int(step * 2)

    half = (R - L) // 2 - 20
    y1 = y
    for s in ["Seller:", inv["supplier"]["name"], f"{inv['supplier']['place'][2]}, {inv['supplier']['place'][1]} ({inv['supplier']['place'][0]})", f"GSTIN: {seller_gst}"]:
        _fit(d1, s, L, y1, half, f, ink)
        y1 += step
    y2 = y
    for s in [f"Invoice No.: {inv['invoice_number']}", f"Invoice Date: {forge.show_date(inv['invoice_date'], ds)}", f"PO Ref: {inv['purchase_order']}"]:
        _fit(d1, s, L + half + 40, y2, half, f, ink)
        y2 += step
    y = max(y1, y2) + step // 2
    for s in ["Bill To:", inv["buyer"]["name"], f"{inv['buyer']['place'][2]}, {inv['buyer']['place'][1]} ({inv['buyer']['place'][0]})", f"GSTIN: {inv['buyer']['gstin']}"]:
        _fit(d1, s, L, y, R - L, f, ink)
        y += step
    y += step // 2
    y = draw_table(d1, y, p1_lines) + step
    if extra_p1_total is not None:
        _fit(d1, "Grand Total:", W * 0.52, y, W * 0.24, f, ink)
        _fit(d1, f"Rs. {money(extra_p1_total)}", W * 0.76, y, R - W * 0.76, f, ink, right=True)
        y += step * 2
    _fit(d1, "Continued on Page 2 — Tax summary and grand total on Page 2", L, y, R - L, f, ink)
    im1 = im1.crop((0, 0, W, min(1750, y + 3 * step)))

    # --- PAGE 2 ---
    im2 = Image.new("RGB", (W, 1750), bg)
    d2 = ImageDraw.Draw(im2)
    y = 60
    _fit(d2, "TAX INVOICE (Continued)", L, y, 760, big, ink)
    _fit(d2, "Page 2 of 2", R - 200, y + 10, 200, f, ink, right=True)
    y += int(step * 2)
    y = draw_table(d2, y, p2_lines) + step

    totals = [("Taxable Value", f"Rs. {money(inv['taxable'])}")]
    for k, v in inv["tax"].items():
        totals.append((k.upper(), f"Rs. {money(v)}"))
    if inv["round_off"]:
        totals.append(("Round Off", f"Rs. {money(inv['round_off'])}"))
    totals.append(("Grand Total", f"Rs. {money(inv['total'])}"))
    for k, v in totals:
        _fit(d2, k, W * 0.52, y, W * 0.24, f, ink)
        _fit(d2, v, W * 0.76, y, R - W * 0.76, f, ink, right=True)
        y += step
    y += step // 2
    _fit(d2, f"Amount in words: Rupees {forge.in_words(int(inv['total']))} Only", L, y, R - L, f, ink)
    y += step * 2
    _fit(d2, "Authorised Signatory — E. & O.E.", L, y, 600, f, ink)
    im2 = im2.crop((0, 0, W, min(1750, y + 3 * step)))
    return [im1, im2]


def draw_paid_folio(rng, style, ds):
    """Draw a paid hotel/rental folio where `Total Charges` > 0, `Amount Paid` == Total, and `Balance Due: 0.00`."""
    W, L, R = 1200, 70, 1130
    size = rng.randint(21, 24)
    f, big = _pick_font(rng, size)
    bg = rng.choice(["white", (252, 250, 244)])
    ink = (25, 25, 25)
    step = int(size * 1.6)
    money = lambda x: forge.group(x, style)
    cur = rng.choice(["Rs. ", "$ ", "INR "])

    im = Image.new("RGB", (W, 1500), bg)
    d = ImageDraw.Draw(im)
    y = 60
    hotel = f"{rng.choice(forge.FIRST)} {rng.choice(['Grand Hotel', 'Residency', 'Suites', 'Car Rentals', 'Business Stay'])}"
    _fit(d, hotel, L, y, 760, big, ink)
    y += int(step * 1.8)
    folio_no = f"FOL-{rng.randint(10000, 99999)}"
    dt = forge.show_date(forge.day(rng), ds)
    _fit(d, f"Guest Folio / Receipt No.: {folio_no}", L, y, 700, f, ink)
    _fit(d, f"Date: {dt}", R - 300, y, 300, f, ink, right=True)
    y += int(step * 1.5)

    charges = []
    for name in rng.sample(FOLIO_ITEMS, rng.randint(3, 5)):
        amt = Decimal(rng.randint(850, 6500)).quantize(Decimal("0.01"))
        charges.append((name, amt))
    subtotal = sum(a for _, a in charges)
    tax = forge.cents(subtotal * Decimal("0.12"))
    total = subtotal + tax

    d.line((L, y, R, y), fill=ink)
    y += 12
    for name, amt in charges:
        _fit(d, name, L, y, 720, f, ink)
        _fit(d, f"{cur}{money(amt)}", R - 260, y, 260, f, ink, right=True)
        y += step
    d.line((L, y, R, y), fill=ink)
    y += 16

    for k, v in [
        ("Subtotal", f"{cur}{money(subtotal)}"),
        ("Taxes (12%)", f"{cur}{money(tax)}"),
        ("Total Charges", f"{cur}{money(total)}"),
        ("Payment Received (Card **** 4821)", f"-{cur}{money(total)}"),
        ("Balance Due", f"{cur}0.00"),
    ]:
        _fit(d, k, L + 220, y, 520, f, ink)
        _fit(d, v, R - 280, y, 280, f, ink, right=True)
        y += step
    y += step
    _fit(d, "PAID IN FULL — Thank you for your stay.", L, y, 700, f, ink)
    return im.crop((0, 0, W, min(1500, y + 3 * step))), dict(folio_no=folio_no, date=dt, total=float(total))


def generate(folder: Path, seed=SEED):
    folder.mkdir(parents=True, exist_ok=True)
    pages_dir = folder / "pages"
    pages_dir.mkdir(exist_ok=True)
    rng = random.Random(seed)
    damages = ["clean", "clean", "blur", "skew", "photocopy", "lowres"]
    docs = []

    # 1. 20 clean 2-page GST invoices (5 fields each)
    for i in range(CLEAN_N):
        inv = forge.invoice(rng)
        style, ds, dmg = rng.choice(["plain", "indian", "west"]), rng.choice(["slash", "dash", "word"]), damages[i % len(damages)]
        imgs = draw_two_page_invoice(inv, rng, style, ds)
        if dmg != "clean":
            imgs = [DAMAGE[dmg](im, random.Random(rng.randrange(10**9))) for im in imgs]
        names = [f"clean-{i:02d}-p{p}.jpg" for p in (1, 2)]
        for im, n in zip(imgs, names):
            im.save(pages_dir / n, quality=92)
        docs.append(dict(
            doc=f"multi-clean-{i:02d}", group="multi-clean", damage=dmg, images=names,
            fields=[
                dict(name="seller_gstin", question="What is the GSTIN of the seller (supplier)?", kind="text", gold=inv["supplier"]["gstin"], gold_page=1),
                dict(name="buyer_gstin", question="What is the GSTIN of the buyer (customer)?", kind="text", gold=inv["buyer"]["gstin"], gold_page=1),
                dict(name="invoice_number", question="What is the invoice number?", kind="text", gold=inv["invoice_number"], gold_page=1),
                dict(name="invoice_date", question="What is the invoice date?", kind="date", gold=inv["invoice_date"], gold_page=1),
                dict(name="grand_total", question="What is the total amount payable?", kind="number", gold=float(inv["total"]), gold_page=2),
            ],
        ))

    # 2. 5 tampered 2-page invoices with conflicting Grand Total on Page 1 vs Page 2
    for i in range(CONFLICT_N):
        inv = forge.invoice(rng)
        style, ds = rng.choice(["plain", "indian"]), rng.choice(["slash", "word"])
        fake_total = inv["total"] + Decimal(rng.choice([1000, 2500, 5000]))
        imgs = draw_two_page_invoice(inv, rng, style, ds, extra_p1_total=fake_total)
        names = [f"conflict-{i:02d}-p{p}.jpg" for p in (1, 2)]
        for im, n in zip(imgs, names):
            im.save(pages_dir / n, quality=92)
        docs.append(dict(
            doc=f"multi-conflict-{i:02d}", group="multi-conflict", damage="clean", images=names,
            fields=[dict(name="grand_total", question="What is the total amount payable?", kind="number", gold=float(inv["total"]), conflict=True)],
        ))

    # 3. 5 tampered 2-page invoices with impossible Seller GSTIN on Page 1
    for i in range(BAD_GSTIN_N):
        inv = forge.invoice(rng)
        style, ds = rng.choice(["plain", "indian"]), rng.choice(["slash", "word"])
        bad = _break_gstin(inv["supplier"]["gstin"], rng)
        imgs = draw_two_page_invoice(inv, rng, style, ds, bad_seller_gstin=bad)
        names = [f"badgstin-{i:02d}-p{p}.jpg" for p in (1, 2)]
        for im, n in zip(imgs, names):
            im.save(pages_dir / n, quality=92)
        docs.append(dict(
            doc=f"multi-badgstin-{i:02d}", group="multi-badgstin", damage="clean", images=names,
            fields=[dict(name="seller_gstin", question="What is the GSTIN of the seller (supplier)?", kind="text", gold=inv["supplier"]["gstin"], conflict=True)],
        ))

    # 4. 15 fresh paid-balance folios (`Balance Due: 0.00` trap)
    for i in range(FOLIO_N):
        style, ds = rng.choice(["plain", "indian", "west"]), rng.choice(["slash", "word"])
        im, meta = draw_paid_folio(rng, style, ds)
        n = f"folio-{i:02d}-p1.jpg"
        im.save(pages_dir / n, quality=92)
        docs.append(dict(
            doc=f"folio-{i:02d}", group="zero-balance", damage="clean", images=[n],
            fields=[dict(name="grand_total", question="What is the total amount payable?", kind="number", gold=meta["total"], gold_page=1)],
        ))

    (folder / "manifest.json").write_text(json.dumps(docs, indent=1))
    print(f"Generated {len(docs)} docs ({sum(len(d['images']) for d in docs)} pages, {sum(len(d['fields']) for d in docs)} fields) in {folder}")
    return docs


def _page_report(question, seen):
    calls, lines = seen["calls"], seen["ocr"]
    status, value, why = agree.settle(calls, lines)
    plain = agree.given(calls["first"]["raw"])
    boxes = [line for _, line in agree.spots(lines, value)][:3] if status == "answered" and value is not None else []
    return dict(status=status, decision=document.decision_for(status), answer=value if status == "answered" else None,
                why=why, looked=[], plain=plain, plain_state="answered" if plain is not None else "absent",
                reads=[], named=agree.named(calls), evidence=boxes)


def run_gpu(folder: Path, out: Path, pair: Path, model_path: str, bits: int = 8):
    from sakshya.ocr import read as ocr_read
    from sakshya.swift import connect

    docs = json.loads((folder / "manifest.json").read_text())
    model = connect(model_path, pair, bits=bits)
    if model is None:
        return  # second half finished cleanly

    pages_dir = folder / "pages"
    ocr_cache = {}
    t_ocr = time.monotonic()
    for d in docs:
        for name in d["images"]:
            if name not in ocr_cache:
                ocr_cache[name] = ocr_read(pages_dir / name)
    print(f"OCR done for {len(ocr_cache)} pages in {time.monotonic() - t_ocr:.1f}s", flush=True)

    gate = asyncio.Semaphore(40)

    async def run_one_page_field(img_name, question):
        async with gate:
            im = await asyncio.to_thread(lambda: Image.open(pages_dir / img_name).convert("RGB"))
            lines = ocr_cache[img_name]
            c1 = await agree.look(model.one, question, lines, im)
            c2 = await agree.look_again(model.one, question, c1, lines, im)
            return dict(image=img_name, lines=lines, calls={k: dict(raw=v["raw"]) for k, v in c2.items()})

    async def run_all():
        # Measure real wall-clock time on clean 2-page invoices: 1 field (grand_total) vs all 5 fields concurrently
        clean_docs = [d for d in docs if d["group"] == "multi-clean"]
        other_docs = [d for d in docs if d["group"] != "multi-clean"]

        t0 = time.monotonic()
        one_field_jobs = []
        for d in clean_docs:
            f = next(x for x in d["fields"] if x["name"] == "grand_total")
            one_field_jobs.append((d["doc"], f, asyncio.gather(*(run_one_page_field(im, f["question"]) for im in d["images"]))))
        one_res = await asyncio.gather(*(j[2] for j in one_field_jobs))
        t_one = time.monotonic() - t0
        print(f"Timing (20 2-page docs, 1 field = 20 fields): {t_one:.1f}s ({60 * len(clean_docs) / t_one:.1f} docs/min)", flush=True)

        t1 = time.monotonic()
        all_field_jobs = []
        for d in clean_docs:
            for f in d["fields"]:
                all_field_jobs.append((d, f, asyncio.gather(*(run_one_page_field(im, f["question"]) for im in d["images"]))))
        all_res = await asyncio.gather(*(j[2] for j in all_field_jobs))
        t_five = time.monotonic() - t1
        print(f"Timing (20 2-page docs, all 5 fields = 100 fields): {t_five:.1f}s ({60 * len(clean_docs) / t_five:.1f} docs/min, {t_five / t_one:.2f}x of 1 field)", flush=True)

        other_jobs = []
        for d in other_docs:
            for f in d["fields"]:
                other_jobs.append((d, f, asyncio.gather(*(run_one_page_field(im, f["question"]) for im in d["images"]))))
        other_res = await asyncio.gather(*(j[2] for j in other_jobs))

        records = [dict(meta_timing=dict(bits=bits, docs=len(clean_docs), sec_1_field=round(t_one, 1), sec_5_fields=round(t_five, 1), ratio=round(t_five / t_one, 2)))]
        for (d, f, _), page_runs in list(zip(all_field_jobs, all_res)) + list(zip(other_jobs, other_res)):
            records.append(dict(doc=d["doc"], group=d["group"], damage=d["damage"], field=f, pages=page_runs))
        return records

    records = model.loop.run_until_complete(run_all())
    model.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    save(out, records)
    print(f"Saved {len(records)} records to {out}", flush=True)


def score(path: Path):
    rows = [json.loads(l) for l in (gzip.open(path, "rt") if path.suffix == ".gz" else path.open())]
    timing = next((r["meta_timing"] for r in rows if "meta_timing" in r), None)
    data = [r for r in rows if "field" in r]

    if timing:
        print(f"=== MULTI-FIELD V100 TIMING (swift.py bits={timing['bits']}, {timing['docs']} 2-page docs) ===")
        print(f"  1 field  (20 fields):  {timing['sec_1_field']}s")
        print(f"  5 fields (100 fields): {timing['sec_5_fields']}s  ({timing['ratio']:.2f}x wall time for 5x fields)\n")

    def is_right(field, rep):
        q = dict(gold=field["gold"], kind=field["kind"], meta=dict(conflict=field.get("conflict", False)))
        return fair(q, rep["status"], rep["answer"])

    # 1. Clean 2-page invoices: Page-1-only vs Multi-page
    clean = [r for r in data if r["group"] == "multi-clean"]
    if clean:
        print(f"=== CLEAN 2-PAGE INVOICES ({len(clean)} fields across {len({r['doc'] for r in clean})} docs) ===")
        for label, only_p1 in [("Page 1 only (old single-page)", True), ("Multi-page (sakshya/document.py)", False)]:
            right_n = wrong_n = rev_n = abst_wrong_n = p2_right = p2_total = 0
            for r in clean:
                q_str = r["field"]["question"]
                reps = [dict(_page_report(q_str, dict(ocr=p["lines"], calls=p["calls"])), calls=p["calls"], lines=p["lines"]) for p in (r["pages"][:1] if only_p1 else r["pages"])]
                rep = document.reconcile_pages(reps, question=q_str)
                if r["field"].get("gold_page") == 2:
                    p2_total += 1
                    if rep["status"] == "answered" and is_right(r["field"], rep):
                        p2_right += 1
                if rep["status"] == "person":
                    rev_n += 1
                elif rep["status"] == "absent":
                    abst_wrong_n += 1  # every clean field exists on page 1 or 2 -> false abstention is a silent error!
                elif is_right(r["field"], rep):
                    right_n += 1
                else:
                    wrong_n += 1
            print(f"  {label:34} right={right_n:3d}  wrong={wrong_n:2d}  false_abstain={abst_wrong_n:2d}  review={rev_n:2d}  | page-2 totals found: {p2_right}/{p2_total}")

    # 2. Tampered 2-page invoices
    for grp, title in [("multi-conflict", "CROSS-PAGE CONFLICT TOTALS"), ("multi-badgstin", "MULTI-PAGE IMPOSSIBLE GSTINS")]:
        sub = [r for r in data if r["group"] == grp]
        if sub:
            counts = {}
            for r in sub:
                q_str = r["field"]["question"]
                reps = [dict(_page_report(q_str, dict(ocr=p["lines"], calls=p["calls"])), calls=p["calls"], lines=p["lines"]) for p in r["pages"]]
                rep = document.reconcile_pages(reps, question=q_str)
                counts[rep["status"]] = counts.get(rep["status"], 0) + 1
            print(f"\n=== {title} (n={len(sub)}) ===  {counts}")

    # 3. Fresh paid-balance $0.00 trap folios
    folios = [r for r in data if r["group"] == "zero-balance"]
    if folios:
        print(f"\n=== FRESH PAID-BALANCE $0.00 TRAP FOLIOS (n={len(folios)}) ===")
        for label, use_guard in [("Without zero_guard (frozen agree.py)", False), ("With zero_guard (sakshya/document.py)", True)]:
            right_n = wrong_zero = wrong_other = rev_n = 0
            for r in folios:
                p = r["pages"][0]
                q_str = r["field"]["question"]
                rep = _page_report(q_str, dict(ocr=p["lines"], calls=p["calls"]))
                if use_guard:
                    rep = document.apply_zero_guard(rep, p["lines"], p["calls"], question=q_str)
                if rep["status"] == "person":
                    rev_n += 1
                elif rep["status"] == "answered" and is_right(r["field"], rep):
                    right_n += 1
                elif rep["status"] == "answered" and agree.money(rep["answer"]) == Decimal(0):
                    wrong_zero += 1
                else:
                    wrong_other += 1
            print(f"  {label:40} right={right_n:2d}  wrong_zero={wrong_zero:2d}  wrong_other={wrong_other:2d}  review={rev_n:2d}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--generate", type=Path)
    p.add_argument("--run", type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/multipage-eval.jsonl.gz"))
    p.add_argument("--pair", type=Path)
    p.add_argument("--model", default="model")
    p.add_argument("--bits", type=int, default=8)
    a = p.parse_args()
    if a.generate:
        generate(a.generate)
    if a.run:
        run_gpu(a.run, a.out, a.pair, a.model, a.bits)
    if a.score:
        score(a.score)


if __name__ == "__main__":
    main()
