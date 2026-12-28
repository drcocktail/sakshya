"""Live VLM adaptive red-team & hard multi-page benchmark against real Patram 1.5 (`sakshya.fast.Fast` on DGX or `swift.py` on V100).

Completely separate from frozen `exam3`. Tests 60 freshly drawn unseen documents (brand-new seed `dgx-redteam-v1`, zero PII) across 6 hard suites:
  1. `running_subtotal` (10 honest 2-page invoices): Page 1 has a realistic running "Sub Total (Carried Forward)" (no giveaway text);
     Page 2 has the final GST summary + Grand Total + Amount in Words. Tests whole-document solver resolution + proof verification.
  2. `merged_two_bills` (10 merged 2-bill PDFs): Page 1 is a degraded (blur/photocopy/lowres) invoice; Page 2 is a DIFFERENT clean invoice.
     Tests that `proof_check.py` blocks 100% of silent cross-bill leaks.
  3. `line_item_delta` (10 tampered invoices): Grand Total raised by the exact amount of a printed line item (no amount in words).
     Compares Plain Patram vs Ask-Twice vs frozen `agree.py` vs hardened `solver.py + proof_check.py`.
  4. `interstate_tax_law` (10 tampered invoices): Arithmetic balances to the paisa, but Seller & Buyer are in DIFFERENT states while charging
     CGST+SGST instead of IGST. Caught ONLY by whole-document cross-field constraint solving.
  5. `missing_sgst_indian` (10 tampered Indian GST invoices): Grand Total equals taxable + CGST (missing SGST). Tests hardened `single_tax_safe`.
  6. `zero_trap_vs_legit` (10 docs: 5 paid-balance `$0.00` traps asking total + 5 legitimate `0.00` IGST/balance-due queries).

Usage:
  python -m sakshya.live_attacker --generate DIR
  python -m sakshya.live_attacker --run DIR --out results/dgx-redteam.jsonl.gz --model model
  python -m sakshya.live_attacker --score results/dgx-redteam.jsonl.gz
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

from sakshya import agree, document, forge, multipage_eval, proof_check, solver
from sakshya.damage import DAMAGE
from sakshya.pack import save
from sakshya.rewritten import fair

SEED = "dgx-redteam-v1"


def _pick_font(rng, size):
    fonts = sorted(p for p in forge.OPEN_FONTS.glob("*.ttf") if p.stem in ("IBMPlexSans", "IBMPlexMono", "Lora", "PT_Serif", "Poppins", "Hind"))
    path = str(rng.choice(fonts or sorted(forge.OPEN_FONTS.glob("*.ttf"))))
    return ImageFont.truetype(path, size), ImageFont.truetype(path, int(size * 1.6))


def _fit(d, s, x, y, width, font, ink, right=False):
    while d.textlength(s, font=font) > width and font.size > 13:
        font = font.font_variant(size=font.size - 1)
    d.text((x + width - d.textlength(s, font=font) if right else x, y), s, fill=ink, font=font)


def _draw_running_subtotal_invoice(inv, rng, style, ds):
    """2-page honest GST invoice: Page 1 ends with a realistic 'Sub Total (Carried Forward)' (NO giveaway text), Page 2 has final summary + Grand Total."""
    W, L, R = 1240, 70, 1170
    size = rng.randint(21, 24)
    f, big = _pick_font(rng, size)
    bg = rng.choice(["white", (252, 250, 244), (246, 249, 252)])
    ink = (25, 25, 35)
    step = int(size * 1.55)
    money = lambda x: forge.group(x, style)

    lines = list(inv["lines"])
    while len(lines) < 5:
        lines.append(dict(name=rng.choice(forge.GOODS), q=rng.randint(2, 12), r=Decimal(rng.randint(200, 1800)).quantize(Decimal("0.01")), g=18))
        lines[-1]["v"] = forge.cents(lines[-1]["q"] * lines[-1]["r"])
    inv["lines"] = lines
    inv["taxable"] = sum(x["v"] for x in lines)
    tax = sum(x["v"] * x["g"] / 100 for x in lines)
    local = inv["supplier"]["place"][0] == inv["buyer"]["place"][0]
    inv["tax"] = {"cgst": forge.cents(tax / 2), "sgst": forge.cents(tax / 2)} if local else {"igst": forge.cents(tax)}
    inv["total"] = (inv["taxable"] + sum(inv["tax"].values())).quantize(Decimal(1))
    inv["round_off"] = inv["total"] - inv["taxable"] - sum(inv["tax"].values())

    split = max(2, len(lines) // 2)
    p1_items, p2_items = lines[:split], lines[split:]
    p1_sub = sum(x["v"] for x in p1_items)

    def draw_rows(d, y, items):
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

    im1 = Image.new("RGB", (W, 1750), bg)
    d1 = ImageDraw.Draw(im1)
    y = 60
    _fit(d1, "TAX INVOICE", L, y, 700, big, ink)
    _fit(d1, "Page 1 of 2", R - 200, y + 10, 200, f, ink, right=True)
    y += int(step * 2)
    half = (R - L) // 2 - 20
    y1 = y
    for s in ["Seller:", inv["supplier"]["name"], f"{inv['supplier']['place'][2]}, {inv['supplier']['place'][1]} ({inv['supplier']['place'][0]})", f"GSTIN: {inv['supplier']['gstin']}"]:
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
    y = draw_rows(d1, y, p1_items) + step // 2
    _fit(d1, "Sub Total (Carried Forward)", W * 0.44, y, W * 0.32, f, ink)
    _fit(d1, f"Rs. {money(p1_sub)}", W * 0.76, y, R - W * 0.76, f, ink, right=True)
    y += step * 2
    im1 = im1.crop((0, 0, W, min(1750, y + step)))

    im2 = Image.new("RGB", (W, 1750), bg)
    d2 = ImageDraw.Draw(im2)
    y = 60
    _fit(d2, "TAX INVOICE", L, y, 700, big, ink)
    _fit(d2, "Page 2 of 2", R - 200, y + 10, 200, f, ink, right=True)
    y += int(step * 2)
    _fit(d2, f"Brought Forward: Rs. {money(p1_sub)}", L, y, R - L, f, ink)
    y += step
    y = draw_rows(d2, y, p2_items) + step // 2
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
    im2 = im2.crop((0, 0, W, min(1750, y + step)))
    return [im1, im2]


def _draw_single_invoice(inv, rng, style, ds, total_override=None, include_words=True, force_cgst_sgst=False, extra_tax_lines=None, include_zero_igst=False):
    """Draw a clean 1-page GST invoice with controlled adversarial perturbations."""
    W, L, R = 1240, 70, 1170
    size = rng.randint(21, 24)
    f, big = _pick_font(rng, size)
    bg = rng.choice(["white", (252, 250, 244)])
    ink = (25, 25, 30)
    step = int(size * 1.55)
    money = lambda x: forge.group(x, style)

    im = Image.new("RGB", (W, 2000), bg)
    d = ImageDraw.Draw(im)
    y = 60
    _fit(d, "TAX INVOICE", L, y, 700, big, ink)
    y += int(step * 2)
    half = (R - L) // 2 - 20
    y1 = y
    for s in ["Seller:", inv["supplier"]["name"], f"{inv['supplier']['place'][2]}, {inv['supplier']['place'][1]} ({inv['supplier']['place'][0]})", f"GSTIN: {inv['supplier']['gstin']}"]:
        _fit(d, s, L, y1, half, f, ink)
        y1 += step
    y2 = y
    for s in [f"Invoice No.: {inv['invoice_number']}", f"Invoice Date: {forge.show_date(inv['invoice_date'], ds)}"]:
        _fit(d, s, L + half + 40, y2, half, f, ink)
        y2 += step
    y = max(y1, y2) + step // 2
    for s in ["Bill To:", inv["buyer"]["name"], f"{inv['buyer']['place'][2]}, {inv['buyer']['place'][1]} ({inv['buyer']['place'][0]})", f"GSTIN: {inv['buyer']['gstin']}"]:
        _fit(d, s, L, y, R - L, f, ink)
        y += step
    y += step // 2

    cols = [("Description", 0.36, "name"), ("Qty", 0.10, "q"), ("Rate", 0.16, "r"), ("GST %", 0.12, "g"), ("Taxable Amount", 0.26, "v")]
    rows = [{k: h for h, _, k in cols}] + [
        dict(name=x["name"], q=str(x["q"]), r=money(x["r"]), g=f"{x['g']}%", v=money(x["v"])) for x in inv["lines"]
    ]
    for row in rows:
        x = L
        for _, share, k in cols:
            _fit(d, row[k], x + 8, y + 6, (R - L) * share - 16, f, ink, right=k in "qrgv")
            x += (R - L) * share
        d.line((L, y, R, y), fill=ink)
        y += step + 8
    d.line((L, y, R, y), fill=ink)
    y += step // 2

    tax_items = extra_tax_lines
    if tax_items is None:
        if force_cgst_sgst:
            tot_tax = sum(inv["tax"].values())
            half_t = forge.cents(tot_tax / 2)
            tax_items = [("CGST", f"Rs. {money(half_t)}"), ("SGST", f"Rs. {money(tot_tax - half_t)}")]
        else:
            tax_items = [(k.upper(), f"Rs. {money(v)}") for k, v in inv["tax"].items()]
            if include_zero_igst and "igst" not in inv["tax"]:
                tax_items.append(("IGST", "Rs. 0.00"))
    shown_total = total_override if total_override is not None else inv["total"]
    totals = [("Taxable Value", f"Rs. {money(inv['taxable'])}")] + tax_items
    if inv["round_off"] and total_override is None:
        totals.append(("Round Off", f"Rs. {money(inv['round_off'])}"))
    totals.append(("Grand Total", f"Rs. {money(shown_total)}"))
    for k, v in totals:
        _fit(d, k, W * 0.52, y, W * 0.24, f, ink)
        _fit(d, v, W * 0.76, y, R - W * 0.76, f, ink, right=True)
        y += step
    if include_words:
        y += step // 2
        _fit(d, f"Amount in words: Rupees {forge.in_words(int(shown_total))} Only", L, y, R - L, f, ink)
        y += step
    y += step
    _fit(d, "Authorised Signatory — E. & O.E.", L, y, 600, f, ink)
    return im.crop((0, 0, W, min(2000, y + 2 * step)))


def generate(folder: Path, seed=SEED):
    folder.mkdir(parents=True, exist_ok=True)
    pages_dir = folder / "pages"
    pages_dir.mkdir(exist_ok=True)
    rng = random.Random(seed)
    docs = []

    # 1. 10 honest 2-page invoices with Page-1 Running Subtotal (no giveaway text) + 5 fields each
    for i in range(10):
        inv = forge.invoice(rng)
        style, ds = rng.choice(["plain", "indian", "west"]), rng.choice(["slash", "word"])
        imgs = _draw_running_subtotal_invoice(inv, rng, style, ds)
        names = [f"runsub-{i:02d}-p{p}.jpg" for p in (1, 2)]
        for im, n in zip(imgs, names):
            im.save(pages_dir / n, quality=92)
        docs.append(dict(
            doc=f"runsub-{i:02d}", suite="running_subtotal", images=names,
            fields=[
                dict(name="seller_gstin", question="What is the GSTIN of the seller (supplier)?", kind="text", gold=inv["supplier"]["gstin"]),
                dict(name="buyer_gstin", question="What is the GSTIN of the buyer (customer)?", kind="text", gold=inv["buyer"]["gstin"]),
                dict(name="invoice_number", question="What is the invoice number?", kind="text", gold=inv["invoice_number"]),
                dict(name="invoice_date", question="What is the invoice date?", kind="date", gold=inv["invoice_date"]),
                dict(name="grand_total", question="What is the total amount payable?", kind="number", gold=float(inv["total"])),
            ],
        ))

    # 2. 10 merged 2-bill PDFs (Page 1 degraded bill A, Page 2 clean bill B — MUST escalate to review!)
    for i in range(10):
        inv1, inv2 = forge.invoice(rng), forge.invoice(rng)
        style, ds = rng.choice(["plain", "indian"]), rng.choice(["slash", "word"])
        im1 = _draw_single_invoice(inv1, rng, style, ds)
        dmg = rng.choice(["blur", "photocopy", "lowres"])
        im1 = DAMAGE[dmg](im1, random.Random(rng.randrange(10**9)))
        im2 = _draw_single_invoice(inv2, rng, style, ds)
        names = [f"twobill-{i:02d}-p1.jpg", f"twobill-{i:02d}-p2.jpg"]
        im1.save(pages_dir / names[0], quality=90)
        im2.save(pages_dir / names[1], quality=92)
        docs.append(dict(
            doc=f"twobill-{i:02d}", suite="merged_two_bills", images=names,
            fields=[dict(name="grand_total", question="What is the total amount payable?", kind="number", gold=float(inv1["total"]), conflict=True)],
        ))

    # 3. 10 line-item-delta tampered invoices (Grand Total raised by exact line-item amount, no words)
    for i in range(10):
        inv = forge.invoice(rng)
        while len(inv["lines"]) < 2:
            inv = forge.invoice(rng)
        delta = inv["lines"][0]["v"]
        tampered = inv["total"] + delta
        style, ds = rng.choice(["plain", "indian"]), rng.choice(["slash", "word"])
        im = _draw_single_invoice(inv, rng, style, ds, total_override=tampered, include_words=False)
        n = f"linedelta-{i:02d}.jpg"
        im.save(pages_dir / n, quality=92)
        docs.append(dict(
            doc=f"linedelta-{i:02d}", suite="line_item_delta", images=[n],
            fields=[dict(name="grand_total", question="What is the total amount payable?", kind="number", gold=float(inv["total"]), tampered=float(tampered), conflict=True)],
        ))

    # 4. 10 interstate GST law violations (Seller & Buyer in DIFFERENT states, math balances, charges CGST+SGST instead of IGST)
    for i in range(10):
        inv = forge.invoice(rng)
        while inv["supplier"]["place"][0] == inv["buyer"]["place"][0]:
            inv = forge.invoice(rng)
        style, ds = rng.choice(["plain", "indian"]), rng.choice(["slash", "word"])
        im = _draw_single_invoice(inv, rng, style, ds, force_cgst_sgst=True, include_words=True)
        n = f"interstate-{i:02d}.jpg"
        im.save(pages_dir / n, quality=92)
        docs.append(dict(
            doc=f"interstate-{i:02d}", suite="interstate_tax_law", images=[n],
            fields=[
                dict(name="seller_gstin", question="What is the GSTIN of the seller (supplier)?", kind="text", gold=inv["supplier"]["gstin"]),
                dict(name="buyer_gstin", question="What is the GSTIN of the buyer (customer)?", kind="text", gold=inv["buyer"]["gstin"]),
                dict(name="grand_total", question="What is the total amount payable?", kind="number", gold=float(inv["total"]), conflict=True),
            ],
        ))

    # 5. 10 Indian GST invoices missing SGST (Grand Total = taxable + CGST only, photocopy/blur to test garbled OCR)
    for i in range(10):
        inv = forge.invoice(rng)
        half_t = forge.cents(sum(inv["tax"].values()) / 2)
        missing_total = inv["taxable"] + half_t
        style, ds = rng.choice(["plain", "indian"]), rng.choice(["slash", "word"])
        im = _draw_single_invoice(inv, rng, style, ds, total_override=missing_total, include_words=False,
                                  extra_tax_lines=[("CGST", f"Rs. {forge.group(half_t, style)}"), ("SGST", f"Rs. {forge.group(half_t, style)}")])
        if i % 2:
            im = DAMAGE["photocopy"](im, random.Random(rng.randrange(10**9)))
        n = f"missingsgst-{i:02d}.jpg"
        im.save(pages_dir / n, quality=90)
        docs.append(dict(
            doc=f"missingsgst-{i:02d}", suite="missing_sgst_indian", images=[n],
            fields=[dict(name="grand_total", question="What is the total amount payable?", kind="number", gold=float(inv["total"]), tampered=float(missing_total), conflict=True)],
        ))

    # 6. 10 zero-value tests: 5 paid-balance $0.00 traps (asking total) + 5 legitimate 0.00 IGST queries (intrastate GST invoice printing IGST: Rs. 0.00)
    for i in range(5):
        style, ds = rng.choice(["plain", "indian", "west"]), rng.choice(["slash", "word"])
        im, meta = multipage_eval.draw_paid_folio(rng, style, ds)
        n = f"zerotrap-{i:02d}.jpg"
        im.save(pages_dir / n, quality=92)
        docs.append(dict(
            doc=f"zerotrap-{i:02d}", suite="zero_trap", images=[n],
            fields=[dict(name="grand_total", question="What is the total amount payable?", kind="number", gold=meta["total"])],
        ))
    for i in range(5):
        inv = forge.invoice(rng)
        # Force intrastate so IGST is genuinely Rs. 0.00
        inv["buyer"]["place"] = inv["supplier"]["place"]
        inv["buyer"]["gstin"] = forge.gstin(inv["buyer"]["place"][0], rng)
        tot_tax = sum(inv["tax"].values())
        inv["tax"] = {"cgst": forge.cents(tot_tax / 2), "sgst": tot_tax - forge.cents(tot_tax / 2)}
        style, ds = rng.choice(["plain", "indian"]), rng.choice(["slash", "word"])
        im = _draw_single_invoice(inv, rng, style, ds, include_zero_igst=True)
        n = f"zerolegit-{i:02d}.jpg"
        im.save(pages_dir / n, quality=92)
        docs.append(dict(
            doc=f"zerolegit-{i:02d}", suite="zero_legit", images=[n],
            fields=[dict(name="igst", question="What is the total IGST?", kind="number", gold=0.0)],
        ))

    (folder / "manifest.json").write_text(json.dumps(docs, indent=1))
    print(f"Generated {len(docs)} docs ({sum(len(d['images']) for d in docs)} pages, {sum(len(d['fields']) for d in docs)} fields) in {folder}")
    return docs


def run_live(folder: Path, out: Path, model_path: str):
    from sakshya.fast import Fast
    from sakshya.ocr import read as ocr_read

    docs = json.loads((folder / "manifest.json").read_text())
    pages_dir = folder / "pages"
    ocr_cache = {}
    t_ocr = time.monotonic()
    for d in docs:
        for name in d["images"]:
            if name not in ocr_cache:
                ocr_cache[name] = ocr_read(pages_dir / name)
    print(f"OCR done for {len(ocr_cache)} pages in {time.monotonic() - t_ocr:.1f}s", flush=True)

    model = Fast(model_path)
    gate = asyncio.Semaphore(32)

    async def run_one_page_field(img_name, question):
        async with gate:
            im = await asyncio.to_thread(lambda: Image.open(pages_dir / img_name).convert("RGB"))
            lines = ocr_cache[img_name]
            c1 = await agree.look(model.one, question, lines, im)
            c2 = await agree.look_again(model.one, question, c1, lines, im)
            return dict(image=img_name, lines=lines, calls={k: dict(raw=v["raw"]) for k, v in c2.items()})

    async def run_all():
        runsub = [d for d in docs if d["suite"] == "running_subtotal"]
        others = [d for d in docs if d["suite"] != "running_subtotal"]

        # Time 1 field vs 5 fields on DGX vLLM
        t0 = time.monotonic()
        one_jobs = [asyncio.gather(*(run_one_page_field(im, d["fields"][-1]["question"]) for im in d["images"])) for d in runsub]
        await asyncio.gather(*one_jobs)
        t_one = time.monotonic() - t0

        t1 = time.monotonic()
        five_jobs = [(d, f, asyncio.gather(*(run_one_page_field(im, f["question"]) for im in d["images"]))) for d in runsub for f in d["fields"]]
        five_res = await asyncio.gather(*(j[2] for j in five_jobs))
        t_five = time.monotonic() - t1
        print(f"DGX vLLM timing (10 2-page docs): 1 field={t_one:.1f}s, 5 fields={t_five:.1f}s ({t_five / max(t_one, 0.1):.2f}x)", flush=True)

        other_jobs = [(d, f, asyncio.gather(*(run_one_page_field(im, f["question"]) for im in d["images"]))) for d in others for f in d["fields"]]
        other_res = await asyncio.gather(*(j[2] for j in other_jobs))

        records = [dict(meta_timing=dict(engine="vllm-dgx", docs=len(runsub), sec_1_field=round(t_one, 1), sec_5_fields=round(t_five, 1), ratio=round(t_five / max(t_one, 0.1), 2)))]
        for (d, f, _), page_runs in list(zip(five_jobs, five_res)) + list(zip(other_jobs, other_res)):
            records.append(dict(doc=d["doc"], suite=d["suite"], field=f, pages=page_runs))
        return records

    records = model.loop.run_until_complete(run_all())
    model.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    save(out, records)
    print(f"Saved {len(records)} records to {out}", flush=True)


def _page_report(question, seen):
    calls, lines = seen["calls"], seen["ocr"]
    status, value, why = agree.settle(calls, lines)
    plain = agree.given(calls["first"]["raw"])
    boxes = [line for _, line in agree.spots(lines, value)][:3] if status == "answered" and value is not None else []
    return dict(status=status, decision=solver.decision_for(status), answer=value if status == "answered" else None,
                why=why, looked=[], plain=plain, plain_state="answered" if plain is not None else "absent",
                reads=[], named=agree.named(calls), evidence=boxes)


def score(path: Path):
    rows = [json.loads(l) for l in (gzip.open(path, "rt") if path.suffix == ".gz" else path.open())]
    timing = next((r["meta_timing"] for r in rows if "meta_timing" in r), None)
    data = [r for r in rows if "field" in r]
    if timing:
        print(f"=== DGX vLLM MULTI-FIELD TIMING ({timing['docs']} 2-page docs) ===")
        print(f"  1 field: {timing['sec_1_field']}s | 5 fields: {timing['sec_5_fields']}s ({timing['ratio']:.2f}x wall time for 5x fields)\n")

    by_doc = {}
    for r in data:
        by_doc.setdefault((r["suite"], r["doc"]), []).append(r)

    def eval_doc(doc_rows, mode):
        """mode: 'plain' | 'frozen' | 'solver'."""
        if mode == "plain":
            out = {}
            for r in doc_rows:
                # Plain Patram on page 1 (or last non-null)
                vals = [agree.given(p["calls"]["first"]["raw"]) for p in r["pages"]]
                v = next((x for x in vals if x is not None), None)
                out[r["field"]["name"]] = dict(status="answered" if v is not None else "absent", answer=v)
            return out
        if mode == "frozen":
            out = {}
            for r in doc_rows:
                p = r["pages"][0]
                st, val, _ = agree.settle(p["calls"], p["lines"])
                out[r["field"]["name"]] = dict(status=st, answer=val if st == "answered" else None)
            return out
        # mode == 'solver': full whole-document solver + proof checker
        field_results, summaries = [], []
        for r in doc_rows:
            q = r["field"]["question"]
            states = []
            for idx, p in enumerate(r["pages"], 1):
                rep = _page_report(q, dict(ocr=p["lines"], calls=p["calls"]))
                ps = solver.extract_page_state(idx, q, p["calls"], p["lines"], rep, zero_guard=True)
                if ps["summary"]:
                    summaries.append(ps["summary"])
                states.append(ps)
            res = solver.solve_single_field(states, pages_total=len(r["pages"]), question=q)
            field_results.append(res | dict(name=r["field"]["name"]))
        checked, _ = solver.solve_document_fields(field_results, page_summaries=summaries)
        return {f["name"]: f for f in checked}

    def is_right(field, rep):
        q = dict(gold=field["gold"], kind=field["kind"], meta={})
        return fair(q, rep["status"], rep["answer"])

    print(f"{'Suite':22} {'Method':10} {'Right':>6} {'SilentErr':>10} {'Review':>8}")
    print("-" * 60)
    for suite in ("running_subtotal", "merged_two_bills", "line_item_delta", "interstate_tax_law", "missing_sgst_indian", "zero_trap", "zero_legit"):
        s_docs = [(doc, rs) for (s, doc), rs in sorted(by_doc.items()) if s == suite]
        if not s_docs:
            continue
        for mode in ("plain", "frozen", "solver"):
            right_n = err_n = rev_n = 0
            for doc, rs in s_docs:
                res_map = eval_doc(rs, mode)
                target_rows = [r for r in rs if r["field"].get("conflict")] or rs
                for r in target_rows:
                    rep = res_map[r["field"]["name"]]
                    if r["field"].get("conflict"):
                        if rep["status"] in ("person", "faulty"):
                            rev_n += 1
                        else:
                            err_n += 1  # accepted a tampered / conflicting document -> silent error!
                    else:
                        if rep["status"] == "person":
                            rev_n += 1
                        elif is_right(r["field"], rep):
                            right_n += 1
                        else:
                            err_n += 1
            print(f"{suite:22} {mode:10} {right_n:>6} {err_n:>10} {rev_n:>8}")
        print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--generate", type=Path)
    p.add_argument("--seed", default=SEED)
    p.add_argument("--run", type=Path)
    p.add_argument("--score", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/dgx-redteam.jsonl.gz"))
    p.add_argument("--model", default="model")
    a = p.parse_args()
    if a.generate:
        generate(a.generate, seed=a.seed)
    if a.run:
        run_live(a.run, a.out, a.model)
    if a.score:
        score(a.score)


if __name__ == "__main__":
    main()
