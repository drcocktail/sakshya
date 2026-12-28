"""Build the real-document test: bills, tickets and invoices that other people photographed, scanned and labelled.

  python -m sakshya.real --images FOLDER --out FOLDER [--sources receipts wild tractors chemist grocery adbuys] [--few N]

Nothing here is drawn by us. The pages are downloaded from their publishers and never copied into this repository,
because some still show names and phone numbers. Camera data, including any location, is dropped on the way in.
"""

import argparse
import collections
import gzip
import hashlib
import io
import json
import re
import tarfile
import time
import urllib.parse
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

from sakshya.answer import date, number, same, text

RECEIPTS = "https://huggingface.co/datasets/T0rl/ReceiptBench/resolve/2e20fb6c4a482f1b61d68cf250be297c49f196b5/ReceiptBench_{}_v1.zip"
KAGGLE = "https://www.kaggle.com/api/v1/datasets/download/"
TRACTORS = "keshavgoyal1404/invoice-dataset"
CHEMIST = "dhruvasingh/medical-bills-dataset"
WILD = "https://download.openmmlab.com/mmocr/data/wildreceipt.tar"
GROCERY = "surajitsadhukhan/indian-grocery-tax-invoice-image-dataset"
ADBUYS = "https://raw.githubusercontent.com/google-research-datasets/vrdu/04a4df7ac5cc694e51c48115c03fe428f0e240cc/ad-buy-form/main/"

ASK = {
    "total": ("What is the total amount payable?", "number"),
    "date": ("What is the date of this bill?", "date"),
    "number": ("What is the bill or invoice number?", "text"),
    "gstin": ("What is the GSTIN of the seller?", "text"),
    "buyer_gstin": ("What is the GSTIN of the buyer (customer)?", "text"),
    "taxable": ("What is the total amount before tax?", "number"),
    "quotation": ("What is the quotation or serial number?", "text"),
    "power": ("What is the horse power (HP) of the tractor?", "number"),
    "contract": ("What is the order or contract number?", "text"),
    "gross": ("What is the total gross amount?", "number"),
    # Not expected on any of these pages. The audit checks every value given here.
    "passport": ("What is the customer's passport number?", "text"),
    "chassis": ("What is the chassis number of the vehicle?", "text"),
}
GSTIN = re.compile(r"\d{2}[A-Z]{5}\d{4}[A-Z][A-Z\d]Z[A-Z\d]")
DIGITS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# Medical papers are ruled out by the challenge. Exam forms carry students' photographs.
LEFT_OUT = ("Medical", "EducationTraining")
# These print a ticket number and a booking reference, and the published "invoice number" is sometimes one and sometimes the other.
TWO_NUMBERS = ("BusTicket", "CarBusTicket", "SubwayTicket", "ShipTicket", "AirTicket", "FlightTicket", "FlightItinerary")
# Published labels found wrong by looking at a practice page: this one gave the customer's GSTIN as the seller's.
CORRECTED = {
    "receipts-2_InternetFee_30:gstin": "27AAECJ1496J1Z8",  # published: the customer's
    "receipts-3_TaxiTicket_512:number": "CRN8987169545",  # published with a 4 for the 1
    "receipts-2_TollFee_45:date": "2016-11-11",  # published: the day the ticket expires
    "receipts-2_HotelBill_827:number": "191331",  # published: the booking confirmation, though "Bill No." is printed
    "receipts-1_PurchaseTicket_879:number": "142",  # published: the order, though "Bill No" is printed
    "receipts-3_DiningPurchaseTicket_144:total": "211.50",  # published: the total before the customer's balance, not "Total Due"
    "receipts-1_PurchaseTicket_2046:total": "187.72",  # the same
    "receipts-2_PurchaseTicket_430:number": "245969",  # published with a 5 for the 6
}
# The same bill scanned a second time, found by eye among pages that look alike.
TWICE = {f"real_train_{n}" for n in "00159 00164 00197 00257 00263 00347 00497 00663".split()}
# Patram read these in an early prototype, so they cannot test it now.
SEEN = {"172811933_2_pg24", "172589759_3_pg6", "173645201_1_pg39", "90018407639_OTHERS_v1_pg1"}
EYE = json.loads(Path(__file__).with_name("by_eye.json").read_text())
INDIAN_WILD = set("""cadbc9b575 587028acd6 8d228e75ea 479ba5e383 ea9de309d7 60ac133828 2c9c08f42a 0ed1d367cc 4be910cb91
    e46ec2e276 79a22d45f0 b5af3c9b61 998577c318 3e50339623 10a353ab7a 6446e941fc 5e10e462a2 1d062eaabd
    25e26ee751 82a0f972ff 6f8c97f12f e478fcd5cd d9544f8692 60cdf60178 2cec5cd4a9 8d7179bcb2 4fd902ebbc
    4833e1d897 b9000e4bba 67c10ac3c0 62afa3fa08 5326bd45e6 018af73235 5936232104 45331a50ae 2522b072b9""".split())
# Signs of an Indian page when its label names no country or currency, or the wrong one.
MONEY = re.compile(r"₹|\b[cs]gst\b|\birctc\b|\bfssai\b", re.I)
FIRMS = re.compile(r"^(ola|uber india|rapido|meru|indigo|spicejet|vistara|air india|akasa|go first|goair|redbus|makemytrip|goibibo|ani technologies|easy cabs|irctc)\b", re.I)
PLACES = re.compile(r"\b(india|bengaluru|bangalore|mumbai|delhi|chennai|hyderabad|kolkata|pune|kerala|gujarat|jaipur|ahmedabad|goa|kochi|lucknow)\b", re.I)


def indian(d):
    if d.get("std_curr") == "INR" or str(d.get("place")).split("-")[0].strip().lower() in ("india", "ind", "in") or GSTIN.search(str(d.get("tax_number"))):
        return True
    if MONEY.search(json.dumps(d, ensure_ascii=False)):
        return True
    if d.get("std_curr"):
        return False
    seller = d.get("seller_name") or ""
    seller = str(seller[0]) if isinstance(seller, list) else str(seller)
    ends = [PLACES.search(str(d.get(f))) for f in ("departure", "arrival")]
    return bool(FIRMS.search(seller) or PLACES.search(f"{d.get('place')} {d.get('seller_address')}") or all(ends))


def fetch(address, span=None):
    head = {"User-Agent": "sakshya"} | ({"Range": f"bytes={span[0]}-{span[1]}"} if span else {})
    for wait in (1, 3, 15, 60, 0):
        try:
            with urllib.request.urlopen(urllib.request.Request(address, headers=head), timeout=180) as r:
                return r.read(), r.headers, r.geturl()
        except OSError as e:
            if not wait:
                raise
            asked = str((getattr(e, "headers", None) or {}).get("Retry-After", ""))
            time.sleep(max(wait, min(int(asked), 120) if asked.isdigit() else 0))


def get(address, span=None):
    return fetch(address, span)[:2]


class Remote(io.RawIOBase):
    """A zip on a web server, read piece by piece, so a few hundred pages do not cost a 5 GB download."""

    def __init__(self, address):
        self.address, self.at = address, 0
        self.size = int(get(address, (0, 0))[1]["Content-Range"].split("/")[1])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, to, whence=0):
        self.at = to + (0, self.at, self.size)[whence]
        return self.at

    def readinto(self, buffer):
        n = min(len(buffer), self.size - self.at)
        if n <= 0:
            return 0
        got = get(self.address, (self.at, self.at + n - 1))[0]
        buffer[: len(got)] = got
        self.at += len(got)
        return len(got)


def members(address):
    archive = zipfile.ZipFile(io.BufferedReader(Remote(address), 1 << 20))
    return {i.filename: i for i in archive.infolist() if not i.is_dir() and "__MACOSX" not in i.filename}


def member(address, info):
    raw = get(address, (info.header_offset, info.header_offset + 30 + len(info.filename.encode()) + 4096 + info.compress_size))[0]
    # A one-file zip in memory: the stored bytes with the header the archive gave them.
    start = 30 + int.from_bytes(raw[26:28], "little") + int.from_bytes(raw[28:30], "little")
    body = raw[start : start + info.compress_size]
    data = body if info.compress_type == 0 else zlib.decompress(body, -15)
    if len(data) != info.file_size:
        raise ValueError(info.filename)
    return data


def shrink(page, most=2600):
    """No larger than a scanned sheet with a long side of `most`. A long till roll or several sheets joined into one picture gets as
    many pixels as that sheet, because limiting its long side would leave it too narrow to read."""
    k = max(most / max(page.size), (most * most / 2**0.5 / (page.width * page.height)) ** 0.5)
    return page if k >= 1 else page.resize((max(1, round(page.width * k)), max(1, round(page.height * k))), Image.LANCZOS)


def save(data, target):
    """Turn a phone photo the right way up, drop everything but the pixels, and keep the size a scanner would give."""
    page = shrink(ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB"))
    clean = Image.new("RGB", page.size)
    clean.paste(page)
    clean.save(target, quality=94)


def check_digit(gstin):
    total = 0
    for i, c in enumerate(gstin[:14]):
        v = DIGITS.index(c) * (i % 2 + 1)
        total += v // 36 + v % 36
    return DIGITS[-total % 36] == gstin[14]


def half(group, seed="real-1"):
    """All pages from one seller go to the same side, so the test holds no layout seen in practice."""
    return "practice" if int(hashlib.sha256(f"{seed}:{group}".encode()).hexdigest(), 16) % 100 < 35 else "test"


def rank(key):
    return hashlib.sha256(f"real-1:{key}".encode()).hexdigest()


def question(source, doc, field, gold, group, also=(), **meta):
    ask, kind = ASK[field]
    gold = CORRECTED.get(f"{doc}:{field}", gold)
    return dict(id=f"{doc}:{field}", doc=doc, set=f"real-{source}", split=half(group), group=rank(group)[:12], rank=0, images=[f"{doc}.jpg"], question=ask, kind=kind,
                gold=gold, scale="", meta=meta | ({"also": [a for a in also if a]} if any(also) else {}))


def never(source, doc, group):
    """One question in ten asks for something the page does not have."""
    n = int(rank(doc + "never"), 16)
    return [question(source, doc, ("passport", "chassis")[n // 10 % 2], None, group)] if n % 10 < 3 else []


def by_eye(source, doc, boxes):
    """Questions for a page whose publisher typed no answers. `boxes` maps each field to where the value is, or to None.

    A seller is known by the tax number on its pages. Practice sellers' pages were read by eye before Patram saw any of them.
    A page whose tax number could not be read may belong to any seller, so it stays in the test half and is marked."""
    seller = EYE["sellers"].get(doc)
    if seller and half(seller) == "practice":
        values = EYE["values"].get(doc, {})
        asked = [question(source, doc, f, values[f], seller, **({"box": b} if b else {})) for f, b in boxes.items() if f in values]
        return asked + [q for q in never(source, doc, seller) if asked and q["id"].endswith("passport")]
    return [question(source, doc, f, None, seller or doc, **({"box": b} if b else {}) | ({} if seller else {"seller_unknown": True}))
            | {"unlabelled": True, "split": "test"} for f, b in boxes.items()]


def fetch_all(jobs, images):
    """jobs: (file name, function returning its bytes). Returns the names that arrived, one copy of each distinct page."""
    def one(job):
        name, load = job
        try:
            if not (images / name).exists():
                save(load(), images / name)
            return name, hashlib.sha256((images / name).read_bytes()).hexdigest()
        except Exception as e:
            print("skipped", name, type(e).__name__, str(e)[:80])

    with ThreadPoolExecutor(10) as pool:
        got = [x for x in pool.map(one, jobs) if x]
    seen, keep = set(), set()
    for name, digest in sorted(got):
        if digest not in seen:
            seen.add(digest)
            keep.add(name)
    return keep


def receipts(images, few):
    """ReceiptBench: real bills and tickets with paid, reviewed labels. Every Indian page, and a sample of the rest."""
    archive = zipfile.ZipFile(io.BytesIO(get(RECEIPTS.format("json"))[0]))
    labels = {Path(n).stem: json.loads(archive.read(n).decode("utf-8-sig")) for n in archive.namelist() if n.endswith(".json") and "__MACOSX" not in n}
    pages = {Path(n).stem: i for n, i in members(RECEIPTS.format("image")).items()}
    kind = lambda k: re.sub(r"^\d+_|_\d+$", "", k)
    usable = sorted((k for k in labels if k in pages and kind(k) not in LEFT_OUT), key=rank)
    here = [k for k in usable if indian(labels[k])][: few or None]
    away = [k for k in usable if not indian(labels[k])][: few or 500]
    keep = fetch_all([(f"receipts-{k}.jpg", lambda k=k: member(RECEIPTS.format("image"), pages[k])) for k in here + away], images)
    out, dropped = [], collections.Counter()
    for k in here + away:
        doc, d = f"receipts-{k}", labels[k]
        if f"{doc}.jpg" not in keep:
            dropped["same page twice or unreadable"] += 1
            continue
        source = "india" if k in set(here) else "abroad"
        seller = d.get("seller_name") or [""]
        group = text(seller[0] if isinstance(seller, list) else seller).split(" ")[0] or k
        q = lambda f, gold, also=(): question(source, doc, f, gold, group, also, sort=kind(k))
        # An empty label does not prove the page lacks the value, so it asks nothing.
        total = str(d.get("std_total") or "").replace(",", "")
        if number(total) and number(total) > 0:
            out.append(q("total", total))
        if date(d.get("std_invoice_time")):
            out.append(q("date", d["std_invoice_time"], [str(d.get("orig_invoice_time") or "").strip()]))
        if str(d.get("invoice_number") or "").strip() and kind(k) not in TWO_NUMBERS:
            out.append(q("number", str(d["invoice_number"]).strip()))
        gstin = GSTIN.search(str(d.get("tax_number") or "").upper().replace(" ", ""))
        if gstin and check_digit(gstin.group()):
            out.append(q("gstin", gstin.group()))
        elif gstin:
            dropped["GSTIN label fails its own check digit"] += 1
        out += never(source, doc, group)
    print("receipts left out:", dict(dropped))
    return out


def grocery(images, few):
    """Photographs of real Indian wholesale tax invoices. Published without answers, so these are read and audited separately."""
    path = images / "grocery.zip"
    if not path.exists():
        path.write_bytes(get(KAGGLE + GROCERY)[0])
    archive = zipfile.ZipFile(path)
    names = sorted((n for n in archive.namelist() if n.lower().endswith(".jpg") and "__MACOSX" not in n), key=rank)[: few or None]
    label = lambda n: "grocery-" + Path(n).stem
    # One archive handle is not safe across threads, so each page is read before it is handed over.
    keep = set()
    for i in range(0, len(names), 20):
        keep |= fetch_all([(label(n) + ".jpg", lambda b=archive.read(n): b) for n in names[i : i + 20]], images)
    # With no seller labels, one shop's layout could land on both sides, so none of these are for practice.
    return [question("grocery", label(n), f, None, label(n)) | {"unlabelled": True, "split": "test"}
            for n in names if label(n) + ".jpg" in keep for f in ("total", "date", "number", "gstin", "buyer_gstin", "taxable")]


def kaggle(name):
    """Every page of a Kaggle dataset, read out of its one zip: asking for files one at a time is soon refused."""
    address = fetch(KAGGLE + name, (0, 0))[2]  # the storage address behind the download link
    return address, members(address)


def tractors(images, few):
    """Scans of real quotations from tractor dealers across India, often filled in by hand and often not in English.
    The publisher greyed out the customers. Published without the answers we need."""
    address, files = kaggle(TRACTORS)
    names = sorted((n for n in files if n.endswith(".png") and Path(n).stem not in SEEN), key=rank)[: few or None]
    label = lambda n: "tractors-" + Path(n).stem
    keep = fetch_all([(label(n) + ".jpg", lambda n=n: member(address, files[n])) for n in names], images)
    return [q for n in names if label(n) + ".jpg" in keep
            for q in by_eye("tractors", label(n), dict.fromkeys(("total", "date", "quotation", "gstin", "power")))]


def chemist(images, few):
    """Scans of real GST invoices from medicine wholesalers, mostly to one shop: trade papers, not patients' records.
    The publisher drew a box round each value without typing it, so the box says where the right answer is."""
    address, files = kaggle(CHEMIST)
    listed = [n for n in files if n.startswith("archived/")]  # the rest of that dataset is drawn by a computer
    boxes = {Path(n).stem: n for n in listed if n.endswith(".txt")}
    names = sorted((n for n in listed if n.endswith(".jpg") and Path(n).stem in boxes and Path(n).stem not in TWICE), key=rank)[: few or 400]
    keep = fetch_all([(f"chemist-{Path(n).stem}.jpg", lambda n=n: member(address, files[n])) for n in names], images)
    with ThreadPoolExecutor(10) as pool:
        marks = dict(zip(names, pool.map(lambda n: member(address, files[boxes[Path(n).stem]]).decode(), names)))
    out = []
    for n in names:
        doc = f"chemist-{Path(n).stem}"
        rows = [[float(x) for x in l.split()] for l in marks[n].splitlines() if l.strip()]
        boxes = {}
        for f, c in (("date", 0), ("gstin", 1), ("number", 2), ("total", 7)):
            found = [r[1:5] for r in rows if int(r[0]) == c and len(r) == 5]
            if f"{doc}.jpg" in keep and len(found) == 1:
                x, y, w, h = found[0]
                boxes[f] = [round(v, 5) for v in (x - w / 2, y - h / 2, x + w / 2, y + h / 2)]
        out += by_eye("chemist", doc, boxes)
    return out


def wild(images, few):
    """The Indian receipts in WildReceipt, a set of receipt photos from the web. We picked them out by eye."""
    path = images / "wild.tar"
    if not path.exists():
        path.write_bytes(get(WILD)[0])
    out = []
    with tarfile.open(path) as archive:
        rows = [json.loads(l) for part in ("train", "test") for l in archive.extractfile(f"wildreceipt/{part}.txt").read().decode().splitlines()]
        rows = sorted((r for r in rows if Path(r["file_name"]).stem[:10] in INDIAN_WILD), key=lambda r: rank(r["file_name"]))[: few or None]
        name = lambda r: "wild-" + Path(r["file_name"]).stem[:10]
        pages = {name(r): archive.extractfile("wildreceipt/" + r["file_name"]).read() for r in rows}
    keep = fetch_all([(f"{k}.jpg", lambda b=b: b) for k, b in pages.items()], images)
    for r in rows:
        said = lambda k: [a["text"] for a in r["annotations"] if a["label"] == k]
        group = text((said(1) or [name(r)])[0])
        totals = {number(v): v for v in (re.sub(r"^\D+", "", v) for v in said(23)) if number(v)}
        dates = {date(v): v for v in (v.strip("-. ") for v in said(7)) if date(v)}
        if f"{name(r)}.jpg" not in keep:
            continue
        # Two different labelled totals, or none, asks nothing.
        out += [question("wild", name(r), f, next(iter(v.values())), group) for f, v in (("total", totals), ("date", dates)) if len(v) == 1]
        out += never("wild", name(r), group)
    return out


def adbuys(images, few):
    """Orders and invoices that American television stations filed with their regulator. First page only."""
    import pypdfium2

    rows = [json.loads(l) for l in gzip.decompress(get(ADBUYS + "dataset.jsonl.gz")[0]).splitlines()]
    rows = sorted(rows, key=lambda r: rank(r["filename"]))[: few or 300]

    def first(name):
        page = pypdfium2.PdfDocument(get(ADBUYS + "pdfs/" + urllib.parse.quote(name))[0])[0]
        flat = io.BytesIO()
        page.render(scale=150 / 72).to_pil().convert("RGB").save(flat, "PNG")
        return flat.getvalue()

    for r in rows:  # pdfium is not safe across threads
        target = images / f"adbuys-{Path(r['filename']).stem}.jpg"
        if not target.exists():
            save(first(r["filename"]), target)
    out = []
    for r in rows:
        doc = f"adbuys-{Path(r['filename']).stem}"
        found = {n: v for n, v in r["annotations"] if isinstance(n, str)}
        group = text((found.get("property") or [[doc]])[0][0])
        for f, name in (("contract", "contract_num"), ("gross", "gross_amount")):
            values = {" ".join(v[0].split()) for v in found.get(name, [])}
            if len(values) == 1 and any(v[1][0] == 0 for v in found[name]):
                gold = values.pop()
                if f == "contract" or number(gold):
                    out.append(question("adbuys", doc, f, gold, group))
        out += never("adbuys", doc, group)
    return out


# These pages print somebody's Aadhaar number. We noticed after the test was scored, and took them out of the exam.
AADHAAR = {"receipts-2_HotelBill_294", "tractors-172677667_2_pg30", "tractors-173224947_2_pg17",
           "chemist-real_test_00016", "chemist-real_train_00252", "chemist-real_train_00255", "chemist-real_train_00256"}


def tidy(value):
    """The value without what is printed around it: its label ("Inv. No.:17538"), a stray stroke ("2410562 /"), the way of paying
    ("RDB19123 /Credit"), a note in brackets, a weekday, or the nd of "Feb 22nd 2024". Its own letters and digits stay."""
    s = re.sub(r"^[A-Za-z][A-Za-z. ]*[:#]\s*(?=\S*\d)", "", str(value).strip())
    s = re.sub(r"(?i)^(?:mon|tues?|wed(?:nes)?|thu(?:rs)?|fri|sat(?:ur)?|sun)(?:day)?,?\s+(?=\w)", "", s)
    # The hour after a date: 09:53:43 HRS, 11:36 am, 12:14 (GMT+7)
    s = re.sub(r"(?i)(?<=\d)[,\s]+\d{1,2}:\d\d(?::\d\d)?\s*(?:[ap]\.?m\.?|hrs?\.?|hours)?\s*(?:\(?(?:GMT|UTC)[^)]*\)?)?$", "", s)
    s = re.sub(r"\s*\[[^\]]*\]$|\s+/\s*(?:[A-Za-z]+)?$|\s+\|$|\s*/\s*(?=\d{1,2}:\d{2}\b)", " ", s).strip()
    s = re.sub(r"(?i)\b(\d{1,2})(?:st|nd|rd|th)\b", r"\1", s)
    s = re.sub(r"\b(\d{1,2} [A-Za-z]{3,9}),? (?=\d{4}\b)", r"\1 ", s)
    return re.sub(r"\b([A-Za-z]{3,9} \d{1,2}) (?=\d{4}\b)", r"\1, ", s)


CURRENCY = r"(?:(?:approx\.?|[A-Z]{0,3}[₹$€£]|Rs|Rp|INR|L\.?E|[A-Z]{3}(?=[\s\d]))\.?\s*)+"


def comma(value):
    """The number in an amount, without currency, /- or HP. 1,35 is one and thirty-five hundredths, since no country groups the last
    two digits, and Rp365.000 is grouped with dots."""
    s = re.sub(r"(?i)[\s-]*(/[-=]+|h\.?\s?p\.?)$|(?<=\d)-$", "", str(value).strip())  # 8,25,000/- and 47 HP and 10,00,000-
    s = re.sub(r"(?<=\d{3})(?:-|\s=\s)00$", "", s)  # 800000-00
    rupiah = re.match(r"(?:Rp|IDR)", s)
    s = re.sub(r"(?<=\d)\s?(?:[A-Z]{3}|(?<=\.\d\d)[A-Z])$", "", re.sub(f"^{CURRENCY}(?=[\\d.])", "", s))  # EGP 417.00, 871,700 IDR and 8.10W
    if rupiah and re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s):
        return s.replace(".", "")
    return re.sub(r"\.(?=.*,)", "", s).replace(",", ".") if re.search(r"\d,\d{2}\D*$", s) else s


def day(value):
    """A date in the forms receipts print: JANUARY 30,2018 and 07 FEBRUARY 18 and 26 Januari 2024 and 110ct23."""
    s = re.sub(r"(?<=\d)0(?=ct)", "O", tidy(value), flags=re.I)
    m = re.fullmatch(r"(?i)(\d{1,2})[\s,.-]*([a-z]{3,9})[\s,.-]*(\d{4}|\d{2})", s)
    n = re.fullmatch(r"(?i)([a-z]{3,9})[\s.]*(\d{1,2})\s*,\s*(\d{4})", s)
    d, name, y = m.groups() if m else (n[2], n[1], n[3]) if n else (0, "", 0)
    return date(value) or date(tidy(value)) or (date(f"{d} {name[:3]} {y}") if name else None)


def bare(value, gold):
    """Ola prints CRN before its ride numbers, and the published labels sometimes leave it out."""
    m = re.fullmatch(r"(CRN)(\d{5,})", tidy(value))
    return bool(m) and m[2] == str(gold).strip()


def alike(a, b):
    """Do two readings state the same value? The kind is judged from the values, because a user's question does not name one."""
    if a is None or b is None:
        return False
    if re.sub(r"\s+", "", str(a)).casefold() == re.sub(r"\s+", "", str(b)).casefold():
        return True
    a, b = tidy(a), tidy(b)
    x, y = day(a), day(b)
    if x and y:
        return x == y
    x, y = number(comma(a)), number(comma(b))
    # A long run of digits is a code: 0123 and 123 are different bills.
    return x is not None and x == y and not (str(a).strip().startswith("0") ^ str(b).strip().startswith("0")) if x is not None and y is not None else text(a) == text(b)


def right(q, status, value):
    """Does an answer match the published label? A date also counts when it is copied exactly as printed."""
    if status == "faulty":
        return bool((q.get("meta") or {}).get("conflict"))
    if q["gold"] is None:
        return status == "absent"
    if status != "answered":
        return False
    if str(value) == str(q["gold"]):
        return True
    if q["kind"] == "number":
        value = comma(value)
    if q["kind"] == "date":
        return day(value) is not None and day(value) == day(q["gold"]) or any(text(value) == text(a) for a in (q.get("meta") or {}).get("also", []))
    if q["kind"] == "text" and (bare(value, q["gold"]) or GSTIN.fullmatch(str(q["gold"])) and re.sub(r"\s", "", value) == q["gold"]):
        return True
    return same(value, "", q["gold"], "", q["kind"]) or same(tidy(value), "", q["gold"], "", q["kind"])


def main():
    sources = dict(receipts=receipts, wild=wild, tractors=tractors, chemist=chemist, grocery=grocery, adbuys=adbuys)
    p = argparse.ArgumentParser()
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sources", nargs="+", choices=sources, default=list(sources))
    p.add_argument("--few", type=int, default=0, help="only this many pages from each source")
    a = p.parse_args()
    a.images.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.sources:
        items = [q for q in sources[name](a.images, a.few) if q["doc"] not in AADHAAR]
        for side in ("practice", "test"):
            rows = [q for q in items if q["split"] == side]
            (a.out / f"{name}-{side}.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in rows))
            c = collections.Counter((q["set"], q["id"].rsplit(":", 1)[1]) for q in rows)
            print(name, side, len({q["doc"] for q in rows}), "pages,", len(rows), "questions", {f"{s[5:]} {f}": n for (s, f), n in sorted(c.items())}, flush=True)


if __name__ == "__main__":
    main()
