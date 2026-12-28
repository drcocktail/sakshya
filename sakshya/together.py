"""When pages of one document give different answers, let Patram read them together.

A filing can show its contract dates on page 1 and one week's dates on page 2. Read one page at a time, that looks the same as two bills
merged into one file. Three things have to hold before a page's answer is taken:

  1. The print itself says the pages belong together: "Page 1 of 2", "Page 2 of 2", in order, with none that disagrees. Patram also reads
     each page's own document number, and no two of those may differ: merged bills can carry matching page numbers by chance.
  2. Patram, shown every page at once, gives the same answer five times out of five, and one page already gave it with full confidence.
  3. That answer is the first confident page's, or Patram also picks it out of cut-outs of all the candidates, in both orders.

A page whose doubt is about whether it is true (sums, check digit, a struck-out line) is never settled here, and nor are two pages that are
each a complete bill with their own sums.
"""

import asyncio
import json
import re
import zlib

from PIL import Image

from sakshya import agree

MOST_PAGES = 4
PAGE = re.compile(r"(?i)\bpage\s*:?\s*(\d{1,2})\s*(?:of|/)\s*(\d{1,2})\b")
UNSURE = ("the reads give different answers", "the reads disagree on whether the page shows it", "the page has a place for it",
          "a close look did not show the same characters")
WHOLE = ("These are the {n} pages of one document, in order. Question about the whole document: {q}\n\nReturn only JSON"
         ' {{"answer": value copied exactly as printed}}. Use null if no page shows it.')
PICK = ("These {n} pieces are cut from different places of one document. Each holds a value:\n{list}\n\nQuestion about the whole document: {q}\n\n"
        "Read the printed words around each value. Which piece answers the question exactly? Reply with only its number, or 0 if none does.")


OWN = ("What is this document's own number: its invoice, bill, order or contract number? Not a customer, tax, phone or account number.\n\nReturn only JSON"
       ' {"answer": value copied exactly as printed}. Use null if this page does not show it.')


def same(a, b):
    return a is not None and b is not None and (agree.same(a, b) or agree.same(b, a))


def page_number(lines):
    """(page, of how many) as printed, or None when it is not printed or the page prints more than one."""
    texts = [str(x[0]) for x in (lines or ())]
    found = {tuple(map(int, m)) for t in texts for m in PAGE.findall(t)} or {tuple(map(int, m)) for m in PAGE.findall(" ".join(texts))}
    return next(iter(found)) if len(found) == 1 else None


def one_document(numbers):
    """At least one page prints its number, and every number printed fits its place in the file."""
    return any(numbers) and all(m is None or tuple(m) == (i, len(numbers)) for i, m in enumerate(numbers, 1))


def number_key(v):
    return str(v).upper().replace("O", "0").replace("I", "1").replace("L", "1").strip()


def one_number(owns):
    """At least one page shows the document's number, and the rest show the same one, the same one with an ending ("379098-1"), or none."""
    keys = sorted({number_key(v) for v in owns if v is not None}, key=len)
    return bool(keys) and all(re.fullmatch(re.escape(keys[0]) + r"(?:[^A-Z0-9].*)?", k) for k in keys)


def own_numbers(calls, pages):
    return [agree.given(calls.get(f"own {i}", {}).get("raw", "")) for i in range(1, pages + 1)]


def values(states):
    """Every different value read on any page, as (page, value)."""
    out = []
    for s in states:
        for v in [s["answer"], s["candidate"], *(r["value"] for r in s["rivals"])]:
            if v is not None and not any(same(v, w) for _, w in out):
                out.append((s["page"], v))
    return out


def worth_asking(states, pages_total, numbers):
    """Only pages that disagree about what is printed, in one numbered document that was read in full."""
    if not 2 <= len(states) <= MOST_PAGES or len(states) != pages_total or not one_document(numbers):
        return False
    if any(s["status"] == "faulty" or (s["status"] == "person" and not s["why"].startswith(UNSURE)) for s in states):
        return False
    bills = [s["summary"]["grand_total"] for s in states if s["summary"] and s["summary"]["closes"]]
    return len(set(bills)) < 2 and any(s["status"] == "answered" for s in states)


def nearby(image, lines, value):
    """The strip of the page around a value, wide enough to show what stands next to it."""
    at = agree.spots(lines, value)
    if not at:
        return None
    _, y0, _, y1 = at[0][1]
    w, h = image.size
    reach, middle = max(0.12 * h, 4 * (y1 - y0)), (y0 + y1) / 2
    cut = image.crop((0, int(max(0, middle - reach)), w, int(min(h, middle + reach))))
    k = max(1, min(2.0, 1700 / w))
    return cut.resize((round(cut.width * k), round(cut.height * k)), Image.LANCZOS) if k != 1 else cut


async def look(ask, question, states, pages):
    """The reads that `decide` needs. pages is [(image, lines)]. `ask` takes (images, prompt, limit, confidence, heat, seed)."""
    cuts = []
    for page, v in values(states)[:5]:
        cut = await asyncio.to_thread(nearby, *pages[page - 1], v)
        if cut is not None:
            cuts.append((v, cut))
    cuts, jobs = cuts[:4], {}
    if len(cuts) > 1:
        for name, order in (("pick", cuts), ("pick back", cuts[::-1])):
            listed = "\n".join(f"{i}: {v}" for i, (v, _) in enumerate(order, 1))
            jobs[name] = ([c for _, c in order], PICK.format(n=len(order), q=question, list=listed), 4)
    whole = [im for im, _ in pages]
    prompt = WHOLE.format(n=len(whole), q=question)
    jobs["whole 0"] = (whole, prompt, 60)
    # Each document gets its own seeds. With the same four for all, one unlucky seed turned most of them away at once.
    seed = zlib.crc32(json.dumps([question, [[x[0] for x in lines] for _, lines in pages]]).encode()) % 10**9
    jobs |= {f"whole {i}": (whole, prompt, 60, False, 0.7, seed + i) for i in range(1, 5)}
    jobs |= {f"own {i}": ([im], OWN, 60) for i, im in enumerate(whole, 1)}
    got = await asyncio.gather(*(ask(*j) for j in jobs.values()))
    return dict(cuts=[v for v, _ in cuts], numbers=[page_number(lines) for _, lines in pages], calls={k: dict(raw=g["raw"]) for k, g in zip(jobs, got)})


def picked(calls, name, cuts):
    m = re.search(r"\d+", calls.get(name, {}).get("raw", ""))
    return cuts[int(m[0]) - 1] if m and 0 < int(m[0]) <= len(cuts) else None


def decide(states, pages_total, reads):
    """The answer the pages give together, or None. It uses only saved reads, so anyone can settle them again."""
    if not reads or not worth_asking(states, pages_total, reads["numbers"]):
        return None
    calls, cuts = reads["calls"], reads["cuts"]
    if not all(f"own {i}" in calls for i in range(1, pages_total + 1)) or not one_number(own_numbers(calls, pages_total)):
        return None
    whole = [agree.given(calls.get(f"whole {i}", {}).get("raw", "")) for i in range(5)]
    v = whole[0]
    if not all(same(v, w) for w in whole):
        return None
    sure = [s["answer"] for s in states if s["status"] == "answered"]
    one, two = picked(calls, "pick", cuts), picked(calls, "pick back", cuts[::-1])
    if any(same(v, s) for s in sure) and (same(v, sure[0]) or (same(v, one) and same(v, two))):
        return next(s for s in sure if same(v, s))
    return None
