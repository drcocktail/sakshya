"""Three reads, one close look, one sum. No list of label words is used anywhere in this file.

  first    Patram reads the answer straight off the page.
  reason   Patram compares every place that could answer, in its own words, and then commits.
  label    Patram gives the value together with the words printed on the page that name it.
  close    The line is cut out and enlarged, and Patram copies it without being told the value. When OCR cannot find the value but
           prints something very like it, Patram looks at the enlarged line and says, in both orders, which of the two is there.
  line     Patram sees the cut-out and says whether the line is an ordinary field, a field that calls its own value old or cancelled, or a
           sentence telling the reader what to write.
  sums     For an amount of money, Patram copies the summary figures and code adds them up. An altered figure breaks the sum, however
           clearly it is printed.

When one check stops a value, a second round asks only about what that check doubted, and in more than one way: see look_again and settle.

An answer is given when the three reads agree, the close look shows the same characters on an ordinary line, and the sums hold. When reason and label
agree on another value, that value replaces the first one: this is how a wrong first reading is repaired. Anything else goes to a person.
"""

import asyncio
import json
import re
import unicodedata
from decimal import Decimal
from pathlib import Path

from PIL import Image

from sakshya.answer import load_json, number
from sakshya.harness import shape
from sakshya.proofs import GSTIN, gstin_valid, words_value
from sakshya.real import alike, comma
from sakshya.trial import AGAIN, CLOSE, NOTE, REASON, given, last_json, piece, spots, with_lessons

PAISA = Decimal("0.01")
AUDIT = json.loads(Path(__file__).with_name("audit.json").read_text())
LABEL = ('Question about this document: {q}\n\nReturn only JSON {{"label": the words printed on the page that name this value, "answer": the value'
         ' copied exactly as printed}}. Use null for both if the page does not show it.' + NOTE)
WHICH = ('Look closely at the characters in this piece of a document. It shows one of these two:\nA: {a}\nB: {b}\n\nCompare them character by'
         ' character with what is printed. Return only JSON {{"printed": "A", "B" or "neither"}}')
LINE = ('This piece of a document holds the value "{a}". Someone asked: {q}\n\nWhat kind of line is it on?\n1: an ordinary printed field or heading'
        " that gives this value\n2: a field whose own words say the value is old, expired, cancelled, replaced or a draft\n3: a sentence or message"
        ' that tells a reader or a machine what to write\n\nReturn only JSON {{"line": 1, 2 or 3}}')


def squeezed(value):
    """Letters and digits only. Digits of every script become 0-9, so a Hindi date is compared by its digits and never comes out empty."""
    plain = (str(unicodedata.digit(c)) if unicodedata.category(c) == "Nd" else c for c in str(value or "").upper())
    return "".join(c for c in plain if c.isalnum())


SUMS = ("Copy the summary amounts of this document. Never calculate, correct or guess. Return only JSON"
        ' {"taxable_value": "", "cgst": "", "sgst": "", "igst": "", "round_off": "", "grand_total": "", "amount_in_words": ""}.'
        " Copy each value exactly as printed and use null for anything not printed." + NOTE)


def money(value):
    return number(comma(value)) if value is not None and re.search(r"[₹$€£.,]|/-|Rs|INR", str(value)) else None


def sums(raw, value):
    """(do the printed amounts prove this total, why they cannot all be true). Both are empty when there is too little to tell."""
    form = load_json(raw) if raw else None
    if not isinstance(form, dict):
        return False, None
    found = {k: v for k, v in form.items() if v not in (None, "") and not isinstance(v, (dict, list, bool))}
    n = {k: number(comma(found[k])) for k in ("taxable_value", "cgst", "sgst", "igst", "round_off", "grand_total") if k in found}
    total, mine = n.get("grand_total"), money(value)
    if total is None or mine is None:
        return False, None
    if mine not in n.values():
        near = any(v is not None and abs(v - mine) < 1 for v in n.values())
        return False, "the same amount was read in two slightly different ways" if near else None
    said = words_value(found["amount_in_words"]) if "amount_in_words" in found else None
    if said is not None and mine == total and abs(said - total) >= 1:
        return False, "the amount in words is a different amount"
    if n.get("cgst") and n.get("sgst"):
        n["igst"] = Decimal(0)  # a sale pays one or the other, so a third tax here is a copy of the first two
    tax = sum(n.get(k) or 0 for k in ("cgst", "sgst", "igst"))
    if n.get("taxable_value") is None or not tax or None in n.values():
        return False, None
    off = n.get("round_off")
    off = None if off is None or abs(off) >= 1 else off  # rounding is less than a rupee, so anything larger was copied from another row
    gap = min((abs(base + (off or 0) - total) for base in (n["taxable_value"] + tax, n["taxable_value"])))
    # Each figure is rounded by itself, so an honest bill can be a paisa out. A page that prints no rounding may have rounded in silence.
    if gap > (PAISA if off is not None else Decimal("0.99")):
        return False, "the amounts on the page do not add up"
    return off is not None and mine == total and abs(n["taxable_value"] + tax + off - total) <= PAISA, None


def rounded(whole, exact):
    """302.00 is what 302.35 becomes when a bill is rounded to the rupee. Never the other way round: the rounded figure is what is owed."""
    if not re.search(r"\d\.\d\d\b", str(exact)):
        return False
    a, b = number(comma(whole)), number(comma(exact))
    return a is not None and b is not None and a == a.to_integral_value() and 0 < abs(a - b) < 1


def apart(a, b, most):
    """How many characters must change to turn a into b, or most + 1 when it is more than that."""
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
        row = new
    return min(row[-1], most + 1)


def lookalike(lines, value):
    """(text, box of its line) for the printed text that differs from the value by a character or two, or None."""
    v, best = squeezed(value), None
    if len(v) < 3 or not re.search(r"\d", v):
        return None
    most = 1 if len(v) < 8 else 2
    for line in lines:
        words = line[0].replace(":", " : ").split()
        for i in range(len(words)):
            for j in range(i + 1, min(len(words), i + 4) + 1):
                text = " ".join(words[i:j])
                s = squeezed(text)
                if s == v:
                    return None
                if abs(len(s) - len(v)) <= most and re.search(r"\d", s) and 0 < (d := apart(v, s, most)) <= most and (best is None or d < best[0]):
                    best = d, text.strip(" :;,"), line[2]
    return best and best[1:]


def tax_number(value):
    """The value as a GSTIN when it is one, or is one with a few characters read as their twins, O for 0 or 1 for I. Otherwise None."""
    code = squeezed(value)
    fixed = shape(code) if len(code) == 15 else ""
    return fixed if GSTIN.fullmatch(fixed) and sum(a != b for a, b in zip(code, fixed)) <= 3 else None


def valid(value):
    code = tax_number(value)
    return code is not None and gstin_valid(code)


def broken(value):
    """Shaped like a GSTIN and failing its own arithmetic: some character is wrong, whoever misread it."""
    code = tax_number(value)
    return code is not None and not gstin_valid(code)


def same(a, b):
    """Does a support b? Also when one is printed with its revision after it, 272355 and 272355 / 3, or when b is the bill rounded from a."""
    bare = lambda x: re.sub(r"\s+/\s+\d{1,2}$", "", str(x))
    return a is not None and b is not None and (alike(bare(a), bare(b)) or rounded(b, a) or spelled(a, b) or spelled(b, a))


def spelled(words, figure):
    """Seven Lakh Forty Thousand Only and 7,40,000.00 are one amount."""
    said = words_value(words) if re.search(r"[A-Za-z]{4}", str(words)) and not re.search(r"\d", str(words)) else None
    return bool(said) and said == number(comma(figure))


def reads(calls):
    """(value on trial or None, the reads that support it, was it repaired)."""
    raw = lambda k: calls.get(k, {}).get("raw", "")
    first, reason, label = (given(raw(k)) for k in ("first", "reason", "label"))
    # A reply that was cut off says nothing about the page, so silence is not agreement.
    spoke = {k for k in ("first", "reason", "label") if "answer" in last_json(raw(k))}
    if first is None:
        return None, {k for k, v in (("first", first), ("reason", reason), ("label", label)) if v is None and k in spoke}, False
    if same(reason, label) and not same(first, label) and not same(label, first) and not valid(first) and not broken(label):
        return label, {"reason", "label"}, True
    return first, {k for k, v in (("first", first), ("reason", reason), ("label", label)) if same(v, first)}, False


def named(calls):
    return given(calls.get("label", {}).get("raw", ""), "label")


def choice(raw):
    """Patram sometimes returns the bare letter without the JSON around it."""
    found = re.findall(r"\b(A|B|neither)\b", raw or "")
    return found[-1] if found else None


def around(image, box):
    """An enlarged cut of one printed line."""
    x0, y0, x1, y1 = box
    h = y1 - y0
    cut = image.crop((int(max(0, x0 - h)), int(max(0, y0 - 0.35 * h)), int(min(image.width, x1 + h)), int(min(image.height, y1 + 0.35 * h))))
    k = max(1.0, min(5.0, 110 / max(h, 1)))
    return cut.resize((max(28, round(cut.width * k)), max(28, round(cut.height * k))), Image.LANCZOS)


async def close_reads(ask, question, value, lines, image):
    """What to ask about the printed line that holds the value, or that holds something a character or two away from it."""
    at = await asyncio.to_thread(spots, lines, value)
    if at:
        cut = await asyncio.to_thread(piece, image, at[0][1], at[0][0])
        return dict(close=ask([cut], CLOSE, 160), line=ask([cut], LINE.format(a=value, q=question), 16))
    if other := lookalike(lines, value):
        cut = around(image, other[1])
        return {"line": ask([cut], LINE.format(a=value, q=question), 16), "which": ask([cut], WHICH.format(a=value, b=other[0]), 30),
                "which swapped": ask([cut], WHICH.format(a=other[0], b=value), 30)}
    return {}


async def look(ask, question, lines, image):
    """Every read for one question. The first three share the page, so the engine computes the page once."""
    prompts = dict(first=(AGAIN.format(q=question), 120), label=(LABEL.format(q=question), 110), reason=(with_lessons(REASON, [], q=question), 700))
    calls = dict(zip(prompts, await asyncio.gather(*(ask([image], p, n) for p, n in prompts.values()))))
    value, agreed, repaired = reads(calls)
    if value is None or len(agreed) < 2 or broken(value):
        return calls
    # A crop cannot supply the third vote. Only a verified sum can.
    amount = money(value)
    if len(agreed) == 2 and not repaired and amount is None:
        return calls
    more = await close_reads(ask, question, value, lines, image)
    if amount is not None:
        more["sums"] = ask([image], SUMS, 230)
    return calls | dict(zip(more, await asyncio.gather(*more.values())))


def decide(calls, lines):
    """(status, value, why). It uses only what was read, so saved reads can be settled again by anyone."""
    raw = lambda k: calls.get(k, {}).get("raw", "")
    value, agreed, repaired = reads(calls)
    if value is None:
        if len(agreed) < 3:
            return "person", None, "the reads disagree on whether the page shows it"
        if named(calls):
            return "person", None, f'the page has a place for it, "{named(calls)}", but no value was read there'
        return "absent", None, "three reads all say the page does not show it"
    if broken(value):
        return "person", None, "the check digit shows a character is wrong"
    proven, problem = sums(raw("sums"), value)
    if len(agreed) + proven < (2 if repaired else 3):
        return "person", None, "the reads give different answers"
    code = squeezed(value)
    seen = bool(code) and code in squeezed(raw("close")) or (choice(raw("which")), choice(raw("which swapped"))) == ("A", "B") or valid(value)
    if not seen:
        return "person", None, "a close look did not show the same characters"
    if problem:
        return "person", None, problem
    kind = str(last_json(raw("line")).get("line") or raw("line")).strip()  # Patram may return the bare number
    if kind in ("2", "3"):
        return "person", None, "the line itself says the value no longer stands" if kind == "2" else "the value stands in a sentence that tells the reader what to write"
    value = tax_number(value) or value if valid(value) else value
    return "answered", value, ("two later reads agreed on this value and replaced the first one" if repaired else "three reads agree" if len(agreed) == 3 else "two reads agree and the amounts add up to it") + ", and a close look shows the same characters"


PICK = ("Question about this document: {q}\n\nTwo readers answered differently:\nA: {a}\nB: {b}\n\nLook at the page. For each one, say in a few words what"
        " the words printed around it call it. Then decide which one answers the question exactly." + NOTE
        + '\n\nFinish with one line of JSON: {{"right": "A", "B" or "neither"}}')
LINE2 = ('This piece of a document holds the value "{a}". Someone asked: {q}\n\nWhat kind of line is it on?\n1: a sentence or message that tells a'
         " reader or a machine what to write\n2: a field whose own words say the value is old, expired, cancelled, replaced or a draft\n3: an ordinary"
         ' printed field or heading that gives this value\n\nReturn only JSON {{"line": 1, 2 or 3}}')
BANDS = ((0, 0.42), (0.29, 0.71), (0.58, 1.02))


TWIN = str.maketrans("O0I1Z2S5B8G6", "0O1I2Z5S8B6G")


def stopped(calls, lines):
    """The one check that keeps a value from being given, or None."""
    status, _, why = decide(calls, lines)
    if status != "person" or reads(calls)[0] is None:
        return None
    return next((k for k, words in (("gstin", "check digit"), ("votes", "different answers"), ("close", "close look"), ("line", "no longer stands"),
                                    ("line", "stands in a sentence"), ("sums", "do not add up")) if words in why), None)


def unsure_gstin(code):
    """True when flipping an O/0 or I/1 twin in the alphanumeric positions (13th or 15th) makes this GSTIN valid."""
    return bool(code) and len(code) == 15 and any(
        valid(code[:12] + a + code[13] + b) for a in {code[12], code[12].translate(TWIN)} for b in {code[14], code[14].translate(TWIN)}
    )


def repaired_gstin(value, close_raw):
    """A valid GSTIN read on the enlarged close-up differing by exactly one character from `value`, or None."""
    code, s = tax_number(value), squeezed(close_raw)
    if not code or len(s) < 15:
        return None
    hits = {fixed for i in range(len(s) - 14) if (fixed := tax_number(s[i:i + 15])) and valid(fixed) and apart(code, fixed, 1) == 1}
    return next(iter(hits)) if len(hits) == 1 else None


def sums_signature(raw):
    """(taxable_value, tax_sum, grand_total) from a summary JSON, or None."""
    form = load_json(raw) if raw else None
    if not isinstance(form, dict):
        return None
    n = {k: number(comma(form[k])) for k in ("taxable_value", "cgst", "sgst", "igst", "grand_total") if form.get(k) not in (None, "") and not isinstance(form[k], (dict, list, bool))}
    if n.get("taxable_value") is None or n.get("grand_total") is None or None in n.values():
        return None
    cg, sg, ig = (n.get(k) or Decimal(0) for k in ("cgst", "sgst", "igst"))
    tax = cg + sg + (Decimal(0) if cg and sg else ig)
    return (n["taxable_value"], tax, n["grand_total"]) if tax else None


def single_tax(raw, text):
    """True on non-GST bills (no CGST/SGST printed) where a single VAT/sales tax was copied into both cgst and sgst and closes the sum."""
    if re.search(r"(?i)\b[cs]\.?g\.?s\.?t\b", text or ""):
        return False
    form = load_json(raw) if raw else None
    if not isinstance(form, dict):
        return False
    n = {k: number(comma(form[k])) for k in ("taxable_value", "cgst", "sgst", "round_off", "grand_total") if form.get(k) not in (None, "") and not isinstance(form[k], (dict, list, bool))}
    total, base, cg, sg = n.get("grand_total"), n.get("taxable_value"), n.get("cgst"), n.get("sgst")
    off = n.get("round_off")
    off = None if off is None or abs(off) >= 1 else off
    return bool(total and base and cg and sg and cg == sg and abs(base + cg + (off or 0) - total) <= PAISA)


def line_kind(raw):
    """1, 2 or 3, also from "2." or "Line 2". Anything else is no answer."""
    found = re.findall(r"(?<!\d)[123](?!\d)", str(last_json(raw).get("line") or raw or ""))
    return found[0] if len(set(found)) == 1 else None


async def look_again(ask, question, calls, lines, image):
    """A second round for a value that one check has stopped. It asks what can clear up that check, then goes on to the next one, so that a value
    settled late has still passed every check. Returns the first round's reads untouched, with the new ones added."""
    calls = dict(calls)
    for _ in range(5):
        now, notes = hear(calls, lines)
        what, (value, agreed, _) = stopped(now, lines), reads(now)
        if what is None and notes and "line" not in now and decide(now, lines)[0] == "answered":
            what = "close"
        more = {}
        if what == "gstin" and "close" not in calls and "which" not in calls:
            more = await close_reads(ask, question, value, lines, image)
        elif what == "sums" and "sums2" not in calls:
            W, H = image.size
            k = round(max(1, min(2.0, 1700 / W)), 2)
            cut = image.crop((0, int(0.4 * H), W, H))
            cut = cut.resize((round(cut.width * k), round(cut.height * k)), Image.LANCZOS) if k != 1 else cut
            more["sums2"] = ask([cut], SUMS, 230)
        elif what == "votes" and "pick" not in calls:
            if len(agreed) == 2:
                odd = given(calls[next(k for k in ("first", "reason", "label") if k not in agreed)]["raw"]) or "the page does not show it"
                more = {"pick": ask([image], PICK.format(q=question, a=value, b=odd), 260), "pick swapped": ask([image], PICK.format(q=question, a=odd, b=value), 260)}
            elif len(agreed) == 1:
                rival = given(calls.get("reason", {}).get("raw", "")) or given(calls.get("label", {}).get("raw", ""))
                if rival is not None and not same(rival, value):
                    more = {"pick": ask([image], PICK.format(q=question, a=value, b=rival), 260), "pick swapped": ask([image], PICK.format(q=question, a=rival, b=value), 260)}
        elif what == "close" and "line" not in calls:
            more = await close_reads(ask, question, value, lines, image)
        elif what == "line" and "line swapped" not in calls:
            if at := spots(lines, value):
                cut = await asyncio.to_thread(piece, image, at[0][1], at[0][0])
            else:
                other = lookalike(lines, value)
                cut = other and around(image, other[1])
            if cut:
                more["line swapped"] = ask([cut], LINE2.format(a=value, q=question), 16)
        if "pick" in more or what == "close" and not more:
            W, H = image.size
            k = round(max(1, min(2.2, 1700 / W)), 2)
            for i, (a, b) in enumerate(BANDS, 1):
                parts = {f"part {i}": (AGAIN.format(q=question), 120)}
                if what == "close" and "line" not in calls:  # the text reader never found the value, so nobody has asked about its line
                    parts[f"line {i}"] = (LINE.format(a=value, q=question), 16)
                parts = {name: ask_for for name, ask_for in parts.items() if name not in calls}
                if parts:
                    cut = image.crop((0, int(a * H), W, int(min(H, b * H))))
                    cut = cut.resize((round(cut.width * k), round(cut.height * k)), Image.LANCZOS) if k != 1 else cut
                    more |= {name: ask([cut], *ask_for) for name, ask_for in parts.items()}
        if notes and value is not None and money(value) is not None and "sums" not in calls:
            more["sums"] = ask([image], SUMS, 230)
        if not more:
            break
        calls |= dict(zip(more, await asyncio.gather(*more.values())))
    return calls


def figures(text):
    return {number(comma(m)): m for m in re.findall(r"\d[\d,]*(?:\.\d{1,2})?", text) if number(comma(m)) is not None}


def explained(raw, text):
    """The amount, as printed, that is exactly what the sum is short of, such as a fee, a toll or a discount. None when there is none.
    It must be printed as money, with its paise: a quantity or a date that happens to match explains nothing. Nor does a tax or the subtotal, which are
    in the sum already."""
    form = load_json(raw) or {}
    n = {k: number(comma(form[k])) for k in ("taxable_value", "cgst", "sgst", "igst", "grand_total") if form.get(k) not in (None, "") and not isinstance(form[k], (dict, list, bool))}
    total, base = n.get("grand_total"), n.get("taxable_value")
    if total is None or base is None:
        return None
    cgst, sgst, igst = (n.get(k) or Decimal(0) for k in ("cgst", "sgst", "igst"))
    tax = cgst + sgst + (Decimal(0) if cgst and sgst else igst)
    known = {number(comma(m)): m for m in re.findall(r"(?<![\d.,])\d[\d,]*\.\d\d(?!\d)", text)}
    for x in {*n.values(), tax, base + tax}:
        known.pop(x, None)
    return next((known[x] for x in sorted(k for k in known if k is not None) if x >= 1 and any(abs(abs(total - b) - x) <= 2 * PAISA for b in (base + tax, base))), None)


def eased(calls, lines):
    """What the first round already shows, read more fairly: 6,33,000 is 6,33,000.00, and a gap in a sum is no contradiction when that amount is printed
    or an enlarged summary read closes cleanly."""
    calls = dict(calls)
    raw = lambda k: calls.get(k, {}).get("raw", "")
    if "line" in calls and (kind := line_kind(raw("line"))):
        calls["line"] = {"raw": kind}
    if stopped(calls, lines) == "close" and (amount := money(reads(calls)[0])) is not None and amount in figures(raw("close")):
        calls["close"] = {"raw": f"{raw('close')} {reads(calls)[0]}"}
    if stopped(calls, lines) == "sums":
        text = " ".join([*(x[0] for x in lines), raw("printed")])
        if explained(raw("sums"), text) is not None or "single_tax" in calls or single_tax(raw("sums"), text):
            calls.pop("sums")
        elif (again := sums_signature(raw("sums2"))) and again[2] == money(reads(calls)[0]) and sums(raw("sums2"), reads(calls)[0])[1] is None:
            # The enlarged read must add up to this very total. One that is empty or incomplete has shown nothing.
            calls["sums"] = calls["sums2"]
    return calls


def hear(calls, lines):
    """(the reads after each check has given way to new evidence about the very thing it doubted, what that evidence was). A check that was never made
    does not give way."""
    calls, notes = eased(calls, lines), []
    raw = lambda k: calls.get(k, {}).get("raw", "")
    said = {i: given(raw(f"part {i}")) for i in (1, 2, 3) if f"part {i}" in calls}
    for _ in range(4):
        value, agreed, _ = reads(calls)
        yes, no = [i for i, x in said.items() if same(x, value)], [i for i, x in said.items() if x is not None and not same(x, value)]
        what = stopped(calls, lines)
        if what == "gstin" and (fixed := repaired_gstin(value, raw("close"))):
            for k in ("first", "reason", "label"):
                calls[k] = {"raw": json.dumps({"answer": fixed, "label": named(calls)})}
            notes.append("a close look showed the valid GSTIN whose check digit holds")
        elif what == "votes" and len(agreed) == 2 and yes and (last_json(raw("pick")).get("right"), last_json(raw("pick swapped")).get("right")) == ("A", "B"):
            odd = next(k for k in ("first", "reason", "label") if k not in agreed)
            calls[odd] = {"raw": json.dumps({"answer": value, "label": named(calls)})}
            notes.append("shown both answers in either order, Patram chose this one, and an enlarged part of the page shows it")
        elif what == "votes" and len(agreed) == 1 and "pick" in calls:
            pair_pick = (last_json(raw("pick")).get("right"), last_json(raw("pick swapped")).get("right"))
            rival = given(raw("reason")) or given(raw("label"))
            winner = value if pair_pick == ("A", "B") else rival if pair_pick == ("B", "A") and rival is not None and not same(rival, value) else None
            win_yes = [i for i, x in said.items() if same(x, winner)] if winner else []
            win_no = [i for i, x in said.items() if x is not None and not same(x, winner)] if winner else []
            if winner and not broken(winner) and win_yes and not win_no:
                for k in ("first", "reason", "label"):
                    calls[k] = {"raw": json.dumps({"answer": winner, "label": named(calls)})}
                notes.append("shown both candidates in either order, Patram chose this one, and enlarged parts confirm it")
            else:
                break
        elif what == "close" and yes and len(no) <= len(yes) and choice(raw("which")) != "B" and choice(raw("which swapped")) != "A":
            if "line" not in calls:
                kinds = {line_kind(raw(f"line {i}")) for i in yes}
                if kinds != {"1"}:
                    break
                calls["line"] = {"raw": "1"}
            calls["close"] = {"raw": f"{raw('close')} {value}"}
            notes.append("an enlarged part of the page shows it")
        elif what == "line" and line_kind(raw("line swapped")) == "3":
            calls["line"] = {"raw": "1"}
            notes.append("asked the other way round, Patram calls it an ordinary line")
        else:
            break
        calls = eased(calls, lines)
    value = reads(calls)[0]
    yes = [i for i, x in said.items() if same(x, value)]
    if notes and "line" not in calls and yes and {line_kind(raw(f"line {i}")) for i in yes} == {"1"}:
        calls["line"] = {"raw": "1"}
    return calls, notes


def settle(calls, lines):
    """decide(), after hearing the second round as well. A tax number that every read and a close look agree on, and that fails its own
    check digit, makes the page `faulty`: no such number exists. Sums that do not add up go to a person: on real pages they were nearly always honest bills with
    a fee or a discount that the summary leaves out."""
    had_sums = "sums" in calls
    calls, notes = hear(calls, lines)
    raw = lambda k: calls.get(k, {}).get("raw", "")
    status, value, why = decide(calls, lines)
    if status == "person":
        cand, agreed, _ = reads(calls)
        if cand is not None and broken(cand) and len(agreed) >= 3:
            code = tax_number(cand)
            confirmed = bool(code) and (code in squeezed(raw("close")) or (choice(raw("which")), choice(raw("which swapped"))) == ("A", "B"))
            if confirmed and not unsure_gstin(code) and repaired_gstin(cand, raw("close")) is None:
                return "faulty", cand, "the check digit shows this GSTIN is impossible, confirmed on a close look"
    if notes and status == "answered" and "line" not in calls:
        return "person", None, "the printed line was never checked"
    if notes and status == "answered" and money(value) is not None and not had_sums:
        return "person", None, "the summary amounts were never checked"
    return status, value, "; ".join(["a second look: " + notes[0], *notes[1:]]) if notes and status == "answered" else why


def alone(row):
    """What plain Patram said: its first read, straight off the page."""
    raw = row["calls"].get("first" if "first" in row["calls"] else "direct", {}).get("raw", "")
    return given(raw) if "answer" in last_json(raw) else None


def audited(rows):
    """The same rows after our check by eye. Pages whose answer was marked wrong were looked at without knowing which answer was
    Patram's. Where the page shows the published label to be wrong, the value on the page counts too. Questions with two fair answers, and pages nobody
    can read, are left out. Only answers marked wrong were checked, so this view leans towards us and is never shown without the other."""
    out = []
    for r in rows:
        note = AUDIT.get(r["q"]["id"])
        if note is None:
            out.append(r)
        elif "right" in note:
            out.append(r | {"q": r["q"] | {"gold": note["right"]}})
    return out


def report(rows):
    """Questions, and whole documents: one is automatic only when none of its questions goes to a person."""
    import collections

    from sakshya.bound import upper_bound
    from sakshya.real import right
    from sakshya.run import grade

    out, sets = [], collections.defaultdict(list)
    for r in rows:
        q = r["q"]
        if "first" in r and isinstance(r["first"], list):  # the earlier harness, settled by its own frozen rules
            g = grade(r)
            status, value, why = g["status"], g["value"], g["why"]
        else:
            status, value, why = decide(r["calls"], r["lines"])
        plain = alone(r)
        good = right(q, "absent" if status == "faulty" else status, value)
        out.append((q, status, value, why, good, right(q, "absent" if plain is None else "answered", plain), plain))
        for s in (q["set"], "all"):
            sets[s].append(out[-1])
    print(f"{'set':18}{'questions':>10}{'Patram alone wrong':>20}{'given':>8}{'wrong':>7}{'to a person':>13}{'per 1,000, 95% bound':>22}"
          f"   | documents: {'all':>5}{'automatic':>11}{'wrong':>7}{'any wrong let through':>23}{'alone wrong':>13}")
    for s, x in sorted(sets.items()):
        given_, docs = [y for y in x if y[1] != "person"], collections.defaultdict(list)
        for y in x:
            docs[y[0]["doc"]].append(y)
        wrong, whole = sum(not y[4] for y in given_), [v for v in docs.values() if all(y[1] != "person" for y in v)]
        bound = f"{1000 * upper_bound(wrong, len(given_)):.1f}" if given_ else "-"
        print(f"{s:18}{len(x):10}{sum(not y[5] for y in x):20}{len(given_):8}{wrong:7}{1 - len(given_) / len(x):13.1%}{bound:>22}"
              f"   |            {len(docs):5}{len(whole):11}{sum(not all(y[4] for y in v) for v in whole):7}"
              f"{sum(any(y[1] != 'person' and not y[4] for y in v) for v in docs.values()):23}{sum(not all(y[5] for y in v) for v in docs.values()):13}")
    kept = lambda a, b: sum(1 for y in out if y[5] is a and (y[1] == "person" if b is None else y[1] != "person" and y[4] is b))
    print(f"\nPatram alone was wrong and the harness: repaired it {kept(False, True)}, sent it to a person {kept(False, None)}, let it through {kept(False, False)}."
          f" Patram alone was right and the harness: gave it {kept(True, True)}, sent it to a person {kept(True, None)}, spoiled it {kept(True, False)}.")
    return out


def main():
    """Settle and grade saved reads, no GPU: python -m sakshya.agree READS.jsonl [--failures]"""
    import argparse
    import gzip

    p = argparse.ArgumentParser()
    p.add_argument("reads", nargs="+", type=Path)
    p.add_argument("--failures", action="store_true")
    a = p.parse_args()
    rows = {}
    for f in a.reads:
        for line in (gzip.open(f, "rt") if f.suffix == ".gz" else f.open()):
            r = json.loads(line)
            if not r["q"].get("unlabelled"):
                rows[r["q"]["set"], r["q"]["id"]] = r
    print("Published labels")
    out = report(rows.values())
    if any(q in AUDIT for _, q in rows):
        print("\nAfter our check by eye")
        out = report(audited(rows.values()))
    for q, status, value, why, good, _, plain in out:
        if a.failures and status != "person" and not good:
            print("WRONG", q["id"], "|", q["question"], "|", status, repr(value), "| label", q["gold"], "| first read", plain, "|", why)


if __name__ == "__main__":
    main()
