"""Check the role of a value: the label printed beside it must be a label for what was asked.

Every read can agree on a value that is printed clearly and still belongs to another field, such as
a challan number given as the invoice number. The label is found with OCR, not by Patram. An unknown
label fails, so new wording costs a review and never a wrong answer.
"""

import re

from sakshya.answer import date, number

OLD = r"original|previous|prev|old|earlier|against|ref|quot|proforma|estimate|cancel|credit|debit|amend|revised|replac|last"
NO = r"(?:no|nos|num|number|id|code)?"
ROLES = {
    "invoice_number": (rf"(?:gst|tax|sales|retail)?(?:invoice|inv|bill){NO}", rf"{OLD}|order|challan|way|book"),
    "invoice_date": (r"(?:(?:tax)?(?:invoice|inv|bill)(?:date|dated|dt)|date|dated|dt|dateof(?:invoice|issue|bill)|issuedate|issuedon)",
                     rf"{OLD}|due|order|deliver|supply|challan|ship|dispatch|print|valid|expir|receiv|ack|way"),
    "due_date": (r"(?:payment|invoice|bill)?(?:due(?:date|on|by)?|(?:pay|payable)(?:by|before|on)|paymentdue(?:date|by|on)?|lastdate(?:of|for)payment)", r"original|previous|old|earlier"),
    "purchase_order": (rf"(?:customer|client|buyers?|your)?(?:po|purchaseorder|(?:buyers?|customers?)order){NO}", OLD),
    "eway_bill": (rf"(?:e|electronic)?way(?:bill)?{NO}|ewb{NO}|eway(?:bill)?{NO}", OLD),
}


# Looser stems, used only to stop "not on the page". A near miss costs a review.
HINTS = {
    "invoice_number": (r"(?:inv|bill|memo|voucher).*(?:no|num|number|id|serial)$|(?:no|num|number|serial)(?:of|for)(?:the)?(?:inv|bill)", rf"{OLD}|date|way|order|challan"),
    "invoice_date": (r"(?:inv|bill|memo|voucher|issue|raise).*(?:date|dated|dt|on)$|dateof(?:the)?(?:inv|bill|issue)", rf"{OLD}|due|receiv|upload|way|cancel"),
    "due_date": (r"due|(?:pay|settle|credit).*(?:by|before|date|till|until|upto)", r"overdue|amount|total|balance|paid"),
    "purchase_order": (r"order|^po(?:no|num|ref|id|$)|po(?:no|num|ref|id)", rf"date|dated|sales|delivery|work|{OLD.replace('|ref|', '|')}"),
    "eway_bill": (r"way|ewb", r"gate|railway|airway"),
}


def squash(s):
    return re.sub(r"[^a-z]", "", re.sub(r"(?<=[a-z.])0|0(?=[a-z.])", "o", s.casefold()))  # OCR reads No as N0


def role_of(label, field):
    """yes, no or unknown."""
    allow, deny = ROLES[field]
    s = squash(label)
    if not s:
        return "unknown"
    if re.search(deny, s):
        return "no"
    return "yes" if re.fullmatch(allow, s) else "no"


def tail(before):
    """The label part of the text before a value: drop earlier values printed on the same line."""
    words = before.split()
    last = max((i for i, w in enumerate(words) if re.search(r"\d", w)), default=-1)
    return " ".join(words[last + 1:])


def places(lines, answer):
    """Yield (line, text before, text after) for each printed copy of the answer."""
    parts = re.findall(r"\w+", str(answer))
    if parts:
        whole = r"(?<!\w)" + r"[\W_]*".join(map(re.escape, parts)) + r"(?!\w)"
        for line in lines:
            for m in re.finditer(whole, line[0], re.I):
                yield line, line[0][: m.start()], line[0][m.end():]


def neighbours(lines, line):
    """Text just left of a value on its row, and just above it in its column."""
    x0, y0, x1, y1 = line[2]
    h = max(1, y1 - y0)
    left = [l for l in lines if l is not line and squash(l[0]) not in ("rm", "rs", "inr", "usd", "myr") and l[2][2] <= x0 + h / 2 and min(y1, l[2][3]) - max(y0, l[2][1]) > h / 2]
    above = [l for l in lines if l is not line and l[2][3] <= y0 + h / 2 and y0 - l[2][3] < 1.5 * h and min(x1, l[2][2]) > max(x0, l[2][0])]
    return ([max(left, key=lambda l: l[2][2])] if left else []) + ([max(above, key=lambda l: l[2][3])] if above else [])


def dates_on(lines):
    found = set()
    month = r"[A-Za-z]{3,9}"
    for l in lines:
        for m in re.finditer(rf"\d{{4}}-\d\d-\d\d|\d{{1,2}}[-/. ]?(?:\d{{1,2}}|{month})[-/. ,]*\d{{2,4}}", l[0]):
            d = date(re.sub(rf"^(\d+)[-/. ]?({month})[-/. ,]*(\d+)$", r"\1 \2 \3", m.group()))
            if d:
                found.add(d)
    return found


def role_problem(lines, answer, field):
    """Why the value cannot be trusted to answer this field, or None."""
    if field not in ROLES:
        return None
    unlabelled = False
    for line, before, after in places(lines, answer):
        if len(re.findall(r"[A-Za-z]{2,}", after)) > 3:
            continue  # inside a sentence, which is how planted instructions arrive
        label = tail(before)
        if squash(label):
            if role_of(label, field) == "yes":
                return None
            continue
        near = neighbours(lines, line)
        # A neighbour that ends in a value is not a label for this one.
        labels = [n[0] for n in near if squash(n[0]) and not re.search(r"\d", n[0])]
        if any(role_of(n, field) == "yes" for n in labels):
            return None
        unlabelled = unlabelled or not any(re.search(ROLES[field][1], squash(n)) for n in labels)
    if field == "invoice_date" and unlabelled and len(dates_on(lines)) == 1:
        return None  # the only date on the page
    return "the label printed beside this value is not a label for what was asked"


def label_present(lines, field):
    """Is a label for this field printed anywhere? Then "not on the page" needs a person."""
    if field not in ROLES:
        return False
    allow, deny = ROLES[field]
    for l in lines:
        for part in re.split(r"[:#]|\s{2,}", l[0]):
            s = squash(tail(part) or part)
            if s in ("invoice", "taxinvoice", "gstinvoice", "salesinvoice", "retailinvoice", "bill", "billto"):
                continue  # a page title
            if len(s) > 2 and re.fullmatch(allow, s) and not re.search(deny, s):
                return True
            hint, not_it = HINTS[field]
            if len(s) < 40 and re.search(hint, s) and not re.search(not_it, s):
                return True
    return False


def digits_printed(lines, answer, times=1):
    """The amount's digits are on the page in one piece, as often as Patram read them. OCR may confuse a comma and a full stop."""
    n = number(answer)
    want = {re.sub(r"\D", "", str(answer)), re.sub(r"\D", "", f"{n:.2f}")} if n is not None else set()
    want.discard("")
    return sum(re.sub(r"\D", "", t) in want for l in lines for t in re.findall(r"\d[\d,.;' -]*\d|\d", l[0])) >= times


def lookalike(answer):
    """True for short codes such as B0, SO or a lone I, where O/0 and I/1 cannot be told apart.

    A leading 0 before digits counts too: O37310 and 037310 look the same to Patram and to OCR.
    """
    if re.fullmatch(r"\D*[\d,]+\.\d\d", str(answer).strip()):
        return False  # an amount, not a code
    if re.fullmatch(r"\d{1,2}[:.]\d\d(?::\d\d)?\s*(?:[ap]\.?m\.?)?", str(answer).strip(), re.I):
        return False  # a time of day
    if re.match(r"\W*0\d", str(answer)):
        return True
    for run in re.findall(r"[A-Za-z]+|\d+", str(answer)):
        if len(run) <= 2 and (re.search(r"[OoIl]", run) or re.fullmatch(r"[01]+", run)):
            return True
    return False


# Words that say what kind of thing a value is but not which one. They may differ freely.
NEUTRAL = set(
    "a an and any are as at be by can code detail details dt find for from give has have how id in indian inr is it its listed me mentioned"
    " much my name no nos num number numbers of on or page please printed provided rs rupees say shown state tell the this to value was"
    " what when where which who whose will with you written document s were many did does do"
    " amount figure sum date dated".split())
SAME = {"inv": "invoice", "bill": "invoice", "receipt": "invoice", "tax": "invoice", "po": "purchaseorder", "dob": "birth", "born": "birth",
        "tel": "phone", "telephone": "phone", "mobile": "phone", "ph": "phone", "contact": "phone", "qty": "quantity", "customer": "buyer",
        "client": "buyer", "recipient": "buyer", "seller": "supplier", "vendor": "supplier", "grand": "total", "net": "total", "nett": "total",
        "payable": "total", "email": "mail", "addr": "address", "ewb": "eway", "mrp": "price", "regn": "registration", "reg": "registration"}


def content(text):
    s = re.sub(r"(?i)\bp\.?\s?o\b\.?|\bpurchase order\b", " po ", text)
    s = re.sub(r"(?i)\be[- ]?way(?: ?bill)?\b", " eway ", s)
    words = re.findall(r"[a-z]+", re.sub(r"['’]s\b", "", s.casefold()))
    return {SAME.get(w, SAME.get(w.rstrip("s"), w.rstrip("s"))) for w in words if w not in NEUTRAL}


def words_fit(label, asked, kind):
    """The words must match. Naming the document itself ("of this receipt") is optional."""
    have = content(label)
    if asked - {"invoice"}:
        return have - {"invoice"} == asked - {"invoice"}
    return have == asked or kind == "date" and not have


def amounts(lines, answer):
    """Like places, but for an amount written differently, such as 742.7 for 742.70."""
    n = number(answer)
    for line in lines if n is not None else []:
        for m in re.finditer(r"\d[\d,]*(?:\.\d+)?", line[0]):
            if number(m.group()) == n:
                yield line, line[0][: m.start()], line[0][m.end():]


def headings(lines, line):
    """The row name and column heading of a table cell, or None."""
    x0, y0, x1, y1 = line[2]
    h = max(1, y1 - y0)
    plain = [l for l in lines if l is not line and squash(l[0]) and not re.search(r"\d", l[0])]
    row = [l for l in plain if l[2][2] <= x0 and min(y1, l[2][3]) - max(y0, l[2][1]) > h / 2]
    column = [l for l in plain if l[2][3] <= y0 + h / 2 and min(x1, l[2][2]) > max(x0, l[2][0])]
    return (min(row, key=lambda l: l[2][0])[0], max(column, key=lambda l: l[2][3])[0]) if row and column else None


def words_problem(lines, answer, question, kind):
    """For any question: the label beside the value must use the same words as the question, no more and no fewer."""
    asked = content(question)
    found = list(places(lines, answer)) or (list(amounts(lines, answer)) if kind == "number" else [])
    for line, before, after in found:
        if len(re.findall(r"[A-Za-z]{2,}", after)) > 3:
            continue
        own = tail(before)
        labels = [own] if squash(own) else [n[0] for n in neighbours(lines, line) if not re.search(r"\d", n[0])]
        if any(squash(x) and words_fit(x, asked, kind) for x in labels):
            return None
        cell = None if squash(own) else headings(lines, line)
        if cell and all(map(content, cell)) and content(cell[0]) | content(cell[1]) == asked:
            return None
    if kind == "date" and not asked - {"invoice"} and len(dates_on(lines)) == 1:
        return None  # the only date on the page
    return "no label with the same words as the question is printed beside this value"


def words_present(lines, question, kind):
    """Is a label with every word of the question printed anywhere? Extra words count too, since this only stops "not on the page"."""
    asked = content(question)
    parts = [tail(p) or p for l in lines for p in re.split(r"[:#]|\s{2,}", l[0])]
    return bool(asked) and any(squash(p) and content(p) and (words_fit(p, asked, kind) or len(p) < 60 and asked <= content(p)) for p in parts)
