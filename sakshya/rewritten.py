"""Is an answer the published value, only written differently? "Rs. 559.05*" is 559.05, "Fri 04/07/2017" is 2017-04-07 and "MB 1563" is MB1563.

Written after the third exam was scored, because the committed scorer counts these as wrong. So it never replaces that score: the tables that use it stand beside
the first ones, and it is applied in the same way to Patram alone and to every other method. It never guesses: an answer with two amounts, or a date that can be
read in two ways, stays wrong.
"""

import datetime
import re
from decimal import Decimal

from sakshya.real import GSTIN, right

MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
DAYS = "mon tue wed thu fri sat sun".split()


def amount(value):
    text = re.sub(r"\([^)]*\)", " ", str(value))
    found = re.findall(r"-?\d[\d.,]*", text)
    if len(found) != 1:
        return None
    x = found[0].rstrip(".,")
    if re.fullmatch(r"-?\d{1,3}(\.\d{3}){2,}", x):  # 2.390.000
        x = x.replace(".", "")
    elif re.fullmatch(r"-?\d+,\d\d", x):  # 584,00
        x = x.replace(",", ".")
    x = x.replace(",", "")
    return Decimal(x) if re.fullmatch(r"-?\d+(\.\d+)?", x) else None


def dates(value):
    """Every day that the text can mean. A printed weekday rules out those that fall on another."""
    text = re.sub(r"\([^)]*\)|\d{1,2}:\d\d(:\d\d)?\s*([ap]\.?m\.?)?", " ", str(value).lower())
    weekday = next((i for i, d in enumerate(DAYS) if re.search(rf"\b{d}[a-z]*\b", text)), None)
    month = next((i for i, m in enumerate(MONTHS, 1) if re.search(rf"(?<![a-z]){m}[a-z]*", text)), None)
    n = re.findall(r"\d+", text)
    if month and len(n) == 2:
        tries = [(n[1], month, n[0])]
    elif not month and len(n) == 3:
        tries = [(n[0], n[1], n[2])] if len(n[0]) == 4 else [(n[2], n[1], n[0]), (n[2], n[0], n[1])]
    else:
        return set()
    out = set()
    for y, m, d in tries:
        try:
            if len(str(y)) in (2, 4):
                out.add(datetime.date(int(y) + (2000 if len(str(y)) == 2 else 0), int(m), int(d)))
        except ValueError:
            pass
    return {x for x in out if weekday is None or x.weekday() == weekday}


def letters(value):
    return re.sub(r"[^0-9a-z]", "", str(value).lower())


def fair(q, status, value):
    """right(), or the same value in another form."""
    gold = q["gold"]
    if right(q, status, value):
        return True
    if status != "answered" or gold is None:
        return False
    if q["kind"] == "number":
        return amount(value) is not None and amount(value) == amount(gold)
    if q["kind"] == "date":
        return len(dates(value)) == 1 and dates(value) == dates(gold)
    if GSTIN.fullmatch(str(gold)):
        found = [x for x in re.findall(r"[0-9A-Z]{15}", str(value).upper()) if GSTIN.fullmatch(x)]
        return found == [str(gold)]
    return letters(gold) != "" and letters(value) == letters(gold)
