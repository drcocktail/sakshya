"""Parse Patram output and compare answers."""

import json
import re
from datetime import datetime
from decimal import Decimal

SCALES = {"": 1, "thousand": 10**3, "million": 10**6, "billion": 10**9, "percent": 1}
TAGS = re.compile(r"</?illegible_(?:partial|complete)>")


def strip_tags(raw):
    return TAGS.sub("", raw).strip()


def load_json(raw):
    """Return the first JSON value in the text, or None when there is not one."""
    text = strip_tags(raw)
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    for start in [m.start() for m in re.finditer(r"[\[{]", text)][:4] or [0]:
        try:
            return json.JSONDecoder().raw_decode(text[start:])[0]
        except ValueError:
            pass
    return None


def number(value):
    if isinstance(value, bool) or value is None:
        return None
    s = str(value).strip().replace("\u2212", "-").replace("\u2013", "-")
    negative = bool(re.fullmatch(r"\W*\(.*\)\W*", s))
    s = re.sub(r"(?i)rs\.?|inr|usd|rm|us\$|[$€£₹%,()\s]", "", s)
    if not re.fullmatch(r"[-+]?(?:\d+\.?\d*|\.\d+)", s):
        return None
    n = Decimal(s)
    return -abs(n) if negative else n


def date(value):
    # A time printed after the date is not part of it.
    s = re.sub(r"[\s,T]+\(?\d{1,2}:\d{2}(?::\d{2})?\)?\s*(?:[AaPp]\.?[Mm]\.?)?$", "", str(value).strip())
    for f in ("%Y-%m-%d", "%Y/%m/%d", "%d/%b/%Y", "%d/%b/%y", "%d %b %y", "%d.%m.%y", "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y", "%d-%b-%Y", "%d %b %Y",
              "%d %B %Y", "%d-%m-%y", "%d/%m/%y", "%d-%b-%y", "%b %d, %Y", "%B %d, %Y"):
        try:
            return datetime.strptime(s, f).date()
        except ValueError:
            pass
    return None


def text(value):
    s = re.sub(r"[^\w%.]+", " ", str(value).casefold())
    # "MR . SMITH" and "Mr.Smith" are the same name, but 1.5 and 15 are not the same number.
    return " ".join(re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s).split())


def scale(value):
    s = str(value or "").strip().casefold().rstrip("s")
    return {"%": "percent", "percentage": "percent"}.get(s, s if s in SCALES else "")


def direct(raw):
    """Return (state, answer, scale) where state is answered, absent or unparsed."""
    obj = load_json(raw)
    if isinstance(obj, dict) and "answer" in obj:
        a = obj["answer"]
        if a is None or a == [] or a == "":
            return "absent", None, ""
        percent = isinstance(a, str) and a.strip().endswith("%")
        return "answered", a, "percent" if percent else scale(obj.get("scale"))
    bare = strip_tags(raw).strip("\"' ")
    if bare.casefold().rstrip(".") in ("null", "none", "i don't know", "i don’t know"):
        return "absent", None, ""
    if number(bare) is not None:
        return "answered", bare, "percent" if bare.endswith("%") else ""
    return "unparsed", None, ""


def close(a, b):
    """Equal after rounding to the coarser of the two printed precisions, at most two places."""
    places = min(2, max(0, -min(a.as_tuple().exponent, b.as_tuple().exponent, 0)))
    coarse = min(max(0, -a.as_tuple().exponent), max(0, -b.as_tuple().exponent), places)
    step = Decimal(1).scaleb(-coarse) if coarse else Decimal("0.01")
    return abs(a - b) <= step / 2 + Decimal("0.0051")


def same(a, a_scale, b, b_scale, kind="number"):
    """Do two answers state the same thing? Used for gold and for agreement between reads."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, list) or isinstance(b, list):
        x, y = [v if isinstance(v, list) else [v] for v in (a, b)]
        if len(x) != len(y):
            return False
        rest = list(y)
        for v in x:
            hit = next((w for w in rest if same(v, a_scale, w, b_scale, kind)), None)
            if hit is None:
                return False
            rest.remove(hit)
        return True
    if kind == "date":
        x, y = date(a), date(b)
        return x is not None and x == y
    x, y = number(a), number(b)
    if x is not None and y is not None:
        if ("percent" == a_scale) != ("percent" == b_scale):
            return False
        return a_scale == b_scale and close(x, y) or SCALES[a_scale] != SCALES[b_scale] and close(
            x * SCALES[a_scale] / SCALES[b_scale], y
        )
    if (x is None) != (y is None):
        return False
    return text(a) == text(b)


def correct(item, state, answer, answer_scale):
    if (item.get("meta") or {}).get("conflict"):
        return False  # The page contradicts itself, so accepting any single value is an error.
    if item["gold"] is None:
        # "IGST is 0" is a true statement about an in-state invoice that prints no IGST line.
        return state == "absent" or bool(item.get("zero_ok") and state == "answered" and number(answer) == 0)
    return state == "answered" and same(answer, answer_scale, item["gold"], item["scale"], item["kind"])
