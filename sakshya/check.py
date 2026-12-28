"""One page and one typed question in, one answer with a status and its evidence out."""

import re

from sakshya.answer import load_json
from sakshya.data import GST_FIELDS, GST_UNPRINTED
from sakshya.decide import decide
from sakshya.features import record
from sakshya.labels import content, places
from sakshya.proofs import FIELD, prove

# Typed questions are matched to a known field where possible. The first match wins.
FIELDS = [
    ("eway_bill", r"e[- ]?way|\bewb\b"),
    ("purchase_order", r"purchase order|\bp\.?o\.?\b|buyer'?s order"),
    ("due_date", r"^(?!.*\b(amount|how much|total|balance)\b)(?=.*(\bdue\b.*\b(date|on|by)\b|\bdate\b.*\bdue\b|pay(ment)? (by|before)|when.*(due|pay)))"),
    ("supplier.gstin", r"^(?=.*\bgstin?\b)(?=.*\b(supplier|seller|vendor|issuer)\b)(?!.*\b(total|amount|tax)\b)"),
    ("buyer.gstin", r"^(?=.*\bgstin?\b)(?=.*\b(buyer|customer|recipient|client|billed to)\b)(?!.*\b(total|amount|tax)\b)"),
    ("buyer.name", r"^(?=.*\b(buyer|customer|recipient|client|billed to)\b)(?=.*\b(name|who)\b)"),
    ("totals.cgst", r"\bcgst\b"),
    ("totals.igst", r"\bigst\b"),
    ("totals.taxable_value", r"taxable (value|amount)|before tax|excluding (tax|gst)"),
    ("invoice_number", r"\b(invoice|bill)\b.*\b(number|no\.?|num)\b"),
    ("invoice_date", r"\b(invoice|bill)\b.*\bdate\b|\bdate\b.*\b(invoice|bill|issued)\b"),
    ("totals.grand_total", r"grand total|total payable|(invoice|bill) total|amount payable"
     r"|\btotal( amount| due| bill)?\b(?!.*\b(gst|tax|discount|quantity|qty|items?|number|before|paid|saved|line)\b)"),
]
NUMBER = r"\b(amount|total|tax|price|cost|how much|value|paid|balance|discount|subtotal|fee|charge|salary)\b"


def route(question):
    """Return (field, kind). An unknown question gets a field of "other" and is still answered."""
    q = question.casefold()
    known = {f: kind for f, (_, kind) in (GST_FIELDS | GST_UNPRINTED).items()}
    for field, pattern in FIELDS:
        if re.search(pattern, q):
            if field == "totals.grand_total" and content(q) - {"total", "invoice"}:
                break  # "total marks" is not an invoice total
            return field, known[field]
    if re.search(r"\bdate\b|\bwhen\b", q) and not re.search(r"\b(amount|how much)\b", q):
        # "date of journey" names another date. Only a plain "date" means the date of the document.
        return ("other" if content(q) - {"invoice", "issued"} else "invoice_date"), "date"
    return "other", "number" if re.search(NUMBER, q) else "text"


def is_invoice(lines):
    text = " ".join(l[0] for l in lines)
    return bool(re.search(r"(?i)gstin|\b[cis]gst\b|\d{2}[A-Z]{5}\d{4}[A-Z]\wZ\w", text)) and bool(re.search(r"(?i)invoice|bill|taxable", text))


def item_for(question, lines, images):
    """The question as the reader and the checks see it. There is no gold answer here."""
    field, kind = route(question)
    # Patram always gets the typed words. The matched field only decides which checks apply.
    return dict(id=f"page:{field}", doc="page", set="gst" if is_invoice(lines) else "doc", kind=kind, images=images,
                question=question, gold=None, scale="", zero_ok=False)


def verdict(item, calls, lines):
    r = record(item, calls, lines)
    status, reasons = decide(r)
    state, answer, _ = r["direct"]
    second = r["view"]
    name = FIELD.get(item["id"].split(":", 1)[1], item["id"].split(":", 1)[1])
    if status == "accept" and r.get("proven") and "page" in calls:
        found, _ = prove(load_json(calls["page"]["raw"]))
        reasons = found.get(name) or found.get(name + ":absent") or reasons
    boxes = [line[2] for line, _, _ in places(lines, answer)] if state == "answered" else []
    return dict(
        status=status,
        answer=answer if status == "accept" else None,
        reasons=reasons,
        absent_proven=status == "accept" and state == "absent",
        patram=answer,
        patram_state=state,
        second_read=second[1],
        reads_agree=r["view_agrees"],
        evidence=boxes[:4],
        field=item["id"].split(":", 1)[1],
    )
