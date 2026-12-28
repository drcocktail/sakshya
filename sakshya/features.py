"""Combine every read of one question into the record that decide.py works from."""

import re

from sakshya.answer import direct, load_json, number, same
from sakshya.data import GST_FIELDS
from sakshya.labels import digits_printed, label_present, lookalike, role_problem, words_present, words_problem
from sakshya.ocr import confirms
from sakshya.proofs import FIELD, before_rounding, cash_not_total, consistent, prove, value


def copies(calls, answer):
    """How many times the full-page read shows this amount among line amounts and totals."""
    page = load_json(calls["page"]["raw"]) if "page" in calls else None
    if not isinstance(page, dict):
        return 1
    rows = [i.get("taxable_value") for i in page.get("line_items") or [] if isinstance(i, dict)]
    rows += [page.get(k) for k in ("taxable_value", "cgst", "sgst", "igst", "grand_total")]
    n = number(answer)
    return max(1, sum(n is not None and number(x) == n for x in rows))


def unregistered(value):
    return str(value).strip(" .()").casefold() in ("unregistered", "urp", "unregistered person")


def record(item, calls, lines):
    """lines are the OCR lines of the item's pages. The correct answer is never used here."""
    d, v = direct(calls["direct"]["raw"]), direct(calls["view"]["raw"])
    if item["id"].endswith(".gstin"):
        # A buyer printed as "Unregistered" has no GSTIN, so the reading means absent.
        d, v = [("absent", None, "") if x[0] == "answered" and unregistered(x[1]) else x for x in (d, v)]
    agree = lambda a, b: a[0] == b[0] != "unparsed" and (a[0] == "absent" or same(a[1], a[2], b[1], b[2], item_kind(item)))
    out = dict(id=item["id"], kind=item["kind"], direct=d, view=v, view_agrees=bool(agree(d, v)))
    if lines is not None:
        field = item["id"].split(":", 1)[-1]
        out["printed"] = d[0] == "answered" and confirms(lines, d[1], item["kind"])
        doubts = []
        if d[0] == "answered":
            if field == "other":
                doubts.append(words_problem(lines, d[1], item["question"], item["kind"]))
            else:
                doubts.append(role_problem(lines, d[1], field))
            if item["kind"] == "number" and not digits_printed(lines, d[1], copies(calls, d[1])):
                doubts.append("OCR does not find this amount on the page")
            if (field in ("invoice_number", "purchase_order") or field == "other" and item["kind"] == "text" and re.search(r"\d", str(d[1]))) and lookalike(d[1]):
                doubts.append("a short code where O and 0, or I and 1, cannot be told apart")
        elif d[0] == "absent" and (label_present(lines, field) or field == "other" and words_present(lines, item["question"], item["kind"])):
            doubts.append("reported missing, but a label for it is printed")
        out["doubts"] = [x for x in doubts if x]
    if "pick" in calls:
        # The answer reached through the full list of labels and values, without the image.
        k = direct(calls["pick"]["raw"])
        out["pick"], out["page_agrees"], out["page_absent"] = k, bool(agree(d, k)), k[0] == "absent"
        asks_paid = re.search(r"(?i)\bcash\b|\bpaid\b|\btender", item["question"])
        listed = load_json(calls["list"]["raw"])
        listed = listed if isinstance(listed, list) else []
        if d[0] == "answered" and re.search(r"(?i)\btotal\b|payable", item["question"]) and before_rounding(listed, d[1]):
            out["conflicts"] = ["a later line rounds this amount to a different total"]
        if d[0] == "answered" and not asks_paid and cash_not_total(listed, d[1]):
            out["conflicts"] = ["the answer looks like the cash handed over, not the amount asked for"]
    if "page" in calls:
        path = item["id"].split(":", 1)[1]
        page = load_json(calls["page"]["raw"])
        proven, conflicts = prove(page)
        name = FIELD.get(path, path)
        out["conflicts"] = conflicts
        in_form = d[0] == "answered" and consistent(page, d[1], path, item["kind"], d[2])
        if path in GST_FIELDS:
            out["page_agrees"] = in_form
            out["page_absent"] = isinstance(page, dict) and (
                value(page, path) in (None, "") or path.endswith(".gstin") and unregistered(value(page, path)))
        elif "pick" not in calls:
            out["page_agrees"] = out["page_absent"] = False
        out["proven"] = bool(
            (d[0] == "answered" and name in proven and in_form)
            or (d[0] == "absent" and name + ":absent" in proven)
        )
    return out


def item_kind(item):
    return "date" if item["kind"] == "date" else "number"
