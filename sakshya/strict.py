"""Optional review-only safeguards for invoice components and competing references."""
import re

from sakshya import agree


def check(result, question, states):
    if result["status"] != "answered":
        return result
    def review(reason):
        return dict(result, status="person", decision="review", answer=None, why=reason)

    tax = re.search(r"\b(cgst|sgst|igst|taxable\s+(?:amount|value))\b", question, re.I)
    if tax and not re.search(r"\b(?:rate|percentage|number|id)\b", question, re.I):
        key = tax[1].lower()
        if key.startswith("taxable"):
            key = "taxable_value"
        amount = agree.money(result["answer"])
        summary = next((s["summary"] for s in states if s["page"] == result["page"]), None)
        if not summary or not summary["closes"] or amount is None or amount != summary[key]:
            return review("the stated tax component lacks a matching, balanced summary on its page")
    if re.search(r"\binvoice\s+(number|no|id)\b", question, re.I):
        if re.search(r"\b(original|previous|replaced|prior)\b", result.get("named") or "", re.I):
            if any(not agree.same(r["value"], result["answer"]) for s in states for r in s["rivals"]):
                return review("an earlier invoice reference competes with another printed number")
    return result
