"""Conservative cross-document transaction reconciliation.

This module checks whether extracted document fields agree with one another. It
does not establish that any document or extracted value is genuine.
"""

from decimal import Decimal, InvalidOperation
import re


_ROLES = {"invoice", "purchase_order", "receipt", "credit_note"}
_ALIASES = {
    "invoice_number": "invoice_id",
    "invoice_no": "invoice_id",
    "invoice_id": "invoice_id",
    "purchase_order_number": "po_id",
    "purchase_order_no": "po_id",
    "po_number": "po_id",
    "po_no": "po_id",
    "document_number": "document_id",
    "document_no": "document_id",
    "grand_total": "grand_total",
    "total": "grand_total",
    "amount": "grand_total",
    "amount_paid": "amount_paid",
    "paid": "amount_paid",
    "payment_amount": "amount_paid",
    "credit_amount": "credit_amount",
    "currency": "currency",
}


def _canonical_name(name):
    key = re.sub(r"[^a-z0-9]+", "_", str(name or "").strip().casefold()).strip("_")
    return _ALIASES.get(key)


def _identifier(value):
    """Ignore case and separators, preserving distinct letters and digits."""
    if value is None:
        return None
    return re.sub(r"[^A-Z0-9]", "", str(value).upper()) or None


def _money(value):
    if value is None or isinstance(value, bool):
        return None
    raw = str(value).strip()
    raw = re.sub(r"(?i)^(?:INR|USD|EUR|GBP|RS\.?|₹|\$|€|£)\s*", "", raw)
    raw = re.sub(r"\s*(?:INR|USD|EUR|GBP|RS\.?|ONLY)$", "", raw, flags=re.I).strip()
    # Reject malformed separators, negative payments and non-finite numbers.
    if not re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})(?:\.\d{1,2})?", raw):
        return None
    try:
        return Decimal(raw.replace(",", "")).quantize(Decimal("0.01"))
    except (InvalidOperation, ValueError):
        return None


def _fields(doc, index):
    out = {}
    for field_index, field in enumerate(doc.get("fields") or []):
        if not isinstance(field, dict) or field.get("status") != "answered":
            continue
        name = _canonical_name(field.get("name"))
        value = field.get("answer")
        if not name or value in (None, ""):
            continue
        out.setdefault(name, []).append({
            "ref": f"d{index}.f{field_index}",
            "value": value,
        })
    return out


def reconcile(documents):
    """Return typed, deterministic consistency checks for extracted transaction docs.

    Accepted field names: invoice_number, purchase_order_number/po_number,
    document_number, grand_total/total/amount, amount_paid/paid,
    credit_amount, currency. Only fields with status ``answered`` are used.
    Receipt payments may be partial. Credits and payments are summed against
    invoice totals only when linked by invoice ID. No tax, authenticity, or
    commercial validity is inferred.
    """
    docs = []
    for i, raw in enumerate(documents or []):
        doc = raw if isinstance(raw, dict) else {}
        role = str(doc.get("role", "")).casefold()
        if role not in _ROLES:
            continue
        docs.append({"index": i, "role": role, "fields": _fields(doc, i)})

    checks, conflicts, missing = [], [], []

    def add(kind, result, evidence, detail):
        item = {"type": kind, "result": result, "evidence": evidence, "detail": detail}
        checks.append(item)
        if result == "conflict":
            conflicts.append(item)
        elif result == "missing":
            missing.append(item)

    by_role = {role: [d for d in docs if d["role"] == role] for role in sorted(_ROLES)}
    if not docs:
        add("documents", "missing", [], "No supported documents were supplied.")

    for role, key, kind in (("invoice", "invoice_id", "duplicate_invoice_id"),
                            ("receipt", "document_id", "duplicate_payment"),
                            ("credit_note", "document_id", "duplicate_credit"),
                            ("purchase_order", "po_id", "duplicate_order")):
        seen = {}
        for doc in by_role[role]:
            for item in doc["fields"].get(key, []):
                seen.setdefault(_identifier(item["value"]), []).append(item["ref"])
            if role in ("receipt", "credit_note"):
                amount = "amount_paid" if role == "receipt" else "credit_amount"
                values = doc["fields"].get(amount, [])
                if len(values) != 1 or _money(values[0]["value"]) is None:
                    add(amount, "missing", [v["ref"] for v in values], f"Missing or ambiguous {role} amount.")
                if not doc["fields"].get("invoice_id"):
                    add("invoice_link", "missing", [], f"No invoice ID for {role}.")
            for field in ("invoice_id", "po_id", "document_id"):
                for item in doc["fields"].get(field, []):
                    if not _identifier(item["value"]):
                        add("identifier", "missing", [item["ref"]], "No usable identifier.")
        for refs in seen.values():
            if len(refs) > 1:
                add(kind, "conflict", refs, f"Duplicate {role} identifier.")

    # Check explicit cross-document references. A reference is compared only
    # with a corresponding answered document ID; absent targets remain missing.
    id_specs = (("invoice", "invoice_id"), ("purchase_order", "po_id"), ("receipt", "document_id"), ("credit_note", "document_id"))
    for role, own_key in id_specs:
        for doc in by_role[role]:
            own = doc["fields"].get(own_key, [])
            if len(own) > 1 and len({_identifier(x["value"]) for x in own}) > 1:
                add("duplicate_document_id", "conflict", [x["ref"] for x in own], f"Conflicting {own_key} values within {role} document.")
            ref_key = "po_id" if role == "invoice" else "invoice_id" if role in ("receipt", "credit_note") else None
            refs = doc["fields"].get(ref_key, []) if ref_key else []
            if not refs:
                continue
            target_role = "purchase_order" if role == "invoice" else "invoice"
            targets = by_role[target_role]
            target_key = "po_id" if role == "invoice" else "invoice_id"
            target_ids = [(t, f) for t in targets for f in t["fields"].get(target_key, [])]
            for ref in refs:
                wanted = _identifier(ref["value"])
                if not target_ids:
                    add("identifier_link", "missing", [ref["ref"]], f"{role} references a {target_role}, but no answered target ID is available.")
                elif not any(_identifier(f["value"]) == wanted for _, f in target_ids):
                    add("identifier_link", "conflict", [ref["ref"], *(f["ref"] for _, f in target_ids)], f"{role} reference does not match any supplied {target_role} ID.")
                else:
                    matched = next(f for _, f in target_ids if _identifier(f["value"]) == wanted)
                    add("identifier_link", "consistent", [ref["ref"], matched["ref"]], f"{role} reference matches a supplied {target_role} ID.")

    # Total comparisons between invoices and purchase orders are intentionally
    # omitted: order totals may legitimately exclude tax, freight, or changes.
    # Check each invoice's own total and linked receipts/credits conservatively.
    for inv in by_role["invoice"]:
        totals = inv["fields"].get("grand_total", [])
        if len(totals) > 1:
            nums = [_money(x["value"]) for x in totals]
            if all(n is not None for n in nums) and len(set(nums)) > 1:
                add("invoice_total", "conflict", [x["ref"] for x in totals], "Invoice contains conflicting answered total fields.")
        total = _money(totals[0]["value"]) if totals else None
        if total is None:
            add("invoice_total", "missing", [x["ref"] for x in totals], "No usable answered invoice total is available.")
            continue
        inv_ids = {_identifier(x["value"]) for x in inv["fields"].get("invoice_id", [])}
        if not inv_ids:
            add("invoice_id", "missing", [], "Invoice has no answered invoice ID for linking receipts or credits.")
            continue
        linked_receipts, linked_credits = [], []
        for role, bucket, key in (("receipt", linked_receipts, "amount_paid"), ("credit_note", linked_credits, "credit_amount")):
            for doc in by_role[role]:
                refs = doc["fields"].get("invoice_id", [])
                if any(_identifier(x["value"]) in inv_ids for x in refs):
                    bucket.extend((doc, f) for f in doc["fields"].get(key, []))

        if not linked_receipts:
            add("payments", "missing", [x["ref"] for x in totals], "No linked receipt evidence was supplied; payment state is unknown.")
        payments = [(_money(f["value"]), f) for _, f in linked_receipts]
        credits = [(_money(f["value"]), f) for _, f in linked_credits]

        if payments and all(n is not None for n, _ in payments):
            paid = sum((n for n, _ in payments), Decimal(0))
            if paid > total:
                add("payments_vs_total", "conflict", [*[x[1]["ref"] for x in payments], totals[0]["ref"]], "Linked receipt payments exceed the invoice total.")
            else:
                add("payments_vs_total", "consistent", [*[x[1]["ref"] for x in payments], totals[0]["ref"]], "Linked receipt payments do not exceed the invoice total; partial payment is allowed.")
        inv_currency = inv["fields"].get("currency", [])
        po_refs = inv["fields"].get("po_id", [])
        for ref in po_refs:
            for po in by_role["purchase_order"]:
                if any(_identifier(x["value"]) == _identifier(ref["value"]) for x in po["fields"].get("po_id", [])):
                    po_currency = po["fields"].get("currency", [])
                    if inv_currency and po_currency and str(inv_currency[0]["value"]).strip().casefold() != str(po_currency[0]["value"]).strip().casefold():
                        add("currency", "conflict", [inv_currency[0]["ref"], po_currency[0]["ref"], ref["ref"]], "Linked purchase order and invoice currencies differ.")
        for role, linked in (("receipt", linked_receipts), ("credit_note", linked_credits)):
            for doc, amount_field in linked:
                other_currency = doc["fields"].get("currency", [])
                if inv_currency and other_currency and str(inv_currency[0]["value"]).strip().casefold() != str(other_currency[0]["value"]).strip().casefold():
                    add("currency", "conflict", [inv_currency[0]["ref"], other_currency[0]["ref"], amount_field["ref"]], f"Linked {role} and invoice currencies differ.")
        if credits and all(n is not None for n, _ in credits):
            credited = sum((n for n, _ in credits), Decimal(0))
            if credited > total:
                add("credits_vs_total", "conflict", [*[x[1]["ref"] for x in credits], totals[0]["ref"]], "Linked credit notes exceed the invoice total.")
            else:
                add("credits_vs_total", "consistent", [*[x[1]["ref"] for x in credits], totals[0]["ref"]], "Linked credit notes do not exceed the invoice total.")
        if payments and credits and all(n is not None for n, _ in payments + credits):
            paid = sum((n for n, _ in payments), Decimal(0))
            credited = sum((n for n, _ in credits), Decimal(0))
            if paid + credited > total:
                add("payments_and_credits_vs_total", "conflict", [*[x[1]["ref"] for x in payments + credits], totals[0]["ref"]], "Payments plus linked credits exceed the invoice total.")
            else:
                add("payments_and_credits_vs_total", "consistent", [*[x[1]["ref"] for x in payments + credits], totals[0]["ref"]], "Payments plus linked credits do not exceed the invoice total.")

    # Report a missing counterpart only where a supplied document expresses a
    # reference that cannot be checked; no workflow completeness is presumed.
    status = "conflict" if conflicts else "incomplete" if missing else "consistent"
    return {
        "status": status,
        "checks": checks,
        "conflicts": conflicts,
        "missing_evidence": missing,
        "assumptions": [
            "Only answered fields are used; other statuses are not treated as values.",
            "Receipt amounts may be partial payments; an absent payment is not a zero payment.",
            "Invoice and purchase order totals are not compared because their scopes may differ.",
            "Identifier matching ignores case and separators. Letters and digits stay distinct.",
            "Consistency checks do not establish document authenticity or source correctness.",
        ],
    }
