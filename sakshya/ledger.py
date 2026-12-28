"""Indian distributor messy-folder reconciliation, SQLite FTS5 + Patram-structured retrieval, and reviewer override engine.

Operates strictly on verified outputs from `sakshya/policy.py` (never using gold data).
Separates:
  - Verified cleared transactions (explicitly complete ledger, same currency, Decimal paise math)
  - Conditional transactions (missing receipt -> payment state UNKNOWN, never assumed 0 paid)
  - Held / blocked transactions (conflicting references, overpayments, currency/supplier mismatches,
    duplicate distinct invoices, or unverified extractions — strictly excluded from verified totals)

Also provides a plain OCR/FTS5 lexical baseline on the exact same SQLite database so retrieval
quality (recall@3, cited correctness, missing-answer errors, false joins, duplicate effects) can
be compared head-to-head against Patram-structured retrieval on the same corpus and queries.
"""

import csv
import hashlib
import io
import re
import sqlite3
from decimal import Decimal, InvalidOperation

from sakshya import policy

ROLE_PATTERNS = [
    ("credit_note", re.compile(r"(?i)\bcredit\s*note\b|\bcr\.?\s*note\b")),
    ("purchase_order", re.compile(r"(?i)\bpurchase\s*order\b|\bp\.?\s*o\.?\b")),
    ("receipt", re.compile(r"(?i)\bpayment\s*receipt\b|\breceipt\b|\bpayment\s*voucher\b")),
    ("invoice", re.compile(r"(?i)\btax\s*invoice\b|\binvoice\b|\bbill\b")),
]

CURRENCY_NORM = {
    "inr": "INR", "rs": "INR", "rs.": "INR", "₹": "INR", "rupees": "INR",
    "usd": "USD", "$": "USD", "us$": "USD",
    "eur": "EUR", "€": "EUR",
    "gbp": "GBP", "£": "GBP",
}

SUPPLIER_STOP = {"pvt", "ltd", "limited", "llp", "inc", "co", "company", "private", "industries", "india"}


def canonical_id(value):
    """Normalize case and punctuation while keeping letters and digits (O/0, I/1, S/5) strictly distinct."""
    if value is None:
        return None
    s = re.sub(r"[^A-Z0-9]", "", str(value).strip().upper())
    return s or None


def canonical_role(value):
    if not value:
        return None
    s = str(value).strip()
    low = s.casefold().replace(" ", "_")
    if low in ("invoice", "purchase_order", "credit_note", "receipt"):
        return low
    for role, pat in ROLE_PATTERNS:
        if pat.search(s):
            return role
    return None


def canonical_currency(value):
    if not value:
        return None
    s = str(value).strip()
    low = s.casefold()
    if low in CURRENCY_NORM:
        return CURRENCY_NORM[low]
    m = re.search(r"(?i)\b(INR|USD|EUR|GBP|RS\.?)\b|[₹$€£]", s)
    if m:
        tok = m.group(0).casefold()
        return CURRENCY_NORM.get(tok, tok.upper().rstrip("."))
    return s.upper()[:6]


def canonical_money(value):
    if value is None or isinstance(value, bool):
        return None
    raw = str(value).strip()
    raw = re.sub(r"(?i)^(?:INR|USD|EUR|GBP|RS\.?|₹|\$|€|£)\s*", "", raw)
    raw = re.sub(r"\s*(?:INR|USD|EUR|GBP|RS\.?|ONLY)$", "", raw, flags=re.I).strip()
    if not re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3})(?:\.\d{1,2})?", raw):
        return None
    try:
        return Decimal(raw.replace(",", "")).quantize(Decimal("0.01"))
    except (InvalidOperation, ValueError):
        return None


def supplier_tokens(name):
    if not name:
        return set()
    return {w for w in re.findall(r"[a-z0-9]{2,}", str(name).lower()) if w not in SUPPLIER_STOP}


def suppliers_compatible(a, b):
    """True when both supplier names are absent/overlapping, False when both are present and clearly different."""
    ta, tb = supplier_tokens(a), supplier_tokens(b)
    if not ta or not tb:
        return True
    return bool(ta & tb)


def content_hash_for(doc):
    """Compute stable SHA-256 content hash for exact file deduplication."""
    if doc.get("content_hash"):
        return str(doc["content_hash"])
    if doc.get("image_bytes"):
        return hashlib.sha256(doc["image_bytes"]).hexdigest()
    if doc.get("image_b64"):
        return hashlib.sha256(str(doc["image_b64"]).encode()).hexdigest()
    # Fallback to exact OCR text + doc fields if bytes not embedded (never mixes distinct files with different text)
    payload = repr((doc.get("ocr_text") or "", doc.get("page_id") or doc.get("file_name") or ""))
    return hashlib.sha256(payload.encode()).hexdigest()


def _field_map(doc):
    """Map canonical field name -> field dict from `doc['fields']`."""
    out = {}
    for f in doc.get("fields") or ():
        name = str(f.get("name") or "").strip().lower()
        if name:
            out[name] = f
    return out


def _accepted(fmap, *names):
    """Return `(value, field_dict)` for the first accepted (`status=='answered'`) field among `names`."""
    for n in names:
        f = fmap.get(n)
        if f and f.get("status") == "answered" and f.get("answer") not in (None, ""):
            return f["answer"], f
    return None, None


def _is_held_field(fmap, name):
    f = fmap.get(name)
    return bool(f and f.get("status") == "person")


def deduplicate_folder(documents):
    """Deduplicate identical files by content hash while retaining full provenance."""
    kept, duplicates = [], []
    seen = {}
    for idx, doc in enumerate(documents or ()):
        ch = content_hash_for(doc)
        doc_id = doc.get("doc_id") or doc.get("page_id") or f"doc_{idx + 1}"
        fname = doc.get("file_name") or f"{doc_id}.png"
        if ch in seen:
            duplicates.append({
                "file_name": fname,
                "doc_id": doc_id,
                "content_hash": ch[:16],
                "duplicate_of": seen[ch],
            })
            continue
        seen[ch] = doc_id
        dcopy = dict(doc)
        dcopy["doc_id"] = doc_id
        dcopy["file_name"] = fname
        dcopy["content_hash"] = ch
        kept.append(dcopy)
    return kept, duplicates


def extract_record(doc):
    """Convert one policy-verified document into a typed ledger record."""
    fmap = _field_map(doc)
    manual_role = canonical_role(doc.get("manual_role"))
    raw_role, role_f = _accepted(fmap, "document_type", "role")
    inferred_role = canonical_role(raw_role) or canonical_role(doc.get("role"))
    role = manual_role or inferred_role or "unknown"
    reviewed = bool(doc.get("reviewed_by_human") or manual_role or any(f.get("reviewed_by_human") for f in fmap.values()))

    sup_v, sup_f = _accepted(fmap, "supplier_name", "vendor", "supplier")
    own_v, own_f = _accepted(fmap, "document_number", "document_no")
    inv_v, inv_f = _accepted(fmap, "invoice_number", "invoice_no", "invoice_id")
    po_v, po_f = _accepted(fmap, "purchase_order_number", "po_number", "po_no")
    date_v, date_f = _accepted(fmap, "document_date", "invoice_date", "date")
    cur_v, cur_f = _accepted(fmap, "currency")
    amt_v, amt_f = _accepted(fmap, "amount", "grand_total", "amount_paid", "credit_amount", "total")

    # For invoices, own_no and invoice_number may refer to the same printed ID
    if role == "invoice" and not inv_v and own_v:
        inv_v, inv_f = own_v, own_f
    if role == "purchase_order" and not po_v and own_v:
        po_v, po_f = own_v, own_f
    if not own_v:
        own_v, own_f = (inv_v, inv_f) if role == "invoice" else (po_v, po_f) if role == "purchase_order" else (None, None)

    # Check required fields for this role (any held/unverified required field flags the document!)
    required = {
        "invoice": ("document_type", "invoice_number", "currency", "amount"),
        "purchase_order": ("document_type", "purchase_order_number", "currency", "amount"),
        "receipt": ("document_type", "document_number", "invoice_number", "currency", "amount"),
        "credit_note": ("document_type", "document_number", "invoice_number", "currency", "amount"),
    }.get(role, ("document_type",))

    held_fields = []
    for req in required:
        if req == "document_type" and manual_role:
            continue
        f = fmap.get(req)
        if f is None:
            # Allow fallback alias (e.g. grand_total for amount)
            if req == "amount" and amt_f is not None:
                continue
            if req == "invoice_number" and role == "invoice" and inv_f is not None:
                continue
            if req == "purchase_order_number" and role == "purchase_order" and po_f is not None:
                continue
            continue
        if f.get("status") != "answered" or f.get("answer") in (None, ""):
            held_fields.append({
                "field": req,
                "status": f.get("status", "person"),
                "reason": f.get("reason") or f.get("why") or "field not verified",
                "smallest_question": f.get("smallest_question"),
                "direct_patram": f.get("direct_patram"),
                "alternatives": f.get("alternatives") or [],
            })

    if role == "unknown":
        held_fields.append({"field": "document_type", "status": "person", "reason": "document role could not be verified"})

    def box_of(f):
        if not f:
            return []
        return f.get("region") or f.get("evidence") or ((f.get("proof") or {}).get("where") or {}).get("evidence") or []

    return {
        "doc_id": doc["doc_id"],
        "file_name": doc["file_name"],
        "content_hash": doc["content_hash"][:16],
        "role": role,
        "role_source": "manual" if manual_role else ("patram_verified" if inferred_role else "unverified"),
        "reviewed_by_human": reviewed,
        "supplier": sup_v,
        "document_number": own_v,
        "document_id_key": canonical_id(own_v),
        "invoice_number": inv_v,
        "invoice_id_key": canonical_id(inv_v),
        "purchase_order_number": po_v,
        "po_id_key": canonical_id(po_v),
        "date": date_v,
        "currency": canonical_currency(cur_v),
        "amount_raw": amt_v,
        "amount": canonical_money(amt_v),
        "held_fields": held_fields,
        "ocr_text": doc.get("ocr_text") or "",
        "boxes": {
            "document_type": box_of(role_f),
            "supplier_name": box_of(sup_f),
            "document_number": box_of(own_f),
            "invoice_number": box_of(inv_f),
            "purchase_order_number": box_of(po_f),
            "currency": box_of(cur_f),
            "amount": box_of(amt_f),
        },
        "fields": doc.get("fields") or [],
    }


def reconcile_folder(documents, complete_ledger=True):
    """Reconcile an unordered messy folder of supplier documents into a verified accounts-payable ledger.

    Parameters
    ----------
    documents       : list[dict] (each carrying `fields` verified through `sakshya/policy.py`)
    complete_ledger : bool; if True, invoices with at least one verified linked payment and zero
                      conflicts produce a cleared remaining balance (explicitly labeled as conditional
                      on supplied documents). Missing receipts ALWAYS stay `conditional` (`remaining=None`).
    """
    unique_docs, duplicates = deduplicate_folder(documents)
    records = [extract_record(d) for d in unique_docs]

    by_role = {"invoice": [], "purchase_order": [], "credit_note": [], "receipt": [], "unknown": []}
    for rec in records:
        by_role[rec["role"] if rec["role"] in by_role else "unknown"].append(rec)

    # Index verified POs and invoices by strict canonical ID (O/0, I/1, S/5 distinct!)
    pos_by_id = {}
    for po in by_role["purchase_order"]:
        if po["po_id_key"]:
            pos_by_id.setdefault(po["po_id_key"], []).append(po)

    invs_by_id = {}
    for inv in by_role["invoice"]:
        if inv["invoice_id_key"]:
            invs_by_id.setdefault(inv["invoice_id_key"], []).append(inv)

    # Detect orphan receipts / credit notes whose referenced invoice_id does not exist in the folder
    orphan_docs = []
    for role in ("receipt", "credit_note"):
        for doc in by_role[role]:
            ikey = doc["invoice_id_key"]
            if ikey and ikey not in invs_by_id:
                orphan_docs.append(doc)

    # Detect duplicate distinct receipts / credit notes by own document_id
    dup_own_keys = set()
    for role in ("receipt", "credit_note", "purchase_order"):
        seen_k = {}
        for doc in by_role[role]:
            dk = doc["document_id_key"]
            if dk:
                seen_k.setdefault(dk, []).append(doc["doc_id"])
        for dk, ids in seen_k.items():
            if len(ids) > 1:
                dup_own_keys.add((role, dk))

    transactions = []
    verified_totals_by_currency = {}
    cleared_list, conditional_list, held_list = [], [], []

    for inv_key, inv_group in sorted(invs_by_id.items()):
        inv = inv_group[0]
        conflicts = []
        notes = []
        linked_docs = [inv]
        citations = [{"doc_id": inv["doc_id"], "role": "invoice", "field": "invoice_number", "value": inv["invoice_number"], "boxes": inv["boxes"]["invoice_number"]}]

        # 1. Duplicate distinct invoices sharing the same invoice_id
        if len(inv_group) > 1:
            linked_docs.extend(inv_group[1:])
            conflicts.append({
                "type": "duplicate_invoice_id",
                "detail": f"Multiple distinct files claim invoice {inv['invoice_number']} ({', '.join(x['doc_id'] for x in inv_group)}).",
                "docs": [x["doc_id"] for x in inv_group],
            })

        # 2. Unverified required fields on the invoice itself
        if inv["held_fields"]:
            conflicts.append({
                "type": "unverified_extraction",
                "detail": f"Invoice {inv['invoice_number']} has unverified field(s): {', '.join(h['field'] for h in inv['held_fields'])}.",
                "docs": [inv["doc_id"]],
                "held_fields": inv["held_fields"],
            })

        # 3. Link Purchase Order (one PO can cover multiple invoices!)
        linked_po = None
        if inv["po_id_key"]:
            matching_pos = pos_by_id.get(inv["po_id_key"], [])
            if matching_pos:
                linked_po = matching_pos[0]
                linked_docs.append(linked_po)
                citations.append({"doc_id": linked_po["doc_id"], "role": "purchase_order", "field": "purchase_order_number", "value": linked_po["purchase_order_number"], "boxes": linked_po["boxes"]["purchase_order_number"]})
                if linked_po["held_fields"]:
                    conflicts.append({"type": "unverified_extraction", "detail": f"Linked PO {linked_po['purchase_order_number']} has unverified fields.", "docs": [linked_po["doc_id"]]})
                if not suppliers_compatible(inv["supplier"], linked_po["supplier"]):
                    conflicts.append({"type": "supplier_mismatch", "detail": f"Invoice supplier '{inv['supplier']}' differs from PO supplier '{linked_po['supplier']}'.", "docs": [inv["doc_id"], linked_po["doc_id"]]})
                if inv["currency"] and linked_po["currency"] and inv["currency"] != linked_po["currency"]:
                    conflicts.append({"type": "currency", "detail": f"Invoice currency {inv['currency']} differs from PO currency {linked_po['currency']}.", "docs": [inv["doc_id"], linked_po["doc_id"]]})
            else:
                # Check if same supplier supplied a DIFFERENT PO in this folder -> explicit PO mismatch!
                same_sup_pos = [p for p in by_role["purchase_order"] if suppliers_compatible(inv["supplier"], p["supplier"]) and p["po_id_key"]]
                if same_sup_pos:
                    other_po = same_sup_pos[0]
                    linked_docs.append(other_po)
                    conflicts.append({
                        "type": "identifier_link",
                        "detail": f"Invoice {inv['invoice_number']} references {inv['purchase_order_number']}, but supplier PO on file is {other_po['purchase_order_number']}.",
                        "docs": [inv["doc_id"], other_po["doc_id"]],
                        "printed_refs": [inv["purchase_order_number"], other_po["purchase_order_number"]],
                    })
                else:
                    notes.append(f"Referenced PO {inv['purchase_order_number']} was not supplied in this folder.")

        # 4. Link verified Credit Notes & Payment Receipts by strict canonical invoice_id + supplier check
        linked_credits, linked_receipts = [], []
        for role, bucket in (("credit_note", linked_credits), ("receipt", linked_receipts)):
            for doc in by_role[role]:
                if doc["invoice_id_key"] != inv_key:
                    continue
                linked_docs.append(doc)
                if not suppliers_compatible(inv["supplier"], doc["supplier"]):
                    conflicts.append({
                        "type": "supplier_mismatch",
                        "detail": f"{role} {doc['document_number']} supplier '{doc['supplier']}' differs from invoice supplier '{inv['supplier']}'.",
                        "docs": [inv["doc_id"], doc["doc_id"]],
                    })
                    continue
                if doc["held_fields"]:
                    conflicts.append({
                        "type": "unverified_extraction",
                        "detail": f"Linked {role} {doc['document_number'] or doc['doc_id']} has unverified field(s): {', '.join(h['field'] for h in doc['held_fields'])}.",
                        "docs": [doc["doc_id"]],
                        "held_fields": doc["held_fields"],
                    })
                if (role, doc["document_id_key"]) in dup_own_keys:
                    conflicts.append({
                        "type": f"duplicate_{role}",
                        "detail": f"Multiple distinct files share {role} number {doc['document_number']}.",
                        "docs": [doc["doc_id"]],
                    })
                if inv["currency"] and doc["currency"] and inv["currency"] != doc["currency"]:
                    conflicts.append({
                        "type": "currency",
                        "detail": f"Linked {role} currency {doc['currency']} differs from invoice currency {inv['currency']}.",
                        "docs": [inv["doc_id"], doc["doc_id"]],
                    })
                bucket.append(doc)
                citations.append({"doc_id": doc["doc_id"], "role": role, "field": "amount", "value": doc["amount_raw"], "invoice_ref": doc["invoice_number"], "boxes": doc["boxes"]["amount"]})

        # 5. Detect supplier-matched orphan receipt/credit referencing a WRONG/unmatched invoice ID!
        #    (e.g., Hero Receipt Swap: Deccan Paper receipt references INV-7449 while INV-7351 lacks a receipt!)
        if not linked_receipts:
            for orph in orphan_docs:
                if orph["role"] == "receipt" and suppliers_compatible(inv["supplier"], orph["supplier"]):
                    linked_docs.append(orph)
                    conflicts.append({
                        "type": "identifier_link",
                        "detail": f"Receipt {orph['document_number'] or orph['doc_id']} from {orph['supplier'] or 'same supplier'} references {orph['invoice_number']}, which does not match invoice {inv['invoice_number']}.",
                        "docs": [inv["doc_id"], orph["doc_id"]],
                        "printed_refs": [inv["invoice_number"], orph["invoice_number"]],
                    })
                    citations.append({"doc_id": orph["doc_id"], "role": "receipt", "field": "invoice_number", "value": orph["invoice_number"], "boxes": orph["boxes"]["invoice_number"]})

        # 6. Exact Decimal arithmetic checks (paise precision, same currency, no double-counting)
        inv_total = inv["amount"]
        cred_total = sum((c["amount"] for c in linked_credits if c["amount"] is not None), Decimal("0.00"))
        paid_total = sum((r["amount"] for r in linked_receipts if r["amount"] is not None), Decimal("0.00"))
        if inv_total is None:
            conflicts.append({"type": "invoice_total", "detail": "Invoice total amount could not be verified as a decimal figure.", "docs": [inv["doc_id"]]})
        else:
            if linked_credits and cred_total > inv_total:
                conflicts.append({"type": "credits_vs_total", "detail": f"Linked credits ({cred_total:.2f}) exceed invoice total ({inv_total:.2f}).", "docs": [inv["doc_id"], *[c["doc_id"] for c in linked_credits]]})
            if linked_receipts and paid_total > inv_total:
                conflicts.append({"type": "payments_vs_total", "detail": f"Linked receipt payments ({paid_total:.2f}) exceed invoice total ({inv_total:.2f}).", "docs": [inv["doc_id"], *[r["doc_id"] for r in linked_receipts]]})
            if linked_credits and linked_receipts and (cred_total + paid_total) > inv_total:
                conflicts.append({"type": "payments_and_credits_vs_total", "detail": f"Credits ({cred_total:.2f}) + payments ({paid_total:.2f}) exceed invoice total ({inv_total:.2f}).", "docs": [inv["doc_id"], *[c["doc_id"] for c in linked_credits], *[r["doc_id"] for r in linked_receipts]]})

        any_reviewed = any(d["reviewed_by_human"] for d in linked_docs)
        if conflicts:
            status = "held"
            remaining = None
        elif not linked_receipts or not complete_ledger:
            status = "conditional"
            remaining = None
            notes.append("No linked payment receipt supplied; payment state is unknown (never inferred as zero paid).")
        else:
            status = "cleared"
            remaining = (inv_total - cred_total - paid_total).quantize(Decimal("0.01"))
            cur = inv["currency"] or "UNKNOWN"
            verified_totals_by_currency[cur] = verified_totals_by_currency.get(cur, Decimal("0.00")) + remaining

        txn = {
            "invoice_number": inv["invoice_number"],
            "invoice_id_key": inv_key,
            "supplier": inv["supplier"],
            "date": inv["date"],
            "currency": inv["currency"],
            "invoice_total": f"{inv_total:.2f}" if inv_total is not None else None,
            "credits_total": f"{cred_total:.2f}",
            "payments_total": f"{paid_total:.2f}" if linked_receipts else None,
            "remaining": f"{remaining:.2f}" if remaining is not None else None,
            "status": status,
            "reviewed_by_human": any_reviewed,
            "doc_ids": list(dict.fromkeys(d["doc_id"] for d in linked_docs)),
            "conflicts": conflicts,
            "notes": notes,
            "citations": citations,
        }
        transactions.append(txn)
        if status == "cleared":
            cleared_list.append(txn)
        elif status == "conditional":
            conditional_list.append(txn)
        else:
            held_list.append(txn)

    # Also surface any invoice documents whose invoice_number itself was held/unverified!
    for inv in by_role["invoice"]:
        if not inv["invoice_id_key"]:
            txn = {
                "invoice_number": None,
                "invoice_id_key": None,
                "supplier": inv["supplier"],
                "date": inv["date"],
                "currency": inv["currency"],
                "invoice_total": f"{inv['amount']:.2f}" if inv["amount"] is not None else None,
                "credits_total": "0.00",
                "payments_total": None,
                "remaining": None,
                "status": "held",
                "reviewed_by_human": inv["reviewed_by_human"],
                "doc_ids": [inv["doc_id"]],
                "conflicts": [{"type": "unverified_extraction", "detail": f"Invoice number on {inv['doc_id']} was not verified.", "docs": [inv["doc_id"]], "held_fields": inv["held_fields"]}],
                "notes": [],
                "citations": [],
            }
            transactions.append(txn)
            held_list.append(txn)

    return {
        "policy_version": policy.POLICY_VERSION,
        "authenticity": "not_assessed",
        "complete_ledger_assumption": bool(complete_ledger),
        "documents_input": len(documents or ()),
        "documents_unique": len(records),
        "duplicates_deduped": duplicates,
        "records": records,
        "transactions": transactions,
        "cleared": cleared_list,
        "conditional": conditional_list,
        "held": held_list,
        "orphan_documents": [d["doc_id"] for d in orphan_docs],
        "verified_outstanding_by_currency": {k: f"{v:.2f}" for k, v in sorted(verified_totals_by_currency.items())},
        "assumptions": [
            "Computes only against supplied, policy-verified fields; held items are excluded from verified totals.",
            "Identifier matching keeps O/0, I/1, and S/5 strictly distinct; amount equality is never treated as identity.",
            "Missing payment receipts stay conditional/unknown and are never assumed to mean zero paid.",
            "Exact duplicate files (matching SHA-256) are deduplicated with provenance retained to prevent double-counting.",
            "Consistency across supplied documents does not establish legal authenticity; no payment is ever initiated.",
        ],
    }


def export_verified_csv(ledger):
    """Return CSV string containing ONLY verified cleared rows (never held items)."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["invoice_number", "supplier", "date", "currency", "invoice_total", "credits_total", "payments_total", "remaining_outstanding", "reviewed_by_human", "supporting_docs"])
    for t in ledger.get("cleared") or ():
        writer.writerow([
            t["invoice_number"], t["supplier"] or "", t["date"] or "", t["currency"] or "",
            t["invoice_total"], t["credits_total"], t["payments_total"], t["remaining"],
            "yes" if t["reviewed_by_human"] else "no", ";".join(t["doc_ids"]),
        ])
    return buf.getvalue()


class FolderIndex:
    """Dual SQLite FTS5 plain-OCR index AND Patram-structured ledger over the same folder."""

    def __init__(self, documents, complete_ledger=True):
        self.documents = documents
        self.ledger = reconcile_folder(documents, complete_ledger=complete_ledger)
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE VIRTUAL TABLE ocr_fts USING fts5(doc_id UNINDEXED, text)")
        for rec in self.ledger["records"]:
            self.db.execute("INSERT INTO ocr_fts(doc_id, text) VALUES (?, ?)", (rec["doc_id"], rec["ocr_text"]))
        self.db.commit()

    def search_ocr_lexical(self, query, k=3):
        """Plain OCR + SQLite FTS5 lexical baseline (no Patram structure, no constrained joins)."""
        toks = re.findall(r"[A-Za-z0-9]+", str(query or ""))
        if not toks:
            return []
        # Prefer specific ID-like tokens first, else OR query across tokens
        id_toks = [t for t in toks if any(c.isdigit() for c in t) and len(t) >= 3]
        fts_q = " OR ".join(f'"{t}"' for t in (id_toks or toks))
        try:
            rows = self.db.execute(
                "SELECT doc_id, bm25(ocr_fts) FROM ocr_fts WHERE ocr_fts MATCH ? ORDER BY bm25(ocr_fts) LIMIT ?",
                (fts_q, int(k)),
            ).fetchall()
            return [r[0] for r in rows]
        except sqlite3.OperationalError:
            return []

    def query(self, intent, target=None):
        """Execute one of the 3 reliable Track-3 folder intents with explicit absent & review paths."""
        key = canonical_id(target) if target else None
        txns = self.ledger["transactions"]
        records = self.ledger["records"]

        if intent == "outstanding_balances":
            if key:
                matched = [t for t in txns if t["invoice_id_key"] == key]
                if not matched:
                    return {
                        "intent": intent, "target": target, "status": "absent", "decision": "abstain",
                        "abstention_kind": "absent", "pages": [],
                        "answer": f"No invoice matching '{target}' was found in this folder.",
                    }
                t = matched[0]
                return {
                    "intent": intent, "target": target, "status": t["status"],
                    "decision": "accept" if t["status"] == "cleared" else "review",
                    "remaining": t["remaining"], "currency": t["currency"],
                    "pages": t["doc_ids"], "transaction": t,
                    "assumptions": self.ledger["assumptions"],
                }
            return {
                "intent": intent, "status": "ok",
                "verified_outstanding_by_currency": self.ledger["verified_outstanding_by_currency"],
                "cleared": self.ledger["cleared"],
                "conditional": self.ledger["conditional"],
                "held": self.ledger["held"],
                "duplicates_deduped": self.ledger["duplicates_deduped"],
                "csv": export_verified_csv(self.ledger),
                "assumptions": self.ledger["assumptions"],
            }

        if intent == "supporting_docs":
            if not key:
                return {"intent": intent, "status": "review", "decision": "review", "pages": [], "answer": "Provide an invoice or PO number to look up supporting documents."}
            # Match invoice first, else PO
            matched_txns = [t for t in txns if t["invoice_id_key"] == key]
            if matched_txns:
                t = matched_txns[0]
                return {
                    "intent": intent, "target": target, "status": t["status"],
                    "decision": "accept" if t["status"] in ("cleared", "conditional") else "review",
                    "pages": t["doc_ids"], "citations": t["citations"], "transaction": t,
                }
            # Try Purchase Order lookup
            po_docs = [r for r in records if r["po_id_key"] == key]
            if po_docs:
                pages = list(dict.fromkeys(r["doc_id"] for r in po_docs))
                return {"intent": intent, "target": target, "status": "cleared", "decision": "accept", "pages": pages}
            return {
                "intent": intent, "target": target, "status": "absent", "decision": "abstain",
                "abstention_kind": "absent", "pages": [],
                "answer": f"No supporting documents for '{target}' exist in this folder.",
            }

        if intent == "explain_hold":
            if not key:
                return {"intent": intent, "status": "ok", "held": self.ledger["held"]}
            matched = [t for t in txns if t["invoice_id_key"] == key]
            if not matched:
                return {
                    "intent": intent, "target": target, "status": "absent", "decision": "abstain",
                    "abstention_kind": "absent", "pages": [],
                    "answer": f"No transaction matching '{target}' exists in this folder.",
                }
            t = matched[0]
            if t["status"] == "cleared":
                return {"intent": intent, "target": target, "status": "cleared", "pages": t["doc_ids"], "answer": f"Invoice {t['invoice_number']} is cleared (not held)."}
            return {
                "intent": intent, "target": target, "status": t["status"],
                "pages": t["doc_ids"], "conflicts": t["conflicts"], "notes": t["notes"],
                "citations": t["citations"], "transaction": t,
            }

        return {"intent": intent, "status": "review", "answer": f"Unsupported intent: {intent}"}


def apply_review_override(documents, doc_id, field_name, new_value, action="correct"):
    """Apply a human reviewer's correction or confirmation to a held field, marking it reviewed permanently."""
    updated = []
    for d in documents:
        dc = dict(d)
        if dc.get("doc_id") == doc_id or dc.get("page_id") == doc_id:
            dc["reviewed_by_human"] = True
            new_fields = []
            found = False
            for f in dc.get("fields") or ():
                fc = dict(f)
                if fc.get("name") == field_name:
                    found = True
                    fc["reviewed_by_human"] = True
                    fc["review_action"] = action
                    if action == "correct":
                        fc["answer"] = new_value
                        fc["status"] = "answered"
                        fc["decision"] = "accept"
                        fc["reason"] = f"Human reviewer corrected {field_name} to '{new_value}'."
                    elif action == "confirm":
                        val = new_value if new_value not in (None, "") else (fc.get("direct_patram") or fc.get("answer"))
                        fc["answer"] = val
                        fc["status"] = "answered" if val not in (None, "") else "absent"
                        fc["decision"] = "accept" if val not in (None, "") else "abstain"
                        fc["reason"] = f"Human reviewer confirmed {field_name} as '{val}'."
                new_fields.append(fc)
            if not found and field_name == "document_type":
                dc["manual_role"] = new_value
            dc["fields"] = new_fields
        updated.append(dc)
    return updated
