"""Single authoritative Track 3 decision policy shared by API, web app, batch replay, and folder ledger.

Strict inference boundary:
  - Inputs are ONLY page evidence (OCR lines, frozen Patram 1.5 call outputs, geometry)
    and the user's question / optional explicit field schema.
  - NEVER reads `gold`, `conflict`, `split`, `source`, `suite`, or `track`.
  - Field type (`number`, `date`, `gstin`, `text`) comes ONLY from explicit user schema
    or question-only inference (`infer_kind`).
  - Every output exposes:
      status           : 'answered' | 'absent' | 'faulty' | 'person'
      decision         : 'accept' | 'abstain' | 'review'
      abstention_kind  : None | 'absent' | 'invalid'
      answer           : accepted value or None
      page             : 1-indexed supporting page or None
      region           : list of [x0, y0, x1, y1] evidence boxes on `page`
      reason           : human-readable explanation
      smallest_question: targeted single question for a human reviewer (when decision == 'review')
      direct_patram    : raw first-read value from Patram 1.5 (before verification)
      alternatives     : competing values observed across views/pages
      proof            : deterministic zero-AI proof certificate
      proof_ok         : bool (independently re-verified by `proof_check.verify_proof`)
      policy_version   : frozen version string
      authenticity     : 'not_assessed' (explicitly separates consistency from authenticity)

Never converts ambiguous reads into `absent`. Never bypasses `proof_check.enforce_proof`.
"""

import re
from decimal import Decimal

from sakshya import agree, proof_check, solver, strict as strict_policy
from sakshya.proofs import GSTIN, gstin_valid

POLICY_VERSION = "sakshya-rc1.0"

SENTINEL_RE = re.compile(r"(?i)^\s*(?:n/?a|none|null|nil|nan|tbd|unknown|not\s+applicable|-+|--+)\s*$")
ILLEGIBLE_RE = re.compile(r"</?illegible(?:_partial)?>", re.I)
GSTIN_Q_RE = re.compile(r"(?i)\bgstin\b|\bgst\s*(?:no|num|number|id|in)\b")
DATE_Q_RE = re.compile(r"(?i)\b(?:date|dated|when|issued|due\s+date|valid\s+till|expiry)\b")
AMOUNT_Q_RE = re.compile(
    r"(?i)\b(?:total|amount|payable|gross|net|subtotal|sub-total|tax|vat|gst|cgst|sgst|igst|cash|tendered|paid|change|balance|price|fee|discount|credit|charge|worth|cost|sum)\b"
)
NEAR_GSTIN_RE = re.compile(r"^[0-9A-Z]{13,17}$")


def infer_kind(question, explicit_kind=None):
    """Infer field type strictly from explicit schema or question text (never from gold)."""
    if explicit_kind in ("number", "date", "gstin", "text"):
        return explicit_kind
    q = str(question or "")
    if GSTIN_Q_RE.search(q):
        return "gstin"
    if DATE_Q_RE.search(q):
        return "date"
    if AMOUNT_Q_RE.search(q):
        return "number"
    return "text"


def strict_gstin_ok(value):
    """True iff raw un-tweaked `value` passes 15-char GSTIN syntax, Indian state code, and mod-36."""
    sq = agree.squeezed(value)
    return bool(len(sq) == 15 and GSTIN.fullmatch(sq) and sq[:2] in proof_check.VALID_GST_STATES and gstin_valid(sq))


def near_bad_gstin(question, value, kind=None):
    """True when a GSTIN question received a 13..17-char alphanumeric failing strict Indian GSTIN check."""
    if not value:
        return False
    if (kind or infer_kind(question)) != "gstin":
        return False
    sq = agree.squeezed(value)
    return bool(NEAR_GSTIN_RE.fullmatch(sq) and not proof_check.valid_indian_gstin(value))


def strict_rounding_bad(calls, value):
    """True when a taxed summary `sums` has a 0.02..0.99 silent gap on a non-integral grand_total."""
    raw = (calls or {}).get("sums", {}).get("raw", "")
    ps = solver.parse_summary(raw)
    if not ps or ps["round_off"] != 0 or ps["tax"] <= 0:
        return False
    mv = agree.money(value)
    if mv is None or mv != ps["grand_total"]:
        return False
    gap = abs(ps["taxable_value"] + ps["tax"] - ps["grand_total"])
    # Only flag silent rounding gaps (0.02..0.99) when grand_total is NOT rounded to a whole unit.
    if gap <= agree.PAISA or gap >= Decimal("1.00"):
        return False
    return ps["grand_total"] != ps["grand_total"].to_integral_value()


def _direct_patram(page_states):
    """Return raw first-read value from Patram 1.5 across pages (None if absent/unreadable)."""
    for st in page_states:
        if st.get("plain") is not None:
            return st["plain"]
    return None


def _alternatives(page_states, chosen):
    """Collect distinct competing non-empty values observed across views/pages."""
    seen, out = [], []
    if chosen is not None:
        seen.append(chosen)
    for st in page_states:
        cands = [st.get("answer"), st.get("candidate"), st.get("plain")]
        cands.extend(r.get("value") for r in st.get("rivals") or () if isinstance(r, dict))
        for v in cands:
            if v is None:
                continue
            sv = str(v).strip()
            if not sv:
                continue
            if not any(agree.same(sv, prev) or agree.same(prev, sv) for prev in seen):
                seen.append(sv)
                out.append(sv)
    return out[:6]


def _smallest_question(question, status, reason, direct_val, alts, page):
    """Construct the smallest targeted question a human reviewer needs to resolve a held field."""
    if status != "person":
        return None
    q_clean = str(question or "this field").strip().rstrip("?")
    loc = f" on page {page}" if page else ""
    other_alts = [a for a in (alts or ()) if not (direct_val and (agree.same(a, direct_val) or agree.same(direct_val, a)))]
    if direct_val and other_alts:
        return f"Confirm '{q_clean}'{loc}: is the printed value '{direct_val}' or '{other_alts[0]}' (or absent)?"
    if len(other_alts) >= 2:
        return f"Confirm '{q_clean}'{loc}: choose between '{other_alts[0]}' and '{other_alts[1]}' (or absent)."
    if direct_val:
        return f"Verify '{q_clean}'{loc}: confirm whether '{direct_val}' matches the printed document ({reason})."
    return f"Locate '{q_clean}'{loc}: verify whether this field is printed or genuinely absent ({reason})."


def _apply_rc1_guards(result, question, page_states, calls_by_page=None, explicit_kind=None, use_strict=True):
    """Deterministic RC1 verification guards on top of `solver.solve_single_field`.

    Only downgrades unsafe/malformed accepts to `person` (review) — NEVER invents answers
    and NEVER converts ambiguous reads into `absent`.
    """
    res = dict(result)
    if use_strict:
        res = strict_policy.check(res, question, page_states)
    if res.get("status") != "answered":
        return res
    ans = res.get("answer")
    sval = str(ans or "").strip()
    kind = infer_kind(question, explicit_kind)

    def hold(why):
        out = dict(res)
        out["status"] = "person"
        out["decision"] = "review"
        out["answer"] = None
        out["why"] = why
        return out

    # 1. Reject placeholder sentinels ("NA", "N/A", "NONE", "TBD", "--")
    if not sval or SENTINEL_RE.fullmatch(sval):
        return hold("rc1: sentinel placeholder returned as value")

    # 2. Reject model illegibility markup tags leaked into accepted value
    if ILLEGIBLE_RE.search(sval):
        return hold("rc1: model flagged characters as partially illegible")

    # 3. Reject 13..17-char near-GSTIN that fails strict Indian GSTIN checksum/state code
    if near_bad_gstin(question, sval, kind=kind):
        return hold("rc1: malformed or checksum-invalid near-GSTIN")

    # 4. Reject non-integral silent rounding gap in taxed summary arithmetic (0.02..0.99)
    pg = res.get("page")
    calls = (calls_by_page or {}).get(pg) if pg else None
    if calls is None and calls_by_page:
        calls = next(iter(calls_by_page.values()), None)
    if calls and strict_rounding_bad(calls, sval):
        return hold("rc1: non-integral rounding discrepancy in summary arithmetic")

    # 5. Reject if blind reverse-label probe explicitly flagged a cancelled/superseded field
    if calls:
        rev_raw = (calls.get("role_rev") or {}).get("raw", "")
        rev_lbl = agree.given(rev_raw, "label") or ""
        if "NONE_CANCELLED" in rev_lbl.upper():
            return hold("rc1: blind reverse-label check flagged cancelled or superseded field")

    # 6. Always enforce deterministic zero-AI proof certificate last
    return proof_check.enforce_proof(res)


def format_decision(result, question, page_states, explicit_kind=None, policy_version=POLICY_VERSION):
    """Attach the complete Track 3 audit fields to a solver/guarded result dict."""
    out = dict(result)
    status = out.get("status", "person")
    decision = solver.decision_for(status)
    abstention_kind = "absent" if status == "absent" else ("invalid" if status == "faulty" else None)
    direct_val = _direct_patram(page_states)
    chosen = out.get("answer") if status == "answered" else None
    alts = _alternatives(page_states, chosen)
    where = (out.get("proof") or {}).get("where") or {}
    page = out.get("page") or where.get("page")
    region = out.get("evidence") or where.get("evidence") or where.get("boxes") or []
    reason = out.get("why") or ""

    out["status"] = status
    out["decision"] = decision
    out["abstention_kind"] = abstention_kind
    out["answer"] = chosen
    out["page"] = page
    out["region"] = region
    out["reason"] = reason
    out["smallest_question"] = _smallest_question(question, status, reason, direct_val, alts, page)
    out["direct_patram"] = direct_val
    out["alternatives"] = alts
    out["inferred_kind"] = infer_kind(question, explicit_kind)
    out["policy_version"] = policy_version
    out["authenticity"] = "not_assessed"
    return out


def decide_field(question, page_states, pages_total, together_reads=None, calls_by_page=None,
                 explicit_kind=None, use_strict=True, risk_gate=None):
    """THE single Track 3 field decision function reused across API, replay, batch, and ledger.

    Parameters
    ----------
    question       : str (user question)
    page_states    : list[dict] from `solver.extract_page_state` / `scale.page_states`
    pages_total    : int (true page count of the document; unread pages always escalate)
    together_reads : optional multi-page joint reads dict
    calls_by_page  : optional dict[int, dict] mapping 1-indexed page -> raw Patram calls
    explicit_kind  : optional explicit schema type ('number'|'date'|'gstin'|'text'); never gold
    use_strict     : bool, apply RC1 deterministic guards (default True)
    risk_gate      : optional callable `(result, question, page_states, calls_by_page) -> (allow: bool, risk: float, note: str)`
                     calibrated strictly on clean `original_train` calibration data.
                     A risk gate can ONLY tighten `accept -> review`, NEVER override a proof failure or conflict.
    """
    base = solver.solve_single_field(page_states, pages_total=int(pages_total), question=question, together_reads=together_reads)
    guarded = _apply_rc1_guards(base, question, page_states, calls_by_page=calls_by_page, explicit_kind=explicit_kind, use_strict=use_strict)
    if risk_gate is not None and guarded.get("status") == "answered":
        allow, risk_val, note = risk_gate(guarded, question, page_states, calls_by_page)
        guarded["risk_score"] = round(float(risk_val), 6)
        if not allow:
            guarded = dict(guarded, status="person", decision="review", answer=None, why=note or "rc1: calibrated risk gate held field for review")
    return format_decision(guarded, question, page_states, explicit_kind=explicit_kind)


def decide_document(field_results, page_summaries=()):
    """Run whole-document cross-field constraints + proof enforcement + Track 3 rollup."""
    checked, notes = solver.solve_document_fields(field_results, page_summaries=page_summaries)
    reformatted = []
    for item, orig in zip(checked, field_results):
        # Preserve original metadata and update status/decision/smallest_question if cross-field downgraded it
        updated = dict(orig)
        updated.update(item)
        if updated.get("status") == "answered":
            updated = proof_check.enforce_proof(updated)
        st = updated.get("status", "person")
        updated["decision"] = solver.decision_for(st)
        updated["abstention_kind"] = "absent" if st == "absent" else ("invalid" if st == "faulty" else None)
        if st != "answered":
            updated["answer"] = None
        updated["reason"] = updated.get("why") or ""
        updated["smallest_question"] = _smallest_question(
            updated.get("question", ""), st, updated["reason"], updated.get("direct_patram"), updated.get("alternatives") or [], updated.get("page")
        )
        updated["policy_version"] = POLICY_VERSION
        updated["authenticity"] = "not_assessed"
        reformatted.append(updated)
    return reformatted, notes
