"""Zero-review multi-view candidate arbiter for Starshot.

Instead of scoring risk on a single heuristic answer (`dial.best`), this module:
  1. Gathers every candidate answer produced across all Patram 1.5 views:
     `first`, `reason`, `label`, `close`, `close_hi`, `part 1..3`, `band`,
     question-independent page inventory (`inv`, with fenced-JSON parsing),
     summary arithmetic (`sums`, `sums2`), verified statutory GSTIN repair,
     and explicit `absent` (None).
  2. Strips model uncertainty tags (`<illegible_partial>`) while recording them
     as negative evidence features, and groups equivalent renderings cleanly.
  3. Computes zero-leakage candidate-level features (view votes, view-specific
     Patram token logprobs/margins/entropy, label-to-question overlap, reverse-label
     check, arithmetic closure, RapidOCR support, digit/GSTIN validity, edit-distance
     consensus, and Stage-2 Patram arbitration signals when available).
  4. Ranks candidates with a pure-NumPy L2 logistic regression + GBDT blend trained
     strictly on `dev` (5-fold grouped CV for model checks), outputting the single
     highest-probability answer at 100% automation (0% review).

Zero dataset names, document IDs, question IDs, or hardcoded foreign dictionaries.
Frozen Patram 1.5 remains the sole document reader.
"""

import collections
import hashlib
import math
import re
from decimal import Decimal

import numpy as np

from sakshya import agree, solver
from sakshya.active import inventory as _strict_inventory
from sakshya.proof_check import VALID_GST_STATES, valid_indian_gstin
from sakshya.proofs import GSTIN, gstin_valid
from sakshya.starshot import features as F, models as M


def strict_gstin_ok(value):
    """True iff raw un-repaired `value` already passes 15-char GSTIN syntax, state code, and mod-36 checksum."""
    sq = agree.squeezed(value)
    return bool(len(sq) == 15 and GSTIN.fullmatch(sq) and sq[:2] in VALID_GST_STATES and gstin_valid(sq))

TAG_RE = re.compile(r"</?illegible(?:_partial)?>", re.I)
STOP = {"what", "which", "when", "where", "who", "this", "that", "from", "with", "does", "page", "document", "value", "printed", "the", "and", "for", "are", "was", "were", "have", "has", "any", "how", "many", "much", "name", "give", "find", "copy", "exact"}
MONEY_Q = {"total", "amount", "payable", "gross", "net", "subtotal", "tax", "vat", "gst", "cash", "tendered", "paid", "change", "balance", "due", "price", "fee", "discount", "cgst", "sgst", "igst", "round"}
TOTAL_Q = {"total", "payable", "grand", "amount"}
CASH_Q = {"cash", "tendered", "paid", "handed", "received"}
CHANGE_Q = {"change", "returned", "back"}
TAX_Q = {"tax", "vat", "gst", "cgst", "sgst", "igst"}
SUB_Q = {"subtotal", "sub", "taxable", "net", "before"}
DATE_Q = {"date", "dated", "issued", "issue", "due", "expiry", "when"}
DUE_Q = {"due", "expiry", "valid", "until"}
ID_Q = {"number", "no", "id", "invoice", "order", "po", "contract", "receipt", "bill", "reference", "ref", "gstin", "registration", "code"}
INV_Q = {"invoice", "bill", "receipt", "ticket", "doc"}
PO_Q = {"order", "po", "purchase"}
NEG_LBL = {"old", "expired", "cancelled", "canceled", "superseded", "draft", "instruction", "message", "note", "previous", "prior", "void"}
NUM_TOK = re.compile(r"(?<![A-Za-z0-9])[-+]?\d[\d,.\s]{0,18}\d(?![A-Za-z0-9])|\b\d\b")
ID_TOK = re.compile(r"[A-Za-z0-9][A-Za-z0-9/\-_.:]{3,28}")
DATE_RE = re.compile(r"(?:\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|\d{1,2}[\s\-][A-Za-z]{3,9}[\s\-,]+\d{2,4})")
CURRENCY_RE = re.compile(r"(?i)\b(?:inr|rs\.?|rp\.?|usd|eur|gbp|idr|sgd|myr|jpy|chf|cad|aud)\b|[₹$€£¥]")
PURE_NUM_STR = re.compile(r"^[+-]?\d{1,3}(?:[.,\s]\d{3})*(?:[.,]\d{1,2})?$|^[+-]?\d+(?:[.,]\d{1,2})?$")
TWINS = set("O0I1L6C5S8B2Z")
QUOTED_RE = re.compile(r'"([^"\n]{1,40})"')


def _clean_raw(raw):
    if not raw:
        return "", False
    had_tag = bool(TAG_RE.search(raw))
    return TAG_RE.sub("", raw).strip(), had_tag


def parse_inv_flex(raw):
    """Parse question-independent page inventory JSON even when wrapped in markdown fences or prose."""
    if not raw:
        return []
    t = TAG_RE.sub("", raw).strip()
    m = re.search(r"```(?:json)?\s*([\s\S]*?)```", t, flags=re.I)
    if m:
        t = m.group(1).strip()
    res = _strict_inventory(t)
    if res:
        return res
    a, b = t.find("["), t.rfind("]")
    if a >= 0 and b > a:
        res = _strict_inventory(t[a:b + 1])
        if res:
            return res
    pairs = re.findall(r'\[\s*"([^"\n]{1,80})"\s*,\s*"([^"\n]{0,120})"\s*\]', t)
    return [(k.strip(), v.strip()) for k, v in pairs if k.strip() and v.strip()]


def _words(s):
    return {w for w in re.findall(r"[a-z0-9]{2,}", str(s or "").lower()) if w not in STOP}


def _strip_noise_val(v, q_kind):
    """Clean pure-display wrappers (like '<illegible_partial>' or stray trailing whitespace)."""
    if v is None:
        return None
    s = TAG_RE.sub("", str(v)).strip()
    if not s or F.SENTINEL.fullmatch(s):
        return None
    # Strip trailing/leading punctuation artifacts when numeric
    if q_kind == "number":
        s_nc = CURRENCY_RE.sub("", s).strip(" :;,.")
        if PURE_NUM_STR.fullmatch(s_nc):
            return s_nc
    return s


def _val_num(v):
    if v is None:
        return None
    return F._norm_locale_num(v)


def _cand_same(a, b, q_kind, q_name=None):
    """Conservative equivalence for deduplicating identical candidate strings."""
    if a is None or b is None:
        return a is None and b is None
    sa, sb = str(a).strip(), str(b).strip()
    if sa.lower() == sb.lower():
        return True
    if q_kind == "number":
        na, nb = _val_num(sa), _val_num(sb)
        if na is not None and nb is not None:
            return na == nb
    sqa, sqb = agree.squeezed(sa), agree.squeezed(sb)
    if sqa and sqa == sqb:
        return True
    if q_name == "invoice_number" or q_kind == "text":
        pa, pb = agree.squeezed(F._norm_inv_prefix(sa)), agree.squeezed(F._norm_inv_prefix(sb))
        if len(pa) >= 5 and pa == pb:
            return True
    return False


def _rep_score(v, q_kind):
    """Prefer the cleanest canonical surface string within an equivalence class."""
    s = str(v).strip()
    score = 0.0
    if not TAG_RE.search(s):
        score += 4.0
    if not CURRENCY_RE.search(s):
        score += 1.0
    if q_kind == "number":
        if PURE_NUM_STR.fullmatch(s):
            score += 3.0
        # Penalize extra prefix letters like "DU 1,565,938"
        if re.search(r"[A-Za-z]", CURRENCY_RE.sub("", s)):
            score -= 4.0
    else:
        # Prefer pure ID without leading "ID "/"INV " noise only if identical after _norm_inv_prefix
        if not re.match(r"(?i)^(?:id|no|num)[:.\s]+", s):
            score += 0.5
        if len(s) >= 4:
            score += 0.2
    return score - 0.01 * len(s)


def _extract_value_from_call(raw):
    clean, had_tag = _clean_raw(raw)
    if not clean:
        return None, had_tag, True
    obj = agree.last_json(clean)
    if "answer" in obj:
        ans = obj["answer"]
        if ans is None or str(ans).strip().lower() in ("null", "none", ""):
            return None, had_tag, False
        return TAG_RE.sub("", str(ans)).strip(), had_tag, False
    g = agree.given(clean)
    return (TAG_RE.sub("", str(g)).strip() if g is not None else None), had_tag, (g is None)


def _near_tokens_from_text(raw, q_kind):
    """Extract plausible candidate tokens from blind crop / reason prose."""
    clean, _ = _clean_raw(raw)
    if not clean:
        return []
    out = []
    if q_kind == "number":
        for m in NUM_TOK.findall(clean):
            mc = m.strip()
            if _val_num(mc) is not None:
                out.append(mc)
    else:
        for m in DATE_RE.findall(clean):
            out.append(m.strip())
        for m in ID_TOK.findall(clean):
            if any(c.isdigit() for c in m):
                out.append(m.strip(" :;,.()\"'"))
    return out


def _gstin_repair(v):
    """If v is a 15-char GSTIN-like string with OCR twin noise, return repaired valid GSTIN or None."""
    if not v:
        return None
    code = agree.tax_number(v)
    if code and valid_indian_gstin(code):
        return code
    return None


def _parse_receipt_balance(inv_pairs):
    """Check if any triple (a, b, c) in numeric inventory pairs satisfies a - b = c (e.g. cash - change = total)."""
    nums = []
    for k, v in inv_pairs:
        n = _val_num(v)
        if n is not None and n > 0:
            nums.append((k, v, n))
    # Limit combinatorial blowup
    nums = nums[-14:]
    cash_vals, change_vals, total_vals = set(), set(), set()
    for i in range(len(nums)):
        for j in range(len(nums)):
            if i == j or nums[i][2] <= nums[j][2]:
                continue
            diff = nums[i][2] - nums[j][2]
            for m in range(len(nums)):
                if m in (i, j):
                    continue
                if abs(diff - nums[m][2]) <= Decimal("0.01"):
                    # In a receipt cash-change-total triple, cash is largest, total/change are smaller.
                    cash_vals.add(nums[i][2])
                    # Larger of (diff, nums[j]) is usually total when change < total, though not always; track both.
                    total_vals.add(max(nums[j][2], nums[m][2]))
                    change_vals.add(min(nums[j][2], nums[m][2]))
    return cash_vals, total_vals, change_vals


def _label_role_compat(label, q_words):
    """Generic English semantic compatibility features between a printed label and the question."""
    lw = _words(label)
    ov = len(lw & q_words) / max(len(q_words), 1) if (lw and q_words) else 0.0
    q_is_tot = bool(q_words & TOTAL_Q) and not bool(q_words & CASH_Q) and not bool(q_words & CHANGE_Q) and not bool(q_words & TAX_Q)
    q_is_cash = bool(q_words & CASH_Q)
    q_is_chg = bool(q_words & CHANGE_Q)
    q_is_tax = bool(q_words & TAX_Q)
    q_is_sub = bool(q_words & SUB_Q)
    q_is_inv = bool(q_words & INV_Q) and not bool(q_words & PO_Q)
    q_is_po = bool(q_words & PO_Q)
    q_is_due = bool(q_words & DUE_Q)
    q_is_date = bool(q_words & DATE_Q) and not q_is_due

    lbl_is_tot = bool(lw & {"total", "grand", "payable", "amount", "sum", "due"})
    lbl_is_cash = bool(lw & CASH_Q)
    lbl_is_chg = bool(lw & CHANGE_Q)
    lbl_is_tax = bool(lw & TAX_Q)
    lbl_is_sub = bool(lw & {"subtotal", "sub", "taxable", "net"})
    lbl_is_inv = bool(lw & {"invoice", "inv", "bill", "receipt", "ticket"})
    lbl_is_po = bool(lw & {"order", "po", "purchase"})
    lbl_is_due = bool(lw & DUE_Q)
    lbl_is_neg = bool(lw & NEG_LBL)

    mismatch = 0.0
    if q_is_tot and (lbl_is_cash or lbl_is_chg or lbl_is_tax or lbl_is_sub):
        mismatch = 1.0
    if q_is_cash and (lbl_is_chg or lbl_is_tax or lbl_is_sub):
        mismatch = 1.0
    if q_is_chg and (lbl_is_cash or lbl_is_sub or lbl_is_tax):
        mismatch = 1.0
    if q_is_tax and (lbl_is_tot or lbl_is_cash or lbl_is_chg or lbl_is_sub):
        mismatch = 1.0
    if q_is_inv and lbl_is_po:
        mismatch = 1.0
    if q_is_po and lbl_is_inv:
        mismatch = 1.0
    if q_is_date and lbl_is_due:
        mismatch = 1.0
    if q_is_due and not lbl_is_due and ("date" in lw or "invoice" in lw):
        mismatch = 1.0
    exact_role = 0.0
    if (q_is_tot and lbl_is_tot and not lbl_is_sub and not lbl_is_cash and not lbl_is_chg and not lbl_is_tax):
        exact_role = 1.0
    elif q_is_cash and lbl_is_cash:
        exact_role = 1.0
    elif q_is_chg and lbl_is_chg:
        exact_role = 1.0
    elif q_is_tax and lbl_is_tax:
        exact_role = 1.0
    elif q_is_sub and lbl_is_sub:
        exact_role = 1.0
    elif q_is_inv and lbl_is_inv:
        exact_role = 1.0
    elif q_is_po and lbl_is_po:
        exact_role = 1.0
    elif q_is_due and lbl_is_due:
        exact_role = 1.0
    elif q_is_date and ("date" in lw) and not lbl_is_due:
        exact_role = 1.0
    return ov, exact_role, mismatch, float(lbl_is_neg)


def _match_in_list(val, items, q_kind, q_name):
    return any(_cand_same(val, x, q_kind, q_name) for x in items if x is not None)


CAND_FEATURES = [
    # Core view support
    "is_absent", "is_first", "is_reason", "is_label", "is_close", "is_close_hi",
    "is_part1", "is_part2", "is_part3", "n_parts", "is_inv", "is_sum_grand",
    "is_sum_base", "is_sum_tax", "is_rules", "is_cand_dial", "is_gstin_repaired",
    "is_reason_quoted", "is_close_hi_tok", "is_close_tok",
    # Vote counts & relative consensus
    "n_core_votes", "core_share", "n_all_views", "all_view_share", "n_unique_cands",
    "is_plurality_core", "is_plurality_all", "has_both_reason_label", "has_inv_and_core",
    "has_close_hi_and_part", "disagrees_first", "matches_all_core",
    # Absent-vs-present competition
    "n_null_core", "first_invalid", "first_explicit_null", "label_present_any",
    "any_valid_non_null_core", "any_inv_match_q",
    # Tag / format / validity signals
    "had_illegible_tag", "is_sentinel", "is_currency_wrapped", "has_alpha_on_num",
    "is_valid_gstin", "is_broken_gstin", "is_near_bad_gstin", "is_gstin_q",
    "is_date_shape", "is_num_shape", "is_id_shape", "len_log", "twin_share",
    "is_short_val", "is_long_val",
    # Semantic role & reverse-label signals
    "lbl_q_ov", "lbl_exact_role", "lbl_mismatch", "lbl_neg",
    "inv_lbl_q_ov", "inv_lbl_exact_role", "inv_lbl_mismatch", "inv_lbl_neg",
    "rev_matches_cand", "rev_q_ov", "rev_exact_role", "rev_mismatch", "rev_neg",
    # Arithmetic & receipt balance closure
    "has_sum", "sum_closes", "sum_words_ok", "sum_has_round", "sum_eq_grand",
    "sum_eq_base", "sum_eq_tax", "receipt_is_cash", "receipt_is_total", "receipt_is_change",
    "q_is_total", "q_is_cash", "q_is_change", "q_is_tax", "q_is_id", "q_is_date",
    "is_round_number", "is_largest_num", "is_smallest_num", "num_rank_rel",
    # RapidOCR independent support
    "ocr_exact", "ocr_sq_match", "ocr_num_match", "ocr_box_conf", "ocr_min_dist", "ocr_nbr_ov",
    # Candidate-specific Patram logprobs (from the views that produced THIS candidate!)
    "lp_first_min_mg", "lp_label_min_mg", "lp_reason_min_mg", "lp_support_mean_mg",
    "lp_support_max_mg", "lp_support_min_lp", "lp_support_mean_ent", "lp_first_hit_gap",
    # Pick / swap & close-up checks
    "pick_supports", "pick_opposes", "line_ok_rules", "close_ok_rules",
    # Edit distance / relationship to other candidates
    "min_rival_dist", "max_rival_dist", "has_close_rival", "is_substring_of_rival", "is_superstring_of_rival",
    "close_hi_confirms_this_over_first",
    # Stage-2 Patram arbitration signals (0 when Stage-2 not run; clean zero-dropout fallback!)
    "s2_has", "s2_pick_a", "s2_pick_b", "s2_both_agree", "s2_min_mg", "s2_crop_match", "s2_crop_disagree", "s2_is_null",
]


def build_candidates(row, text_by_img, states, base_result, dial_cand, stage2=None):
    """Return list of `(canonical_value_or_None, feature_vector)` for one question row."""
    f = row["field"]
    q = f["question"]
    q_kind = f.get("kind", "text")
    q_name = f.get("name")
    qw = _words(q)
    pages = row.get("pages") or []
    # Select supporting page (or page 0)
    pg_idx = ((base_result.get("page") or 1) - 1) if base_result.get("page") else 0
    pg_idx = pg_idx if 0 <= pg_idx < len(pages) else 0
    pg = pages[pg_idx] if pages else {}
    calls = pg.get("calls") or {}
    lines = text_by_img.get(pg.get("image", ""), []) if pg else []

    raw_of = lambda k: (calls.get(k) or {}).get("raw", "")

    # Extract values & tags from each Patram view
    extracted = {}
    tags = {}
    invalids = {}
    for k in ("first", "reason", "label", "close", "part 1", "part 2", "part 3", "band"):
        if k in calls:
            v, had_tag, inv_flag = _extract_value_from_call(raw_of(k))
            extracted[k] = v
            tags[k] = had_tag
            invalids[k] = inv_flag
        else:
            extracted[k] = None
            tags[k] = False
            invalids[k] = False

    # Close-up blind raw text (may contain label + value, e.g. "Invoice number INV38921387")
    close_raw, close_tag = _clean_raw(raw_of("close"))
    close_hi_raw, close_hi_tag = _clean_raw(raw_of("close_hi"))
    close_hi_given = agree.given(close_hi_raw) if close_hi_raw else None
    close_toks = _near_tokens_from_text(close_raw, q_kind)
    close_hi_toks = _near_tokens_from_text(close_hi_raw, q_kind)
    if close_hi_given:
        close_hi_toks.insert(0, close_hi_given)

    # Reason quoted spans (Patram's prose often quotes the exact right printed value even when JSON erred)
    reason_clean, _ = _clean_raw(raw_of("reason"))
    reason_quoted = []
    for qm in QUOTED_RE.findall(reason_clean):
        qms = qm.strip()
        if qms and len(qms) <= 36:
            if q_kind == "number" and _val_num(qms) is not None:
                reason_quoted.append(qms)
            elif q_kind == "text" and any(c.isdigit() for c in qms) and len(agree.squeezed(qms)) >= 4:
                reason_quoted.append(qms)

    # Inventory (with fenced JSON parsing!)
    inv_pairs = []
    for pgi in pages:
        inv_pairs.extend(parse_inv_flex((pgi.get("calls") or {}).get("inv", {}).get("raw", "")))
    # Also include inline label+value inside keys like ("TICKET 3-76723-342", "OP. 07")
    inv_extra = []
    for ik, iv in inv_pairs:
        inv_extra.append((ik, iv))
        if q_kind == "text":
            for m in ID_TOK.findall(ik):
                if any(c.isdigit() for c in m) and len(agree.squeezed(m)) >= 5:
                    inv_extra.append((ik, m))

    # Summary amounts
    sm = solver.parse_summary(raw_of("sums"))
    sm_vals = {}
    if sm:
        for sk in ("grand_total", "taxable_value", "tax", "cgst", "sgst", "igst"):
            if sm.get(sk) is not None:
                sm_vals[sk] = str(sm[sk])
    receipt_cash, receipt_tot, receipt_chg = _parse_receipt_balance(inv_pairs)

    # Build raw candidate pool (preserving source list!)
    raw_pool = []
    def push(v, src):
        if v is None:
            return
        sv = _strip_noise_val(v, q_kind)
        if sv is None:
            return
        raw_pool.append((sv, src))

    for k in ("first", "reason", "label", "close", "part 1", "part 2", "part 3", "band"):
        push(extracted.get(k), k)
        # Statutory GSTIN repair candidate if valid after positional twin fix
        gr = _gstin_repair(extracted.get(k))
        if gr and gr != agree.squeezed(extracted.get(k)):
            push(gr, "gstin_fix")
    # Multi-page fallback: gather `first`, `reason`, `label` from other pages too
    for j, pgi in enumerate(pages):
        if j == pg_idx:
            continue
        cl = pgi.get("calls") or {}
        for k in ("first", "reason", "label"):
            if k in cl:
                vv, _, _ = _extract_value_from_call(cl[k].get("raw", ""))
                push(vv, k)
    if base_result["status"] == "answered" and base_result.get("answer") is not None:
        push(base_result["answer"], "rules")
        gr = _gstin_repair(base_result["answer"])
        if gr:
            push(gr, "gstin_fix")
    if dial_cand is not None:
        push(dial_cand, "dial")
    if close_hi_given is not None:
        push(close_hi_given, "close_hi")
    # Only add inventory values that match question kind or are close to an existing candidate or have label overlap
    existing_sqs = {agree.squeezed(x) for x, _ in raw_pool if x}
    for ik, iv in inv_extra:
        ov_ik, er_ik, mm_ik, _ = _label_role_compat(ik, qw)
        iv_num = _val_num(iv)
        keep_inv = False
        if q_kind == "number" and iv_num is not None:
            keep_inv = (ov_ik > 0 or er_ik > 0 or not mm_ik)
        elif ov_ik > 0 or er_ik > 0:
            keep_inv = True
        elif any(agree.apart(agree.squeezed(iv), sq, 2) <= 2 for sq in existing_sqs if len(sq) >= 4):
            keep_inv = True
        if keep_inv:
            push(iv, "inv")
    # Add summary amounts on number questions
    if q_kind == "number":
        for sk, sv in sm_vals.items():
            push(sv, f"sum:{sk}")
    # Add close_hi / close tokens ONLY when they are close edits of an existing candidate (prevents injecting noise!)
    for tok in close_hi_toks:
        tsq = agree.squeezed(tok)
        if not tsq:
            continue
        if q_kind == "number" and _val_num(tok) is not None:
            if any(abs((_val_num(tok) or 0) - (_val_num(x) or -99999)) <= max(Decimal(10), Decimal("0.2") * abs(_val_num(x) or 0)) for x, _ in raw_pool if _val_num(x) is not None):
                push(tok, "close_hi_tok")
        elif any(len(sq) >= 4 and abs(len(sq) - len(tsq)) <= 2 and agree.apart(tsq, sq, 2) <= 2 for sq in existing_sqs):
            push(tok, "close_hi_tok")
    for rq in reason_quoted:
        rsq = agree.squeezed(rq)
        if any(len(sq) >= 4 and abs(len(sq) - len(rsq)) <= 3 and agree.apart(rsq, sq, 3) <= 3 for sq in existing_sqs):
            push(rq, "reason_q")
        elif q_kind == "number" and _val_num(rq) is not None:
            push(rq, "reason_q")
    # Add Stage-2 Patram candidate if present
    s2 = stage2 or {}
    if s2.get("val_a"):
        push(s2["val_a"], "s2_a")
    if s2.get("val_b"):
        push(s2["val_b"], "s2_b")
    if s2.get("crop_val"):
        push(s2["crop_val"], "s2_crop")
    # For `first` containing a prefix before a number (like "DU 1,565,938"), include bare number too if numeric question
    if q_kind == "number":
        for sv, src in list(raw_pool):
            m_tail = re.search(r"([+-]?\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{1,2})?|[+-]?\d+(?:[.,]\d{1,2})?)$", sv)
            if m_tail and m_tail.group(1) != sv:
                push(m_tail.group(1), src)

    # Deduplicate into equivalence classes
    groups = []  # each: {"members": [sv...], "srcs": set()}
    for sv, src in raw_pool:
        matched = False
        for g in groups:
            if _cand_same(sv, g["members"][0], q_kind, q_name):
                g["members"].append(sv)
                g["srcs"].add(src)
                matched = True
                break
        if not matched:
            groups.append({"members": [sv], "srcs": {src}})

    # Cap pool safely (keep highest-support + core-view candidates first; max 16 non-null + optional None)
    core_set = {"first", "reason", "label", "rules", "dial", "close_hi", "gstin_fix", "part 1", "part 2", "part 3"}
    if len(groups) > 16:
        groups.sort(key=lambda g: (len(g["srcs"] & core_set), len(g["srcs"]), _rep_score(g["members"][0], q_kind)), reverse=True)
        groups = groups[:16]

    reps = [max(g["members"], key=lambda m: _rep_score(m, q_kind)) for g in groups]

    # Always include explicit `absent` (None) whenever ANY core read said null/absent OR pool is empty
    n_null_core = sum(1 for k in ("first", "reason", "label") if k in calls and extracted[k] is None and not invalids[k])
    first_invalid = float(invalids.get("first", False))
    first_explicit_null = float("first" in calls and extracted["first"] is None and not invalids["first"])
    include_null = (not reps) or (n_null_core >= 1) or bool(s2.get("is_null")) or (base_result["status"] == "absent")
    cand_list = list(reps) + ([None] if include_null else [])

    # Precompute global question/call stats
    lbl_text = agree.given(raw_of("label"), "label") or ""
    rev_lbl = agree.given(raw_of("role_rev"), "label") or ""
    rev_neg = float(bool(re.search(r"NONE_INSTRUCTION|NONE_CANCELLED", rev_lbl.upper())))
    label_present_any = float(bool(lbl_text))
    any_valid_non_null_core = float(any(extracted[k] is not None for k in ("first", "reason", "label")))
    any_inv_match_q = float(any(_label_role_compat(ik, qw)[0] > 0 or _label_role_compat(ik, qw)[1] > 0 for ik, _ in inv_pairs))

    # Pick consensus
    pk_a = agree.last_json(raw_of("pick")).get("right")
    pk_b = agree.last_json(raw_of("pick swapped")).get("right")
    pick_winner, pick_loser = None, None
    first_v, reason_v, label_v = extracted.get("first"), extracted.get("reason"), extracted.get("label")
    if (pk_a, pk_b) == ("A", "B"):
        pick_winner = base_result.get("answer") or first_v
        pick_loser = reason_v if (reason_v and not _cand_same(reason_v, pick_winner, q_kind, q_name)) else label_v
    elif (pk_a, pk_b) == ("B", "A"):
        pick_loser = first_v
        pick_winner = reason_v if (reason_v and not _cand_same(reason_v, first_v, q_kind, q_name)) else label_v

    # Call logprob margins
    lp_mg = {}
    lp_min_lp = {}
    lp_ent = {}
    for k in ("first", "label", "reason", "close", "close_hi", "part 1", "part 2", "part 3"):
        has_lp, min_lp, _, min_mg, _, _, mean_ent, _ = F.call_lp_stats(calls.get(k))
        if has_lp:
            lp_mg[k] = min_mg
            lp_min_lp[k] = min_lp
            lp_ent[k] = mean_ent

    # Core votes summary across all candidates
    def core_votes_for(v):
        if v is None:
            return sum(1 for k in ("first", "reason", "label") if k in calls and extracted[k] is None and not invalids[k])
        return sum(1 for k in ("first", "reason", "label") if extracted[k] is not None and _cand_same(extracted[k], v, q_kind, q_name))

    def view_flags(v):
        if v is None:
            return dict(
                first=float("first" in calls and extracted["first"] is None and not invalids["first"]),
                reason=float("reason" in calls and extracted["reason"] is None and not invalids["reason"]),
                label=float("label" in calls and extracted["label"] is None and not invalids["label"]),
                close=0.0, close_hi=0.0, part1=0.0, part2=0.0, part3=0.0, inv=0.0,
                sum_g=0.0, sum_b=0.0, sum_t=0.0, rules=float(base_result["status"] == "absent"),
                dial=float(dial_cand is None), gfix=0.0, rq=0.0, chi_tok=0.0, c_tok=0.0,
            )
        m = lambda x: float(x is not None and _cand_same(x, v, q_kind, q_name))
        return dict(
            first=m(extracted["first"]),
            reason=m(extracted["reason"]),
            label=m(extracted["label"]),
            close=m(extracted["close"]) or float(_match_in_list(v, close_toks, q_kind, q_name)),
            close_hi=m(close_hi_given),
            part1=m(extracted["part 1"]),
            part2=m(extracted["part 2"]),
            part3=m(extracted["part 3"]),
            inv=float(any(_cand_same(v, iv, q_kind, q_name) for _, iv in inv_extra)),
            sum_g=m(sm_vals.get("grand_total")),
            sum_b=m(sm_vals.get("taxable_value")),
            sum_t=float(any(_cand_same(v, sm_vals.get(sk), q_kind, q_name) for sk in ("tax", "cgst", "sgst", "igst"))),
            rules=float(base_result["status"] == "answered" and _cand_same(base_result["answer"], v, q_kind, q_name)),
            dial=float(dial_cand is not None and _cand_same(dial_cand, v, q_kind, q_name)),
            gfix=float(any(g["srcs"] & {"gstin_fix"} and _cand_same(g["members"][0], v, q_kind, q_name) for g in groups)),
            rq=float(_match_in_list(v, reason_quoted, q_kind, q_name)),
            chi_tok=float(_match_in_list(v, close_hi_toks, q_kind, q_name)),
            c_tok=float(_match_in_list(v, close_toks, q_kind, q_name)),
        )

    # Numeric ranking among candidates
    cand_nums = [_val_num(v) if v is not None else None for v in cand_list]
    valid_nums = sorted({n for n in cand_nums if n is not None})
    n_tot_cands = float(len(cand_list))
    all_core_votes = [core_votes_for(v) for v in cand_list]
    max_core = max(all_core_votes) if all_core_votes else 0
    vflags_list = [view_flags(v) for v in cand_list]
    all_view_counts = [
        vf["first"] + vf["reason"] + vf["label"] + vf["close"] + vf["close_hi"] + vf["part1"] + vf["part2"] + vf["part 3" if "part 3" in vf else "part3"] + vf["inv"] + vf["sum_g"] + vf["sum_b"] + vf["sum_t"]
        for vf in vflags_list
    ]
    max_all = max(all_view_counts) if all_view_counts else 0.0
    total_all_votes = max(sum(all_view_counts), 1.0)

    # Role flags on question
    q_is_total = float(bool(qw & TOTAL_Q) and not bool(qw & CASH_Q) and not bool(qw & CHANGE_Q) and not bool(qw & TAX_Q))
    q_is_cash = float(bool(qw & CASH_Q))
    q_is_change = float(bool(qw & CHANGE_Q))
    q_is_tax = float(bool(qw & TAX_Q))
    q_is_id = float(bool(qw & ID_Q))
    q_is_date = float(bool(qw & DATE_Q))
    is_gstin_q = float(bool(F.GSTIN_Q.search(q)))

    # Label compat once per label string
    l_ov, l_er, l_mm, l_ng = _label_role_compat(lbl_text, qw)
    r_ov, r_er, r_mm, r_ng_w = _label_role_compat(rev_lbl, qw)
    r_ng = max(rev_neg, r_ng_w)

    out = []
    for idx, (v, vf, nv, cv, av) in enumerate(zip(cand_list, vflags_list, cand_nums, all_core_votes, all_view_counts)):
        is_abs = float(v is None)
        sval = str(v or "")
        sq = agree.squeezed(v)
        n_parts = vf["part1"] + vf["part2"] + vf["part3"]
        # Inventory label compatibility (best match across all inv pairs holding v)
        iv_ov = iv_er = iv_mm = iv_ng = 0.0
        if v is not None:
            hits = [_label_role_compat(ik, qw) for ik, iv in inv_extra if _cand_same(v, iv, q_kind, q_name)]
            if hits:
                iv_ov = max(h[0] for h in hits)
                iv_er = max(h[1] for h in hits)
                iv_mm = min(h[2] for h in hits)
                iv_ng = max(h[3] for h in hits)

        # Does this candidate suffer from `<illegible_partial>` in supporting core calls?
        had_tag = 0.0
        if v is not None:
            for k in ("first", "reason", "label"):
                if tags.get(k) and extracted.get(k) is not None and _cand_same(extracted[k], v, q_kind, q_name):
                    had_tag = 1.0
        # Does `label` / `role_rev` support this candidate specifically?
        lbl_hit = vf["label"]
        rev_hit = float(v is not None and (vf["first"] > 0 or vf["rules"] > 0 or vf["dial"] > 0))
        # Arithmetic & receipt balance
        sum_closes = float(bool(sm and sm.get("closes")))
        sum_words_ok = float(bool(sm and sm.get("words_ok")))
        sum_has_round = float(bool(sm and sm.get("round_off", 0) != 0))
        rc_cash = float(nv is not None and nv in receipt_cash)
        rc_tot = float(nv is not None and nv in receipt_tot)
        rc_chg = float(nv is not None and nv in receipt_chg)
        # Round number (e.g. 70.00 EUR cash tendered vs 69.40 EUR total)
        is_round = float(nv is not None and nv >= 5 and nv == nv.to_integral_value())
        is_largest = float(nv is not None and len(valid_nums) >= 2 and nv == valid_nums[-1])
        is_smallest = float(nv is not None and len(valid_nums) >= 2 and nv == valid_nums[0])
        num_rank = (valid_nums.index(nv) / max(len(valid_nums) - 1, 1)) if (nv is not None and len(valid_nums) >= 2) else 0.5
        # OCR support
        oi = F.ocr_stats(lines, v, q) if v is not None else dict(exact=0.0, sq_match=0.0, num_match=0.0, box_conf=0.0, min_dist=1.0, nbr_overlap=0.0)
        # Supporting logprobs
        sup_mgs = [lp_mg[k] for k in ("first", "label", "reason", "close", "close_hi", "part 1", "part 2", "part 3") if k in lp_mg and vf[{"first":"first","label":"label","reason":"reason","close":"close","close_hi":"close_hi","part 1":"part1","part 2":"part2","part 3":"part3"}[k]] > 0]
        sup_lps = [lp_min_lp[k] for k in ("first", "label", "reason", "close", "close_hi", "part 1", "part 2", "part 3") if k in lp_min_lp and vf[{"first":"first","label":"label","reason":"reason","close":"close","close_hi":"close_hi","part 1":"part1","part 2":"part2","part 3":"part3"}[k]] > 0]
        sup_ents = [lp_ent[k] for k in ("first", "label", "reason", "close", "close_hi", "part 1", "part 2", "part 3") if k in lp_ent and vf[{"first":"first","label":"label","reason":"reason","close":"close","close_hi":"close_hi","part 1":"part1","part 2":"part2","part 3":"part3"}[k]] > 0]
        sup_mean_mg = sum(sup_mgs) / len(sup_mgs) if sup_mgs else 0.0
        sup_max_mg = max(sup_mgs) if sup_mgs else 0.0
        sup_min_lp = min(sup_lps) if sup_lps else -5.0
        sup_mean_ent = sum(sup_ents) / len(sup_ents) if sup_ents else 0.0
        first_mg = lp_mg.get("first", 0.0)
        label_mg = lp_mg.get("label", 0.0)
        reason_mg = lp_mg.get("reason", 0.0)
        # Edit distances to rivals
        rival_sqs = [agree.squeezed(x) for j, x in enumerate(cand_list) if j != idx and x is not None and sq]
        if rival_sqs:
            dists = [agree.apart(sq, rs, max(4, len(sq))) / max(len(sq), len(rs), 1) for rs in rival_sqs if rs]
            min_rd = min(dists) if dists else 1.0
            max_rd = max(dists) if dists else 1.0
            has_close_riv = float(any(agree.apart(sq, rs, 2) <= 2 for rs in rival_sqs if rs))
            is_sub = float(any(sq in rs and sq != rs for rs in rival_sqs if rs))
            is_sup = float(any(rs in sq and sq != rs for rs in rival_sqs if rs))
        else:
            min_rd = max_rd = 1.0
            has_close_riv = is_sub = is_sup = 0.0
        chi_over_first = float((vf["close_hi"] > 0 or vf["chi_tok"] > 0) and vf["first"] == 0 and close_hi_given is not None)
        # Pick features
        p_sup = float(pick_winner is not None and v is not None and _cand_same(v, pick_winner, q_kind, q_name))
        p_opp = float(pick_loser is not None and v is not None and _cand_same(v, pick_loser, q_kind, q_name))
        # Stage-2 signals
        s2_has = float(bool(s2))
        s2_a = float(s2_has and v is not None and s2.get("val_a") is not None and _cand_same(v, s2["val_a"], q_kind, q_name))
        s2_b = float(s2_has and v is not None and s2.get("val_b") is not None and _cand_same(v, s2["val_b"], q_kind, q_name))
        s2_both = float(s2_a > 0 and s2_b > 0)
        s2_mg = float(s2.get("min_mg", 0.0)) if (s2_a > 0 or s2_b > 0) else 0.0
        s2_cm = float(s2_has and v is not None and s2.get("crop_val") is not None and _cand_same(v, s2["crop_val"], q_kind, q_name))
        s2_cd = float(s2_has and v is not None and s2.get("crop_val") is not None and not _cand_same(v, s2["crop_val"], q_kind, q_name))
        s2_null = float(s2_has and is_abs > 0 and s2.get("is_null"))

        feats = [
            is_abs, vf["first"], vf["reason"], vf["label"], vf["close"], vf["close_hi"],
            vf["part1"], vf["part2"], vf["part3"], n_parts, vf["inv"], vf["sum_g"],
            vf["sum_b"], vf["sum_t"], vf["rules"], vf["dial"], vf["gfix"],
            vf["rq"], vf["chi_tok"], vf["c_tok"],
            float(cv), float(cv) / 3.0, av, av / total_all_votes, n_tot_cands,
            float(cv == max_core and max_core > 0), float(av == max_all and max_all > 0),
            float(vf["reason"] > 0 and vf["label"] > 0),
            float(vf["inv"] > 0 and (vf["first"] + vf["reason"] + vf["label"] > 0)),
            float((vf["close_hi"] > 0 or vf["chi_tok"] > 0) and n_parts > 0),
            float(vf["first"] == 0 and extracted["first"] is not None),
            float(cv == 3),
            float(n_null_core), first_invalid, first_explicit_null, label_present_any,
            any_valid_non_null_core, any_inv_match_q,
            had_tag, float(v is not None and bool(F.SENTINEL.fullmatch(sval))),
            float(bool(CURRENCY_RE.search(sval))),
            float(q_kind == "number" and bool(re.search(r"[A-Za-z]", CURRENCY_RE.sub("", sval)))),
            float(v is not None and valid_indian_gstin(v)),
            float(v is not None and agree.broken(v)),
            float(F.near_bad_gstin(q, v)),
            is_gstin_q,
            float(bool(DATE_RE.search(sval))),
            float(nv is not None),
            float(bool(sq) and any(c.isdigit() for c in sq) and not DATE_RE.search(sval)),
            math.log1p(len(sq)),
            (sum(c in TWINS for c in sq) / len(sq)) if sq else 0.0,
            float(0 < len(sq) <= 3),
            float(len(sq) > 20),
            l_ov * lbl_hit, l_er * lbl_hit, l_mm * lbl_hit, l_ng * lbl_hit,
            iv_ov, iv_er, iv_mm, iv_ng,
            rev_hit, r_ov * rev_hit, r_er * rev_hit, r_mm * rev_hit, r_ng * rev_hit,
            float(bool(sm)), sum_closes, sum_words_ok, sum_has_round,
            vf["sum_g"], vf["sum_b"], vf["sum_t"],
            rc_cash, rc_tot, rc_chg,
            q_is_total, q_is_cash, q_is_change, q_is_tax, q_is_id, q_is_date,
            is_round, is_largest, is_smallest, num_rank,
            oi["exact"], oi["sq_match"], oi["num_match"], oi["box_conf"], oi["min_dist"], oi["nbr_overlap"],
            first_mg * vf["first"], label_mg * vf["label"], reason_mg * vf["reason"],
            sup_mean_mg, sup_max_mg, sup_min_lp, sup_mean_ent, (sup_max_mg - first_mg) if sup_mgs else 0.0,
            p_sup, p_opp,
            float(vf["rules"] > 0 and base_result["status"] == "answered"),
            float(vf["close"] > 0 and vf["rules"] > 0),
            min_rd, max_rd, has_close_riv, is_sub, is_sup, chi_over_first,
            s2_has, s2_a, s2_b, s2_both, s2_mg, s2_cm, s2_cd, s2_null,
        ]
        assert len(feats) == len(CAND_FEATURES), (len(feats), len(CAND_FEATURES))
        out.append((v, feats))
    return out


def fit_arbiter(questions_cands, l2=3.0, n_trees=90, seed=42):
    """Fit pure-NumPy LR+GBDT candidate scorer on DEV questions `(cands, y_list)`."""
    X_all, y_all = [], []
    for cands, ys in questions_cands:
        if len(cands) <= 1:
            continue
        # Skip degenerate questions where zero or all candidates are right (no ranking gradient).
        if len(set(ys)) < 2:
            continue
        for _, feats in cands:
            X_all.append(feats)
        y_all.extend(ys)
    X = np.asarray(X_all, dtype=float)
    y = np.asarray(y_all, dtype=float)
    lr = M.fit_logreg(X, y, l2=l2)
    gb = M.fit_gbdt(X, y, n_trees=n_trees, lr=0.06, max_depth=3, min_child_hess=4.0, lam=10.0, subsample=0.8, colsample=0.65, seed=seed)
    return dict(kind="blend", weights=[0.35, 0.65], models=[lr, gb], features=CAND_FEATURES)


def score_candidates(model, cands):
    if not cands:
        return []
    X = np.asarray([f for _, f in cands], dtype=float)
    ps = M.predict(model, X)
    return sorted([(v, float(p), f) for (v, f), p in zip(cands, ps)], key=lambda t: -t[1])


def pick_best(model, cands):
    """Return `(best_val_or_None, best_prob, margin_top1_top2, scored_list)`.

    Applies one purely mathematical tie-break: when the top candidate is a
    checksum-invalid or malformed near-GSTIN and a valid 15-char Indian GSTIN
    sits within edit distance 2 in the same candidate pool, prefer the valid one.
    """
    scored = score_candidates(model, cands)
    if not scored:
        return None, 0.0, 0.0, []
    top_v = scored[0][0]
    if top_v is not None and (agree.broken(top_v) or (F.NEAR_GSTIN.fullmatch(agree.squeezed(top_v)) and not strict_gstin_ok(top_v))):
        top_sq = agree.squeezed(top_v)
        # Only swap when the pool itself contains a verified valid raw Indian GSTIN within 2 edits (never invent one).
        valid_rivals = [
            item for item in scored[1:]
            if item[0] is not None and strict_gstin_ok(item[0]) and agree.apart(top_sq, agree.squeezed(item[0]), 2) <= 2
        ]
        if valid_rivals:
            best_valid = valid_rivals[0]
            scored.remove(best_valid)
            scored.insert(0, best_valid)
    p1 = scored[0][1]
    p2 = scored[1][1] if len(scored) > 1 else 0.0
    return scored[0][0], p1, p1 - p2, scored


def group_kfold(groups, k=5, seed=0):
    uniq = sorted(set(groups))
    buckets = {}
    for u in uniq:
        buckets[u] = int(hashlib.sha256(f"{seed}:{u}".encode()).hexdigest()[:8], 16) % k
    return [buckets[g] for g in groups]
