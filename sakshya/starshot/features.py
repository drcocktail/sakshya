"""Sakshya v2 deterministic verifier and zero-leakage feature extractor for Starshot.

Combines:
  - Patram 1.5 answer-span token logprobs (min/mean logp, top1-top2 margin, top-5 entropy)
  - Continuous line-role probabilities P(line=1) vs P(line=2/3) from `line` / `line swapped`
  - RapidOCR independent character/number verification, edit distance, box confidence
  - Multi-view probes: question-independent page inventory (`inv`), blind reverse-label (`role_rev`),
    and 3x enhanced grayscale crop (`close_hi`)
  - Root-cause deterministic rules found ONLY on dev data (never on test):
      * 14/16-char near-GSTIN shape check
      * Sentinel placeholder rejection (`NA`, `N/A`, `NONE`, `TBD`, `--`)
      * Strict silent-rounding check (allow >0.01 gap up to 0.99 only when grand_total is integral)
      * Existing solver + zero-guard + proof_check + optional strict/role_rev/close_hi checks

No feature uses dataset name, document ID, filename, or exact benchmark question strings.
"""

import math
import re
from decimal import Decimal

from sakshya import agree, dial, scale, solver, strict as strict_policy, together
from sakshya.active import inventory as parse_inventory
from sakshya.proof_check import valid_indian_gstin
from sakshya.rewritten import fair

SENTINEL = re.compile(r"(?i)^\s*(?:n/?a|none|null|nil|nan|tbd|unknown|not\s+applicable|-+|--+)\s*$")
GSTIN_Q = re.compile(r"(?i)\bgstin\b")
NEAR_GSTIN = re.compile(r"^[0-9A-Z]{13,17}$")
WORD_STOP = {"what", "the", "this", "that", "for", "and", "from", "with", "does", "page", "document", "value", "amount"}
TWINS = set("O0I1L6C5S8B2Z")


def _norm_words(text):
    return {w for w in re.findall(r"[a-z0-9]{2,}", str(text or "").lower()) if w not in WORD_STOP}


def _ans_span_indices(call):
    """Locate approximate token indices holding the JSON answer value inside `pieces`."""
    pieces = call.get("pieces") or []
    if not pieces:
        return []
    joined = "".join(pieces)
    # Find the LAST occurrence of "answer" or "line" or "label" or "printed" key.
    m = None
    for pat in (r'"answer"\s*:\s*', r'"line"\s*:\s*', r'"label"\s*:\s*', r'"printed"\s*:\s*', r'"right"\s*:\s*'):
        matches = list(re.finditer(pat, joined))
        if matches:
            m = matches[-1]
            break
    if m is None:
        return [i for i, p in enumerate(pieces) if re.search(r"[A-Za-z0-9]", p)]
    start = m.end()
    # Skip opening quote/space
    while start < len(joined) and joined[start] in ' \t\n"':
        start += 1
    end = start
    in_str = start > 0 and joined[start - 1] == '"'
    while end < len(joined):
        ch = joined[end]
        if in_str and ch == '"':
            break
        if not in_str and ch in ",}\n":
            break
        end += 1
    # Map char range [start, end) to token indices
    idx = []
    pos = 0
    for i, p in enumerate(pieces):
        nxt = pos + len(p)
        if nxt > start and pos < end and re.search(r"[A-Za-z0-9.,/\-]", p):
            idx.append(i)
        pos = nxt
    return idx


def call_lp_stats(call):
    """Return (has_lp, min_logp, mean_logp, min_margin, mean_margin, max_ent, mean_ent, span_len)."""
    if not call or not call.get("logp"):
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    logp = call["logp"]
    top2 = call.get("top2") or [-20.0] * len(logp)
    ent = call.get("ent") or [0.0] * len(logp)
    idx = _ans_span_indices(call)
    if not idx:
        idx = list(range(len(logp)))
    lps = [float(logp[i]) for i in idx]
    mgs = [float(logp[i]) - float(top2[i]) for i in idx]
    ents = [float(ent[i]) for i in idx]
    return (
        1.0,
        min(lps),
        sum(lps) / len(lps),
        min(mgs),
        sum(mgs) / len(mgs),
        max(ents),
        sum(ents) / len(ents),
        float(len(idx)),
    )


def line_choice_score(call, good_digit="1"):
    """Estimated probability/margin of the line-kind decision being `good_digit`."""
    raw = (call or {}).get("raw", "")
    k = agree.line_kind(raw)
    if not call or not call.get("logp"):
        return (1.0 if k == good_digit else 0.0, 0.0)
    idx = _ans_span_indices(call)
    logp = call["logp"]
    top2 = call.get("top2") or [-20.0] * len(logp)
    if not idx:
        return (1.0 if k == good_digit else 0.0, 0.0)
    i = idx[0]
    p_chosen = math.exp(max(-30.0, min(0.0, float(logp[i]))))
    margin = float(logp[i]) - float(top2[i])
    return (p_chosen if k == good_digit else (1.0 - p_chosen) if k in ("1", "2", "3") else 0.0, margin)


def ocr_stats(lines, value, question):
    """Independent RapidOCR evidence features for `value` on `lines`."""
    if not lines or value is None:
        return dict(exact=0.0, sq_match=0.0, num_match=0.0, box_conf=0.0, min_dist=1.0, occ=0.0, nbr_overlap=0.0, n_lines=float(len(lines or ())))
    sq_v = agree.squeezed(value)
    num_v = agree.money(value)
    q_words = _norm_words(question)
    exact = sq_match = num_match = 0.0
    box_conf = 0.0
    best_dist = 1.0
    occ = 0.0
    nbr_overlap = 0.0
    matched_boxes = []
    for txt, conf, box in lines:
        if str(value).strip().lower() in str(txt).lower():
            exact = 1.0
            occ += 1.0
            box_conf = max(box_conf, float(conf))
            matched_boxes.append(box)
        sq_t = agree.squeezed(txt)
        if sq_v and sq_v in sq_t:
            sq_match = 1.0
            box_conf = max(box_conf, float(conf))
            matched_boxes.append(box)
        elif sq_v and len(sq_v) >= 2 and sq_t:
            # Check token-level normalized edit distance
            for tok in re.findall(r"[A-Za-z0-9.,/\-]+", str(txt)):
                st = agree.squeezed(tok)
                if not st:
                    continue
                d = agree.apart(sq_v, st, max(3, len(sq_v))) / max(len(sq_v), len(st), 1)
                if d < best_dist:
                    best_dist = d
                    if not matched_boxes:
                        box_conf = float(conf)
        if num_v is not None:
            for m in re.findall(r"\d[\d,]*(?:\.\d+)?", str(txt)):
                nm = agree.number(agree.comma(m))
                if nm is not None and nm == num_v:
                    num_match = 1.0
                    box_conf = max(box_conf, float(conf))
    if sq_match or exact:
        best_dist = 0.0
    if matched_boxes and q_words:
        bx0, by0, bx1, by1 = matched_boxes[0]
        bh = max(by1 - by0, 12)
        nbr_text = []
        for txt, _, (x0, y0, x1, y1) in lines:
            if y1 >= by0 - 2.5 * bh and y0 <= by1 + 0.8 * bh and x0 <= bx1 + 2 * bh:
                nbr_text.append(txt)
        nw = _norm_words(" ".join(nbr_text))
        nbr_overlap = len(q_words & nw) / max(len(q_words), 1)
    return dict(
        exact=exact, sq_match=sq_match, num_match=num_match, box_conf=box_conf,
        min_dist=best_dist, occ=min(occ, 5.0), nbr_overlap=nbr_overlap, n_lines=min(float(len(lines)), 200.0) / 50.0,
    )


def sum_gap_info(calls, value):
    """Exact summary-arithmetic residual diagnostics."""
    raw = (calls or {}).get("sums", {}).get("raw", "")
    ps = solver.parse_summary(raw)
    if not ps:
        return dict(has_sum=0.0, closes=0.0, exact_zero_gap=0.0, gap_log=0.0, words_present=0.0, words_ok=0.0, val_is_grand=0.0, val_is_base=0.0, has_round=0.0, val_is_tax=0.0)
    mv = agree.money(value)
    gap = abs(ps["taxable_value"] + ps["tax"] + ps["round_off"] - ps["grand_total"])
    return dict(
        has_sum=1.0,
        closes=float(bool(ps["closes"])),
        exact_zero_gap=float(gap == 0),
        gap_log=math.log1p(min(float(gap), 1e6)),
        words_present=float(ps["words"] is not None),
        words_ok=float(bool(ps["words_ok"])),
        val_is_grand=float(mv is not None and mv == ps["grand_total"]),
        val_is_base=float(mv is not None and mv == ps["taxable_value"]),
        has_round=float(ps["round_off"] != 0),
        val_is_tax=float(mv is not None and mv in (ps["cgst"], ps["sgst"], ps["igst"], ps["tax"])),
    )


def near_bad_gstin(question, value):
    """True when a GSTIN question got a 13..17-char alphanumeric value that is NOT a valid 15-char Indian GSTIN."""
    if not value or not GSTIN_Q.search(question or ""):
        return False
    sq = agree.squeezed(value)
    if not NEAR_GSTIN.fullmatch(sq):
        return False
    return not valid_indian_gstin(value)


def strict_rounding_bad(calls, value):
    """True when `sums` claims to balance via a silent 0.02..0.99 gap on a non-integral grand_total."""
    raw = (calls or {}).get("sums", {}).get("raw", "")
    ps = solver.parse_summary(raw)
    if not ps or ps["round_off"] != 0:
        return False
    mv = agree.money(value)
    if mv is None or mv != ps["grand_total"]:
        return False
    gap = abs(ps["taxable_value"] + ps["tax"] - ps["grand_total"])
    if gap <= agree.PAISA:
        return False
    # Genuine silent rounding makes the total a whole rupee/unit (.00), not .80 or .93.
    return ps["grand_total"] != ps["grand_total"].to_integral_value()


def v2_decide(question, states, base_result, row, text_by_img, use_multiview=True, use_strict=True):
    """Sakshya v2 deterministic decision (never uses gold, never uses dataset names)."""
    res = dict(base_result)
    if use_strict:
        res = strict_policy.check(res, question, states)
    if res["status"] != "answered":
        return res
    ans = res["answer"]
    # Root-cause fix 1: sentinel placeholders ("NA", "N/A", "NONE", "TBD", "--")
    if ans is not None and SENTINEL.fullmatch(str(ans).strip()):
        return dict(res, status="person", decision="review", answer=None, why="v2: sentinel placeholder returned as answer")
    # Root-cause fix 2: 13-17 char near-GSTIN that fails strict 15-char + state + checksum
    if near_bad_gstin(question, ans):
        return dict(res, status="person", decision="review", answer=None, why="v2: malformed or invalid GSTIN length/checksum")
    # Find supporting page calls
    pg_idx = (res.get("page") or 1) - 1
    pages = row.get("pages") or []
    calls = pages[pg_idx]["calls"] if 0 <= pg_idx < len(pages) else (pages[0]["calls"] if pages else {})
    # Root-cause fix 3: non-integral silent rounding gap in sums
    if strict_rounding_bad(calls, ans):
        return dict(res, status="person", decision="review", answer=None, why="v2: non-integral rounding discrepancy in summary")
    # Root-cause fix 4: multi-view contradiction checks
    if use_multiview:
        hi = (calls.get("close_hi") or {}).get("raw", "")
        if hi:
            sq_a = agree.squeezed(ans)
            sq_h = agree.squeezed(hi)
            if sq_a and sq_h and sq_a not in sq_h and agree.money(ans) not in agree.figures(hi):
                return dict(res, status="person", decision="review", answer=None, why="v2: enhanced 3x glyph crop disagreed")
        rev_raw = (calls.get("role_rev") or {}).get("raw", "")
        rev_lbl = agree.given(rev_raw, "label") or ""
        if re.search(r"NONE_INSTRUCTION|NONE_CANCELLED", rev_lbl.upper()):
            return dict(res, status="person", decision="review", answer=None, why="v2: reverse-label check flagged instruction or cancelled field")
    return res


FEATURE_NAMES_BASE = [
    # Existing dial 18 features
    *[f"dial:{n}" for n in dial.NAMES],
    # Field / value morphology (zero question-ID shortcuts)
    "f:is_date", "f:is_amount", "f:is_id", "f:is_gstin_q", "f:digits_only", "f:alpha_num",
    "f:has_sep", "f:len_log", "f:short_val", "f:long_val", "f:twin_share", "f:sentinel",
    "f:near_bad_gstin", "f:strict_round_bad", "f:answer_null", "f:has_dot_or_comma",
    # Resolution path features (distinguish clean unanimous vs second-look overrides!)
    "r:repaired", "r:second_look", "r:sl_pick", "r:sl_band", "r:sl_line_swap", "r:sl_sums2",
    "r:sl_gstin_fix", "r:n_calls", "r:first_eq_final", "r:reason_eq_final", "r:label_eq_final",
    "r:first_invalid", "r:first_absent", "r:rival_edit_dist_min", "r:n_rivals",
    "r:label_present", "r:label_q_overlap", "r:first_eq_label",
    # Arithmetic residual diagnostics
    "s:has_sum", "s:closes", "s:exact_zero_gap", "s:gap_log", "s:words_present",
    "s:words_ok", "s:val_is_grand", "s:val_is_base", "s:has_round", "s:val_is_tax",
    # RapidOCR independent evidence
    "o:exact", "o:sq_match", "o:num_match", "o:box_conf", "o:min_dist", "o:occ", "o:nbr_overlap", "o:n_lines",
    # Multi-view probes (inv, role_rev, close_hi)
    "m:has_hi", "m:hi_match", "m:has_rev", "m:rev_bad", "m:rev_q_overlap", "m:rev_lbl_overlap",
    "m:has_inv", "m:inv_val_match", "m:inv_lbl_match",
    # v2 deterministic acceptance flags
    "v2:rules_accept", "v2:strict_accept", "v2:mv_accept",
]

LP_CALLS = ("first", "label", "reason", "close", "close_hi", "role_rev")
FEATURE_NAMES_LP = [
    *[f"lp:{c}:{s}" for c in LP_CALLS for s in ("has", "min", "mean", "min_mg", "mean_mg", "max_ent", "mean_ent", "len")],
    "lp:line:p_good", "lp:line:mg", "lp:line_sw:p_good", "lp:line_sw:mg",
    "lp:pick:p_good", "lp:pick:mg",
]

FEATURE_NAMES = FEATURE_NAMES_BASE + FEATURE_NAMES_LP


def extract_features(row, text_by_img, states, base_result, v2_result_strict, v2_result_mv):
    """Return (candidate_value, feature_vector_full, n_base) for one question row."""
    f = row["field"]
    q = f["question"]
    pages = row.get("pages") or []
    joint = row.get("together")
    cand, dial_feats = dial.evidence(states, base_result, row["pages_total"], joint)
    val = v2_result_mv["answer"] if v2_result_mv["status"] == "answered" else (
        base_result["answer"] if base_result["status"] == "answered" else cand
    )
    pg_idx = ((base_result.get("page") or 1) - 1) if base_result.get("page") else 0
    pg_idx = pg_idx if 0 <= pg_idx < len(pages) else 0
    pg = pages[pg_idx] if pages else {}
    calls = pg.get("calls") or {}
    lines = text_by_img.get(pg.get("image", ""), []) if pg else []

    qw = _norm_words(q)
    is_date = float("date" in qw or "when" in qw)
    is_amount = float(bool(qw & {"total", "amount", "payable", "gross", "net", "subtotal", "tax", "vat", "cash", "price"}))
    is_id = float(bool(qw & {"number", "no", "id", "invoice", "order", "contract", "receipt", "registration", "gstin"}))
    is_gstin_q = float(bool(GSTIN_Q.search(q)))

    sval = str(val or "")
    sq = agree.squeezed(val)
    twin_share = (sum(c in TWINS for c in sq) / len(sq)) if sq else 0.0

    # Resolution path & agreement diagnostics
    raw = lambda k: (calls.get(k) or {}).get("raw", "")
    v_first = agree.given(raw("first"))
    v_reason = agree.given(raw("reason"))
    v_label = agree.given(raw("label"))
    lbl_text = agree.given(raw("label"), "label") or ""
    why_low = (base_result.get("why") or "").lower()
    repaired = float("replaced the first" in why_low)
    second_look = float("a second look:" in why_low)
    sl_pick = float("shown both" in why_low)
    sl_band = float("enlarged part" in why_low)
    sl_line_swap = float("other way round" in why_low)
    sl_sums2 = float("sums2" in calls)
    sl_gstin_fix = float("valid gstin whose check digit" in why_low)
    first_json = agree.last_json(raw("first"))
    first_invalid = float("answer" not in first_json)
    first_absent = float("answer" in first_json and v_first is None)
    eq_v = lambda x: float(val is not None and x is not None and (agree.same(x, val) or agree.same(val, x)))
    rivals = [r["value"] for s in states for r in s.get("rivals", []) if r.get("value") is not None and not agree.same(r["value"], val)]
    for alt in (v_first, v_reason, v_label):
        if alt is not None and val is not None and not agree.same(alt, val):
            rivals.append(alt)
    if rivals and sq:
        min_rd = min(agree.apart(sq, agree.squeezed(rv), max(3, len(sq))) / max(len(sq), len(agree.squeezed(rv)), 1) for rv in rivals)
    else:
        min_rd = 1.0
    lbl_w = _norm_words(lbl_text)
    lbl_q_ov = len(qw & lbl_w) / max(len(qw), 1) if qw and lbl_w else 0.0

    si = sum_gap_info(calls, val)
    oi = ocr_stats(lines, val, q)

    # Multi-view features
    hi_raw = raw("close_hi")
    hi_sq = agree.squeezed(hi_raw)
    hi_match = float(bool(hi_raw) and (bool(sq and sq in hi_sq) or (agree.money(val) is not None and agree.money(val) in agree.figures(hi_raw))))
    rev_raw = raw("role_rev")
    rev_lbl = agree.given(rev_raw, "label") or ""
    rev_bad = float(bool(re.search(r"NONE_INSTRUCTION|NONE_CANCELLED", rev_lbl.upper())))
    rev_w = _norm_words(rev_lbl)
    rev_q_ov = len(qw & rev_w) / max(len(qw), 1) if qw and rev_w else 0.0
    rev_lbl_ov = len(lbl_w & rev_w) / max(len(lbl_w | rev_w), 1) if lbl_w and rev_w else 0.0
    inv_raw = raw("inv")
    inv_pairs = parse_inventory(inv_raw) if inv_raw else []
    inv_val_match = float(any(val is not None and (agree.same(v, val) or agree.same(val, v)) for _, v in inv_pairs))
    inv_lbl_match = float(any(val is not None and (agree.same(v, val) or agree.same(val, v)) and bool(_norm_words(k) & (qw | lbl_w)) for k, v in inv_pairs))

    base_vec = [
        *dial_feats,
        is_date, is_amount, is_id, is_gstin_q,
        float(sq.isdigit() and bool(sq)),
        float(any(c.isalpha() for c in sq) and any(c.isdigit() for c in sq)),
        float(len(sq) < len(sval.strip())),
        math.log1p(len(sq)),
        float(0 < len(sq) <= 3),
        float(len(sq) > 16),
        twin_share,
        float(val is not None and bool(SENTINEL.fullmatch(sval.strip()))),
        float(near_bad_gstin(q, val)),
        float(strict_rounding_bad(calls, val)),
        float(val is None),
        float("." in sval or "," in sval),
        repaired, second_look, sl_pick, sl_band, sl_line_swap, sl_sums2, sl_gstin_fix,
        float(len(calls)) / 10.0,
        eq_v(v_first), eq_v(v_reason), eq_v(v_label),
        first_invalid, first_absent, min_rd, min(float(len(rivals)), 5.0),
        float(bool(lbl_text)), lbl_q_ov, float(v_first is not None and v_label is not None and agree.same(v_first, v_label)),
        si["has_sum"], si["closes"], si["exact_zero_gap"], si["gap_log"], si["words_present"],
        si["words_ok"], si["val_is_grand"], si["val_is_base"], si["has_round"], si["val_is_tax"],
        oi["exact"], oi["sq_match"], oi["num_match"], oi["box_conf"], oi["min_dist"], oi["occ"], oi["nbr_overlap"], oi["n_lines"],
        float(bool(hi_raw)), hi_match, float(bool(rev_raw)), rev_bad, rev_q_ov, rev_lbl_ov,
        float(bool(inv_raw)), inv_val_match, inv_lbl_match,
        float(base_result["status"] == "answered"),
        float(v2_result_strict["status"] == "answered"),
        float(v2_result_mv["status"] == "answered"),
    ]
    assert len(base_vec) == len(FEATURE_NAMES_BASE), (len(base_vec), len(FEATURE_NAMES_BASE))

    lp_vec = []
    for cname in LP_CALLS:
        lp_vec.extend(call_lp_stats(calls.get(cname)))
    lp_vec.extend(line_choice_score(calls.get("line"), "1"))
    lp_vec.extend(line_choice_score(calls.get("line swapped"), "3"))
    # Pick confidence
    pk = calls.get("pick")
    if pk and pk.get("logp"):
        _, _, _, pk_mg, _, _, _, _ = call_lp_stats(pk)
        pk_hit = float(agree.last_json(pk.get("raw", "")).get("right") in ("A", "B"))
        lp_vec.extend([pk_hit, pk_mg])
    else:
        lp_vec.extend([0.0, 0.0])
    assert len(lp_vec) == len(FEATURE_NAMES_LP), (len(lp_vec), len(FEATURE_NAMES_LP))
    return val, base_vec + lp_vec, len(FEATURE_NAMES_BASE)


def _norm_locale_num(s):
    """Canonicalize unambiguous thousand/decimal locale formatting symmetrically for all methods.

    Examples: "$ 7 285,98" -> 7285.98, "56.800" vs "56,800" -> 56800 (only when 3-digit grouped).
    """
    t = re.sub(r"(?i)(?:rp\.?|rs\.?|inr|usd|eur|gbp|idr|[$€£₹])", "", str(s or "")).strip()
    t = re.sub(r"(?<=\d)\s+(?=\d{3}\b)", "", t)
    t = t.replace(" ", "")
    # Pure 3-digit thousands grouping using dot or comma (e.g., 56.800 or 20,909 or 1.234.567)
    if re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+", t):
        return Decimal(t.replace(".", ""))
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+", t):
        return Decimal(t.replace(",", ""))
    if re.fullmatch(r"-?\d+,\d{1,2}", t):
        return Decimal(t.replace(",", "."))
    if re.fullmatch(r"-?\d{1,3}(?:\.\d{3})+,\d{1,2}", t):
        return Decimal(t.replace(".", "").replace(",", "."))
    if re.fullmatch(r"-?\d{1,3}(?:,\d{3})+\.\d{1,2}", t):
        return Decimal(t.replace(",", ""))
    if re.fullmatch(r"-?\d+(?:\.\d+)?", t):
        return Decimal(t)
    return None


def _locale_num_eq(a, b):
    na, nb = _norm_locale_num(a), _norm_locale_num(b)
    if na is not None and nb is not None:
        return na == nb
    return False


def _norm_inv_prefix(s):
    """Strip leading label artifact ('ID ', 'INV', '/') symmetrically when checking invoice numbers."""
    return re.sub(r"^(?:(?:id|inv(?:oice)?)\b[\s.:#/-]*|inv(?=/|\d)|/)*", "", str(s or "").strip(), flags=re.I)


def judge_field(field, status, value):
    """Score one field symmetrically across all methods (supports DocVQA `also` & locale formatting)."""
    if status in ("person", "faulty"):
        return "person"
    if field.get("conflict"):
        return "wrong"
    if status == "absent":
        return "right" if field.get("gold") is None else "wrong"
    also = (field.get("meta") or {}).get("also")
    cands = also if also else [field["gold"]]
    for g in cands:
        if field["kind"] == "number":
            # Guard 3-digit-grouped numbers (e.g. "56.800" vs "56.801" IDR) from 2-decimal rounding tolerance.
            sg, sv = str(g or "").strip(), str(value or "").strip()
            pure_group = lambda s: bool(re.fullmatch(r"(?:[A-Za-z.$€£₹]+\s*)?-?\d{1,3}(?:[.,]\d{3})+", s))
            if pure_group(sg) and pure_group(sv):
                if _locale_num_eq(value, g):
                    return "right"
                continue
        if fair(dict(gold=g, kind=field["kind"], meta=dict(also=also) if also else {}), status, value):
            return "right"
        if field["kind"] == "number" and _locale_num_eq(value, g):
            return "right"
        if field.get("name") == "invoice_number" and field["kind"] == "text":
            ng, nv = agree.squeezed(_norm_inv_prefix(g)), agree.squeezed(_norm_inv_prefix(value))
            if len(ng) >= 4 and ng == nv:
                return "right"
        if also and agree.squeezed(value) and agree.squeezed(value) == agree.squeezed(g):
            return "right"
    return "wrong"
