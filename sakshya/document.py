"""Multi-page PDF and multi-field extraction powered by the whole-document solver (`sakshya/solver.py`) and zero-AI proof checker (`sakshya/proof_check.py`).

Each page runs the exact frozen single-page harness (`agree.look` + `agree.look_again` + `agree.settle`), so published `exam3` scores are
untouched. Every document-level answer carries an independently verified `proof` certificate:
  - Unread pages (`pages_total != len(pages_read)`) ALWAYS fail proof and escalate to `review`.
  - Any unresolved non-absent page ALWAYS blocks acceptance unless proven by the solver to be a running subtotal of a uniquely closing grand total.
  - Hardened zero-balance, line-item-gap, single-tax, GSTIN state-code, and cross-field constraints run before returning any `accept`.
"""

import asyncio

from sakshya import agree, dial, policy, priority, proof_check, solver, strict as strict_policy, together
from sakshya.active import Investigator

DECISION = solver.DECISION
PRESETS = {
    "invoice": [
        {"name": "seller_gstin", "question": "What is the GSTIN of the seller (supplier)?"},
        {"name": "buyer_gstin", "question": "What is the GSTIN of the buyer (customer)?"},
        {"name": "invoice_number", "question": "What is the invoice number?"},
        {"name": "invoice_date", "question": "What is the invoice date?"},
        {"name": "grand_total", "question": "What is the total amount payable?"},
    ],
    "receipt": [
        {"name": "bill_number", "question": "What is the bill or invoice number?"},
        {"name": "date", "question": "What is the date of this bill?"},
        {"name": "total", "question": "What is the total amount payable?"},
    ],
    "order": [
        {"name": "order_number", "question": "What is the order or contract number?"},
        {"name": "date", "question": "What is the date of this document?"},
        {"name": "total", "question": "What is the total amount?"},
    ],
}


def decision_for(status):
    return solver.decision_for(status)


def zero_balance_trap(status, value, lines, calls=None, question=""):
    return solver.is_zero_balance_trap(question, status, value, lines, calls)


def apply_zero_guard(rep, lines, calls=None, question=""):
    if not solver.is_zero_balance_trap(question, rep.get("status"), rep.get("answer"), lines, calls):
        return dict(rep, decision=decision_for(rep.get("status")))
    out = dict(rep)
    out["status"] = "person"
    out["decision"] = "review"
    out["answer"] = None
    out["why"] = "the read is zero on a total-amount question while non-zero amounts appear on the page"
    return out


def reconcile_pages(page_reports, pages_total=None, question="", strict=True, explicit_kind=None, risk_gate=None):
    """Combine per-page report dicts through the single authoritative Track 3 policy (`sakshya/policy.py`)."""
    total = len(page_reports) if pages_total is None else int(pages_total)
    states, calls_by_page = [], {}
    for i, r in enumerate(page_reports, 1):
        p = r.get("page", i)
        if r.get("calls"):
            calls_by_page[p] = r["calls"]
        if "close_ok" in r and "is_subtotal_page" in r:
            states.append(dict(r, page=p))
        else:
            states.append(solver.extract_page_state(p, question, r.get("calls") or {}, r.get("lines") or (), r, zero_guard=False))
    return policy.decide_field(
        question, states, pages_total=total, calls_by_page=calls_by_page,
        explicit_kind=explicit_kind, use_strict=bool(strict), risk_gate=risk_gate,
    )


def cross_check(fields, page_summaries=()):
    return solver.solve_document_fields(fields, page_summaries=page_summaries)


def summarize_document(fields, notes=()):
    """Roll up per-field verified results into one document-level Track 3 verdict."""
    counts = {"accept": 0, "review": 0, "abstain": 0, "faulty": 0}
    review_fields = []
    all_proofs_ok = True
    for f in fields:
        if f.get("proof") is not None:
            ok, _ = proof_check.verify_proof(f)
            all_proofs_ok = all_proofs_ok and ok
        dec = decision_for(f["status"])
        counts[dec] += 1
        if f["status"] == "faulty":
            counts["faulty"] += 1
        if dec == "review":
            review_fields.append(f["name"])
    if not all_proofs_ok:
        doc_status, doc_decision = "person", "review"
    elif counts["faulty"]:
        doc_status, doc_decision = "faulty", "abstain"
    elif counts["review"]:
        doc_status, doc_decision = "person", "review"
    elif counts["accept"]:
        doc_status, doc_decision = "answered", "accept"
    else:
        doc_status, doc_decision = "absent", "abstain"
    return {
        "status": doc_status,
        "decision": doc_decision,
        "counts": counts,
        "review_fields": review_fields,
        "notes": list(notes),
        "proof_ok": all_proofs_ok,
    }


def resolve_fields(preset=None, fields=None):
    if fields:
        out = []
        for i, f in enumerate(fields, 1):
            if isinstance(f, str):
                q = f.strip()[:400]
                if q:
                    out.append({"name": f"field_{i}", "question": q})
            elif isinstance(f, dict) and str(f.get("question", "")).strip():
                out.append({"name": str(f.get("name") or f"field_{i}").strip()[:64], "question": str(f["question"]).strip()[:400]})
        return out
    return [dict(x) for x in PRESETS.get(preset or "invoice", PRESETS["invoice"])]


async def solve(ask, question, states, prepared_pages, total):
    """Solve one field. When numbered pages of one document disagree, Patram reads them together first."""
    out = solver.solve_single_field(states, pages_total=total, question=question)
    numbers = [together.page_number(lines) for _, lines, _ in prepared_pages]
    if out["status"] != "person" or not together.worth_asking(states, total, numbers):
        return out
    reads = await together.look(ask, question, states, [(im, lines) for im, lines, _ in prepared_pages])
    return solver.solve_single_field(states, pages_total=total, question=question, together_reads=reads)


async def read_field(prepared_pages, question, ask, report_fn, zero_guard, total, investigator=None):
    calls_by_page = {}

    async def one_page(idx, item):
        image, lines, meta = item
        calls = await agree.look(ask, question, lines, image)
        calls = await agree.look_again(ask, question, calls, lines, image)
        state, trace = await inspect_page(idx, question, image, lines, meta, calls, report_fn, zero_guard, investigator)
        calls_by_page[idx] = {k: dict(raw=v["raw"]) for k, v in calls.items()}
        return state, trace

    pairs = await asyncio.gather(*(one_page(i, item) for i, item in enumerate(prepared_pages, 1)))
    states = [s for s, _ in pairs]
    out = await solve(ask, question, states, prepared_pages, total)
    if investigator:
        out["investigations"] = [t for _, t in pairs if t]
    return out, states, calls_by_page


def annotate(result, question, states, total, filing):
    if filing:
        # Advisory scores only. Never stamp a dial suggestion with the solver's proof.
        joint = (result.get("proof") or {}).get("together")
        value, features = priority.evidence(question, states, result, total, joint)
        result["filing"] = dict(candidate=value, priority=dial.risk(features, priority.model()),
                                dial=dial.risk(features[:len(dial.NAMES)]), advisory=True)
    return result


async def inspect_page(idx, question, image, lines, meta, calls, report_fn, zero_guard, investigator):
    calls = {k: dict(raw=v["raw"]) for k, v in calls.items()}
    rep = report_fn(question, dict(meta, ocr=lines, calls=calls))
    trace = None
    if investigator and rep["status"] == "person":
        updated, trace = await investigator.inspect(question, calls, lines, image)
        trace["page"] = idx
        if updated is not calls:
            retry = report_fn(question, dict(meta, ocr=lines, calls=updated))
            rep = dict(retry, plain=rep["plain"], plain_state=rep["plain_state"])
            rep["why"] = trace["reason"] + ". " + rep["why"]
            calls = updated
    return solver.extract_page_state(idx, question, calls, lines, rep, zero_guard=zero_guard), trace


async def ask_pages(prepared_pages, question, ask, report_fn, zero_guard=True, pages_total=None, active=False, strict=True, filing=False, explicit_kind=None, risk_gate=None):
    total = len(prepared_pages) if pages_total is None else int(pages_total)
    investigator = Investigator(ask) if active else None
    reader = investigator.read if active else ask
    out, states, calls_by_page = await read_field(prepared_pages, question, reader, report_fn, zero_guard, total, investigator)
    together_reads = (out.get("proof") or {}).get("together")
    final = policy.decide_field(
        question, states, total, together_reads=together_reads, calls_by_page=calls_by_page,
        explicit_kind=explicit_kind, use_strict=bool(strict), risk_gate=risk_gate,
    )
    if "investigations" in out:
        final["investigations"] = out["investigations"]
    return annotate(final, question, states, total, filing)


async def extract_pages(prepared_pages, fields, ask, report_fn, zero_guard=True, pages_total=None, active=False, strict=True, filing=False, risk_gate=None):
    """Read fields concurrently through the single authoritative Track 3 policy (`sakshya/policy.py`)."""
    total = len(prepared_pages) if pages_total is None else int(pages_total)
    investigator = Investigator(ask) if active else None
    reader = investigator.read if active else ask

    async def one_field(spec):
        res, states, calls_by_page = await read_field(prepared_pages, spec["question"], reader, report_fn, zero_guard, total, investigator)
        together_reads = (res.get("proof") or {}).get("together")
        dec = policy.decide_field(
            spec["question"], states, total, together_reads=together_reads, calls_by_page=calls_by_page,
            explicit_kind=spec.get("kind"), use_strict=bool(strict), risk_gate=risk_gate,
        )
        if "investigations" in res:
            dec["investigations"] = res["investigations"]
        return dict(dec, name=spec["name"], question=spec["question"]), states

    pairs = await asyncio.gather(*(one_field(f) for f in fields))
    summaries = [s["summary"] for _, states in pairs for s in states if s["summary"]]
    checked, notes = policy.decide_document([r for r, _ in pairs], page_summaries=summaries)
    for result, (_, states) in zip(checked, pairs, strict=True):
        annotate(result, result["question"], states, total, filing)
    return dict(summarize_document(checked, notes), pages_checked=len(prepared_pages), pages_total=total, fields=checked, policy_version=policy.POLICY_VERSION, authenticity="not_assessed")
