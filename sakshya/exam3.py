"""The third exam: real pages, and invoices drawn afterwards. Everything here runs on saved reads, without a GPU.

  python -m sakshya.exam3 results/exam3.jsonl.gz [--failures]     every published table
  python -m sakshya.exam3 READS.jsonl ... --publish OUT.jsonl.gz  keep only what a decision uses

The pages belong to real people and shops, so the published reads hold the values, the printed names beside them and the summary amounts.
Patram's reasoning, its copies of whole lines and every passport number are left out. test_exam3.py checks that no decision changes.
"""

import argparse
import gzip
import json
from pathlib import Path

from sakshya.agree import AUDIT, alone, audited, broken, choice, decide, explained, figures, line_kind, load_json, money, reads, repaired_gstin, same, settle, single_tax, squeezed, words_value
from sakshya.bound import upper_bound
from sakshya.pack import save
from sakshya.real import AADHAAR, right
from sakshya.rewritten import fair
from sakshya.trial import given, last_json

GROUPS = [("Real pages", lambda s: s.startswith("real-")), ("Drawn invoices, normal", lambda s: s == "honest-forge"), ("Drawn invoices, tampered", lambda s: s == "gst-forge")]
NAMES = {"real-adbuys": "TV advertising orders", "real-chemist": "Medicine wholesale invoices", "real-grocery": "Grocery wholesale invoices", "real-india": "Indian bills and tickets",
         "real-abroad": "Bills and tickets from abroad", "real-tractors": "Tractor quotations", "real-wild": "Photos of Indian receipts"}
SUMMARY = ("taxable_value", "cgst", "sgst", "igst", "round_off", "grand_total", "amount_in_words")


def hide(calls):
    """Passport numbers belong to people. Each different one becomes PASSPORT-1, PASSPORT-2 and so on, which keeps what agrees with what."""
    names = {}
    name = lambda v: names.setdefault(squeezed(v), f"PASSPORT-{len(names) + 1}") if squeezed(v) else v
    for call in calls.values():
        said = load_json(call["raw"])
        if isinstance(said, dict):
            call["raw"] = json.dumps({k: name(v) if k == "answer" and v is not None else v for k, v in said.items()}, ensure_ascii=False)
    if "close" in calls:
        calls["close"]["raw"] = name(calls["close"]["raw"])


def slim(row):
    calls = {}
    for name, call in row["calls"].items():
        raw, said = call["raw"], last_json(call["raw"])
        if name in ("first", "reason", "label", "pick", "pick swapped", "part 1", "part 2", "part 3"):
            raw = json.dumps({k: said[k] for k in ("label", "answer", "right") if k in said}, ensure_ascii=False)
        elif name == "close":
            value = reads(row["calls"])[0]
            amount = money(value)
            # An amount copied without its paise is kept that way: decide() does not take it for the value, and settle() does.
            raw = (repaired_gstin(value, raw) if broken(value) else None) or (value if squeezed(value) and squeezed(value) in squeezed(raw) else figures(raw).get(amount, "") if amount is not None else "")
        elif name.startswith("line"):
            raw = str(last_json(raw).get("line") or raw).strip()
            raw = raw if raw in ("1", "2", "3") else f"line {line_kind(raw)}" if line_kind(raw) else ""
        elif name.startswith("which"):
            raw = choice(raw) or ""
        elif name in ("sums", "sums2"):
            form = load_json(raw)
            form = {k: v for k, v in form.items() if k in SUMMARY and not isinstance(v, (dict, list))} if isinstance(form, dict) else {}
            if words_value(form.get("amount_in_words") or "") is None:
                form.pop("amount_in_words", None)
            raw = json.dumps(form, ensure_ascii=False)
        calls[name] = {"raw": raw}
    if "sums" in row["calls"]:
        ocr_text = " ".join(x[0] for x in row["lines"])
        if (amount := explained(row["calls"]["sums"]["raw"], ocr_text)) is not None:
            calls["printed"] = {"raw": amount}  # the one amount on the page that accounts for a gap in the sum
        elif single_tax(row["calls"]["sums"]["raw"], ocr_text):
            calls["single_tax"] = {"raw": "1"}
        elif "sums2" in row["calls"] and (amount := explained(row["calls"]["sums2"]["raw"], ocr_text)) is not None:
            calls["printed"] = {"raw": amount}
    if "passport" in row["q"].get("question", "").lower():
        hide(calls)
    q = {k: v for k, v in row["q"].items() if k != "meta"}
    q["meta"] = {k: v for k, v in (row["q"].get("meta") or {}).items() if k in ("also", "sort", "attack", "damage", "seller_unknown", "conflict")}
    return {"q": q, "lines": [], "calls": calls} | ({"second": row["second"]} if row.get("second") else {})


def twice(row):
    """Ask in two ways and accept when both give the same answer."""
    raw = lambda k: row["calls"][k]["raw"]
    if any("answer" not in last_json(raw(k)) for k in ("first", "reason")):
        return "person", None
    a, b = given(raw("first")), given(raw("reason"))
    return ("absent", None) if a is None and b is None else ("answered", a) if same(a, b) or same(b, a) else ("person", None)


def once(row):
    value = alone(row)
    return ("absent" if value is None else "answered"), value


def second(row):
    return settle(row["calls"], row["lines"])[:2]


def first_round(row):
    """The reads of the first round only. The second can ask for a close look or the sums where the first had stopped earlier, so names do not tell."""
    return {k: v for k, v in row["calls"].items() if k not in row.get("second", ())}


def frozen(row):
    return decide(first_round(row), row["lines"])[:2]


WAYS = [("Patram alone", once), ("Asked twice, accepted if both agree", twice),
        ("First round only", frozen), ("With a second look", second)]


def line(name, rows, way, judge=right):
    got = [(r["q"], *way(r)) for r in rows]
    flagged = [q for q, s, _ in got if s == "faulty"]  # a tax number that cannot exist: no answer is given, so none is counted
    kept = [(q, s, v) for q, s, v in got if s not in ("person", "faulty")]
    wrong = [q for q, s, v in kept if not judge(q, s, v)]
    docs = {(q["set"], q["doc"]) for q, _, _ in got}
    deferred = {(q["set"], q["doc"]) for q, s, _ in got if s in ("person", "faulty")}
    whole = docs - deferred
    bad = {(q["set"], q["doc"]) for q in wrong}
    clean = len(whole - bad)
    accuracy = f"{clean / len(whole):.2%}" if whole else "-"
    bound = f"{1000 * upper_bound(len(wrong), len(kept)):.1f}" if kept else "-"
    print(f"{name:38}{len(got):>10,}{1 - len(kept) / len(got):>13.1%}{len(kept):>8,}{len(wrong):>7,}{bound:>16}{len(docs):>12,}{len(whole):>11,}{len(bad):>14,}")
    print(f"  Fully automated documents    {clean} correct    {len(whole & bad)} wrong    {accuracy} accuracy    {len(deferred)} deferred")
    if flagged:
        true = sum(bool((q.get("meta") or {}).get("conflict")) for q in flagged)
        print(f"  Of those, rejected as faulty {len(flagged)} questions whose tax number fails its own check digit: {true} known to be tampered with")


def head(title):
    print(f"\n{title}\n{'':38}{'questions':>10}{'to a person':>13}{'given':>8}{'wrong':>7}{'per 1,000':>16}{'documents':>12}{'automatic':>11}{'with a':>14}")
    print(f"{'':76}{'95% bound':>16}{'':>12}{'':>11}{'wrong answer':>14}")


def tables(rows, judge=right):
    for title, belongs in GROUPS:
        some = [r for r in rows if belongs(r["q"]["set"])]
        if some:
            head(title)
            for name, way in WAYS:
                line(name, some, way, judge)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("reads", nargs="+", type=Path)
    p.add_argument("--publish", type=Path)
    p.add_argument("--failures", action="store_true")
    a = p.parse_args()
    rows, added = {}, []
    for f in a.reads:
        for text in gzip.open(f, "rt") if f.suffix == ".gz" else f.open():
            r = json.loads(text)
            if "key" in r and "q" not in r:  # what the second round added, from sakshya.second
                added.append(r)
            else:
                rows[r["q"]["set"], r["q"]["id"]] = r
    for r in added:
        row = rows[tuple(r["key"])]
        new = {k: v for k, v in r["calls"].items() if k not in row["calls"]}
        row["calls"] |= new
        row["second"] = sorted({*row.get("second", ()), *new})
    rows = [rows[k] for k in sorted(rows) if rows[k]["q"]["doc"] not in AADHAAR]
    if a.publish:
        save(a.publish, map(slim, rows))
        print(len(rows), "questions written to", a.publish)
        return
    known, open_ = [r for r in rows if not r["q"].get("unlabelled")], [r for r in rows if r["q"].get("unlabelled")]
    print("PUBLISHED LABELS")
    tables(known)
    for name, way in WAYS[2:]:
        head(f"{name}, by kind of page")
        for s in sorted({r["q"]["set"] for r in known if r["q"]["set"] in NAMES}):
            line(NAMES[s], [r for r in known if r["q"]["set"] == s], way)
        for kind in sorted({r["q"]["meta"].get("attack", "none") for r in known if r["q"]["set"] == "gst-forge"}):
            line("Tampered: " + kind, [r for r in known if r["q"]["set"] == "gst-forge" and r["q"]["meta"].get("attack", "none") == kind], way)
    real = [r for r in known if r["q"]["set"].startswith("real-")]
    print("\n\nTHE SAME VALUE WRITTEN DIFFERENTLY COUNTS AS RIGHT (sakshya/rewritten.py, written after scoring)")
    tables(real, fair)
    if any(r["q"]["id"] in AUDIT for r in known):
        print("\n\nAND AFTER READING THE DISPUTED PAGES: every dispute of the last two rows, a sample of the others (docs/exam-3.md)")
        tables(audited(real), fair)
    if open_:
        print("\n\nREAL PAGES WITHOUT PUBLISHED ANSWERS: the share sent to a person")
        for s in sorted({r["q"]["set"] for r in open_}):
            some = [r for r in open_ if r["q"]["set"] == s]
            for name, way in WAYS[2:]:
                kept = sum(way(r)[0] not in ("person", "faulty") for r in some)
                print(f"{NAMES.get(s, s):30}{name:22}{len(some):>10,}{1 - kept / len(some):>13.1%}{kept:>8,}")
    if a.failures:
        for name, rule in (("THE FIRST ROUND", lambda r: decide(first_round(r), r["lines"])), ("THE SECOND LOOK", lambda r: settle(r["calls"], r["lines"]))):
            print(f"\n\nEVERY WRONG ANSWER GIVEN WITH {name}, AGAINST PUBLISHED LABELS")
            for r in known:
                q = r["q"]
                status, value, why = rule(r)
                if status not in ("person", "faulty") and not right(q, status, value):
                    print(f"{q['id']} | {q['question']} | gave {value!r} | label {q['gold']!r} | {why}" + (f" | our check: {AUDIT[q['id']]}" if q["id"] in AUDIT else ""))


if __name__ == "__main__":
    main()
