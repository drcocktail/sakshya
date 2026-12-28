import json
from pathlib import Path

import pytest

from sakshya.agree import decide
from sakshya.exam3 import frozen, once, slim, twice

SAMPLES = json.loads(Path("samples/samples.json").read_text())


def row(s):
    return {"q": dict(id=s["name"], doc=s["name"], set="gst-forge", question=s["question"], kind="text", gold=None), "lines": s["ocr"], "calls": s["calls"]}


@pytest.mark.parametrize("s", SAMPLES, ids=lambda s: s["image"])
def test_published_reads_give_the_same_decisions(s):
    r = row(s)
    t = slim(r)
    assert decide(t["calls"], t["lines"]) == decide(r["calls"], r["lines"])
    assert once(t) == once(r) and twice(t) == twice(r)


def test_reads_of_the_second_round_do_not_count_in_the_first():
    r = row(SAMPLES[0])
    alone_ = {k: v for k, v in r["calls"].items() if k in ("first", "reason", "label")}
    both = r | {"second": sorted(r["calls"].keys() - alone_.keys())}
    assert frozen(both) == frozen(slim(both)) == decide(alone_, r["lines"])[:2]


def test_published_reads_leave_the_page_text_out():
    r = row(SAMPLES[0])
    r["calls"]["reason"]["raw"] = 'The buyer is Asha Rao, phone 98000 00000. {"answer": "12", "note": "Asha Rao"}'
    assert "Asha" not in json.dumps(slim(r)) and slim(r)["lines"] == []


def test_published_reads_hide_passport_numbers_but_keep_what_agrees():
    r = row(SAMPLES[0])
    r["q"]["question"] = "What is the customer's passport number?"
    r["calls"] = {"first": {"raw": '{"answer": "Z123 4567"}'}, "reason": {"raw": 'It says Z1234567. {"answer": "Z1234567"}'}, "label": {"raw": '{"label": "Passport", "answer": "K7654321"}'}}
    t = slim(r)
    assert "4567" not in json.dumps(t) and "7654" not in json.dumps(t)
    said = [json.loads(c["raw"])["answer"] for c in t["calls"].values()]
    assert said[0] == said[1] != said[2] and twice(t)[0] == twice(r)[0] and slim(t)["calls"] == t["calls"]
