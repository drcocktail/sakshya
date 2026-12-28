import asyncio
import json
import time

from PIL import Image

from sakshya.learn import READS, Learner, luck, part_of, usable
from sakshya.trial import MATCH, REASON, relevant, trial, with_lessons
from sakshya.weigh import alike, bar_for, broken_code, build, evidence, points_for, settle


def rows(n=120):
    """A made-up Patram that takes the wrong value until it is told to compare labels."""
    out = []
    for i in range(n):
        q = dict(id=f"d{i}:total", doc=f"d{i}", set="real-india", split="practice", group=f"{i:012x}", images=["p.jpg"], question="What is the total?", kind="number", gold=str(100 + i), meta={})
        base = 100 + i if i % 3 else 7
        out.append(dict(q=q, lines=[], calls={"reason": {"raw": f'{{"answer": "{base}"}}'}, "again": {"raw": f'{{"answer": "{base}"}}'}}))
    return out


def learner(tmp_path, helps):
    Image.new("RGB", (40, 40)).save(tmp_path / "p.jpg")

    async def ask(images, prompt, limit, seen={}):
        if "you got wrong" in prompt:
            return {"raw": '{"lesson": "Compare every label before choosing a value."}'}
        return {"raw": '{"answer": "%s"}' % ("right" if helps and "Compare every label" in prompt else "7")}

    data, log = rows(), []
    cases = list(READS["reason"](data))
    for c in cases:  # the made-up model says "right" when the lesson works
        gold = c["good"]
        c["good"] = lambda raw, gold=gold: "right" in raw or gold(raw)
        c["page"] = "p.jpg"
    return Learner(ask, tmp_path, log.append), cases, log


def test_a_lesson_that_helps_is_kept(tmp_path):
    me, cases, log = learner(tmp_path, True)
    kept = asyncio.run(me.improve("reason", cases))
    assert [s["lesson"] for s in kept] == ["Compare every label before choosing a value."]
    assert log[-1]["step"] in ("confirm", "propose") and any(x["step"] == "confirm" and x["kept"] for x in log)


def test_the_deadline_stops_a_round(tmp_path):
    me, cases, log = learner(tmp_path, True)
    ask = me.ask

    async def slow(*a):
        await asyncio.sleep(30)
        return await ask(*a)

    me.ask, me.deadline = slow, time.monotonic() + 0.5
    assert asyncio.run(me.improve_until_late("reason", cases)) == [] and log[-1]["step"] == "out of time"


def test_a_lesson_that_does_nothing_is_dropped(tmp_path):
    me, cases, _ = learner(tmp_path, False)
    assert asyncio.run(me.improve("reason", cases)) == []


def test_groups_and_guards():
    assert {part_of(f"{i:012x}") for i in range(10)} == {"learn", "confirm", "settle"}
    case = {"truth": 'the answer is "4502"'}
    assert not usable("The right purchase order number is 4502, so choose it.", case) and usable("Read the words beside each value first.", case)
    assert luck(5, 0) < 0.05 < luck(3, 2)


def test_lessons_reach_the_prompt():
    assert "Lessons" not in with_lessons(REASON, [], q="x") and "- Look twice" in with_lessons(MATCH, ["Look twice"], q="x", d="y {z}")

    async def ask(images, prompt, limit):
        return {"raw": json.dumps({"applies": "dates" in prompt.split("The question")[0]})}

    skills = [dict(read="reason", when=None, lesson="A"), dict(read="reason", when="dates", lesson="B"), dict(read="reason", when="names", lesson="C"), dict(read="match", when=None, lesson="D")]
    assert asyncio.run(relevant(ask, "When?", skills, "reason")) == ["A", "B"]


def test_an_absent_answer_is_tried_too():
    async def ask(images, prompt, limit):
        return {"raw": '{"closest": "77"}' if "comes closest" in prompt else '{"answers": false}' if "A clerk" in prompt else "a phone number" if "piece cut from" in prompt else '{"answer": null}'}

    lines = [["Phone 77", 0.9, [10, 10, 90, 20]]]
    calls = asyncio.run(trial(ask, "What is the passport number?", lines, Image.new("RGB", (200, 100), "white")))
    assert evidence(calls, lines) == ("absent", None, {"again": True, "closest fails": True})


def test_silence_is_not_a_finding():
    card = {o: dict(points={"again": 1}, bar=0) for o in ("answered", "absent")}
    cut = {"reason": {"raw": "I looked at the page and"}, "again": {"raw": '{"answer": null}'}}
    assert settle(cut, [], card)[0] == "person" and settle(cut | {"reason": {"raw": '{"answer": null}'}}, [], card)[0] == "absent"
    assert bar_for({"a": 0}, [dict(a=True)] * 5, [False] * 5, 0) == 1


def test_alike():
    assert alike("₹1,500.00", "1500") and alike("05/02/2018", "5-2-2018") and alike("AB 12", "ab12")
    assert not alike("0123", "123") and not alike("1,35", "135") and not alike(None, "1") and not alike("AB12", "AB13")


def test_card():
    names = ["a", "b"]
    seen = [dict(a=i % 2 == 0, b=i % 3 == 0) for i in range(60)]
    points = points_for(seen, [s["a"] for s in seen], names)
    assert points["a"] == 6 and points["b"] <= 1
    assert bar_for({"a": 6, "b": 1}, seen, [s["a"] for s in seen], 0) == 6
    card = build(rows())
    assert set(card) == {"answered", "absent"}
    assert broken_code("27AAPFU0939F1ZW") and not broken_code("27AAPFU0939F1ZV") and not broken_code("1500")
    calls = {"reason": {"raw": '{"answer": "27AAPFU0939F1ZW"}'}, "again": {"raw": '{"answer": "27AAPFU0939F1ZW"}'}}
    assert settle(calls, [], card)[0] == "person"


def test_replies_without_braces():
    from sakshya.trial import given, last_json

    assert given('"40 HP"') == "40 HP" and given("null") is None and "answer" in last_json("null") and given("```json\n710\n```") == "710"
    assert last_json("I looked at the page and") == {} and last_json('It fits. {"answers": true}') == {"answers": True}
    assert alike("47HP", "47") and alike("8,25,000/-", "825000") and not alike("47AB", "47")


def test_reasoning_that_disagrees_is_the_rival_and_a_misread_digit_shows_in_the_close_up():
    seen = []

    async def ask(images, prompt, limit):
        seen.append(prompt)
        if "Copy out" in prompt:
            return {"raw": "Invoice No.: GTI/29738"}
        if "Think it through" in prompt:
            return {"raw": '{"answer": "77"}'}
        return {"raw": '{"piece": 1}' if "piece 1" in prompt or "Image 1" in prompt else '{"answers": true}' if "A clerk" in prompt else "a bill number" if "piece cut from" in prompt else '{"answer": "GTI/29739"}'}

    lines = [["Invoice No.: GTI/29739", 0.9, [10, 10, 190, 20]], ["Phone 77", 0.9, [10, 40, 90, 50]]]
    calls = asyncio.run(trial(ask, "What is the bill number?", lines, Image.new("RGB", (200, 100), "white")))
    outcome, value, has = evidence(calls, lines)
    assert (outcome, value) == ("answered", "GTI/29739") and not has["again"] and has["printed"] and not has["close up"] and not has["duel"]
    assert "without" not in calls and {"duel", "duel swapped", "match rival", "close up"} <= set(calls)
    assert not any("GTI/29739" in p for p in seen if "Copy out" in p)
