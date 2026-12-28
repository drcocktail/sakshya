import asyncio
import json

from PIL import Image

from sakshya import active, agree, document, live_attacker, ranker


def raw(s):
    return {"raw": s}


def value(v, label=None):
    return raw(json.dumps(dict(answer=v, label=label)))


def test_missing_read_cannot_create_an_absence():
    assert ranker.state("") == ranker.state('{"answer":false}') == "invalid"
    assert ranker.state('{"answer":null}') == "absent"
    calls = dict(first=raw(""), reason=value(None), label=value(None))
    async def ask(*_):
        return raw("garbled")
    repaired, trace = asyncio.run(active.Investigator(ask).inspect("date?", calls, [], object()))
    assert repaired is calls and not trace["recovered"]


def test_repair_uses_real_reads_preserves_original_and_requires_printed_line():
    q = "What is the invoice number?"
    image = Image.new("RGB", (400, 80), "white")
    lines = [["Invoice Number: INV-812", .99, [5, 5, 360, 50]]]
    calls = dict(first=raw(""), reason=value("INV-812"), label=value("INV-812", "Invoice Number"))
    async def inspect(line):
        async def ask(images, prompt, limit):
            if prompt == active.INVENTORY:
                return raw('[["Invoice Number","INV-812"]]')
            if prompt == active.ROLE.format(q=q):
                return value("INV-812", "Invoice Number")
            if prompt == agree.CLOSE:
                return raw("Invoice Number: INV-812")
            if prompt == agree.LINE.format(a="INV-812", q=q):
                return raw(line)
            raise AssertionError(prompt)
        return await document.inspect_page(1, q, image, lines, {}, calls, live_attacker._page_report,
                                           True, active.Investigator(ask))
    page, trace = asyncio.run(inspect("1"))
    assert trace["recovered"] and page["answer"] == "INV-812"
    assert page["plain"] is None and calls["first"]["raw"] == ""
    assert page["evidence"] and page["line_ok"] and page["close_ok"]
    for line in ("", "2", "3"):
        page, trace = asyncio.run(inspect(line))
        assert page["status"] == "person" and not trace["recovered"]


def test_page_cache_is_request_scoped_and_question_specific_reads_are_distinct():
    called = []
    async def ask(*args):
        called.append(args[1])
        return raw("[]")
    async def run():
        im = object()
        for _ in range(2):
            agent = active.Investigator(ask)
            await asyncio.gather(*(agent.read([im], p, 120)
                                   for p in (active.INVENTORY, active.INVENTORY, "ask", "ask")))
    asyncio.run(run())
    assert called.count(active.INVENTORY) == 2 and called.count("ask") == 4


def test_inventory_skips_malformed_pairs():
    assert active.inventory("not json") == []
    assert active.inventory('```json\n[["X", "1"],{},["X"],["Y",false]]\n```') == [("X", "1")]
