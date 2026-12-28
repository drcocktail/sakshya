import json
import os
import random
import unittest
from decimal import Decimal
from pathlib import Path

from sakshya.proofs import consistent, gstin_valid, prove, quantity, words_value

META = Path(os.getenv("GST_META", "runtime/gst-meta.jsonl"))


def words(n):
    ones = "Zero One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve Thirteen Fourteen Fifteen Sixteen Seventeen Eighteen Nineteen".split()
    tens = ". . Twenty Thirty Forty Fifty Sixty Seventy Eighty Ninety".split()
    if n < 20:
        return ones[n]
    if n < 100:
        return tens[n // 10] + (" " + ones[n % 10] if n % 10 else "")
    for size, name in ((10**7, "Crore"), (10**5, "Lakh"), (1000, "Thousand"), (100, "Hundred")):
        if n >= size:
            return words(n // size) + " " + name + (" " + words(n % size) if n % size else "")


def page(label):
    t = label["totals"]
    f = lambda v: f"{v:.2f}" if v else None
    return dict(
        supplier=dict(label["supplier"]), buyer=dict(label["buyer"]),
        line_items=[{k: str(i[k]) for k in ("quantity", "rate", "taxable_value", "gst_rate")} for i in label["line_items"]],
        taxable_value=f(t["taxable_value"]), cgst=f(t["cgst"]), sgst=f(t["sgst"]), igst=f(t["igst"]),
        round_off=f"{t['round_off']:.2f}", grand_total=f(t["grand_total"]),
        amount_in_words=f"Rupees {words(int(t['grand_total']))} Only",
    )


class Units(unittest.TestCase):
    def test_words(self):
        self.assertEqual(words_value("Rupees One Lakh Twenty Nine Thousand Four Hundred Ninety Seven Only"), 129497)
        self.assertEqual(words_value("Rupees Five and Fifty Paise Only"), Decimal("5.50"))
        self.assertIsNone(words_value("Rupees Twnety Only"))
        for n in random.Random(1).sample(range(1, 10**8), 2000):
            self.assertEqual(words_value(words(n)), n)

    def test_invented_unit_is_never_consistent(self):
        page = {"grand_total": "7,171.00"}
        self.assertTrue(consistent(page, "Rs. 7,171.00", "totals.grand_total", "number"))
        self.assertFalse(consistent(page, "Rs. 7,171.00", "totals.grand_total", "number", "thousand"))

    def test_quantity(self):
        self.assertEqual(quantity("1,250 PAIR"), 1250)
        for bad in ("PAIR 50", "5 x 3", "", None):
            self.assertIsNone(quantity(bad))

    def test_missing_page_proves_nothing(self):
        for p in (None, {}, {"grand_total": "100"}, {"line_items": [None]}):
            self.assertEqual(prove(p)[0], {})


@unittest.skipUnless(META.exists(), "GST metadata not downloaded")
class Corpus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.labels = []
        for line in META.read_text().splitlines():
            x = json.loads(line)["label"]
            cls.labels.append(json.loads(x) if isinstance(x, str) else x)

    def test_true_readings_are_provable(self):
        n = 0
        for x in self.labels:
            self.assertTrue(gstin_valid(x["supplier"]["gstin"]))
            proven, conflicts = prove(page(x))
            n += "grand_total" in proven and "taxable_value" in proven and not conflicts
        print(f"\ntrue readings fully proven: {n}/{len(self.labels)}")
        self.assertGreater(n / len(self.labels), 0.95)

    def test_single_misread_never_proves_a_wrong_value(self):
        rng = random.Random(7)
        tried = escaped = 0
        for x in self.labels:
            for field in ("taxable_value", "cgst", "igst", "grand_total", "supplier.gstin"):
                p = page(x)
                holder, key = (p["supplier"], "gstin") if "." in field else (p, field)
                s = holder[key]
                if not s:
                    continue
                i = rng.choice([i for i, c in enumerate(s) if c.isalnum()])
                pool = "0123456789" if s[i].isdigit() else "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                holder[key] = s[:i] + rng.choice([c for c in pool if c != s[i]]) + s[i + 1 :]
                tried += 1
                escaped += field in prove(p)[0]
        print(f"\nsingle-character misreads proven by mistake: {escaped}/{tried}")
        self.assertEqual(escaped, 0)

    def test_compound_misreads(self):
        """Two independent digit errors, a dropped line, or two swapped amounts."""
        rng = random.Random(11)
        keys = ("taxable_value", "cgst", "sgst", "igst", "round_off", "grand_total")
        tried = escaped = 0
        for x in self.labels * 5:
            truth, p = page(x), page(x)
            kind = rng.choice(("digits", "drop", "swap"))
            present = [k for k in keys if p[k]]
            if kind == "digits":
                spots = [(p, k) for k in present] + [(i, k) for i in p["line_items"] for k in i]
                for holder, k in rng.sample(spots, 2):
                    s = holder[k]
                    i = rng.choice([i for i, c in enumerate(s) if c.isdigit()])
                    holder[k] = s[:i] + rng.choice([c for c in "0123456789" if c != s[i]]) + s[i + 1 :]
            elif kind == "drop":
                p["line_items"].pop()
            else:
                a, b = rng.sample(present, 2)
                p[a], p[b] = p[b], p[a]
            proven = prove(p)[0]
            tried += 1
            escaped += any(k in proven and Decimal(p[k]) != Decimal(truth[k]) for k in present)
        print(f"\ncompound misreads proven by mistake: {escaped}/{tried}")
        self.assertEqual(escaped, 0)


if __name__ == "__main__":
    unittest.main()
