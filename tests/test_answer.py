import unittest

from sakshya.answer import correct, direct, same


class Parsing(unittest.TestCase):
    def test_formats_the_old_parser_threw_away(self):
        for raw in ('{"answer": "<illegible_partial>416.50</illegible_partial>", "scale": ""}', "416.50", '"416.50"'):
            state, a, s = direct(raw)
            self.assertEqual(state, "answered")
            self.assertTrue(same(a, s, "416.5", ""))

    def test_absent(self):
        for raw in ('{"answer": null, "scale": ""}', "null", "I don't know."):
            self.assertEqual(direct(raw)[0], "absent")
        self.assertEqual(direct("The page shows")[0], "unparsed")


class Matching(unittest.TestCase):
    def test_numbers(self):
        self.assertTrue(same("1,234.50", "", 1234.5, ""))
        self.assertTrue(same("(12)", "million", "-12", "million"))
        self.assertTrue(same("33.333333", "percent", 33.33, "percent"))
        self.assertTrue(same("1.5", "million", "1500", "thousand"))
        self.assertFalse(same("7717", "", 7397, ""))
        self.assertFalse(same("12", "percent", "12", ""))
        self.assertFalse(same("5", "million", "5", "thousand"))
        self.assertFalse(same("4.1", "", "4.2", ""))

    def test_lists_dates_text(self):
        self.assertTrue(same(["b", "A"], "", ["a", "b"], ""))
        self.assertFalse(same(["a"], "", ["a", "b"], ""))
        self.assertTrue(same("27-01-2026", "", "2026-01-27", "", "date"))
        self.assertTrue(same("Ganga  Marketing", "", "ganga marketing.", "", "text"))

    def test_wrong_unit_is_an_error(self):
        item = dict(gold=7171.0, scale="", kind="number")
        self.assertFalse(correct(item, "answered", "Rs. 7,171.00", "thousand"))
        self.assertTrue(correct(item, "answered", "Rs. 7,171.00", ""))

    def test_missing_field_needs_an_explicit_absence(self):
        item = dict(gold=None, scale="", kind="number")
        self.assertTrue(correct(item, "absent", None, ""))
        self.assertFalse(correct(item, "unparsed", None, ""))
        self.assertFalse(correct(item, "answered", "386.50", ""))


class Normalising(unittest.TestCase):
    def test_dates_with_times(self):
        from sakshya.answer import date
        want = date("2018-03-24")
        for s in ("24 Mar 2018 18:23", "24/03/2018 4:37:37 PM", "24/Mar/2018", "2018/03/24", "24-03-18"):
            self.assertEqual(date(s), want, s)
        self.assertIsNone(date("24/13/2018"))

    def test_names_but_not_numbers_ignore_dots(self):
        from sakshya.answer import text
        self.assertEqual(text("MR . DAKGALBI SOLARIS"), text("Mr. Dakgalbi Solaris"))
        self.assertNotEqual(text("size 1.5 kg"), text("size 15 kg"))
        self.assertNotEqual(text("INV-12/3"), text("INV-1/23"))

    def test_total_before_rounding(self):
        from sakshya.proofs import before_rounding
        page = [dict(label=k, value=v) for k, v in (("Total Amount", "RM7.72"), ("Rounding", "-RM0.02"), ("Nett Total", "RM7.70"), ("Amount", "7.72"))]
        self.assertTrue(before_rounding(page, "7.72"))
        self.assertFalse(before_rounding(page, "7.70"))
        self.assertFalse(before_rounding(page[1:], "7.70"))

    def test_cash_is_not_the_total(self):
        from sakshya.proofs import cash_not_total
        page = [dict(label="Amount Incl. GST", value="5.00 RM"), dict(label="Accepted total", value="10.00 RM"), dict(label="Change", value="5.00 RM")]
        self.assertTrue(cash_not_total(page, "10.00"))
        self.assertFalse(cash_not_total(page, "5.00"))
        self.assertFalse(cash_not_total(page[:2], "10.00"))


if __name__ == "__main__":
    unittest.main()
