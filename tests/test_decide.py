import unittest

from sakshya.decide import decide
from sakshya.ocr import confirms


def row(**k):
    r = dict(id="d:totals.grand_total", kind="number", direct=("answered", "10", ""), conflicts=[],
             view_agrees=True, page_agrees=True, page_absent=False, proven=False)
    return r | k


class Decisions(unittest.TestCase):
    def test_unproven_answers_go_to_review(self):
        self.assertEqual(decide(row())[0], "review")
        self.assertEqual(decide(row(proven=True))[0], "accept")

    def test_a_doubt_beats_a_proof(self):
        self.assertEqual(decide(row(proven=True, doubts=["the label is for something else"]))[0], "review")

    def test_absence(self):
        gone = dict(direct=("absent", None, ""), page_agrees=False)
        self.assertEqual(decide(row(**gone, page_absent=True))[0], "abstain")
        self.assertEqual(decide(row(**gone, page_absent=False))[0], "review")

    def test_ocr_only_confirms_answers_that_all_reads_share(self):
        self.assertEqual(decide(row(printed=True))[0], "accept")
        self.assertEqual(decide(row(printed=False))[0], "review")
        self.assertEqual(decide(row(printed=True, page_agrees=False))[0], "review")
        self.assertEqual(decide(row(printed=True, view_agrees=False))[0], "review")
        self.assertEqual(decide(row(printed=True, conflicts=["totals differ"]))[0], "review")
        self.assertEqual(decide(row(printed=True, id="d:buyer.gstin", kind="text"))[0], "review")

    def test_ocr_needs_the_whole_value(self):
        page = [["Bill: GST-2714", 0.9, [0, 0, 1, 1]], ["TOTAL 1,41,081.00", 0.9, [0, 0, 1, 1]]]
        self.assertTrue(confirms(page, "GST-2714", "text"))
        self.assertFalse(confirms(page, "GST-271", "text"))
        self.assertTrue(confirms(page, "Rs 141081", "number"))
        self.assertFalse(confirms(page, "41,081.00", "number"))
        self.assertFalse(confirms(page, "", "text"))

    def test_bad_gstin_never_passes(self):
        self.assertEqual(decide(row(id="d:buyer.gstin", kind="text"))[0], "review")


if __name__ == "__main__":
    unittest.main()
