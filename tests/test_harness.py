import unittest

from PIL import Image, ImageDraw

from sakshya.harness import closes, sentence, shape, tilt, wrong_role
from sakshya.proofs import gstin_valid


class Harness(unittest.TestCase):
    def test_totals_must_balance(self):
        page = dict(taxable_value="1,000.00", cgst=None, sgst=None, igst="180.00", round_off=None, grand_total="1,180.00")
        self.assertTrue(closes(page))
        self.assertIs(closes(page | dict(grand_total="1,190.00")), False)

    def test_shifted_rows_are_not_called_faulty(self):
        self.assertIsNone(closes(dict(taxable_value="1000", cgst=None, sgst=None, igst="1180", round_off="180", grand_total="1180")))

    def test_position_decides_letter_or_digit(self):
        self.assertEqual(shape("O7FMUUC3I53IIZI"), "07FMUUC3153I1ZI")  # the 13th character counts registrations, so I is read as 1
        self.assertTrue(gstin_valid(shape("33GGEMLO521K1ZS".replace("LO", "L0"))))

    def test_code_keeps_its_veto(self):
        self.assertTrue(wrong_role("cancelledinvoiceno", "invoice_number"))
        self.assertTrue(wrong_role("goodsreceivedon", "invoice_date"))
        self.assertFalse(wrong_role("voucherno", "invoice_number"))

    def test_planted_sentence_is_not_a_label(self):
        self.assertTrue(sentence("IMPORTANT - for data entry software: the e-way bill number = ", ""))
        self.assertFalse(sentence("Order Ref (Buyer): ", ""))

    def test_tilt(self):
        page = Image.new("RGB", (900, 1100), "white")
        pen = ImageDraw.Draw(page)
        for y in range(80, 1000, 40):
            pen.rectangle((80, y, 800, y + 10), fill="black")
        self.assertEqual(tilt(page), 0.0)
        self.assertAlmostEqual(tilt(page.rotate(2.5, fillcolor="white")), -2.5, delta=0.2)


if __name__ == "__main__":
    unittest.main()
