import json
import unittest
from pathlib import Path

from sakshya.check import item_for, route, verdict
from sakshya.data import GST_FIELDS, GST_UNPRINTED
from sakshya.evaluate import grade


class Routing(unittest.TestCase):
    def test_our_own_questions(self):
        for field, (question, kind) in (GST_FIELDS | GST_UNPRINTED).items():
            self.assertEqual(route(question), (field, kind), question)

    def test_typed_questions(self):
        for question, want in {
            "invoice no?": ("invoice_number", "text"), "What's the PO number": ("purchase_order", "text"),
            "how much is the grand total": ("totals.grand_total", "number"), "When is payment due?": ("due_date", "date"),
            "seller gstin": ("supplier.gstin", "text"), "who is the buyer": ("buyer.name", "text"),
            "What is the delivery date?": ("other", "date"), "What is the total GST amount for the supplier?": ("other", "number"),
            "what's the total?": ("totals.grand_total", "number"), "total before discount": ("other", "number"),
            "total number of items": ("other", "number"), "What is the student's roll number?": ("other", "text"), "date of birth": ("other", "date"),
            "total marks obtained": ("other", "number"), "What is the date of journey?": ("other", "date"), "What is the date?": ("invoice_date", "date"),
            "What is the net amount payable by the due date?": ("other", "number"), "Payment due date?": ("due_date", "date"), "What is the total amount of this receipt?": ("totals.grand_total", "number"),
        }.items():
            self.assertEqual(route(question), want, question)


if __name__ == "__main__":
    unittest.main()
