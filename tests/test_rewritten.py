import pytest

from sakshya.rewritten import fair


@pytest.mark.parametrize("kind, gold, said, want", [
    ("number", "559.05", "Rs. 559.05*", True), ("number", "584.00", "*584,00", True), ("number", "2390000.00", "2.390.000", True),
    ("number", "600.00", "600/- (SIX HUNDRED ONLY)", True), ("number", "150000.00", "N 150,000.00", True),
    ("number", "442.50", "₹ 443.00", False), ("number", "249.90", "0.00", False), ("number", "10.00", "10.00 or 12.00", False), ("number", "12.50", "-12.50", False),
    ("date", "2017-04-07", "Fri 04/07/2017", True), ("date", "2017-04-07", "04/07/2017", False), ("date", "2017-09-08", "20:27 08Sep17", True),
    ("date", "2017-02-11", "SAT FEB 11 13:16:47 2017", True), ("date", "2024-10-03", "03 Oct 2024, 13:56 (Thursday)", True), ("date", "2015-02-26", "26FEB", False),
    ("date", "2025-07-05", "Sat, 05 JUNE 2025", False),
    ("text", "MB1563", "MB 1563", True), ("text", "713665", "#713665", True), ("text", "15847", "I5847", False), ("text", "-274", "274", True), ("text", None, "274", False),
    ("text", "27ACVPK7943H1ZW", "27ACVPK7943H1ZW (MAHARASHTRA)", True), ("text", "06AAECK0086B1Z0", "06AADCM5146R1ZZ", False)])
def test_the_same_value_written_differently(kind, gold, said, want):
    assert fair(dict(gold=gold, kind=kind), "answered", said) is want


def test_nothing_else_is_forgiven():
    q = dict(gold="559.05", kind="number")
    assert not fair(q, "absent", None) and not fair(q, "faulty", "559.05") and fair(dict(gold=None, kind="number"), "absent", None)
