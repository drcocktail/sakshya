import unittest

from sakshya.bound import upper_bound


class Bound(unittest.TestCase):
    def test_known_values(self):
        for n, expected in ((59, 0.0495), (149, 0.0199), (299, 0.00997)):
            self.assertAlmostEqual(upper_bound(0, n), expected, places=4)
        self.assertAlmostEqual(upper_bound(5, 100), 0.1023, places=3)
        self.assertEqual(upper_bound(3, 3), 1.0)


if __name__ == "__main__":
    unittest.main()
