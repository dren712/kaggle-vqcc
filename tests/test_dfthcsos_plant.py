import unittest

import numpy as np

try:
    from vqcc.dfthcsos_plant import round_columns, shift_order
except ImportError:  # needs PYTHONPATH=data/verifiers
    round_columns = None


@unittest.skipIf(round_columns is None, "official dfthcsos verifier is not importable")
class PlantTest(unittest.TestCase):
    def test_round_columns_clears_low_bits_and_wraps(self):
        words = np.array([[5, 6, 31], [2, 9, 30]])
        rounded = round_columns(words, [0, 2, 3], 5)
        np.testing.assert_array_equal(rounded, [[5, 8, 0], [2, 8, 0]])
        with self.assertRaises(ValueError):
            round_columns(words, [0, 5, 0], 5)
        with self.assertRaises(ValueError):
            round_columns(words, [0, 1], 5)

    def test_shift_order_takes_cheapest_bits_first(self):
        order = shift_order([64.0, 1.0, 4.0], 3)
        np.testing.assert_array_equal(order, [1, 1, 2, 1, 2, 2, 0, 0, 0])
        np.testing.assert_array_equal(np.bincount(order[:5], minlength=3), [0, 3, 2])


if __name__ == "__main__":
    unittest.main()
