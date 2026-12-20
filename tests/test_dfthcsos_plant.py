import unittest

import numpy as np

try:
    from vqcc.dfthcsos_plant import allocate_shifts, round_columns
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

    def test_allocate_shifts_spends_budget_on_insensitive_columns(self):
        shifts = allocate_shifts([64.0, 1.0, 4.0], 2.0, 6)
        np.testing.assert_array_equal(shifts, [0, 3, 2])
        np.testing.assert_array_equal(allocate_shifts([1.0, 1.0], 1e9, 4), [4, 4])
        np.testing.assert_array_equal(allocate_shifts([1.0, 1.0], 0.0, 4), [0, 0])


if __name__ == "__main__":
    unittest.main()
