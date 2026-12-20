from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from vqcc.dfthcsos_circuits import build_angle_k_family, write_angle_k_family

try:
    from data.verifiers.dfthcsos.scoreinfra.circuits import (
        load_circuits,
        recover_words_from_circuits,
    )
except ModuleNotFoundError as exc:
    if exc.name not in {"data", "data.verifiers", "data.verifiers.dfthcsos",
                       "data.verifiers.dfthcsos.scoreinfra",
                       "data.verifiers.dfthcsos.scoreinfra.circuits"}:
        raise
    recover_words_from_circuits = None


class AngleCompilerTests(unittest.TestCase):
    @unittest.skipUnless(recover_words_from_circuits, "requires the competition verifier")
    def test_binary_round_trip(self):
        words = np.random.default_rng(42).integers(0, 4, size=(9, 5))
        for block in (1, 2, 4, 8, 16, None):
            with self.subTest(block_size=block), TemporaryDirectory() as directory:
                paths = write_angle_k_family(words, 2, 3, directory, block_size=block)
                self.assertEqual([path.name for path in paths], ["angle_k_0.kmb", "angle_k_1.kmb"])
                circuits = load_circuits(directory)
                recovered, layout, _ = recover_words_from_circuits(
                    circuits, num_vectors=9, num_angles=5, seed=42
                )
                np.testing.assert_array_equal(recovered, words)
                self.assertEqual((len(layout.selection), layout.brot, layout.batch_size), (4, 2, 3))
                self.assertTrue(all(circuit.num_qubits <= 128 for circuit in circuits))
                with self.assertRaises(FileExistsError):
                    write_angle_k_family(words, 2, 3, directory)

    def test_auto_uses_largest_fitting_block(self):
        words = np.arange(9, dtype=np.int64)[:, None] ^ np.array([[1, 2, 4, 8, 16]])
        (circuit,) = build_angle_k_family(words, 7, 5)
        (explicit,) = build_angle_k_family(words, 7, 5, block_size=2)
        self.assertEqual(str(circuit), str(explicit))
        with self.assertRaisesRegex(ValueError, "128-qubit"):
            build_angle_k_family(words, 7, 5, block_size=4)

    @unittest.skipUnless(recover_words_from_circuits, "requires the competition verifier")
    def test_split_phase_fixup_reduces_toffolis_with_partial_blocks(self):
        words = np.random.default_rng(7).integers(0, 128, size=(129, 7))
        circuits = build_angle_k_family(words, 7, 5, block_size=2)
        recovered, _, toffolis = recover_words_from_circuits(
            circuits, num_vectors=129, num_angles=7, seed=7
        )
        np.testing.assert_array_equal(recovered, words)
        for circuit in circuits:
            self.assertLessEqual(circuit.num_qubits, 14 + 2 * 35)
            self.assertTrue(any(line.startswith("CZ ") and " if " in line
                                for line in str(circuit).splitlines()))
        self.assertLess(toffolis, 2 * len(circuits) * (2 * (65 - 2) + 35))

    def test_invalid_inputs(self):
        for words in (np.empty((0, 1), int), np.empty((2, 0), int),
                      [[0.5], [1.5]], [[0], [-1]], [[0], [4]]):
            with self.subTest(words=words), self.assertRaises(ValueError):
                build_angle_k_family(words, 2, 1)
        with self.assertRaisesRegex(ValueError, "power of two"):
            build_angle_k_family([[0], [1]], 2, 1, block_size=3)
        with TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, "128 qubits"):
            out = Path(directory) / "out"
            try:
                write_angle_k_family([[0], [1]], 63, 3, out)
            finally:
                self.assertFalse(out.exists())
