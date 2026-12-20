from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import kickmix as km
import numpy as np

from vqcc.dfthcsos_circuits import (
    _paired_plan,
    build_angle_k_family,
    canonical_angle_gauge,
    write_angle_k_family,
)

try:
    from data.verifiers.dfthcsos.scoreinfra.circuits import (
        load_circuits,
        recover_words_from_circuits,
        register_layout,
    )
except ModuleNotFoundError as exc:
    if exc.name not in {"data", "data.verifiers", "data.verifiers.dfthcsos",
                       "data.verifiers.dfthcsos.scoreinfra",
                       "data.verifiers.dfthcsos.scoreinfra.circuits"}:
        raise
    recover_words_from_circuits = None


class AngleCompilerTests(unittest.TestCase):
    def test_canonical_gauge_clears_top_bits_and_keeps_vectors_up_to_sign(self):
        rng = np.random.default_rng(7)
        edges = np.array([[0, 3], [0, 1], [1, 4], [3, 2], [2, 5], [0, 6], [2, 7]])
        words = rng.integers(0, 32, size=(40, len(edges)))

        def vectors(table):
            out = np.zeros((len(table), len(edges) + 1))
            out[:, 0] = 1
            for k, (parent, child) in enumerate(edges):
                theta = np.pi * table[:, k] / 16
                p, c = out[:, parent].copy(), out[:, child].copy()
                out[:, parent] = np.cos(theta) * p - np.sin(theta) * c
                out[:, child] = np.sin(theta) * p + np.cos(theta) * c
            return out

        gauged = canonical_angle_gauge(words, edges, 5)
        self.assertLess(int(gauged.max()), 16)
        self.assertGreaterEqual(int(gauged.min()), 0)
        before, after = vectors(words), vectors(gauged)
        signs = np.sign(np.sum(before * after, axis=1, keepdims=True))
        np.testing.assert_allclose(after, signs * before, atol=1e-12)
        self.assertTrue((signs < 0).any() and (signs > 0).any())
        np.testing.assert_array_equal(canonical_angle_gauge(gauged, edges, 5), gauged)
        with self.assertRaises(ValueError):
            canonical_angle_gauge(words, edges[:-1], 5)
        compact = canonical_angle_gauge(np.array([[200, 3, 127, 255, 0, 128, 64]], dtype=np.uint8),
                                        edges, 8)
        self.assertEqual(compact.dtype, np.uint8)
        self.assertLess(int(compact.max()), 128)
        small = np.array([[100, 3, 127, 5, 0, 12, 64]], dtype=np.int8)
        np.testing.assert_array_equal(canonical_angle_gauge(small, edges, 8), small)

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
        (circuit,) = build_angle_k_family(words, 7, 5, method="qroam")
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

    @unittest.skipUnless(recover_words_from_circuits, "requires the competition verifier")
    def test_bilinear_round_trip_and_arbitrary_initial_words(self):
        addresses = np.arange(7)
        products = (addresses & 1) & ((addresses >> 2) & 1)
        words = np.stack([3 * products, 2 + products, addresses % 4], axis=1)
        circuits = build_angle_k_family(words, 2, 2, method="bilinear")
        recovered, _, _ = recover_words_from_circuits(
            circuits, num_vectors=7, num_angles=3, seed=42
        )
        np.testing.assert_array_equal(recovered, words)
        circuit = circuits[0]
        layout = register_layout([circuit])
        self.assertIn("HMR ", str(circuit))
        # Exercise every initial 4-bit word state on every address.
        address = np.tile(addresses, 16)
        initial = np.repeat(np.arange(16), 7)
        selection = ((address >> np.arange(3)[:, None]) & 1).astype(bool)
        sim = km.Simulator(batch_size=len(address), seed=11, debug_print=False)
        sim.use_same_registers_as(circuit)
        sim.write_across_shots(layout.selection, selection)
        for j, register in enumerate(layout.words):
            sim.write_across_shots(register, ((initial >> (2*j + np.arange(2)[:, None])) & 1).astype(bool))
        sim.do(circuit)
        for j, register in enumerate(layout.words):
            actual = np.array([1, 2]) @ sim.read_across_shots(register).astype(int)
            np.testing.assert_array_equal(actual, ((initial >> (2*j)) & 3) ^ words[address, j])
        np.testing.assert_array_equal(sim.read_across_shots(layout.selection), selection)
        self.assertFalse(np.any(sim.read_phase_flipped_across_shots()))
        scratch = km.array([km.q(i) for i in range(7, circuit.num_qubits)])
        self.assertFalse(np.any(sim.read_across_shots(scratch)))

    def test_bilinear_zero_table_and_invalid_options(self):
        (circuit,) = build_angle_k_family(np.zeros((2, 1), int), 1, 1, method="bilinear")
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 0)
        with self.assertRaisesRegex(ValueError, "128-qubit"):
            build_angle_k_family(np.zeros((9, 2), int), 63, 2, method="bilinear")
        with self.assertRaisesRegex(ValueError, "QROAM-only"):
            build_angle_k_family([[0], [1]], 1, 1, method="bilinear", block_size=2)

    @unittest.skipUnless(recover_words_from_circuits, "requires the competition verifier")
    def test_paired_round_trip_with_workspace_bounded_passes(self):
        words = np.random.default_rng(7).integers(0, 16, size=(41, 29))
        for split in (2, 3, 4):
            with self.subTest(split=split), TemporaryDirectory() as directory:
                batch_size = 27 if split == 4 else 28
                write_angle_k_family(words, 4, batch_size, directory, method="paired", low_bits=split)
                circuits = load_circuits(directory)
                self.assertLessEqual(max(c.num_qubits for c in circuits), 128)
                actual, _, _ = recover_words_from_circuits(
                    circuits, num_vectors=41, num_angles=29, seed=33
                )
                np.testing.assert_array_equal(actual, words)

    def test_paired_rejects_invalid_split_and_width(self):
        with self.assertRaisesRegex(ValueError, "low_bits must be 2, 3, or 4"):
            build_angle_k_family([[0], [1]], 1, 1, method="paired", low_bits=5)
        with self.assertRaisesRegex(ValueError, "128-qubit"):
            build_angle_k_family(np.zeros((9, 2), int), 63, 2, method="paired")

    def test_paired_zero_table_has_no_toffolis_without_a_high_register(self):
        (circuit,) = build_angle_k_family(np.zeros((2, 1), int), 1, 1, method="paired")
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 0)

    @unittest.skipUnless(recover_words_from_circuits, "requires the competition verifier")
    def test_paired_shares_linear_combinations_for_arbitrary_words(self):
        addresses = np.arange(16)
        l1, l2, h1, h2 = (addresses >> np.arange(4)[:, None]) & 1
        first = (l1 & h1) ^ (l2 & h2)
        second = (l1 & h2) ^ (l2 & h1)
        words = np.stack((first, second, first ^ second), axis=1)
        (circuit,) = build_angle_k_family(words, 1, 3, method="paired", low_bits=2)
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 4)
        recovered, layout, _ = recover_words_from_circuits(
            [circuit], num_vectors=16, num_angles=3, seed=8
        )
        np.testing.assert_array_equal(recovered, words)
        address = np.tile(addresses, 8)
        selection = ((address >> np.arange(4)[:, None]) & 1).astype(bool)
        initial = ((np.repeat(np.arange(8), 16) >> np.arange(3)[:, None]) & 1).astype(bool)
        sim = km.Simulator(batch_size=len(address), seed=19, debug_print=False)
        sim.use_same_registers_as(circuit)
        sim.write_across_shots(layout.selection, selection)
        for j, register in enumerate(layout.words):
            sim.write_across_shots(register, initial[j:j + 1])
        sim.do(circuit)
        for j, register in enumerate(layout.words):
            np.testing.assert_array_equal(
                sim.read_across_shots(register)[0], initial[j] ^ words[address, j]
            )
        np.testing.assert_array_equal(sim.read_across_shots(layout.selection), selection)
        self.assertFalse(np.any(sim.read_phase_flipped_across_shots()))
        workspace = km.array([km.q(i) for i in range(7, circuit.num_qubits)])
        self.assertFalse(np.any(sim.read_across_shots(workspace)))

    def test_paired_plan_fits_two_apex_address_banks(self):
        split, banks = _paired_plan(1219, 35, 3)
        self.assertEqual(split, 3)
        self.assertEqual([len(rows) for rows, _, _, _ in banks], [77, 76])
        np.testing.assert_array_equal(banks[0][0], np.arange(0, 153, 2))
        np.testing.assert_array_equal(banks[1][0], np.arange(1, 153, 2))
        self.assertEqual([bank[3] for bank in banks], [76, 75])

    @unittest.skipUnless(recover_words_from_circuits, "requires the competition verifier")
    def test_paired_rank_reduction_uses_a_low_parity_in_one_product(self):
        addresses = np.arange(16)
        low_or = (addresses & 3) != 0
        words = (low_or & ((addresses & 4) != 0)).astype(int)[:, None]
        (circuit,) = build_angle_k_family(words, 1, 1, method="paired", low_bits=2)
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 3)
        recovered, _, _ = recover_words_from_circuits(
            [circuit], num_vectors=16, num_angles=1, seed=8
        )
        np.testing.assert_array_equal(recovered, words)

    @unittest.skipUnless(recover_words_from_circuits, "requires the competition verifier")
    def test_paired_cp_improves_a_shared_tensor_and_recovers_words(self):
        rng = np.random.default_rng(9)
        coefficients = np.zeros((6, 5, 4), dtype=np.uint8)
        for _ in range(4):
            fanout = rng.integers(0, 2, 6, dtype=np.uint8)
            high = rng.integers(0, 2, (5, 2), dtype=np.uint8)
            low = rng.integers(0, 2, (2, 3), dtype=np.uint8)
            coefficients[:, :, 1:] ^= fanout[:, None, None] * ((high @ low) & 1)
        for bit in (1, 2):
            upper = np.flatnonzero(np.arange(4) & bit)
            coefficients[:, :, upper] ^= coefficients[:, :, upper ^ bit]
        words = coefficients.transpose(1, 2, 0).reshape(20, 6)
        ordinary = build_angle_k_family(words, 1, 6, method="paired", low_bits=2)
        circuits = build_angle_k_family(words, 1, 6, method="paired-cp", low_bits=2)
        self.assertEqual(ordinary[0].operation_statistics().num_toffoli_like, 8)
        self.assertEqual(circuits[0].operation_statistics().num_toffoli_like, 7)
        recovered, layout, _ = recover_words_from_circuits(
            circuits, num_vectors=20, num_angles=6, seed=8
        )
        np.testing.assert_array_equal(recovered, words)
        (circuit,) = circuits
        address = np.tile(np.arange(20), 64)
        selection = ((address >> np.arange(5)[:, None]) & 1).astype(bool)
        initial = ((np.repeat(np.arange(64), 20) >> np.arange(6)[:, None]) & 1).astype(bool)
        sim = km.Simulator(batch_size=len(address), seed=9, debug_print=False)
        sim.use_same_registers_as(circuit)
        sim.write_across_shots(layout.selection, selection)
        for j, register in enumerate(layout.words):
            sim.write_across_shots(register, initial[j:j + 1])
        sim.do(circuit)
        for j, register in enumerate(layout.words):
            np.testing.assert_array_equal(
                sim.read_across_shots(register)[0], initial[j] ^ words[address, j]
            )
        np.testing.assert_array_equal(sim.read_across_shots(layout.selection), selection)
        self.assertFalse(np.any(sim.read_phase_flipped_across_shots()))
        workspace = km.array([km.q(i) for i in range(11, circuit.num_qubits)])
        self.assertFalse(np.any(sim.read_across_shots(workspace)))

    def test_paired_cp_handles_zero_without_high_bits_and_rejects_excess_width(self):
        (circuit,) = build_angle_k_family(np.zeros((2, 1), int), 1, 1, method="paired-cp")
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 0)
        with self.assertRaisesRegex(ValueError, "128-qubit"):
            build_angle_k_family(np.zeros((9, 2), int), 63, 2, method="paired-cp")

    @unittest.skipUnless(recover_words_from_circuits, "requires the competition verifier")
    def test_mixed_coordinates_improve_translated_table_for_arbitrary_words(self):
        rng = np.random.default_rng(0)
        row = rng.integers(0, 8, (16, 1))
        shifts = rng.integers(0, 16, 9)
        words = row[np.arange(16)[None, :] ^ shifts[:, None]].reshape(-1, 1)
        (baseline,) = build_angle_k_family(words, 3, 1, method="paired", low_bits=4)
        (circuit,) = build_angle_k_family(words, 3, 1, method="paired-mixed", low_bits=4)
        self.assertEqual(baseline.operation_statistics().num_toffoli_like, 24)
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 18)
        recovered, layout, _ = recover_words_from_circuits(
            [circuit], num_vectors=len(words), num_angles=1, seed=5
        )
        np.testing.assert_array_equal(recovered, words)
        address = np.tile(np.arange(len(words)), 8)
        selection = ((address >> np.arange(8)[:, None]) & 1).astype(bool)
        initial = np.repeat(np.arange(8), len(words))
        sim = km.Simulator(batch_size=len(address), seed=7, debug_print=False)
        sim.use_same_registers_as(circuit)
        sim.write_across_shots(layout.selection, selection)
        sim.write_across_shots(layout.words[0], ((initial >> np.arange(3)[:, None]) & 1).astype(bool))
        sim.do(circuit)
        actual = (1 << np.arange(3)) @ sim.read_across_shots(layout.words[0]).astype(int)
        np.testing.assert_array_equal(actual, initial ^ words[address, 0])
        np.testing.assert_array_equal(sim.read_across_shots(layout.selection), selection)
        self.assertFalse(np.any(sim.read_phase_flipped_across_shots()))
        workspace = km.array([km.q(i) for i in range(11, circuit.num_qubits)])
        self.assertFalse(np.any(sim.read_across_shots(workspace)))

    def test_mixed_coordinates_preserve_zero_and_reject_excess_width(self):
        (circuit,) = build_angle_k_family(np.zeros((2, 1), int), 1, 1, method="paired-mixed")
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 0)
        with self.assertRaisesRegex(ValueError, "128-qubit"):
            build_angle_k_family(np.zeros((9, 2), int), 63, 2, method="paired-mixed")

    @unittest.skipUnless(recover_words_from_circuits, "requires the competition verifier")
    def test_mixed_completes_only_the_invalid_tail_addresses(self):
        words = np.ones((83, 1), dtype=int)
        (baseline,) = build_angle_k_family(words, 1, 1, method="paired", low_bits=4)
        (circuit,) = build_angle_k_family(words, 1, 1, method="paired-mixed", low_bits=4)
        self.assertLess(circuit.operation_statistics().num_toffoli_like,
                        baseline.operation_statistics().num_toffoli_like)
        recovered, _, _ = recover_words_from_circuits(
            [circuit], num_vectors=len(words), num_angles=1, seed=5
        )
        np.testing.assert_array_equal(recovered, words)

    @unittest.skipUnless(recover_words_from_circuits, "requires the competition verifier")
    def test_legal_pair_reuses_exact_invariant_parity_and_clears_words(self):
        addresses = np.arange(64)
        parity = (addresses & 3) == 3
        change = parity & ((addresses & 16) != 0)
        words = np.stack((parity, parity, parity, parity ^ change), axis=1).astype(int)
        baseline = build_angle_k_family(words, 1, 2, method="paired-mixed", low_bits=4)
        legal = build_angle_k_family(words, 1, 2, method="paired-legal", low_bits=4)
        self.assertEqual(legal[0].operation_statistics().num_toffoli_like,
                         baseline[0].operation_statistics().num_toffoli_like)
        self.assertLess(legal[-1].operation_statistics().num_toffoli_like,
                        baseline[-1].operation_statistics().num_toffoli_like)
        recovered, _, _ = recover_words_from_circuits(
            legal, num_vectors=len(words), num_angles=4, seed=5
        )
        np.testing.assert_array_equal(recovered, words)

    def test_legal_mode_with_no_invariant_signal_and_excess_width(self):
        legal = build_angle_k_family(np.zeros((32, 2), int), 1, 1,
                                     method="paired-legal", low_bits=4)
        baseline = build_angle_k_family(np.zeros((32, 2), int), 1, 1,
                                        method="paired-mixed", low_bits=4)
        self.assertEqual(tuple(map(str, legal)), tuple(map(str, baseline)))
        with self.assertRaisesRegex(ValueError, "128-qubit"):
            build_angle_k_family(np.zeros((9, 2), int), 63, 2, method="paired-legal")

    def test_default_uses_paired_when_it_fits_and_qroam_when_it_does_not(self):
        words = np.random.default_rng(6).integers(0, 128, size=(9, 5))
        (default,) = build_angle_k_family(words, 7, 5)
        (paired,) = build_angle_k_family(words, 7, 5, method="paired", low_bits=4)
        self.assertEqual(str(default), str(paired))
        zeros = np.zeros_like(words)
        (default,) = build_angle_k_family(zeros, 7, 5)
        (split3,) = build_angle_k_family(zeros, 7, 5, method="paired", low_bits=3)
        (split4,) = build_angle_k_family(zeros, 7, 5, method="paired", low_bits=4)
        self.assertLess(split3.operation_statistics().num_toffoli_like,
                        split4.operation_statistics().num_toffoli_like)
        self.assertEqual(str(default), str(split3))
        words = np.random.default_rng(6).integers(0, 1 << 31, size=(41, 3))
        (default,) = build_angle_k_family(words, 38, 3)
        (paired,) = build_angle_k_family(words, 38, 3, method="paired", low_bits=3)
        self.assertEqual(str(default), str(paired))
        (tight,) = build_angle_k_family(np.array([[0, 0], [0, 1]]), 63, 2, method="paired")
        self.assertLessEqual(tight.num_qubits, 128)
        words = np.array([[0, 0], [0, 1], [1, 0], [1, 1], [0, 0]])
        (default,) = build_angle_k_family(words, 61, 2)
        (qroam,) = build_angle_k_family(words, 61, 2, method="qroam")
        self.assertEqual(str(default), str(qroam))
