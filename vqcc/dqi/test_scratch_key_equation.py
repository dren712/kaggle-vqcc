from io import BytesIO
import unittest

import kickmix as km
import numpy as np

from scratch_key_equation import (
    derivative, emit_coefficient_update, emit_erase_products, emit_product_accumulate,
    evaluate, key_equation, multiplication_terms,
)
from test_scratch_chien import BATCH, FIELD, bits


class KeyEquationTests(unittest.TestCase):
    def check_word(self, positions, amplitudes):
        locators = [FIELD.pow(FIELD.primitive_element, int(pos)) for pos in positions]
        syndromes = [
            int(np.bitwise_xor.reduce([
                FIELD.mul(int(v), FIELD.pow(point, i)) for v, point in zip(amplitudes, locators)
            ], initial=0, dtype=np.int64))
            for i in range(1, 71)
        ]
        locator, evaluator, _ = key_equation(syndromes)
        self.assertEqual(len(locator), len(positions) + 1)
        self.assertNotEqual(locator[-1], 0)
        for point, amplitude in zip(locators, amplitudes, strict=True):
            root = FIELD.pow(point, 4094)
            self.assertEqual(evaluate(locator, root), 0)
            slope = evaluate(derivative(locator), root)
            self.assertNotEqual(slope, 0)
            self.assertEqual(evaluate(evaluator, root), FIELD.mul(int(amplitude), slope))

    def test_every_supported_error_weight(self):
        rng = np.random.default_rng(4174)
        for weight in range(36):
            self.check_word(rng.choice(4095, weight, replace=False), rng.integers(1, 4096, weight))

    def test_zero_initial_discrepancy(self):
        self.check_word([0, 1], [2, 1])
        self.assertEqual(key_equation([0] * 70)[:2], ((1,), ()))

    def test_tensor_on_all_basis_pairs(self):
        terms = multiplication_terms()
        self.assertEqual(len(terms), 42)
        for i in range(12):
            for j in range(12):
                result = 0
                for a, b, out in terms:
                    if (a >> i & 1) and (b >> j & 1):
                        result ^= out
                self.assertEqual(result, FIELD.mul(1 << i, 1 << j))

    def test_in_place_coefficient_update(self):
        rng = np.random.default_rng(1727)
        words = rng.integers(0, 4096, (5, BATCH))
        words[2] = rng.integers(1, 4096, BATCH)
        words[3] = [FIELD.pow(int(v), 4094) for v in words[2]]
        words[4, :2] = (0, 1)
        out = BytesIO()
        outcomes = range(12)
        emit_coefficient_update(out, *(range(i * 12, (i + 1) * 12) for i in range(6)), outcomes)
        circuit = km.Circuit(out.getvalue().decode("ascii"))
        regs = km.array([km.q(i) for i in range(60)])
        scratch = km.array([km.q(i) for i in range(60, 72)])
        sim = km.Simulator(batch_size=BATCH, seed=27, counting_operations=True)
        sim.use_same_registers_as(circuit)
        sim.write_across_shots(regs, bits(words))
        sim.do(circuit)
        expected = words.copy()
        for i, (c, old, b, _, d) in enumerate(words.T):
            expected[0, i] = FIELD.mul(int(b), int(c)) ^ FIELD.mul(int(d), int(old))
        np.testing.assert_array_equal(sim.read_across_shots(regs), bits(expected))
        self.assertFalse(sim.read_across_shots(scratch).any())
        self.assertFalse(sim.read_phase_flipped_across_shots().any())
        self.assertEqual(circuit.num_qubits, 72)
        self.assertFalse(sim.read_across_shots(km.array([km.b(i) for i in outcomes])).any())
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 84)
        self.assertEqual(sim.operation_statistics().num_toffoli_like, 84 * BATCH)

    def test_measurement_erases_bilinear_discrepancy(self):
        rng = np.random.default_rng(2650)
        words = rng.integers(0, 4096, (3, BATCH))
        a, b, c, work, output = [range(i * 12, (i + 1) * 12) for i in range(5)]
        outcomes = range(12)
        out = BytesIO()
        for lhs, rhs in ((a, b), (b, c)):
            emit_product_accumulate(out, lhs, rhs, work)
        for q, dest in zip(work, output, strict=True):
            out.write(f"CX q{q} q{dest}\n".encode())
        emit_erase_products(out, ((a, b), (b, c)), work, outcomes)
        circuit = km.Circuit(out.getvalue().decode("ascii"))
        inputs = km.array([km.q(i) for i in range(36)])
        scratch = km.array([km.q(i) for i in work])
        result = km.array([km.q(i) for i in output])
        sim = km.Simulator(batch_size=BATCH, seed=3228, counting_operations=True)
        sim.use_same_registers_as(circuit)
        sim.write_across_shots(inputs, bits(words))
        sim.do(circuit)
        expected = [FIELD.mul(int(x), int(y)) ^ FIELD.mul(int(y), int(z)) for x, y, z in words.T]
        np.testing.assert_array_equal(sim.read_across_shots(result), bits([expected]))
        np.testing.assert_array_equal(sim.read_across_shots(inputs), bits(words))
        self.assertFalse(sim.read_across_shots(scratch).any())
        self.assertFalse(sim.read_phase_flipped_across_shots().any())
        self.assertFalse(sim.read_across_shots(km.array([km.b(i) for i in outcomes])).any())
        self.assertEqual(circuit.num_qubits, 60)
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 84)
        self.assertEqual(sim.operation_statistics().num_toffoli_like, 84 * BATCH)
