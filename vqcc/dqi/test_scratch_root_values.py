from io import BytesIO
import unittest

import kickmix as km
import numpy as np

from scratch_chien import ORDER, WIDTH, emit_value_phase_sweep
from scratch_key_equation import evaluate, key_equation
from scratch_polynomial import emit_convolution, emit_erase_convolution
from scratch_root_values import emit_monic_division, emit_packed_division, value_polynomial
from test_scratch_chien import BATCH, FIELD, bits, parity


class RootValueTests(unittest.TestCase):
    def test_convolution_into_dirty_output(self):
        rng = np.random.default_rng(141)
        n, m = 5, 4
        size = n + m - 1
        words = [range(i * WIDTH, (i + 1) * WIDTH) for i in range(n + m + size + 1)]
        data = rng.integers(0, ORDER + 1, (len(words) - 1, BATCH))
        data[n - 1, :2] = 0
        data[n + m - 1, 1] = 0
        expect = data.copy()
        for i in range(n):
            for j in range(m):
                expect[n + m + i + j] ^= [
                    FIELD.mul(int(a), int(b))
                    for a, b in zip(data[i], data[n + j], strict=True)
                ]

        stream = BytesIO()
        outcomes = range(WIDTH)
        emit_convolution(stream, words[:n], words[n:n + m], words[n + m:-1], words[-1], outcomes)
        circuit = km.Circuit(stream.getvalue().decode("ascii"))
        sim = km.Simulator(batch_size=BATCH, seed=349, counting_operations=True)
        sim.use_same_registers_as(circuit)
        data_regs = km.array([km.q(q) for word in words[:-1] for q in word])
        sim.write_across_shots(data_regs, bits(data))
        sim.do(circuit)
        np.testing.assert_array_equal(sim.read_across_shots(data_regs), bits(expect))
        self.assertFalse(sim.read_across_shots(km.array([km.q(q) for q in words[-1]])).any())
        self.assertFalse(sim.read_across_shots(km.array([km.b(b) for b in outcomes])).any())
        self.assertFalse(sim.read_phase_flipped_across_shots().any())
        self.assertEqual(circuit.num_qubits, 216)
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 42 * size)
        self.assertEqual(sim.operation_statistics().num_toffoli_like, 42 * size * BATCH)

    def test_erase_product_bank_on_live_inputs(self):
        rng = np.random.default_rng(252)
        lhs, rhs, product = ([range(i * WIDTH, (i + 1) * WIDTH) for i in group]
                             for group in (range(2), range(2, 5), range(5, 9)))
        data = rng.integers(0, ORDER + 1, (5, BATCH))
        values = np.zeros((4, BATCH), dtype=int)
        for i in range(2):
            for j in range(3):
                values[i + j] ^= [FIELD.mul(int(a), int(b))
                                  for a, b in zip(data[i], data[2 + j], strict=True)]
        outcomes = [range(i * WIDTH, (i + 1) * WIDTH) for i in range(4)]
        masks = range(4 * WIDTH, 5 * WIDTH)
        stream = BytesIO()
        emit_erase_convolution(stream, lhs, rhs, product, outcomes, masks)
        circuit = km.Circuit(stream.getvalue().decode("ascii"))
        sim = km.Simulator(batch_size=BATCH, seed=11, counting_operations=True)
        sim.use_same_registers_as(circuit)
        inputs = km.array([km.q(q) for word in (*lhs, *rhs) for q in word])
        payload = km.array([km.q(q) for word in product for q in word])
        sim.write_across_shots(inputs, bits(data))
        sim.write_across_shots(payload, bits(values))
        sim.do(circuit)
        np.testing.assert_array_equal(sim.read_across_shots(inputs), bits(data))
        self.assertFalse(sim.read_across_shots(payload).any())
        self.assertFalse(sim.read_across_shots(km.array([km.b(b) for b in range(masks.stop)])).any())
        self.assertFalse(sim.read_phase_flipped_across_shots().any())
        self.assertEqual(circuit.num_qubits, 108)
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 0)
        self.assertEqual(sim.operation_statistics().num_toffoli_like, 0)

    def test_values_from_syndromes(self):
        rng = np.random.default_rng(530)
        for weight in range(36):
            positions = rng.choice(ORDER, weight, replace=False)
            amplitudes = rng.integers(1, ORDER + 1, weight)
            sites = [FIELD.pow(FIELD.primitive_element, int(j)) for j in positions]
            syndromes = [
                int(np.bitwise_xor.reduce([
                    FIELD.mul(int(v), FIELD.pow(x, i)) for v, x in zip(amplitudes, sites, strict=True)
                ], initial=0, dtype=np.int64))
                for i in range(1, 71)
            ]
            locator, evaluator, _ = key_equation(syndromes)
            values = value_polynomial(locator, evaluator)
            self.assertLessEqual(len(values), weight)
            for x, v in zip(sites, amplitudes, strict=True):
                self.assertEqual(evaluate(values, FIELD.pow(x, ORDER - 1)), v)

    def test_monic_division_and_return(self):
        rng = np.random.default_rng(693)
        words = rng.integers(0, ORDER + 1, (7, BATCH))
        expected = words.copy()
        for k in (4, 3, 2):
            for j in range(2):
                expected[k - 2 + j] ^= [FIELD.mul(int(q), int(b))
                                        for q, b in zip(expected[k], expected[5 + j], strict=True)]
        regs = km.array([km.q(q) for q in range(7 * WIDTH)])
        dividend, divisor = ([range(i * WIDTH, (i + 1) * WIDTH) for i in group]
                             for group in (range(5), range(5, 7)))
        sim = km.Simulator(batch_size=BATCH, seed=122, counting_operations=True)
        for reverse, before, after in ((False, words, expected), (True, expected, words)):
            out = BytesIO()
            emit_monic_division(out, dividend, divisor, reverse=reverse)
            circuit = km.Circuit(out.getvalue().decode("ascii"))
            sim.use_same_registers_as(circuit)
            sim.write_across_shots(regs, bits(before))
            sim.do(circuit)
            np.testing.assert_array_equal(sim.read_across_shots(regs), bits(after))
            self.assertFalse(sim.read_phase_flipped_across_shots().any())
            self.assertEqual(circuit.num_qubits, 84)
            self.assertEqual(circuit.operation_statistics().num_toffoli_like, 252)

    def test_packed_nonmonic_division_and_return(self):
        rng = np.random.default_rng(754)
        data = rng.integers(0, ORDER + 1, (9, BATCH))
        data[7] = rng.integers(1, ORDER + 1, BATCH)
        data[8] = [FIELD.pow(int(head), ORDER - 1) for head in data[7]]
        expected = data.copy()
        for k in (4, 3, 2):
            expected[k] = [FIELD.mul(int(a), int(b)) for a, b in zip(expected[k], data[8])]
            for j in range(2):
                expected[k - 2 + j] ^= [
                    FIELD.mul(int(q), int(b)) for q, b in zip(expected[k], data[5 + j])]

        words = [range(i * WIDTH, (i + 1) * WIDTH) for i in range(10)]
        regs = km.array([km.q(q) for word in words[:-1] for q in word])
        work = km.array([km.q(q) for q in words[-1]])
        outcomes = km.array([km.b(i) for i in range(WIDTH)])
        sim = km.Simulator(batch_size=BATCH, seed=218, counting_operations=True)
        for reverse, result in ((False, expected), (True, data)):
            stream = BytesIO()
            emit_packed_division(stream, words[:5], words[5:8], words[8], words[9],
                                 range(WIDTH), reverse=reverse)
            circuit = km.Circuit(stream.getvalue().decode("ascii"))
            if not reverse:
                sim.use_same_registers_as(circuit)
                sim.write_across_shots(regs, bits(data))
            sim.do(circuit)
            np.testing.assert_array_equal(sim.read_across_shots(regs), bits(result))
            self.assertFalse(sim.read_across_shots(work).any())
            self.assertFalse(sim.read_across_shots(outcomes).any())
            self.assertFalse(sim.read_phase_flipped_across_shots().any())
            self.assertEqual(circuit.num_qubits, 120)
            self.assertEqual(circuit.operation_statistics().num_toffoli_like, 378)
            self.assertEqual(sim.operation_statistics().num_toffoli_like,
                             (1 + reverse) * 378 * BATCH)

    def test_degree_35_budget_and_phase_restoration(self):
        rng = np.random.default_rng(371)
        locator = [range(i * WIDTH, (i + 1) * WIDTH) for i in range(36)]
        values = [range(i * WIDTH, (i + 1) * WIDTH) for i in range(36, 71)]
        base = 71 * WIDTH
        ladder, carry = range(base, base + 10), base + 10
        masks = rng.integers(0, ORDER + 1, (3, BATCH))
        words = rng.integers(0, ORDER + 1, (71, BATCH))
        sites = [FIELD.pow(FIELD.primitive_element, -j % ORDER) for j in range(len(masks))]
        for shot in range(BATCH):
            words[0, shot] = evaluate([0, *map(int, words[1:36, shot])], sites[shot % len(masks)])
        phase = np.zeros(BATCH, dtype=bool)
        for point, mask in zip(sites, masks, strict=True):
            for shot, (word, m) in enumerate(zip(words.T, mask, strict=True)):
                if evaluate(word[:36].tolist(), point) == 0:
                    phase[shot] ^= bool(parity(evaluate(word[36:].tolist(), point), m))

        outcome = len(masks) * WIDTH
        stream = BytesIO()
        emit_value_phase_sweep(stream, locator, values,
                               [range(i, i + WIDTH) for i in range(0, outcome, WIDTH)],
                               ladder, carry, outcome)
        circuit = km.Circuit(stream.getvalue().decode("ascii"))
        regs = km.array([km.q(q) for q in range(base)])
        scratch = km.array([km.q(q) for q in range(base, carry + 1)])
        classical = km.array([km.b(b) for b in range(outcome)])
        sim = km.Simulator(batch_size=BATCH, seed=93, counting_operations=True)
        sim.use_same_registers_as(circuit)
        sim.write_across_shots(regs, bits(words))
        sim.write_across_shots(classical, bits(masks))
        sim.do(circuit)
        np.testing.assert_array_equal(sim.read_phase_flipped_across_shots(), phase)
        np.testing.assert_array_equal(sim.read_across_shots(regs), bits(words))
        np.testing.assert_array_equal(sim.read_across_shots(classical), bits(masks))
        self.assertFalse(sim.read_across_shots(scratch).any())
        self.assertFalse(sim.read_across_shots(km.array([km.b(outcome)])).any())
        self.assertEqual(circuit.num_qubits, 863)
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 33)
        self.assertEqual(sim.operation_statistics().num_toffoli_like, 33 * BATCH)
