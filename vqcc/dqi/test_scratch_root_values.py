from io import BytesIO
import unittest

import kickmix as km
import numpy as np

from scratch_chien import ORDER, WIDTH, emit_value_phase_sweep
from scratch_key_equation import evaluate, key_equation
from scratch_root_values import emit_monic_division, value_polynomial
from test_scratch_chien import BATCH, FIELD, bits, parity


class RootValueTests(unittest.TestCase):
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
