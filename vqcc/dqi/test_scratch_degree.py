from io import BytesIO
import unittest

import kickmix as km
import numpy as np

from scratch_chien import ORDER, WIDTH
from scratch_degree import emit_degree, emit_route_leading_word
from test_scratch_chien import BATCH, bits


class DegreeTests(unittest.TestCase):
    def test_coherent_routing_and_return_at_maximum_width(self):
        rng = np.random.default_rng(940)
        size = 36
        source = [range(i * WIDTH, (i + 1) * WIDTH) for i in range(size)]
        flags = range(size * WIDTH, size * WIDTH + size + 1)
        ladder = range(flags.stop, flags.stop + WIDTH - 1)
        data = rng.integers(1, ORDER + 1, (size, BATCH))
        degree = np.arange(BATCH) % (size + 1) - 1
        data[np.arange(size)[:, None] > degree] = 0
        expected = data.copy()
        for i, d in enumerate(degree):
            if d >= 0:
                expected[d, i], expected[-1, i] = expected[-1, i], expected[d, i]
        expected_flags = np.arange(size + 1)[:, None] == degree + 1

        first = BytesIO()
        emit_degree(first, source, flags, ladder, 0)
        emit_route_leading_word(first, source, flags)
        circuit = km.Circuit(first.getvalue().decode("ascii"))
        sim = km.Simulator(batch_size=BATCH, seed=309, counting_operations=True)
        sim.use_same_registers_as(circuit)
        data_regs = km.array([km.q(q) for word in source for q in word])
        flag_regs = km.array([km.q(q) for q in flags])
        scratch = km.array([km.q(q) for q in ladder])
        sim.write_across_shots(data_regs, bits(data))
        sim.do(circuit)
        np.testing.assert_array_equal(sim.read_across_shots(data_regs), bits(expected))
        np.testing.assert_array_equal(sim.read_across_shots(flag_regs), expected_flags)
        self.assertFalse(sim.read_across_shots(scratch).any())
        self.assertFalse(sim.read_phase_flipped_across_shots().any())
        self.assertEqual(circuit.num_qubits, 480)
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 852)
        self.assertEqual(sim.operation_statistics().num_toffoli_like, 852 * BATCH)

        last = BytesIO()
        emit_route_leading_word(last, source, flags, reverse=True)
        emit_degree(last, source, flags, ladder, 0, reverse=True)
        sim.do(km.Circuit(last.getvalue().decode("ascii")))
        np.testing.assert_array_equal(sim.read_across_shots(data_regs), bits(data))
        self.assertFalse(sim.read_across_shots(flag_regs).any())
        self.assertFalse(sim.read_across_shots(scratch).any())
        self.assertFalse(sim.read_across_shots(km.array([km.b(0)])).any())
        self.assertFalse(sim.read_phase_flipped_across_shots().any())
        self.assertEqual(sim.operation_statistics().num_toffoli_like, 1704 * BATCH)
