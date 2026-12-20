from io import BytesIO
import unittest

import kickmix as km
import numpy as np

from scratch_chien import ORDER, WIDTH
from scratch_inverse import emit_inverse
from test_scratch_chien import BATCH, FIELD, bits


class InverseTests(unittest.TestCase):
    def test_all_field_inputs(self):
        source, target, *work = [range(i * WIDTH, (i + 1) * WIDTH) for i in range(7)]
        outcomes = range(WIDTH)
        stream = BytesIO()
        emit_inverse(stream, source, target, work[:-1], work[-1], outcomes)
        circuit = km.Circuit(stream.getvalue().decode("ascii"))
        self.assertEqual(circuit.num_qubits, 84)
        self.assertEqual(circuit.operation_statistics().num_toffoli_like, 210)
        q_in = km.array([km.q(q) for q in source])
        q_out = km.array([km.q(q) for q in target])
        q_work = km.array([km.q(q) for word in work for q in word])
        b_out = km.array([km.b(b) for b in outcomes])
        for start in range(0, ORDER + 1, BATCH):
            values = range(start, start + BATCH)
            expected = [FIELD.pow(x, ORDER - 1) if x else 0 for x in values]
            sim = km.Simulator(batch_size=BATCH, seed=84 + start, counting_operations=True)
            sim.use_same_registers_as(circuit)
            sim.write_across_shots(q_in, bits([values]))
            sim.do(circuit)
            np.testing.assert_array_equal(sim.read_across_shots(q_in), bits([values]))
            np.testing.assert_array_equal(sim.read_across_shots(q_out), bits([expected]))
            self.assertFalse(sim.read_across_shots(q_work).any())
            self.assertFalse(sim.read_across_shots(b_out).any())
            self.assertFalse(sim.read_phase_flipped_across_shots().any())
            self.assertEqual(sim.operation_statistics().num_toffoli_like, 210 * BATCH)
