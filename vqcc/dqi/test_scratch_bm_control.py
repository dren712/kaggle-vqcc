from io import BytesIO
import unittest

import kickmix as km
import numpy as np

from scratch_bm_control import DEGREE_BITS, ROUNDS, emit_bm_pivot
from scratch_chien import WIDTH
from test_scratch_chien import BATCH, bits


class PivotTests(unittest.TestCase):
    def test_degree_tracking_and_return_in_every_round(self):
        data = np.arange(BATCH)
        degrees = data % (1 << DEGREE_BITS)
        discrepancies = np.where(data & (1 << DEGREE_BITS), data, 0)
        degree = range(DEGREE_BITS)
        discrepancy = range(degree.stop, degree.stop + WIDTH)
        grow, nonzero = discrepancy.stop, discrepancy.stop + 1
        ladder = range(nonzero + 1, nonzero + WIDTH - 1)
        q_degree = km.array([km.q(q) for q in degree])
        q_discrepancy = km.array([km.q(q) for q in discrepancy])
        q_grow = km.array([km.q(grow)])
        scratch = km.array([km.q(nonzero), *(km.q(q) for q in ladder)])
        degree_bits = ((degrees[None, :] >> np.arange(DEGREE_BITS)[:, None]) & 1).astype(bool)
        discrepancy_bits = bits([discrepancies])
        for k in range(ROUNDS):
            with self.subTest(round=k):
                first, final = BytesIO(), BytesIO()
                emit_bm_pivot(first, k, degree, discrepancy, grow, nonzero, ladder, 0)
                emit_bm_pivot(final, k, degree, discrepancy, grow, nonzero, ladder, 0,
                              reverse=True)
                forward = km.Circuit(first.getvalue().decode("ascii"))
                reverse = km.Circuit(final.getvalue().decode("ascii"))
                sim = km.Simulator(batch_size=BATCH, seed=81 + k, counting_operations=True)
                sim.use_same_registers_as(forward)
                sim.write_across_shots(q_degree, degree_bits)
                sim.write_across_shots(q_discrepancy, discrepancy_bits)
                sim.do(forward)
                decision = (2 * degrees <= k) & (discrepancies != 0)
                result = np.where(decision, k + 1 - degrees, degrees) % (1 << DEGREE_BITS)
                expect = ((result[None, :] >> np.arange(DEGREE_BITS)[:, None]) & 1).astype(bool)
                np.testing.assert_array_equal(sim.read_across_shots(q_degree), expect)
                np.testing.assert_array_equal(sim.read_across_shots(q_grow), decision[None, :])
                self.assertFalse(sim.read_phase_flipped_across_shots().any())
                self.assertFalse(sim.read_across_shots(scratch).any())
                self.assertEqual(forward.num_qubits, 30)
                count = forward.operation_statistics().num_toffoli_like
                self.assertEqual(sim.operation_statistics().num_toffoli_like, count * BATCH)
                sim.do(reverse)
                np.testing.assert_array_equal(sim.read_across_shots(q_degree), degree_bits)
                np.testing.assert_array_equal(sim.read_across_shots(q_discrepancy), discrepancy_bits)
                self.assertFalse(sim.read_across_shots(q_grow).any())
                self.assertFalse(sim.read_across_shots(scratch).any())
                self.assertFalse(sim.read_phase_flipped_across_shots().any())
                self.assertEqual(sim.operation_statistics().num_toffoli_like, 2 * count * BATCH)
