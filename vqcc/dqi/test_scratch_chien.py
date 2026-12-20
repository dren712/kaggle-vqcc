from io import BytesIO
import unittest

import kickmix as km
import numpy as np

from scratch_chien import WIDTH, emit_chien_step

FIELD = km.GF2Field(WIDTH)
BATCH = 256


def bits(words):
    words = np.array(words)
    return ((words[:, None, :] >> np.arange(WIDTH)[None, :, None]) & 1).reshape(-1, BATCH).astype(bool)


def parity(value, mask):
    return (int(value) & int(mask)).bit_count() & 1


class ChienTests(unittest.TestCase):
    def run_steps(self, coefficients, value, masks, seed):
        locator = [tuple(range(i * WIDTH, (i + 1) * WIDTH)) for i in range(len(coefficients))]
        base = WIDTH * len(coefficients)
        value_word = range(base, base + WIDTH)
        evaluation = range(base + WIDTH, base + 2 * WIDTH)
        ladder = range(base + 2 * WIDTH, base + 3 * WIDTH - 2)
        carry = ladder.stop
        outcome = WIDTH * len(masks)
        stream = BytesIO()
        for j in range(len(masks)):
            emit_chien_step(stream, locator, value_word, range(j * WIDTH, (j + 1) * WIDTH),
                            evaluation, ladder, carry, outcome)
        circuit = km.Circuit(stream.getvalue().decode("ascii"))
        inputs = km.array([km.q(q) for q in range(base + WIDTH)])
        scratch = km.array([km.q(q) for q in range(base + WIDTH, carry + 1)])
        classical = km.array([km.b(b) for b in range(outcome)])
        inputs_values = bits([*coefficients, value])
        masks_values = bits(masks)
        sim = km.Simulator(batch_size=BATCH, seed=seed, counting_operations=True)
        sim.use_same_registers_as(circuit)
        sim.write_across_shots(inputs, inputs_values)
        sim.write_across_shots(classical, masks_values)
        sim.do(circuit)

        expected_phase = np.zeros(BATCH, dtype=bool)
        updated = coefficients.copy()
        for mask in masks:
            zero = np.bitwise_xor.reduce(updated, axis=0) == 0
            expected_phase ^= zero & np.array([parity(v, m) for v, m in zip(value, mask, strict=True)],
                                              dtype=bool)
            for i, word in enumerate(updated):
                scale = FIELD.pow(FIELD.primitive_element, (-i) % 4095)
                updated[i] = [FIELD.mul(int(v), scale) for v in word]
        np.testing.assert_array_equal(sim.read_phase_flipped_across_shots(), expected_phase)
        np.testing.assert_array_equal(sim.read_across_shots(inputs), bits([*updated, value]))
        np.testing.assert_array_equal(sim.read_across_shots(classical), masks_values)
        self.assertFalse(sim.read_across_shots(scratch).any())
        self.assertFalse(sim.read_across_shots(km.array([km.b(outcome)])).any())
        self.assertEqual(sim.operation_statistics().num_toffoli_like, len(masks) * 11 * BATCH)

    def test_all_field_evaluations(self):
        rng = np.random.default_rng(112)
        for start in range(0, 4096, BATCH):
            value, mask = rng.integers(0, 4096, (2, BATCH))
            value[0], mask[0] = 1, 1
            self.run_steps(np.array([np.arange(start, start + BATCH)]), value, [mask], start)

    def test_consecutive_sites(self):
        rng = np.random.default_rng(701)
        coefficients = rng.integers(0, 4096, (4, BATCH))
        for site in range(3):
            for shot in range(site * 64, (site + 1) * 64):
                scale = FIELD.pow(FIELD.primitive_element, (-site) % 4095)
                coefficients[0, shot] = 0
                for i in range(1, len(coefficients)):
                    coefficients[0, shot] ^= FIELD.mul(int(coefficients[i, shot]), FIELD.pow(scale, i))
        value, *masks = rng.integers(0, 4096, (4, BATCH))
        self.run_steps(coefficients, value, masks, seed=692)


if __name__ == "__main__":
    unittest.main()
