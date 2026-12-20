import unittest
from fractions import Fraction
from math import isqrt
from unittest.mock import patch

import kickmix as km
import numpy as np

from vendor.family_c.derive_logic import router as family_c_router, shared_table_stages, staged, table_stages
from vendor.family_c.source import invsqrt_fw_chiprog
from vendor.family_c.source.invsqrt_fc2_patch_h1c import _TABPROG, emit_table, prog_eval
from vendor.family_c.source.invsqrt_fc_kit import Circ, Sim
from vendor.family_c.source.invsqrt_fw_chiprog import emit, schedule_shared_terms
from vqcc.invsqrt_linear import build_circuit as build_linear_circuit
from vqcc.invsqrt_recurrence import (
    Tape,
    build_circuit,
    centered_root,
    first_division,
    kickback,
    normalize,
    phase_angles,
    reciprocal_coordinates,
)


class FamilyCDerivationTests(unittest.TestCase):
    def test_router_is_exact(self):
        net = family_c_router()
        self.assertEqual(sum(map(len, net["layers"])), 59)
        self.assertEqual(sorted(net["order"]), list(range(26)))
        for layer in net["layers"]:
            endpoints = [slot for a, b, _ in layer for slot in (a, b)]
            self.assertEqual(len(endpoints), len(set(endpoints)))
        for shift in range(11):
            order = list(range(26))
            for layer in net["layers"]:
                for a, b, mask in layer:
                    if (shift & mask).bit_count() % 2:
                        order[a], order[b] = order[b], order[a]
            self.assertEqual(order, [(j - shift) % 26 for j in range(26)])

    def test_grouped_reed_muller_shares_a_factor(self):
        spec = dict(rows=8, inputs=[dict(name=n, tt=c) for n, c in
                                   zip("abc", ("aa", "cc", "f0"))],
                    target="28", target_name="out")
        program = staged(spec, group=True)
        self.assertEqual(program["stages"],
                         [dict(gates=[dict(left=[0], right=[1, 2])], internal=0, out=[])])

    def test_serial_table_factors_forward_and_cleanup(self):
        values = [(((row ^ (row >> 1)) & 2) >> 1) * (row & 1) for row in range(8)]
        for cleanup in (False, True):
            self.assertEqual(table_stages(values, 1, cleanup=cleanup, serial=True), [
                [0, [], dict(gates=[dict(left=[0], right=[1, 2])], outputs=[[3]], serial=1)],
            ])

    def test_folded_table_shares_products_across_outputs(self):
        values = [((row & 3) == 3) * (3 ^ (row >> 2)) for row in range(16)]
        [(bits, given, program)] = shared_table_stages(values, 2, 2, schedule_shared_terms)
        self.assertEqual((bits, given), ([0, 1], []))
        self.assertEqual(prog_eval(program, 4), values)
        self.assertIsNone(schedule_shared_terms(program, 4, 0))
        circ = Circ(n_fixed=6)
        schedule = schedule_shared_terms(program, 4, 1)
        emit(circ, program, list(range(4)), [4, 5], 1, sched=schedule)
        self.assertEqual(circ.toffolis_exp(), 3)
        self.assertEqual(circ.live, 6)

    def test_cubic_table_lends_pending_output(self):
        values = [2 * (row & 1) + (row == 7) for row in range(8)]
        stages = [[0, [], dict(gates=[dict(left=[0], right=[1]),
                                     dict(left=[2], right=[3])], outputs=[[4]])],
                  [1, [], dict(gates=[], outputs=[[0]])]]
        circ = Circ(n_fixed=5)
        circ.cap = 5
        with patch.dict("sys.modules", invsqrt_fw_chiprog=invsqrt_fw_chiprog), patch.dict(_TABPROG, prog=stages):
            emit_table(circ, 3, values, [0, 1, 2], [3, 4])
        self.assertEqual(circ.next, 5)
        self.assertEqual(circ.live, 5)
        self.assertFalse(circ.free)
        sim = Sim(8, 5)
        sim.set_word([0, 1, 2], np.arange(8))
        sim.run(circ.ops)
        np.testing.assert_array_equal(sim.get_word([3, 4]), values)


def read(sim, wires):
    return (1 << np.arange(len(wires))) @ sim.read_across_shots(
        km.array([km.q(q) for q in wires])
    ).astype(np.int64)


def division_reference(rem, divisor, schedule):
    word = np.zeros_like(rem)
    for shift in reversed(range(11)):
        sign = rem < 0
        word = 2 * word + sign
        rem = rem - np.where(sign, -1, 1) * (divisor << shift)
    high = divisor >> 1
    for cut in schedule:
        sign = rem < 0
        word = 2 * word + sign
        truncated = high
        if cut:
            truncated = (((high >> (cut + 1)) + ((high >> cut) & 1)) << (cut + 1)) - (high & 1)
        rem = 2 * rem - np.where(sign, -1, 1) * (2 * truncated + 1)
    return 2 * word + (rem < 0)


def check_inputs(xs, phase_seeds):
    x = list(range(22))
    tape = Tape(len(x))
    flags = normalize(tape, x)
    delta, root = centered_root(tape, x)
    front = tape.circuit()
    first_digits, _, _ = first_division(tape, delta, root)
    first_divided = tape.circuit()

    tape = Tape(len(x))
    flags2, root2, digits = reciprocal_coordinates(tape, x)
    divisions = tape.circuit()
    round_trip = tape.circuit(uncompute=True)
    assert round_trip.num_qubits == 36

    bits = ((xs[None, :] >> np.arange(len(x))[:, None]) & 1).astype(bool)
    k = (21 - np.floor(np.log2(xs)).astype(np.int64)) // 2
    n = xs << (2 * k)
    d = 2 * np.sqrt(n >> 6).astype(np.int64) + 1
    rem = n - 16 * d * d
    mask = (1 << 20) - 1
    first = division_reference(rem << 5, d, (0, 0, 1, 2, 3, 4, 5, 6))
    second_word = mask - 2 * first
    second = division_reference(second_word, d, (0, 0, 2, 3, 4, 5, 6, 7))

    def run(circuit, seed):
        sim = km.Simulator(batch_size=len(xs), seed=seed)
        sim.write_across_shots(km.array([km.q(q) for q in x]), bits)
        sim.do(circuit)
        return sim

    sim = run(front, phase_seeds[0])
    np.testing.assert_array_equal(read(sim, flags), k)
    np.testing.assert_array_equal(read(sim, delta), rem % (1 << 15))
    np.testing.assert_array_equal(read(sim, root), (d >> 1) - 128)
    sim = run(first_divided, phase_seeds[0])
    np.testing.assert_array_equal(read(sim, first_digits[::-1]), first)
    sim = run(divisions, phase_seeds[0])
    np.testing.assert_array_equal(read(sim, flags2), k)
    np.testing.assert_array_equal(read(sim, root2), (d >> 1) - 128)
    np.testing.assert_array_equal(read(sim, digits[::-1]), second)
    for seed in phase_seeds:
        sim = run(round_trip, seed)
        np.testing.assert_array_equal(read(sim, x), xs)
        assert not read(sim, list(range(22, 36))).any()
        assert not any(sim.read_shot_phase(i) for i in range(len(xs)))


class RecurrenceTest(unittest.TestCase):
    def test_phase_route_all_slots_and_exponents(self):
        exponents = np.repeat(np.arange(11), 26)
        tokens = np.tile(np.arange(26), 11)
        xs = (1 << tokens) | (exponents << 26)
        wires = list(range(30))
        tape = Tape(len(wires), 37)
        base, wrap = phase_angles()
        kickback(tape, wires[:26], wires[26:], (base, wrap))
        circuit = tape.circuit()
        sim = km.Simulator(batch_size=len(xs), seed=13)
        bits = ((xs[None, :] >> np.arange(len(wires))[:, None]) & 1).astype(bool)
        sim.write_across_shots(km.array([km.q(q) for q in wires]), bits)
        sim.do(circuit)
        np.testing.assert_array_equal(read(sim, wires), xs)
        self.assertFalse(read(sim, list(range(len(wires), circuit.num_qubits))).any())
        for shot, (token, exponent) in enumerate(zip(tokens, exponents)):
            expected = 0
            for bit in (int(token), 26):
                slot = (bit + int(exponent)) % 27
                expected += base[slot]
                if bit + exponent >= 27:
                    expected += wrap[slot]
            self.assertEqual(
                Fraction(sim.read_shot_phase(shot)) % 2,
                Fraction(expected, 1 << 63) % 2,
                f"token={token}, exponent={exponent}",
            )

    def test_coordinates_and_inverse(self):
        rng = np.random.default_rng(1)
        xs = np.concatenate((
            np.arange(1, 1025),
            4 ** np.arange(11),
            4 ** np.arange(1, 11) - 1,
            rng.integers(1, 3133453, size=7158),
        ))
        check_inputs(xs, [7, 57, 1023])

    def test_full_phase_and_cleanup(self):
        rng = np.random.default_rng(2)
        boundaries = 4 ** np.arange(1, 11)
        xs = np.concatenate((
            np.arange(1, 128),
            boundaries - 1,
            boundaries,
            boundaries + 1,
            [1208663, 1430335, 3133452],
            [1129884, 1259010, 1268632],
            rng.integers(1, 3133453, size=512),
        ))
        circuit = build_circuit()
        self.assertLessEqual(circuit.num_qubits, 48)
        self.assertLessEqual(circuit.operation_statistics().num_toffoli_like, 2350)
        self.assertEqual(circuit.operation_statistics().num_z_pow(min_clifford_hierarchy_level=4), 33)
        x = list(range(22))
        inputs = km.array([km.q(q) for q in x])
        bits = ((xs[None, :] >> np.arange(len(x))[:, None]) & 1).astype(bool)
        for seed in (3, 31):
            sim = km.Simulator(batch_size=len(xs), seed=seed)
            sim.write_across_shots(inputs, bits)
            sim.do(circuit)
            np.testing.assert_array_equal(read(sim, x), xs)
            self.assertFalse(read(sim, list(range(22, circuit.num_qubits))).any())
            for i, value in enumerate(xs):
                r = isqrt((1 << 130) // int(value))
                measured = Fraction(sim.read_shot_phase(i)) * (1 << 63)
                error = (measured - ((r + 1) >> 1) + (1 << 63)) % (1 << 64) - (1 << 63)
                self.assertLessEqual(abs(error), r >> 25, f"x={value}, seed={seed}")

    def test_linear_phase_and_cleanup(self):
        circuit = build_linear_circuit()
        self.assertLessEqual(circuit.num_qubits, 50)
        stats = circuit.operation_statistics()
        self.assertLessEqual(stats.num_toffoli_like, 1660)
        self.assertEqual(stats.num_z_pow(min_clifford_hierarchy_level=4), 32)
        edges = 4 ** np.arange(1, 11)
        xs = np.r_[np.arange(1, 256), edges - 1, edges, edges + 1, 3133452,
                   np.random.default_rng(14).integers(1, 3133453, 512)]
        inputs = list(range(22))
        bits = ((xs[None, :] >> np.arange(22)[:, None]) & 1).astype(bool)
        for seed in (3, 31):
            sim = km.Simulator(batch_size=len(xs), seed=seed)
            sim.write_across_shots(km.array([km.q(q) for q in inputs]), bits)
            sim.do(circuit)
            np.testing.assert_array_equal(read(sim, inputs), xs)
            self.assertFalse(read(sim, list(range(22, circuit.num_qubits))).any())
            for i, value in enumerate(xs):
                r = isqrt((1 << 130) // int(value))
                measured = Fraction(sim.read_shot_phase(i)) * (1 << 63)
                error = (measured - ((r + 1) >> 1) + (1 << 63)) % (1 << 64) - (1 << 63)
                self.assertLessEqual(abs(error), r >> 25, f"x={value}, seed={seed}")


if __name__ == "__main__":
    unittest.main()
