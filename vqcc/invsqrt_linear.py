"""Emit the inverse-square-root phase circuit with a 14-digit centered root."""

import argparse
from pathlib import Path

from vqcc.invsqrt_recurrence import (
    INVERSE,
    Tape,
    add_under_budget,
    centered_root,
    corrective_division,
    frame,
    kickback,
    normalize,
    toggle_main_digit,
    xor,
)


def allocate(tape, count, initial=False):
    wires = [tape.alloc() for _ in range(count)]
    for wire in wires:
        xor(tape, initial, wire)
    return wires


def add_signed(tape, sign, source, target, carry=False):
    frame(tape, sign, target)
    add_under_budget(tape, source, target, carry)
    frame(tape, sign, target)


def toggle_digit23(tape, root, next_sign, target):
    """XOR row 23's sign from row 22's sign and the four high divisor bits."""
    d, c, b, a = root[-4:]
    start = len(tape.gates)
    zero, inner, one = (tape.alloc() for _ in range(3))
    xor(tape, b, a)
    xor(tape, True, a)
    tape.gate("AND", c, a, zero)
    xor(tape, True, a)
    xor(tape, b, a)
    xor(tape, a, zero)
    xor(tape, True, b)
    xor(tape, True, d)
    tape.gate("AND", b, d, inner)
    xor(tape, True, d)
    xor(tape, True, b)
    xor(tape, c, inner)
    xor(tape, True, a)
    tape.gate("AND", a, inner, one)
    xor(tape, True, a)
    xor(tape, b, one)
    xor(tape, zero, one)
    prepare = tape.gates[start:]
    xor(tape, zero, target)
    tape.gate("CCX", next_sign, one, target)
    tape.undo(prepare)


def reciprocal_word(tape, root, numerator):
    shift, taper, drop = 13, 10, 2
    bottom = taper + 2
    high = [*root, True]
    divisor = [True, *high]
    width = len(divisor) + 1

    # The first subtraction fits in 40 bits; the 2**40 offset cancels modulo 2**40.
    register = [None] * (shift - bottom) + numerator
    register += allocate(tape, 40 - bottom - len(register), numerator[-1])
    add_signed(tape, False, divisor, register[26 - bottom:])
    digits = {}
    for bit in range(25, bottom - 1, -1):
        offset = bit - bottom
        if bit < shift:
            register[offset] = tape.alloc()
        sign = False if bit == 25 else register[offset + width]
        add_signed(tape, sign, divisor, register[offset:offset + width])
        digits[bit] = sign
        if bit == 24:
            toggle_main_digit(tape, root, register[offset + width - 1], sign)
            tape.free(sign)
        if bit == 23:
            toggle_digit23(tape, root, register[offset + width - 1], sign)
            tape.free(sign)

    window = register[:width - 1]
    sign = register[width - 1]
    frame(tape, sign, window)
    xor(tape, True, sign)
    add_under_budget(tape, high, window, sign)
    xor(tape, True, sign)
    frame(tape, sign, window)
    digits[bottom - 1] = sign
    for bit in range(bottom - 2, drop - 1, -1):
        cut = max(0, taper - bit)
        window = window[-1:] + window[:-1]
        sign = window[0]
        add_signed(tape, sign, high[cut + 1:], window[cut + 1:], high[cut])
        digits[bit] = sign

    spare = window[-5]
    xor(tape, digits[bottom - 1], spare)
    xor(tape, root[taper - 1], spare)
    tape.free(spare)
    digits[23] = tape.alloc()
    toggle_digit23(tape, root, digits[22], digits[23])
    digits[24] = tape.alloc()
    toggle_main_digit(tape, root, digits[23], digits[24])
    word = [window[-1], *(digits[bit] for bit in range(drop, 25))]
    for wire in word:
        xor(tape, True, wire)
    return allocate(tape, drop - 1) + allocate(tape, 1, True) + word


def arithmetic():
    tape = Tape(22, 56)
    x = list(range(22))
    flags = normalize(tape, x)
    delta, root = centered_root(tape, allocate(tape, 6) + x, digits=14)
    first, window, tail = corrective_division(
        tape, allocate(tape, 1) + delta + allocate(tape, 1, delta[-1]),
        root, (0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    )
    spare = window[-4]
    xor(tape, tail, spare)
    xor(tape, root[-2], spare)
    tape.free(spare)
    # Negate the signed-digit word while converting it to two's complement.
    xor(tape, True, first[0])
    second, window, tail = corrective_division(
        tape, allocate(tape, 1, True) + first[::-1] + allocate(tape, 1, first[0]),
        root, (0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
    )
    spare = window[-2]
    xor(tape, tail, spare)
    tape.free(spare)
    for wire in second[1:]:
        xor(tape, True, wire)
    word = reciprocal_word(tape, root, second[::-1])
    return tape, word, flags


def phase_angles():
    base = [0, *(1 << (27 + i) for i in range(1, 27))]
    wrap = [(1 << (54 + i)) - (base[i] if i < 7 else 0) for i in range(10)]
    offsets = (
        0, -5781745, -13202935, -10997933, -36762496, 13172899,
        17077284, -5986004, 9913113, 7520275, 2971147, -8651759,
        -28034240, -23090076, 896743, -4931655, -4843755, 16921636,
        450199, -40772591, -26112180, -22782921, -22565799, 13030811,
        3164367, 77158035, 176197263, 254968983, 271110372, 1015964130,
        1879289899, 4733554362, -2225139642, 31479211157, 0, 0, 0,
    )
    return [a + b for a, b in zip(base, offsets)], [a + b for a, b in zip(wrap, offsets[27:])]


def build_circuit():
    tape, word, flags = arithmetic()
    forward = tape.gates[:]
    kickback(tape, word, flags, phase_angles())
    tape.gates.extend((INVERSE.get(op, op), wires) for op, wires in reversed(forward))
    return tape.circuit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build_circuit().to_file(args.output, format="kmb")


if __name__ == "__main__":
    main()
