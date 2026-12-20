"""Emit the inverse-square-root phase circuit with a 14-digit centered root."""

import argparse
from pathlib import Path

from vqcc.invsqrt_recurrence import (
    INVERSE,
    Tape,
    add_under_budget,
    centered_root,
    compact_kickback,
    corrective_division,
    forward_carries,
    frame,
    normalize,
    xor,
)


def allocate(tape, count, initial=False):
    wires = [tape.alloc() for _ in range(count)]
    for wire in wires:
        xor(tape, initial, wire)
    return wires


def add_signed(tape, sign, source, target, carry=False):
    frame(tape, sign, target)
    add_under_budget(tape, source, target, carry, terminal=True)
    frame(tape, sign, target)


def digit_product(tape, a, b, offset, target, *, clear):
    if clear:
        xor(tape, offset, target)
        tape.gate("DROP", a, b, target)
    else:
        tape.gate("AND", a, b, target)
        xor(tape, offset, target)


def write_digit24(tape, root, next_sign, target, *, clear=False):
    xor(tape, True, next_sign)
    digit_product(tape, root[-2], next_sign, root[-1], target, clear=clear)
    xor(tape, True, next_sign)


def write_digit23(tape, root, next_sign, target, *, clear=False):
    """Prepare or clear row 23's sign from row 22 and four divisor bits."""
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
    digit_product(tape, next_sign, one, zero, target, clear=clear)
    tape.undo(prepare)


def subtract_sign_extended(tape, source, prefix):
    """Subtract into a signed prefix, creating the high result bits in place."""
    sign = prefix[-1]
    frame(tape, False, prefix)
    steps, carry = forward_carries(tape, source, prefix, False)

    # With a fixed destination bit s, the encoded carry c XOR s propagates
    # by AND with a XOR s. The next output lane can hold that carry directly.
    high = [tape.alloc()]
    xor(tape, carry, high[0])
    xor(tape, sign, high[0])
    for a in source[len(prefix):-1]:
        out = tape.alloc()
        xor(tape, sign, a)
        tape.gate("AND", a, high[-1], out)
        xor(tape, sign, a)
        xor(tape, a, high[-1])
        xor(tape, True, high[-1])
        high.append(out)

    # The divisor's top bit is one, so the last output is the encoded carry.
    for a, b, c, prepared in reversed(steps):
        tape.undo(prepared)
        xor(tape, a, b)
        xor(tape, c, b)
    frame(tape, False, prefix)
    return high


def reciprocal_word(tape, root, numerator):
    shift, taper, drop = 13, 10, 2
    bottom = taper + 2
    high = [*root, True]
    divisor = [True, *high]
    width = len(divisor) + 1

    # The first subtraction fits in 40 bits; the 2**40 offset cancels modulo 2**40.
    register = [None] * (shift - bottom) + numerator
    register += subtract_sign_extended(tape, divisor, register[26 - bottom:])
    digits = {}
    for bit in range(25, bottom, -1):
        offset = bit - bottom
        sign = False if bit == 25 else register[offset + width]
        add_signed(tape, sign, divisor, register[offset:offset + width])
        digits[bit] = sign
        if bit == 24:
            write_digit24(tape, root, register[offset + width - 1], sign, clear=True)
            tape.free(sign)
        if bit == 23:
            write_digit23(tape, root, register[offset + width - 1], sign, clear=True)
            tape.free(sign)

    # The zero low lane of row 12 becomes one regardless of the sign.
    # Skip its allocation and inject its carry directly into the next bit.
    window = register[1:width]
    sign = register[width]
    frame(tape, sign, window)
    xor(tape, True, sign)
    add_under_budget(tape, high, window, sign, terminal=True)
    xor(tape, True, sign)
    frame(tape, sign, window)
    digits[bottom] = sign

    first_tail = register[width - 1]
    window = register[:width - 1]
    add_signed(tape, first_tail, high[1:], window[1:], high[0])
    digits[bottom - 1] = first_tail
    for bit in range(bottom - 2, drop - 1, -1):
        cut = max(0, taper - bit)
        window = window[-1:] + window[:-1]
        sign = window[0]
        src, carry_in = high[cut + 1], high[cut]
        target = window[cut + 2:]
        frame(tape, sign, target)
        # The omitted bit is first_tail XOR carry_in before framing.
        # The carry is carry_in if the framed first_tail is zero, else src.
        mark = len(tape.gates)
        frame(tape, sign, [first_tail])
        xor(tape, carry_in, src)
        carry = tape.alloc()
        tape.gate("AND", first_tail, src, carry)
        xor(tape, carry_in, carry)
        xor(tape, carry_in, src)
        frame(tape, sign, [first_tail])
        prepare = tape.gates[mark:]
        add_under_budget(tape, high[cut + 2:], target, carry, terminal=True)
        tape.undo(prepare)
        frame(tape, sign, target)
        digits[bit] = sign

    digits[23] = tape.alloc()
    write_digit23(tape, root, digits[22], digits[23])
    digits[24] = tape.alloc()
    write_digit24(tape, root, digits[23], digits[24])
    word = [window[-1], *(digits[bit] for bit in range(drop, 25))]
    for wire in word:
        xor(tape, True, wire)
    return allocate(tape, drop - 1) + allocate(tape, 1, True) + word


def arithmetic():
    tape = Tape(22, 50)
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
    base = (
        534984837, 1085637518, 2147411606, 4329923638, 8637738253,
        17166661475, 34377242125, 68720804473, 137451936516, 274891506023,
        549769068457, 1099494961213, 2199022824850, 4398054604763, 8796104775461,
        17592229101675, 35184379503330, 70368719981206, 140737498430488, 281474960418518,
        562949947101499, 1125899956216212, 2251799869360674, 4503599725252159, 9007199463973309,
    )
    wrap = (
        18014398496667753, 36028796991737667, 72057593799791936, 144115189340624076,
        288230380507557281, 576460763150317434, 1152921528556526673,
        1 << 61, 1 << 62, 1 << 63,
    )
    return base, wrap


def build_circuit():
    tape, word, flags = arithmetic()
    forward = tape.gates[:]
    compact_kickback(tape, word, flags, phase_angles())
    tape.gates.extend((INVERSE.get(op, op), wires) for op, wires in reversed(forward))
    return tape.circuit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build_circuit().to_file(args.output, format="kmb")


if __name__ == "__main__":
    main()
