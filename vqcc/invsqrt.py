"""Emit an inverse-square-root phase circuit from a piecewise quadratic."""

import argparse
from decimal import Decimal, localcontext
from fractions import Fraction
from math import isqrt
from pathlib import Path

import kickmix as km

WIDTH = 22
EXPONENT_BITS = 4
MAX_EXPONENT = 10
ADDRESS_BITS = 8
FRACTION_BITS = 28
CARRY_BLOCK = 7


def coefficients(address_bits, fraction_bits):
    """Compute slopes at Chebyshev nodes and fit the intercepts after truncation."""
    count = 1 << address_bits
    intercepts, slopes, quadratics = columns = [[0] * (count // 4) for _ in range(3)]
    with localcontext() as ctx:
        ctx.prec = 60
        step = Decimal(4) / count
        t = Decimal(3).sqrt() / 2
        scale = 1 << fraction_bits
        for i in range(count // 4, count):
            center = (Decimal(i) + Decimal("0.5")) * step
            left = 1 / (center - t * step / 2).sqrt()
            middle = 1 / center.sqrt()
            right = 1 / (center + t * step / 2).sqrt()
            linear = (right - left) / (2 * t)
            quadratic = (left + right - 2 * middle) / (2 * t * t)
            # Translate from s in [-1, 1] to u = (s + 1)/2 in [0, 1].
            slopes.append(round((-2 * linear + 4 * quadratic) * scale))
            quadratics.append(round(4 * quadratic * scale))

    residual_bits = WIDTH - address_bits
    reference_bits = 56
    quantum = 1 << (reference_bits - fraction_bits)
    numerator = 1 << (2 * reference_bits + 2 * MAX_EXPONENT)

    def truncated_product(c, residual):
        result = 0
        while residual:
            i = residual.bit_length() - 1
            result += c >> (residual_bits - i)
            residual ^= 1 << i
        return result

    for i in range(count // 4, count):
        start = i << residual_bits
        lower, upper = None, None
        for r in range(1 << residual_bits):
            slope = slopes[i] - truncated_product(quadratics[i], r)
            intercept = isqrt(numerator // (start + r)) + quantum * truncated_product(slope, r)
            lower = intercept if lower is None else min(lower, intercept)
            upper = intercept if upper is None else max(upper, intercept)
        intercepts.append(round(Fraction(lower + upper, 2 * quantum)))
    return columns


def normalize(builder, x, exponent, *, inverse=False):
    """Use four reversible radix-4 barrel shifts to normalize x."""
    shifts = reversed(range(EXPONENT_BITS)) if not inverse else range(EXPONENT_BITS)
    for i in shifts:
        distance = 2 << i
        high = x[-distance:]
        flag = exponent[i]
        if inverse:
            builder.right_rotate(x, distance, control=flag)
        builder.x(high)
        builder.multi_controlled_x(high, flag)
        builder.x(high)
        if not inverse:
            builder.left_rotate(x, distance, control=flag)


def carry_gate(builder, a, b, cin, cout, *, erase):
    """XOR majority into a clean carry, or erase it by X-basis measurement."""
    operation = builder.del_and if erase else builder.init_and
    if a is None:
        operation(b, cin, cout)
    elif cin is None:
        operation(a, b, cout)
    else:
        # maj(a, b, c) = c XOR ((a XOR c) AND (b XOR c)).
        builder.cx(cin, a)
        builder.cx(cin, b)
        if erase:
            builder.cx(cin, cout)
        operation(a, b, cout)
        if not erase:
            builder.cx(cin, cout)
        builder.cx(cin, b)
        builder.cx(cin, a)


def controlled_add(builder, source, target, control, block_size):
    """Defer the control to the sum bits and retain only block-boundary carries."""
    size = len(target)
    starts = range(0, size, block_size)
    boundaries = builder.alloc_qubits(len(starts) - 1)

    def operand(i):
        return source[i] if i < len(source) else None

    def carry(i, cin, cout, *, erase=False):
        carry_gate(builder, operand(i), target[i], cin, cout, erase=erase)

    for block, start in enumerate(starts[:-1]):
        cin = boundaries[block - 1] if block else None
        temporary = builder.alloc_qubits(block_size - 1)
        carries = [cin, *temporary]
        for j, cout in enumerate(temporary):
            carry(start + j, carries[j], cout)
        carry(start + block_size - 1, carries[-1], boundaries[block])
        for j in reversed(range(len(temporary))):
            carry(start + j, carries[j], temporary[j], erase=True)
        builder.free(temporary)

    for block in reversed(range(len(starts))):
        start = starts[block]
        width = min(size - start, block_size)
        cin = boundaries[block - 1] if block else None
        temporary = builder.alloc_qubits(width - 1)
        carries = [cin, *temporary]
        for j, cout in enumerate(temporary):
            carry(start + j, carries[j], cout)
        if block < len(boundaries):
            carry(start + width - 1, carries[-1], boundaries[block], erase=True)
        for j in reversed(range(width)):
            i, a, cin = start + j, operand(start + j), carries[j]
            if cin is None:
                builder.ccx(control, a, target[i])
            elif a is None:
                builder.ccx(control, cin, target[i])
            else:
                builder.cx(a, cin)
                builder.ccx(control, cin, target[i])
                builder.cx(a, cin)
            if j:
                carry(i - 1, carries[j - 1], cin, erase=True)
        builder.free(temporary)
    builder.free(boundaries)


def multiply_accumulate(builder, coefficient, residual, target, *, subtract, block_size):
    """Add or subtract the product, truncating each shifted row at bit zero."""
    if subtract:
        builder.x(target)
    for i, bit in enumerate(residual):
        source = coefficient[len(residual) - i:]
        if len(source):
            controlled_add(builder, source, target, bit, block_size)
    if subtract:
        builder.x(target)


def phase(builder, word, exponent, fraction_bits):
    """Phase by word * 2**(exponent - MAX_EXPONENT - fraction_bits)."""
    for i, flag in enumerate(exponent):
        builder.left_rotate(word, 1 << i, control=flag)
    unit = Fraction(2) ** (1 - MAX_EXPONENT - fraction_bits)
    for i, bit in enumerate(word):
        builder.z_pow(bit, unit * (1 << i))

    # A cyclic shift puts overflow in bits 0 through k-1. Pay the missing
    # high-order phase on those bits, without reserving ten padding qubits.
    threshold, overflow = builder.alloc_qubits(2)
    for i in range(MAX_EXPONENT):
        builder.flip_if_greater_than(exponent, i, target=threshold)
        builder.init_and(threshold, word[i], overflow)
        builder.z_pow(overflow, unit * ((1 << len(word)) - 1) * (1 << i))
        builder.del_and(threshold, word[i], overflow)
        builder.flip_if_greater_than(exponent, i, target=threshold)
    builder.free(km.array([threshold, overflow]))
    for i in reversed(range(len(exponent))):
        builder.right_rotate(word, 1 << i, control=exponent[i])


def build_circuit(*, address_bits=ADDRESS_BITS, fraction_bits=FRACTION_BITS, block_size=CARRY_BLOCK):
    intercept_data, slope_data, quadratic_data = coefficients(address_bits, fraction_bits)
    builder = km.CircuitBuilder()
    x = builder.create_quantum_register(WIDTH, name="x")
    exponent = builder.alloc_qubits(EXPONENT_BITS)
    normalize(builder, x, exponent)
    address = x[-address_bits:]
    residual = x[:-address_bits]

    slope = builder.alloc_qubits(max(slope_data).bit_length())
    builder.init_lookup(table=slope_data, address=address, target=slope)

    def adjust_slope(*, subtract):
        quadratic = builder.alloc_qubits(max(quadratic_data).bit_length())
        builder.init_lookup(table=quadratic_data, address=address, target=quadratic)
        multiply_accumulate(builder, quadratic, residual, slope, subtract=subtract, block_size=block_size)
        builder.del_lookup(table=quadratic_data, address=address, target=quadratic)
        builder.free(quadratic)

    adjust_slope(subtract=True)
    word = builder.alloc_qubits(max(intercept_data).bit_length())
    builder.init_lookup(table=intercept_data, address=address, target=word)
    multiply_accumulate(builder, slope, residual, word, subtract=True, block_size=block_size)
    phase(builder, word, exponent, fraction_bits)
    multiply_accumulate(builder, slope, residual, word, subtract=False, block_size=block_size)
    builder.del_lookup(table=intercept_data, address=address, target=word)
    builder.free(word)
    adjust_slope(subtract=False)
    builder.del_lookup(table=slope_data, address=address, target=slope)
    builder.free(slope)
    normalize(builder, x, exponent, inverse=True)
    builder.free(exponent)
    return builder.finish_circuit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build_circuit().to_file(args.output, format="kmb")


if __name__ == "__main__":
    main()
