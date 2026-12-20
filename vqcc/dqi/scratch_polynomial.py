"""Reversible convolution at public interpolation points."""
from functools import cache

from scratch_chien import ORDER, WIDTH, alpha_power, multiply
from scratch_key_equation import (
    emit_erase_products, emit_product_accumulate, emit_product_phase, evaluate,
)


def emit_linear_xor(stream, source, target, columns):
    for q, col in zip(source, columns, strict=True):
        for i, dest in enumerate(target):
            if col >> i & 1:
                stream.write(f"CX q{q} q{dest}\n".encode("ascii"))


@cache
def _scale_columns(factor):
    return tuple(multiply(factor, 1 << i) for i in range(WIDTH))


@cache
def _interpolation_points(count):
    points = (0, *(alpha_power(i) for i in range(count - 1)))
    product = [1]
    for p in points:
        shifted = [0, *product]
        for i, c in enumerate(product):
            shifted[i] ^= multiply(p, c)
        product = shifted
    basis = []
    for p in points:
        row = [0] * count
        row[-1] = product[-1]
        for i in range(count - 2, -1, -1):
            row[i] = product[i + 1] ^ multiply(p, row[i + 1])
        denominator = evaluate(row, p)
        inverse = _power(denominator, ORDER - 1)
        basis.append(tuple(multiply(inverse, c) for c in row))
    return tuple(zip(points, basis, strict=True))


def _power(base, exponent):
    result = 1
    while exponent:
        if exponent & 1:
            result = multiply(result, base)
        base = multiply(base, base)
        exponent >>= 1
    return result


def _evaluation_xor(stream, field_words, point):
    factor = point
    for word in field_words[1:]:
        emit_linear_xor(stream, word, field_words[0], _scale_columns(factor))
        factor = multiply(factor, point)


def emit_convolution(stream, lhs, rhs, output, work, outcomes):
    """XOR the product into a disjoint output bank, restoring a clean work word."""
    size = len(lhs) + len(rhs) - 1
    if not lhs or not rhs or len(output) != size or size > ORDER + 1:
        raise ValueError("Invalid convolution lengths")
    words = (*lhs, *rhs, *output, work)
    wires = [q for word in words for q in word]
    if (any(len(word) != WIDTH for word in words) or len(wires) != len(set(wires))
            or len(outcomes) != WIDTH or len(set(outcomes)) != WIDTH):
        raise ValueError("Convolution needs disjoint field words and distinct outcome bits")
    for point, lagrange in _interpolation_points(size):
        _evaluation_xor(stream, lhs, point)
        _evaluation_xor(stream, rhs, point)
        emit_product_accumulate(stream, lhs[0], rhs[0], work)
        for dest, c in zip(output, lagrange, strict=True):
            emit_linear_xor(stream, work, dest, _scale_columns(c))
        emit_erase_products(stream, ((lhs[0], rhs[0]),), work, outcomes)
        _evaluation_xor(stream, rhs, point)
        _evaluation_xor(stream, lhs, point)


def emit_erase_convolution(stream, lhs, rhs, output, measured, masks):
    """Erase a pure product bank with phase corrections on the live inputs."""
    size = len(lhs) + len(rhs) - 1
    if not lhs or not rhs or len(output) != size or size > ORDER + 1:
        raise ValueError("Invalid convolution lengths")
    words = (*lhs, *rhs, *output)
    wires = [q for word in words for q in word]
    bits = [b for word in (*measured, masks) for b in word]
    if (any(len(word) != WIDTH for word in (*words, *measured, masks))
            or len(wires) != len(set(wires)) or len(measured) != size
            or len(bits) != len(set(bits))):
        raise ValueError("Erase needs disjoint field words and outcome registers")

    def emit(line):
        stream.write((line + "\n").encode("ascii"))

    for word, outcomes in zip(output, measured, strict=True):
        for q, b in zip(word, outcomes, strict=True):
            emit(f"HMR q{q} b{b}")
    for point, lagrange in _interpolation_points(size):
        for b in masks:
            emit(f"BIT_STORE0 b{b}")
        for outcomes, value in zip(measured, lagrange, strict=True):
            for dst, col in zip(masks, _scale_columns(value), strict=True):
                for i, b in enumerate(outcomes):
                    if col >> i & 1:
                        emit(f"BIT_INVERT b{dst} if b{b}")
        _evaluation_xor(stream, lhs, point)
        _evaluation_xor(stream, rhs, point)
        emit_product_phase(stream, lhs[0], rhs[0], masks)
        _evaluation_xor(stream, rhs, point)
        _evaluation_xor(stream, lhs, point)
    for b in bits:
        emit(f"BIT_STORE0 b{b}")
