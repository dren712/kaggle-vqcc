"""A GF(2^12) reciprocal with measurement-based cleanup of its addition chain."""
from functools import cache

from scratch_chien import WIDTH, linear_network, multiply
from scratch_key_equation import emit_erase_products, emit_product_accumulate
from scratch_polynomial import emit_linear_xor


@cache
def _frobenius_columns(steps):
    columns = tuple(1 << i for i in range(WIDTH))
    for _ in range(steps):
        columns = tuple(multiply(c, c) for c in columns)
    return columns


def emit_inverse(stream, source, target, intermediates, bridge, outcomes):
    """Compute x^-1 (zero maps to zero) with a clean target and five work words."""
    words = (source, target, *intermediates, bridge)
    wires = [q for word in words for q in word]
    if (len(intermediates) != 4 or any(len(word) != WIDTH for word in words)
            or len(set(wires)) != len(wires)
            or len(outcomes) != WIDTH or len(set(outcomes)) != WIDTH):
        raise ValueError("Inverse needs seven disjoint field words and distinct outcome bits")
    f2, f3, f5, f10 = intermediates
    chain = (
        (source, 1, source, f2),
        (f2, 1, source, f3),
        (f3, 2, f2, f5),
        (f5, 5, f5, f10),
        (f10, 1, source, target),
    )
    for lhs, power, rhs, out in chain:
        cols = _frobenius_columns(power)
        emit_linear_xor(stream, lhs, bridge, cols)
        emit_product_accumulate(stream, bridge, rhs, out)
        emit_linear_xor(stream, lhs, bridge, cols)
    for lhs, power, rhs, out in reversed(chain[:-1]):
        cols = _frobenius_columns(power)
        emit_linear_xor(stream, lhs, bridge, cols)
        emit_erase_products(stream, ((bridge, rhs),), out, outcomes)
        emit_linear_xor(stream, lhs, bridge, cols)
    for op, a, b in linear_network(_frobenius_columns(1)):
        stream.write(f"{op} q{target[a]} q{target[b]}\n".encode("ascii"))
