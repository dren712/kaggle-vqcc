"""Root-value interpolation reference and reversible polynomial division."""
from scratch_chien import WIDTH, multiply
from scratch_key_equation import emit_erase_products, emit_product_accumulate


def _trim(poly):
    while poly and not poly[-1]:
        poly.pop()
    return poly


def _inverse(value):
    if not value:
        raise ZeroDivisionError("Zero field element")
    result = value
    for _ in range(WIDTH - 2):
        result = multiply(multiply(result, result), value)
    return multiply(result, result)


def _divide(top, bottom):
    inv = _inverse(bottom[-1])
    quotient = [0] * max(0, len(top) - len(bottom) + 1)
    remainder = list(top)
    for i in range(len(quotient) - 1, -1, -1):
        q = quotient[i] = multiply(remainder.pop(), inv)
        for j, b in enumerate(bottom[:-1]):
            remainder[i + j] ^= multiply(q, b)
    return _trim(quotient), _trim(remainder)


def _add_product(acc, first, second):
    out = list(acc)
    if first and second:
        out.extend([0] * max(0, len(first) + len(second) - 1 - len(out)))
        for i, a in enumerate(first):
            for j, b in enumerate(second):
                out[i + j] ^= multiply(a, b)
    return _trim(out)


def _sqrt(value):
    for _ in range(WIDTH - 1):
        value = multiply(value, value)
    return value


def _bezout(a, b):
    u, v = [1], []
    w, x = [], [1]
    while b:
        q, r = _divide(a, b)
        a, b = b, r
        u, v = v, _add_product(u, q, v)
        w, x = x, _add_product(w, q, x)
    return a, u, w


def value_polynomial(locator, evaluator):
    """Return V = evaluator / locator' mod locator, in ascending degree order."""
    if len(locator) == 1 or not evaluator:
        return ()
    a, b = (_trim([_sqrt(c) for c in locator[parity::2]]) for parity in (0, 1))
    g, u, v = _bezout(a, b)
    if len(g) != 1:
        raise ValueError("Locator is not square-free")
    inverse_derivative = [0] * max(2 * len(v) - 1, 2 * len(u))
    for i, c in enumerate(v):
        inverse_derivative[2 * i] = multiply(c, c)
    for i, c in enumerate(u):
        inverse_derivative[2 * i + 1] = multiply(c, c)
    scale = _inverse(multiply(g[0], g[0]))
    _, values = _divide(_add_product([], _trim(inverse_derivative), evaluator), locator)
    return tuple(multiply(x, scale) for x in values)


def emit_monic_division(stream, dividend, divisor_tail, *, reverse=False):
    """Overwrite dividend with remainder then quotient; the monic head is implicit.

    `divisor_tail` is ordered from the constant term to the term just below
    the leading one. For clean undo, call on the same words with reverse=True.
    """
    degree = len(divisor_tail)
    if not 0 < degree < len(dividend):
        raise ValueError("Expected a nonconstant divisor no larger than the dividend")
    words = (*dividend, *divisor_tail)
    wires = [q for word in words for q in word]
    if any(len(word) != WIDTH for word in words) or len(wires) != len(set(wires)):
        raise ValueError("Division needs disjoint field words")
    steps = [(k, j) for k in range(len(dividend) - 1, degree - 1, -1)
             for j in range(degree)]
    for k, j in reversed(steps) if reverse else steps:
        emit_product_accumulate(stream, dividend[k], divisor_tail[j], dividend[k - degree + j])


def emit_packed_division(stream, dividend, divisor, inverse_head, work, outcomes, *, reverse=False):
    """Store quotient and remainder in the dividend bank using one clean work word."""
    degree = len(divisor) - 1
    if not 0 < degree < len(dividend):
        raise ValueError("Expected a nonconstant divisor no larger than the dividend")
    words = (*dividend, *divisor, inverse_head, work)
    wires = [q for word in words for q in word]
    if (any(len(word) != WIDTH for word in words) or len(wires) != len(set(wires))
            or len(outcomes) != WIDTH or len(set(outcomes)) != WIDTH):
        raise ValueError("Packed division needs disjoint field words and outcomes")

    def rescale(word, factor, inverse):
        emit_product_accumulate(stream, word, factor, work)
        emit_erase_products(stream, ((work, inverse),), word, outcomes)
        for a, b in zip(word, work, strict=True):
            stream.write(f"SWAP q{a} q{b}\n".encode("ascii"))

    indices = range(degree, len(dividend))
    for k in indices if reverse else reversed(indices):
        quotient = dividend[k]
        if not reverse:
            rescale(quotient, inverse_head, divisor[-1])
        for j, coefficient in enumerate(divisor[:-1]):
            emit_product_accumulate(stream, quotient, coefficient, dividend[k - degree + j])
        if reverse:
            rescale(quotient, divisor[-1], inverse_head)
