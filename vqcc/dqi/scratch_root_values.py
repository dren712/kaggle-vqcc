"""Root-value interpolation reference and reversible polynomial division."""
from scratch_chien import WIDTH, multiply
from scratch_key_equation import derivative, emit_product_accumulate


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


def value_polynomial(locator, evaluator):
    """Return V = evaluator / locator' mod locator, in ascending degree order."""
    if len(locator) == 1:
        return ()
    a, b = list(locator), _trim(list(derivative(locator)))
    u, v = [], [1]
    while b:
        q, r = _divide(a, b)
        a, b = b, r
        u, v = v, _add_product(u, q, v)
    if len(a) != 1:
        raise ValueError("Locator is not square-free")
    scale = _inverse(a[0])
    _, values = _divide(_add_product([], u, evaluator), locator)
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
