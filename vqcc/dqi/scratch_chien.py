"""Emit the scratch decoder's linear Chien step and root-phase kernel."""
from functools import cache

WIDTH = 12
MODULUS = 0x1053
ORDER = (1 << WIDTH) - 1


def multiply(a, b):
    result = 0
    while b:
        if b & 1:
            result ^= a
        b >>= 1
        a <<= 1
        if a >> WIDTH:
            a ^= MODULUS
    return result


def alpha_power(exponent):
    exponent %= ORDER
    result, factor = 1, 2
    while exponent:
        if exponent & 1:
            result = multiply(result, factor)
        exponent >>= 1
        factor = multiply(factor, factor)
    return result


@cache
def scale_network(factor):
    """Return a CNOT/SWAP schedule for multiplying a little-endian field word."""
    if not 0 < factor <= ORDER:
        raise ValueError("Multiplication must be invertible")
    return linear_network(tuple(multiply(factor, 1 << i) for i in range(WIDTH)))


def linear_network(columns):
    """Return a CNOT/SWAP schedule for an invertible field-word linear map."""
    rows = [sum(((column >> i) & 1) << j for j, column in enumerate(columns))
            for i in range(WIDTH)]
    operations = []
    for i in range(WIDTH):
        pivot = next(j for j in range(i, WIDTH) if rows[j] >> i & 1)
        if pivot != i:
            rows[i], rows[pivot] = rows[pivot], rows[i]
            operations.append(("SWAP", i, pivot))
        for j in range(WIDTH):
            if j != i and rows[j] >> i & 1:
                rows[j] ^= rows[i]
                operations.append(("CX", i, j))
    return tuple(reversed(operations))


def _phase_if_zero(emit, evaluation, ladder, parity, outcome):
    for q in evaluation:
        emit(f"X q{q}")
    pairs = list(zip((evaluation[0], *ladder[:-1]), evaluation[1:-1], ladder, strict=True))
    for a, b, target in pairs:
        emit(f"CCX q{a} q{b} q{target}")
    emit(f"CCZ q{ladder[-1]} q{evaluation[-1]} q{parity}")
    for a, b, target in reversed(pairs):
        emit(f"HMR q{target} b{outcome}")
        emit(f"CZ q{a} q{b} if b{outcome}")
    for q in evaluation:
        emit(f"X q{q}")


def _rotate(emit, coefficients, steps):
    for i, word in enumerate(coefficients):
        for op, a, b in scale_network(alpha_power(i * steps)):
            emit(f"{op} q{word[a]} q{word[b]}")


def emit_chien_step(stream, coefficients, value, masks, evaluation, ladder, parity, outcome):
    """Phase a supplied value at the current root and advance the scaled locator.

    Coefficients, value, evaluation, ladder and parity occupy disjoint wires.
    The evaluation word, ladder and parity enter clean and are restored.
    Outcome is a disposable classical bit, disjoint from the mask bits.
    """
    if (not coefficients or len(value) != WIDTH or len(masks) != WIDTH
            or len(evaluation) != WIDTH or len(ladder) != WIDTH - 2
            or any(len(word) != WIDTH for word in coefficients)):
        raise ValueError("Invalid Chien step register widths")
    wires = [q for word in (*coefficients, value, evaluation, ladder, (parity,)) for q in word]
    if len(wires) != len(set(wires)) or outcome in masks:
        raise ValueError("Overlapping Chien step registers")

    def emit(line):
        stream.write((line + "\n").encode("ascii"))

    def add_coefficients():
        for word in coefficients:
            for source, target in zip(word, evaluation, strict=True):
                emit(f"CX q{source} q{target}")

    def add_mask_parity():
        for q, b in zip(value, masks, strict=True):
            emit(f"CX q{q} q{parity} if b{b}")

    add_coefficients()
    add_mask_parity()
    _phase_if_zero(emit, evaluation, ladder, parity, outcome)
    emit(f"BIT_STORE0 b{outcome}")
    add_mask_parity()
    add_coefficients()
    _rotate(emit, coefficients, -1)


def emit_value_phase_sweep(stream, locator, values, masks_by_site, ladder, parity, outcome):
    """Phase values(alpha^-j) at locator roots and restore both coefficient banks.

    The first site is j=0. The ladder and parity enter clean and leave clean.
    The classical outcome bit must be disjoint from all the mask bits.
    """
    if not locator or len(ladder) != WIDTH - 2:
        raise ValueError("Invalid root sweep registers")
    words = (*locator, *values)
    wires = [q for word in words for q in word] + [*ladder, parity]
    if any(len(word) != WIDTH for word in words) or len(wires) != len(set(wires)):
        raise ValueError("Root sweep needs disjoint field words and scratch")

    def emit(line):
        stream.write((line + "\n").encode("ascii"))

    def add_locator():
        for word in locator[1:]:
            for source, target in zip(word, locator[0], strict=True):
                emit(f"CX q{source} q{target}")

    def add_value_parity(masks):
        for word in values:
            for q, b in zip(word, masks, strict=True):
                emit(f"CX q{q} q{parity} if b{b}")

    steps = 0
    for masks in masks_by_site:
        if len(masks) != WIDTH or outcome in masks:
            raise ValueError("Invalid root sweep masks")
        if steps:
            _rotate(emit, locator, -1)
            _rotate(emit, values, -1)
        add_locator()
        add_value_parity(masks)
        _phase_if_zero(emit, locator[0], ladder, parity, outcome)
        add_value_parity(masks)
        add_locator()
        steps += 1
    if steps:
        emit(f"BIT_STORE0 b{outcome}")
        _rotate(emit, locator, steps - 1)
        _rotate(emit, values, steps - 1)
