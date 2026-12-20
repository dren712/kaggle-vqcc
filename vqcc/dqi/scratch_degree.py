"""Encode a polynomial's highest occupied coefficient without measuring it."""
from scratch_chien import WIDTH


def emit_degree(stream, coefficients, flags, ladder, outcome, *, reverse=False):
    """Toggle between zero flags and one-hot degree, preserving coefficients.

    Flag 0 denotes the zero polynomial; flag i+1 denotes degree i. The
    ladder must start clean. Reverse clears flags only if they still
    describe the given polynomial.
    """
    size = len(coefficients)
    wires = [q for word in coefficients for q in word] + [*flags, *ladder]
    if (not size or len(flags) != size + 1 or len(ladder) != WIDTH - 1
            or any(len(word) != WIDTH for word in coefficients) or len(wires) != len(set(wires))):
        raise ValueError("Invalid degree registers")

    def emit(line):
        stream.write((line + "\n").encode("ascii"))

    def prefix(i):
        word = coefficients[i]
        for q in word:
            emit(f"X q{q}")
        pairs = list(zip((flags[i + 1], *ladder[:-1]), word[:-1], ladder, strict=True))
        for a, b, target in pairs:
            emit(f"CCX q{a} q{b} q{target}")
        emit(f"CCX q{ladder[-1]} q{word[-1]} q{flags[i]}")
        for a, b, target in reversed(pairs):
            emit(f"HMR q{target} b{outcome}")
            emit(f"CZ q{a} q{b} if b{outcome}")
        for q in word:
            emit(f"X q{q}")

    if reverse:
        for i in range(size):
            emit(f"CX q{flags[i]} q{flags[i+1]}")
        for i in range(size):
            prefix(i)
        emit(f"X q{flags[-1]}")
    else:
        emit(f"X q{flags[-1]}")
        for i in reversed(range(size)):
            prefix(i)
        for i in reversed(range(size)):
            emit(f"CX q{flags[i]} q{flags[i+1]}")
    emit(f"BIT_STORE0 b{outcome}")


def emit_route_leading_word(stream, coefficients, flags, *, reverse=False):
    """Swap the leading nonzero coefficient with the last word using held flags."""
    size = len(coefficients)
    wires = [q for word in coefficients for q in word] + list(flags)
    if (not size or len(flags) != size + 1 or any(len(word) != WIDTH for word in coefficients)
            or len(wires) != len(set(wires))):
        raise ValueError("Invalid degree registers")
    indices = range(size - 1)
    for i in reversed(indices) if reverse else indices:
        for a, b in zip(coefficients[i], coefficients[-1], strict=True):
            for gate in (f"CX q{a} q{b}", f"CCX q{flags[i+1]} q{b} q{a}", f"CX q{a} q{b}"):
                stream.write((gate + "\n").encode("ascii"))
