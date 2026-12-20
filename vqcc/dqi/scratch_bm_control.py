"""Coherent degree update for one Berlekamp–Massey round."""
from scratch_chien import WIDTH

DEGREE_BITS = 6
ROUNDS = 70


def _xor_and(emit, controls, target, ladder, outcome):
    if len(controls) == 1:
        emit(f"CX q{controls[0]} q{target}")
        return
    temporary = ladder[:len(controls) - 2]
    pairs = tuple(zip((controls[0], *temporary), controls[1:], (*temporary, target), strict=True))
    for a, b, out in pairs:
        emit(f"CCX q{a} q{b} q{out}")
    for a, b, out in reversed(pairs[:-1]):
        emit(f"HMR q{out} b{outcome}")
        emit(f"CZ q{a} q{b} if b{outcome}")


def emit_bm_pivot(stream, round_index, degree, discrepancy, grow, nonzero, ladder, outcome,
                  *, reverse=False):
    """Track L and retain the growth decision until the old discrepancy is available.

    Forward requires grow=0; reverse takes the original discrepancy and the
    retained grow bit. The nonzero flag and ladder always enter and leave zero.
    """
    wires = [*degree, *discrepancy, grow, nonzero, *ladder]
    if (not 0 <= round_index < ROUNDS or len(degree) != DEGREE_BITS
            or len(discrepancy) != WIDTH or len(ladder) != WIDTH - 2
            or len(wires) != len(set(wires))):
        raise ValueError("Invalid BM pivot layout or round")

    def emit(line):
        stream.write((line + "\n").encode("ascii"))

    def xor_and(controls, target):
        _xor_and(emit, controls, target, ladder, outcome)

    def toggle_nonzero():
        for q in discrepancy:
            emit(f"X q{q}")
        xor_and(discrepancy, nonzero)
        for q in discrepancy:
            emit(f"X q{q}")
        emit(f"X q{nonzero}")

    def toggle_grow():
        toggle_nonzero()
        bound = round_index // 2 + 1
        for i in range(DEGREE_BITS):
            if not bound >> i & 1:
                continue
            negative = [degree[i], *(degree[j] for j in range(i + 1, DEGREE_BITS)
                                     if not bound >> j & 1)]
            for q in negative:
                emit(f"X q{q}")
            xor_and((nonzero, *degree[i:]), grow)
            for q in negative:
                emit(f"X q{q}")
        toggle_nonzero()

    def reflect_degree():
        # A controlled bit complement plus k+2 implements k+1 - L modulo 64.
        for q in degree:
            emit(f"CX q{grow} q{q}")
        for i in range(DEGREE_BITS):
            if (round_index + 2) >> i & 1:
                for j in reversed(range(i, DEGREE_BITS)):
                    xor_and((grow, *degree[i:j]), degree[j])

    if reverse:
        reflect_degree()
        toggle_grow()
    else:
        toggle_grow()
        reflect_degree()
    emit(f"BIT_STORE0 b{outcome}")
