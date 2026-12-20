"""Emit a non-restoring inverse-square-root phase circuit."""

import argparse
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import kickmix as km


INVERSE = {"AND": "DROP", "DROP": "AND"}


class Tape:
    def __init__(self, width, budget=36):
        self.width = width
        self.budget = budget
        self.wires = width
        self.available = []
        self.gates = []

    def alloc(self):
        if self.available:
            return self.available.pop()
        wire = self.wires
        self.wires += 1
        return wire

    def free(self, wire):
        self.available.append(wire)

    def gate(self, op, *wires):
        self.gates.append((op, wires))

    def undo(self, gates):
        for op, wires in reversed(gates):
            self.gate(INVERSE.get(op, op), *wires)
            if op == "AND":
                self.free(wires[-1])

    def circuit(self, *, uncompute=False):
        gates = self.gates
        if uncompute:
            gates = gates + [(INVERSE.get(op, op), wires) for op, wires in reversed(gates)]
        lines = [f"APPEND_TO_REGISTER q{i} r0" for i in range(self.width)]
        lines.append('REGISTER r0 "x"')
        record = 0
        for op, wires in gates:
            if op == "ZP":
                target, units = wires
                units %= 1 << 64
                whole, remainder = divmod(units * 5**63, 10**63)
                lines.append(f"Z_POW q{target} {whole}.{remainder:063d}")
                continue
            args = " ".join(f"q{i}" for i in wires)
            if op == "DROP":
                a, b, target = wires
                lines.extend((f"HMR q{target} b{record}", f"CZ q{a} q{b} if b{record}"))
                record += 1
            else:
                lines.append(f"{'CCX' if op == 'AND' else op} {args}")
        return km.Circuit("\n".join(lines) + "\n")


def xor(tape, bit, target):
    if type(bit) is int:
        tape.gate("CX", bit, target)
    elif bit:
        tape.gate("X", target)


def majority(tape, a, b, carry, *, in_place=False):
    if type(a) is not int and type(carry) is not int:
        return a if a == carry else b
    if in_place and type(a) is int and type(carry) is int:
        xor(tape, a, b)
        xor(tape, a, carry)
        tape.gate("CCX", b, carry, a)
        return a
    out = tape.alloc()
    if type(a) is not int or type(carry) is not int:
        wire, constant = (carry, a) if type(a) is not int else (a, carry)
        tape.gate("AND", wire, b, out)
        if constant:
            xor(tape, wire, out)
            xor(tape, b, out)
    else:
        xor(tape, carry, a)
        xor(tape, carry, b)
        tape.gate("AND", a, b, out)
        xor(tape, carry, out)
        xor(tape, carry, b)
        xor(tape, carry, a)
    return out


def xor_majority(tape, a, b, carry, target):
    if type(a) is not int and type(carry) is not int:
        xor(tape, a if a == carry else b, target)
    elif type(a) is not int or type(carry) is not int:
        wire, constant = (carry, a) if type(a) is not int else (a, carry)
        tape.gate("CCX", wire, b, target)
        if constant:
            xor(tape, wire, target)
            xor(tape, b, target)
    else:
        xor(tape, carry, a)
        xor(tape, carry, b)
        tape.gate("CCX", a, b, target)
        xor(tape, carry, a)
        xor(tape, carry, b)
        xor(tape, carry, target)


def add(tape, src, dst, carry=False, *, terminal=False):
    """Add modulo the destination width, measuring carries after their last use."""
    pairs = list(zip([*src, *([False] * len(dst))], dst))
    tail = pairs[-2:] if terminal and len(pairs) >= 2 else []
    if tail:
        pairs = pairs[:-2]
    sums = []
    carries = len(pairs) if tail else len(pairs) - 1
    reserved = sum(type(a) is not int for a, _ in pairs[:carries])
    for i, (a, b) in enumerate(pairs):
        mark = len(tape.gates)
        slots = tape.budget - tape.wires + len(tape.available)
        next_carry = (
            majority(tape, a, b, carry, in_place=slots <= reserved)
            if i < carries else False
        )
        reserved -= type(a) is not int
        sums.append((a, b, carry, tape.gates[mark:]))
        carry = next_carry
    if tail:
        (a, b), (hi, top) = tail
        xor(tape, hi, top)
        xor_majority(tape, a, b, carry, top)
        xor(tape, a, b)
        xor(tape, carry, b)
    for a, b, carry, computed in reversed(sums):
        tape.undo(computed)
        xor(tape, a, b)
        xor(tape, carry, b)


def frame(tape, sign, dst):
    for q in dst:
        xor(tape, sign, q)
        xor(tape, True, q)


def forward_carries(tape, src, dst, carry):
    steps = []
    for a, b in zip(src, dst):
        mark = len(tape.gates)
        next_carry = majority(tape, a, b, carry)
        steps.append((a, b, carry, tape.gates[mark:]))
        carry = next_carry
    return steps, carry


def add_segmented(tape, src, dst, carry, sizes):
    boundaries = []
    start = 0
    for size in sizes:
        end = start + size
        x, y = src[start:end], dst[start:end]
        start = end
        if end == len(dst):
            add(tape, x, y, carry)
            break
        steps, out = forward_carries(tape, x, y, carry)
        if not steps[-1][-1]:
            alias = out
            out = tape.alloc()
            xor(tape, alias, out)
        for i, (a, b, c, prep) in enumerate(reversed(steps)):
            if i:
                tape.undo(prep)
            xor(tape, a, b)
            xor(tape, c, b)
        boundaries.append((x, y, carry, out))
        carry = out

    for x, y, carry, out in reversed(boundaries):
        # The carry-out of x + NOT(sum) + carry-in equals the saved carry-out.
        frame(tape, False, y)
        steps, recomputed = forward_carries(tape, x, y, carry)
        xor(tape, recomputed, out)
        for _, _, _, prep in reversed(steps):
            tape.undo(prep)
        frame(tape, False, y)
        tape.free(out)


def arithmetic_cost(tape, limit):
    cost = sum(2 if op == "CCX" else int(op in ("AND", "DROP")) for op, _ in tape.gates)
    return max(0, tape.wires - limit), cost, len(tape.gates)


def trial_tape(tape):
    trial = Tape(tape.wires, tape.budget)
    trial.available = tape.available.copy()
    return trial


def accept_trial(tape, trial):
    tape.wires, tape.available = trial.wires, trial.available
    tape.gates.extend(trial.gates)


def add_under_budget(tape, src, dst, carry=False, *, terminal=False):
    limit = max(tape.wires, tape.budget)
    best = trial_tape(tape)
    add(best, src, dst, carry)
    if best.wires > limit:
        src = [*src, *([False] * max(0, len(dst) - len(src)))]
        for size in range(2, len(dst)):
            for first in range(1, size + 1):
                count, extra = divmod(len(dst) - first, size)
                sizes = [first, *([size] * count)]
                if extra:
                    sizes.append(extra)
                trial = trial_tape(tape)
                add_segmented(trial, src, dst, carry, sizes)
                if arithmetic_cost(trial, limit) < arithmetic_cost(best, limit):
                    best = trial
    if terminal:
        trial = trial_tape(tape)
        add(trial, src, dst, carry, terminal=True)
        def key(candidate):
            return (*arithmetic_cost(candidate, limit)[:2], candidate.wires)
        if key(trial) < key(best):
            best = trial
    accept_trial(tape, best)


def normalization_swaps(length):
    """Generate a low-bit-first butterfly, pruning swaps between known zeros."""
    occupied = [set(range(length - k)) for k in range(length)]
    for bit in range((length - 1).bit_length()):
        distance = 1 << bit
        for i in range(length - distance):
            if i & distance:
                continue
            j = i + distance
            select = [(bool(k & distance) ^ (i % distance < k % distance)) for k in range(length)]
            if not any(s and (i in live or j in live) for s, live in zip(select, occupied)):
                continue
            for s, live in zip(select, occupied):
                if s and ((i in live) != (j in live)):
                    live.symmetric_difference_update((i, j))
            yield i, j, [k for k, s in enumerate(select) if s != (select[k - 1] if k else False)]


def normalize(tape, x):
    """Map a nonzero 22-bit word to x*4**k, recording k in four clean qubits."""
    pairs = list(zip(x[-1:1:-2], x[-2:1:-2]))
    prefixes = [True]
    for a, b in pairs:
        flag = tape.alloc()
        xor(tape, True, a)
        xor(tape, True, b)
        if len(prefixes) == 1:
            tape.gate("AND", a, b, flag)
        else:
            both = tape.alloc()
            tape.gate("AND", a, b, both)
            tape.gate("AND", prefixes[-1], both, flag)
            tape.gate("DROP", a, b, both)
            tape.free(both)
        xor(tape, True, a)
        xor(tape, True, b)
        prefixes.append(flag)
    selector = tape.alloc()
    for i, j, terms in normalization_swaps(len(pairs) + 1):
        for k in terms:
            xor(tape, prefixes[k], selector)
        for parity in (0, 1):
            tape.gate("CSWAP", selector, x[2 * i + parity], x[2 * j + parity])
        for k in terms:
            xor(tape, prefixes[k], selector)
    tape.free(selector)
    flags = [tape.alloc() for _ in range(4)]
    for i, wire in enumerate(flags):
        for k in range(1 << i, len(prefixes), 1 << i):
            xor(tape, prefixes[k], wire)
    clear_normalization_prefixes(tape, prefixes[1:], flags)
    return flags


def clear_normalization_prefixes(tape, prefixes, flags):
    p1, p2, p3, p4, p5, p6, p7, p8, p9, p10 = prefixes
    a, b, c, d = flags
    for q in (p2, a):
        xor(tape, q, p1)
    tape.gate("DROP", p2, a, p1)
    tape.free(p1)
    for q in (p4, b, p6, d, p10):
        xor(tape, q, p2)
    tape.free(p2)
    ab, either = tape.alloc(), tape.alloc()
    tape.gate("AND", a, b, ab)
    for q in (a, b, ab):
        xor(tape, q, either)
    for q in (p4, ab, p7, d):
        xor(tape, q, p3)
    for q in (c, d):
        xor(tape, q, p4)
    for target, control in ((p5, either), (p6, b), (p7, ab)):
        xor(tape, d, target)
        tape.gate("DROP", c, control, target)
    xor(tape, d, p8)
    tape.gate("DROP", d, either, p9)
    tape.gate("DROP", d, b, p10)
    for q in (a, b, ab):
        xor(tape, q, either)
    tape.gate("DROP", a, b, ab)
    for q in (*prefixes[2:], either, ab):
        tape.free(q)


def centered_root(tape, x, digits=9):
    """Return the signed delta and free bits of the odd divisor d.

    At width 22 and nine digits, n = 16*d*d + delta. The original x wires
    hold both results; no copy of the normalized input is retained.
    """
    size = len(x)
    xor(tape, x[-2], x[-1])
    xor(tape, True, x[-1])
    xor(tape, True, x[-2])
    for step in range(1, digits):
        low = size - 2 - 2 * step
        high = size - step + 1
        dst = x[low:high]
        if step == 1:
            frame(tape, False, dst)
            add(tape, [True, False, True], dst)
            frame(tape, False, dst)
            continue
        sign = x[high]
        older = x[high + 1:]
        copy = tape.alloc()
        xor(tape, sign, copy)
        frame(tape, sign, dst)
        for q in [sign, *older]:
            xor(tape, True, q)
        add(tape, [True, copy, sign, *older, True], dst)
        for q in [sign, *older]:
            xor(tape, True, q)
        frame(tape, sign, dst)
        xor(tape, sign, copy)
        tape.free(copy)
    split = size - digits + 2
    for q in x[split:]:
        xor(tape, True, q)
    return x[:split], x[split:]


def add_signed(tape, sign, src, dst, carry=False):
    """Add for a negative remainder, otherwise subtract."""
    frame(tape, sign, dst)
    add(tape, src, dst, carry)
    frame(tape, sign, dst)


def corrective_division(tape, register, root, schedule):
    """Overwrite the remainder's sign wires with the non-restoring quotient."""
    high_divisor = [*root, True]
    divisor = [True, *high_divisor]
    width = len(divisor) + 1
    digits = []
    for i in reversed(range(len(register) - width)):
        sign = register[i + width]
        add_signed(tape, sign, divisor, register[i:i + width])
        digits.append(sign)

    sign = register[width - 1]
    window = register[:width - 1]
    frame(tape, sign, window)
    xor(tape, True, sign)
    add(tape, high_divisor, window, sign)
    xor(tape, True, sign)
    frame(tape, sign, window)
    first_tail = sign
    digits.append(sign)
    for cut in schedule[1:]:
        window = window[-1:] + window[:-1]
        sign = window[0]
        add_signed(tape, sign, high_divisor[cut + 1:], window[cut + 1:], high_divisor[cut])
        xor(tape, root[0], sign)
        digits.append(sign)
    for sign in digits[len(register) - width + 1:]:
        xor(tape, root[0], sign)
    digits.append(window[-1])
    return digits, window, first_tail


def first_division(tape, delta, root):
    register = [tape.alloc() for _ in range(5)] + delta + [tape.alloc()]
    xor(tape, delta[-1], register[-1])
    first, window, first_tail = corrective_division(tape, register, root, (0, 0, 1, 2, 3, 4, 5, 6))
    return first, window[-2], first_tail


def reciprocal_coordinates(tape, x, *, clear_remainder=False):
    """Return exponent, centered divisor, and signed second-division digits."""
    flags = normalize(tape, x)
    delta, root = centered_root(tape, x)
    first, spare, first_tail = first_division(tape, delta, root)
    # This remainder bit equals the complement of the first tail sign.
    # Unloading its sign leaves the required constant-one LSB.
    xor(tape, first_tail, spare)
    register = [spare, *reversed(first[1:]), first[0]]
    for q in register[1:-1]:
        xor(tape, True, q)
    second, window, first_tail = corrective_division(tape, register, root, (0, 0, 2, 3, 4, 5, 6, 7))
    if clear_remainder:
        # A linear relation in the truncated tail leaves one zero lane for the correction.
        spare = window[-2]
        xor(tape, first_tail, spare)
        xor(tape, root[1], spare)
        xor(tape, True, spare)
        tape.free(spare)
    return flags, root, second


def correction_coefficients(digits, fraction_bits):
    """Expand 3*z**2/2**28 - z**3/2**53 in the parity basis of signed digits."""
    square_sum = sum(1 << (2 * j) for j in digits)
    scale = 1 << fraction_bits
    terms = {(): Fraction(3 * square_sum, 1 << 28)}
    for j in digits:
        terms[j,] = Fraction(-(1 << j) * (3 * square_sum - 2 * (1 << (2 * j))), 1 << 53)
    for a, b in combinations(digits, 2):
        terms[a, b] = Fraction(6 << (a + b), 1 << 28)
    for a, b, c in combinations(digits, 3):
        terms[a, b, c] = Fraction(-6 << (a + b + c), 1 << 53)
    out = {(): round(scale * sum(terms.values()))}
    out.update({key: round(-2 * scale * value) for key, value in terms.items() if key})
    return out


def insert_parity(pivots, v):
    while v:
        pivot = v.bit_length() - 1
        if pivot not in pivots:
            pivots[pivot] = v
            return True
        v ^= pivots[pivot]
    return False


def parity_basis(vectors, size):
    """Extend independent parity vectors to a basis; return its CNOT circuit."""
    pivots = {}
    rows = list(vectors)
    for v in rows:
        insert_parity(pivots, v)
    rows.extend(1 << i for i in range(size) if insert_parity(pivots, 1 << i))
    gates = []
    for i in range(size):
        if not rows[i] & (1 << i):
            j = next(j for j in range(i + 1, size) if rows[j] & (1 << i))
            rows[i], rows[j] = rows[j], rows[i]
            gates.append(("SWAP", j, i))
        for j in range(size):
            if j != i and rows[j] & (1 << i):
                rows[j] ^= rows[i]
                gates.append(("CX", i, j))
    return gates[::-1]


def signed_bits(value, width):
    """Use a nonadjacent signed-digit representation modulo 2**width."""
    for bit in range(width):
        if value & 1:
            digit = 2 - value % 4
            yield bit, digit
            value -= digit
        value //= 2


def pack_parity_terms(terms, indices, width, mode, order):
    digits = []
    subtract = mode == "subtract"
    constant = terms.get((), 0)
    if subtract:
        constant = -constant
    for key, coefficient in sorted(terms.items()):
        if not key or not coefficient:
            continue
        mask = sum(1 << indices[j] for j in key)
        for bit, digit in signed_bits(-coefficient if subtract else coefficient, width):
            negative = digit < 0
            split = mode == "split"
            digits.append((bit, mask, negative and not split, negative and split))
            if negative and not split:
                constant -= 1 << bit
    if mode == "split":
        digits.extend((bit, 0, False, digit < 0) for bit, digit in signed_bits(constant, width))
    else:
        digits.extend((bit, 0, False, False) for bit in range(width) if constant & (1 << bit))
    rows = {False: [], True: []}
    for bit, mask, flip, negative in sorted(digits, key=order):
        for row, pivots in rows[negative]:
            if bit not in row and (not mask or insert_parity(pivots, mask)):
                row[bit] = (mask, flip)
                break
        else:
            rows[negative].append(({bit: (mask, flip)}, {mask.bit_length() - 1: mask} if mask else {}))
    return [(row, subtract or negative) for negative, group in rows.items() for row, _ in group]


def emit_parity_rows(tape, dst, wires, rows):
    for row, subtract in rows:
        parities = [mask for mask, _ in row.values() if mask]
        to_wire = dict(zip(parities, wires))
        start = len(tape.gates)
        for op, a, b in parity_basis(parities, len(wires)):
            tape.gate(op, wires[a], wires[b])
        for mask, flip in row.values():
            if flip:
                xor(tape, True, to_wire[mask])
        basis_change = tape.gates[start:]
        low = min(row)
        word = [to_wire.get(row[i][0], True) if i in row else False for i in range(low, len(dst))]
        if subtract:
            frame(tape, False, dst[low:])
        add_under_budget(tape, word, dst[low:])
        if subtract:
            frame(tape, False, dst[low:])
        tape.gates.extend(reversed(basis_change))


def add_parity_terms(tape, dst, sources, terms):
    """Choose a low-cost packing of independent parities under the lane budget."""
    indices = {j: i for i, j in enumerate(sources)}
    wires = list(sources.values())
    orders = (
        lambda t: t[:3],
        lambda t: (t[0], -t[1]),
        lambda t: (t[0], -t[1].bit_count(), t[1]),
        lambda t: (-t[0], t[1]),
        lambda t: (-t[0], -t[1]),
        lambda t: (t[1].bit_count(), t[0], t[1]),
        lambda t: (-t[1].bit_count(), t[0], t[1]),
    )
    candidates = []
    for mode in ("add", "subtract", "split"):
        for order in orders:
            trial = trial_tape(tape)
            rows = pack_parity_terms(terms, indices, len(dst), mode, order)
            emit_parity_rows(trial, dst, wires, rows)
            candidates.append((arithmetic_cost(trial, max(tape.wires, tape.budget)), trial))
    _, best = min(candidates, key=lambda candidate: candidate[0])
    accept_trial(tape, best)


def higher_order(tape, digits, fraction_bits=2):
    """Fold the binomial correction into the shrinking signed-digit remainder."""
    word = digits[::-1]
    guard = tape.alloc()
    xor(tape, True, word[-1])
    xor(tape, word[-1], guard)
    frac = [tape.alloc() for _ in range(fraction_bits)]
    positions = [*frac, *word, guard]
    previous = {}
    for i in reversed(range(len(word) - 1)):
        low, high, sign = positions[i + fraction_bits:i + fraction_bits + 3]
        xor(tape, sign, high)
        xor(tape, low, high)
        xor(tape, True, high)
        xor(tape, True, low)
        current = correction_coefficients(range(len(word) - 2, i - 1, -1), fraction_bits)
        # The phase fit absorbs the error from dropping single-unit parity coefficients.
        current = {key: value for key, value in current.items() if not key or abs(value) > 1}
        diff = {k: current.get(k, 0) - previous.get(k, 0) for k in current.keys() | previous.keys()}
        sources = {j: positions[j + fraction_bits + 2] for j in range(i, len(word) - 1)}
        add_parity_terms(tape, positions[:i + fraction_bits + 2], sources, diff)
        previous = current
    low, sign = positions[fraction_bits:fraction_bits + 2]
    top = positions[fraction_bits + 2:]
    for bit in top:
        xor(tape, True, bit)
    xor(tape, True, sign)
    add_under_budget(tape, [], top, sign)
    xor(tape, True, sign)
    xor(tape, True, top[-1])
    return [*frac, low, *top]


def main_division(tape, word, root, tail=4):
    """Divide the corrected numerator by the centered odd divisor."""
    shift = 8 - (len(word) - 20)
    ext = [tape.alloc() for _ in range(7)]
    for wire in ext:
        xor(tape, word[-1], wire)
    register = [*word, *ext]
    high_divisor = [*root, True]
    divisor = [True, *high_divisor]
    width = len(divisor) + 1
    signs = {}
    # The first subtraction leaves a nonnegative remainder throughout the input domain.
    add_signed(tape, False, divisor, register[26 - shift:])
    for bit in range(25, shift - 1, -1):
        i = bit - shift
        sign = False if bit == 25 else register[i + width]
        add_signed(tape, sign, divisor, register[i:i + width])
        signs[bit] = sign
        if bit == 24:
            toggle_main_digit(tape, root, register[i + width - 1], sign)
            tape.free(sign)
    window = register[:width - 1]
    sign = register[width - 1]
    frame(tape, sign, window)
    xor(tape, True, sign)
    add(tape, high_divisor, window, sign)
    xor(tape, True, sign)
    frame(tape, sign, window)
    signs[shift - 1] = sign
    for bit in range(shift - 2, -1, -1):
        cut = max(0, tail - bit)
        window = window[-1:] + window[:-1]
        sign = window[0]
        add_signed(tape, sign, high_divisor[cut + 1:], window[cut + 1:], high_divisor[cut])
        xor(tape, root[0], sign)
        signs[bit] = sign
    for bit in range(shift - 1):
        xor(tape, root[0], signs[bit])
    signs[24] = tape.alloc()
    toggle_main_digit(tape, root, signs[23], signs[24])
    digits = [window[-1], *(signs[i] for i in range(25))]
    for wire in digits:
        xor(tape, True, wire)
    return digits


def toggle_main_digit(tape, root, next_sign, target):
    xor(tape, root[-1], target)
    xor(tape, True, next_sign)
    tape.gate("CCX", root[-2], next_sign, target)
    xor(tape, True, next_sign)


def phase_route(helpers, *, compact=False):
    """Schedule the five-reflection ring described by the public family-C generator."""
    size = 25 if compact else 27
    centres = (2, 6, 2, 0, size - 1)
    order = [x for i in range(size // 2) for x in (i, size - 1 - i)] + [size // 2]
    slot = {x: (4 - x) % size for x in range(size)}
    visit = {x: i for i, x in enumerate(order)}
    windows = {}
    for stage, centre in enumerate(centres):
        for x in range(size):
            y = (centre - x) % size
            if x >= y:
                continue
            cone = {x, y}
            for later in centres[stage + 1:]:
                cone |= {(later - wire) % size for wire in cone}
            times = [visit[wire] for wire in cone]
            windows[stage, x, y] = min(times), max(times)
    product_slots = (0, 2, 4, 6)
    recycle = compact and helpers < 3
    if compact:
        scratch = (2 if recycle else 3, 2, 2 if recycle else 3, 1,
                   2 if recycle else 3, 2, 2 if recycle else 3, 1, 2)
        remaining = [helpers - (scratch[slot[x]] if slot[x] < len(scratch) else 0)
                     for x in order]
    else:
        remaining = [helpers - 1 - (2 if slot[x] in (*product_slots, 5, 8)
                                    else int(slot[x] < 10))
                     for x in order]
    held = set()
    for key, (start, end) in sorted(
        windows.items(), key=lambda item: (item[1][1], -item[1][0] if compact else item[1][0])
    ):
        if min(remaining[start:end + 1]) > 0:
            held.add(key)
            for t in range(start, end + 1):
                remaining[t] -= 1
    return order, slot, windows, held


def phase_angles():
    base = [0, *(1 << (27 + i) for i in range(1, 27))]
    wrap = [(1 << (54 + i)) - (base[i] if i < 7 else 0) for i in range(10)]
    # Minimax offsets in 2**-64 turns for the sparsified two-fraction-bit correction.
    base_offsets = (
        0, 1639894, 24585710, 4274595, 1816818, -3655672, -2787197,
        19862572, 26478534, -1091078, 13858950, 19846496, 3366393, -11329331,
        15521175, -19728477, 39202565, 18282239, 12011664, 14391824, -10393357,
        -8561257, -1673938, -14460730, -29268165, -25860064, 70042299,
    )
    wrap_offsets = (
        -52384883, 324523376, 761300205, 1684583117,
        0, -2147483648, -2147483648, 0, 0, 0,
    )
    return [a + b for a, b in zip(base, base_offsets)], [a + b for a, b in zip(wrap, wrap_offsets)]


def kickback(tape, word, flags, angles):
    top = tape.alloc()
    xor(tape, True, top)
    word = [*word, top]
    ring = [word[-i % len(word)] for i in range(len(word))]
    order, slots, windows, held = phase_route(tape.budget - tape.wires + len(tape.available))
    base, wrap = angles
    a, b, c, d = flags
    controls = ((c, d, True), (c, True), (b, d), (a, b), (a,))
    p = tape.alloc()
    product_into(tape, (b,), (c, d), p, "AND")
    live = {}
    for t, x in enumerate(order):
        for key, (start, _) in windows.items():
            if start == t:
                live[key] = phase_swap(tape, ring, controls, key, tape.alloc() if key in held else None)
        j = slots[x]
        if base[j]:
            tape.gate("ZP", ring[x], base[j])
        if j < len(wrap):
            wrap_phase(tape, ring[x], (a, b, c, d, p), j, wrap[j])
        for key, (_, end) in reversed(windows.items()):
            if end == t:
                phase_swap(tape, ring, controls, key, live.pop(key), close=True)
    product_into(tape, (b,), (c, d), p, "DROP")
    tape.free(p)
    xor(tape, True, top)
    tape.free(top)


def compact_kickback(tape, word, flags, angles):
    """Route the 24 variable quotient bits and one fixed high bit in place."""
    zero, one, *word = word
    tape.free(zero)
    word.append(one)
    ring = [word[-i % len(word)] for i in range(len(word))]
    helpers = tape.budget - tape.wires + len(tape.available)
    order, slots, windows, held = phase_route(helpers, compact=True)
    base, wrap = angles
    a, b, c, d = flags
    controls = ((c, d, True), (c, True), (b, d), (a, b), (a,))
    live = {}
    for t, x in enumerate(order):
        for key, (start, _) in windows.items():
            if start == t:
                live[key] = phase_swap(tape, ring, controls, key, tape.alloc() if key in held else None)
        j = slots[x]
        tape.gate("ZP", ring[x], base[j])
        if j < len(wrap):
            uses_product = j in (0, 1, 2, 4, 6)
            p = tape.alloc() if uses_product else None
            if uses_product:
                product_into(tape, (b,), (c, d), p, "AND")
            wrap_phase(tape, ring[x], (a, b, c, d, p), j, wrap[j],
                       recycle=uses_product and j != 1 and helpers < 3)
            if uses_product:
                product_into(tape, (b,), (c, d), p, "DROP")
                tape.free(p)
        for key, (_, end) in reversed(windows.items()):
            if end == t:
                phase_swap(tape, ring, controls, key, live.pop(key), close=True)
    tape.available.remove(zero)


def phase_swap(tape, ring, controls, key, helper, *, close=False):
    stage, x, y = key
    left, right = ring[x], ring[y]
    flag, *parity = controls[stage]
    for source in parity:
        xor(tape, source, flag)
    if helper is None:
        tape.gate("CSWAP", flag, left, right)
    else:
        xor(tape, right, left)
        if close:
            xor(tape, helper, right)
            tape.gate("DROP", flag, left, helper)
            tape.free(helper)
        else:
            tape.gate("AND", flag, left, helper)
            xor(tape, helper, right)
        xor(tape, right, left)
    for source in parity:
        xor(tape, source, flag)
    return helper


def product_into(tape, left, right, target, op):
    a, *ax = left
    b, *bx = right
    for q in ax:
        xor(tape, q, a)
    for q in bx:
        xor(tape, q, b)
    tape.gate(op, a, b, target)
    for q in bx:
        xor(tape, q, b)
    for q in ax:
        xor(tape, q, a)


def wrap_phase(tape, wire, flags, slot, angle, *, recycle=False):
    a, b, c, d, p = flags
    terms = (
        ((a,), (b, c, d, p), (a, b, c, d, p)),
        ((), (), (b, c, d, p)),
        ((a,), (b, p), (c, d)),
        ((), (), (c, d)),
        ((a, b), (c, p), (d, p)),
        ((b,), (c,), (d,)),
        ((a,), (p,), (d,)),
        ((), (), (d,)),
        ((a, b), (d,), ()),
        ((b,), (c,), (p,)),
    )
    left, right, parity = terms[slot]
    if slot == 9:
        tape.gate("CCZ", b, d, wire)
        return
    if left:
        control = tape.alloc()
        product_into(tape, left, right, control, "AND")
        signals = parity
    else:
        control, *signals = parity
    for source in signals:
        xor(tape, source, control)
    if recycle:
        product_into(tape, (b,), (c, d), p, "DROP")
        tape.free(p)
    target = tape.alloc()
    tape.gate("AND", control, wire, target)
    tape.gate("ZP", target, angle)
    tape.gate("DROP", control, wire, target)
    tape.free(target)
    if recycle:
        restored = tape.alloc()
        assert restored == p
        product_into(tape, (b,), (c, d), p, "AND")
    for source in signals:
        xor(tape, source, control)
    if left:
        product_into(tape, left, right, control, "DROP")
        tape.free(control)


def arithmetic():
    tape = Tape(22, 40)
    flags, root, digits = reciprocal_coordinates(tape, list(range(tape.width)), clear_remainder=True)
    tape.budget = 48
    numerator = higher_order(tape, digits)
    word = main_division(tape, numerator, root)
    return tape, word, flags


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
