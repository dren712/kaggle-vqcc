"""Reversible radix-4 normalization, square root, and corrective divisions."""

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


def add(tape, src, dst, carry=False):
    """Add modulo the destination width, measuring carries after their last use."""
    pairs = list(zip([*src, *([False] * len(dst))], dst))
    sums = []
    reserved = sum(type(a) is not int for a, _ in pairs[:-1])
    for i, (a, b) in enumerate(pairs):
        mark = len(tape.gates)
        slots = tape.budget - tape.wires + len(tape.available)
        next_carry = (
            majority(tape, a, b, carry, in_place=slots <= reserved)
            if i < len(pairs) - 1 else False
        )
        reserved -= type(a) is not int
        sums.append((a, b, carry, tape.gates[mark:]))
        carry = next_carry
    for a, b, carry, computed in reversed(sums):
        tape.undo(computed)
        xor(tape, a, b)
        xor(tape, carry, b)


def frame(tape, sign, dst):
    for q in dst:
        xor(tape, sign, q)
        xor(tape, True, q)


def and_tree(tape, controls, flag):
    mark = len(tape.gates)
    while len(controls) > 2:
        leaves = controls
        controls = []
        for a, b in zip(leaves[::2], leaves[1::2]):
            out = tape.alloc()
            tape.gate("AND", a, b, out)
            controls.append(out)
        if len(leaves) % 2:
            controls.append(leaves[-1])
    intermediate = tape.gates[mark:]
    tape.gate("AND", *controls, flag)
    tape.undo(intermediate)


def zero_prefix(tape, controls, flag):
    for q in controls:
        xor(tape, True, q)
    if len(controls) == 16:
        # Collapse three leaves first, so the largest conjunction fits in 36 wires.
        a, b, c = controls[:3]
        head = tape.alloc()
        and_tree(tape, [a, b, c], head)
        and_tree(tape, [head, *controls[3:]], flag)
        pair = tape.alloc()
        tape.gate("AND", a, b, pair)
        tape.gate("DROP", pair, c, head)
        tape.gate("DROP", a, b, pair)
        tape.free(pair)
        tape.free(head)
    else:
        and_tree(tape, controls, flag)
    for q in controls:
        xor(tape, True, q)


def normalize(tape, x):
    """Map a nonzero word to x*4**k, recording k in four clean qubits."""
    flags = []
    for bit in reversed(range((len(x) // 2 - 1).bit_length())):
        shift = 2 << bit
        flag = tape.alloc()
        flags.append(flag)
        zero_prefix(tape, x[-shift:], flag)
        for i in reversed(range(len(x) - shift)):
            tape.gate("CSWAP", flag, x[i], x[i + shift])
    return flags[::-1]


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


def reciprocal_coordinates(tape, x):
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
    second, _, _ = corrective_division(tape, register, root, (0, 0, 2, 3, 4, 5, 6, 7))
    return flags, root, second
