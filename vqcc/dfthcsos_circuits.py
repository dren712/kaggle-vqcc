"""Compile DF-THC angle words into width-bounded binary ANGLE circuits."""

import argparse
from functools import lru_cache
from operator import index
from pathlib import Path
import re

import kickmix as km
import numpy as np


MAX_QUBITS = 128


def _width(address_bits, word_bits, block_size):
    high_bits = address_bits - (block_size.bit_length() - 1)
    return address_bits + block_size * word_bits + max(0, high_bits - 1)


def _block_size(address_bits, word_bits, block_size):
    if block_size is None:
        for exponent in range(address_bits, -1, -1):
            candidate = 1 << exponent
            if _width(address_bits, word_bits, candidate) <= MAX_QUBITS:
                return candidate
        raise ValueError("no QROAM block size fits within 128 qubits")
    block_size = index(block_size)
    if block_size < 1 or block_size & (block_size - 1) or block_size > 1 << address_bits:
        raise ValueError("block_size must be a power of two within the address space")
    if _width(address_bits, word_bits, block_size) > MAX_QUBITS:
        raise ValueError("block_size exceeds the 128-qubit budget")
    return block_size


def _unary_lookup(builder, bits, workspace, rows, emit):
    """Apply emit(control, row) on each dyadic interval with one lookup value."""
    def visit(control, level, lo, hi):
        if lo >= len(rows):
            return
        if hi <= len(rows) and np.all(rows[lo:hi] == rows[lo]):
            emit(control, rows[lo])
            return
        bit = bits[level]
        flag = workspace[level - 1]
        mid = (lo + hi) // 2
        builder.x(bit)
        builder.init_and(control, bit, flag)
        builder.x(bit)
        visit(flag, level + 1, lo, mid)
        builder.cx(control, flag)
        visit(flag, level + 1, mid, hi)
        builder.del_and(control, bit, flag)

    if len(rows) == 1 and not bits:
        emit(True, rows[0])
    else:
        top = bits[0]
        half = 1 << (len(bits) - 1)
        builder.x(top)
        visit(top, 1, 0, half)
        builder.x(top)
        visit(top, 1, half, 2 * half)


def _phase_fixup(builder, bits, workspace, scratch, rows, measured, set_positions):
    def unary_phase(control, row):
        for pos in set_positions(row):
            builder.cz(control, measured[pos])

    # A transition needs a separate terminal interval in an unsplit lookup.
    transitions = int(np.count_nonzero(np.any(rows[1:] != rows[:-1], axis=1)))
    best_cost = transitions - 1
    suffix_size = 0
    for width in range(1, len(bits)):
        leaves = 1 << width
        upper_bits = len(bits) - width
        upper_rows = (len(rows) + leaves - 1) // leaves
        cost_bound = (leaves - 2) + max(0, upper_rows - 2) + upper_bits
        free_qubits = len(scratch) + len(workspace) - (upper_bits - 1)
        if 2 * leaves - 3 <= free_qubits and cost_bound < best_cost:
            best_cost = cost_bound
            suffix_size = width
    if not suffix_size:
        _unary_lookup(builder, bits, workspace, rows, unary_phase)
        return

    # Keep suffix equality flags live while visiting prefixes. With both
    # controls known, each measurement-conditioned phase is a Clifford CZ.
    prefix, suffix = bits[:-suffix_size], bits[-suffix_size:]
    split = len(prefix) - 1
    free = iter(scratch + workspace[split:])
    negative_top = next(free)
    builder.x(negative_top)
    builder.cx(suffix[0], negative_top)
    flags = [negative_top, suffix[0]]
    pairs = []
    for bit in suffix[1:]:
        children = []
        for parent in flags:
            lower, upper = next(free), next(free)
            builder.x(bit)
            builder.init_and(parent, bit, lower)
            builder.x(bit)
            builder.cx(parent, upper)
            builder.cx(lower, upper)
            pairs.append((parent, bit, lower, upper))
            children.extend((lower, upper))
        flags = children

    prefix_rows = np.zeros(((len(rows) + len(flags) - 1) // len(flags) * len(flags),
                            rows.shape[1]), dtype=rows.dtype)
    prefix_rows[:len(rows)] = rows
    prefix_rows = prefix_rows.reshape(-1, len(flags), rows.shape[1])

    def split_phase(control, block):
        for flag, row in zip(flags, block):
            for pos in set_positions(row):
                builder.ccz(control, flag, measured[pos])

    _unary_lookup(builder, prefix, workspace[:split], prefix_rows, split_phase)
    for parent, bit, lower, upper in reversed(pairs):
        builder.cx(lower, upper)
        builder.cx(parent, upper)
        builder.x(bit)
        builder.del_and(parent, bit, lower)
        builder.x(bit)
    builder.cx(suffix[0], negative_top)
    builder.x(negative_top)


def _compile_delta(delta, brot, block_size):
    addresses, batch_size = delta.shape
    address_bits = (addresses - 1).bit_length()
    low_bits = block_size.bit_length() - 1
    word_bits = brot * batch_size
    builder = km.CircuitBuilder()
    selection = builder.create_quantum_register(address_bits, "selection")
    output = [
        q for j in range(batch_size)
        for q in builder.create_quantum_register(brot, f"word_{j}")
    ]
    high = list(selection)[low_bits:][::-1]
    workspace = list(builder.alloc_qubits(len(high) - 1)) if len(high) > 1 else []

    blocks = (addresses + block_size - 1) // block_size
    padded = np.zeros((blocks * block_size, batch_size), dtype=delta.dtype)
    padded[:addresses] = delta
    grouped = padded.reshape(blocks, block_size, batch_size)
    lanes = np.empty_like(grouped)
    lanes[:, 0] = grouped[:, 0]
    # Each low address bit contributes the XOR from its prefix to that prefix
    # with the bit set. The first lane can thus load directly into the output.
    for bit in range(low_bits):
        count = block_size >> (bit + 1)
        half = 1 << bit
        lanes[:, count:2 * count] = grouped[:, half::2 * half] ^ grouped[:, ::2 * half]
    rows = lanes.reshape(blocks, -1)
    scratch = list(builder.alloc_qubits((block_size - 1) * word_bits)) if low_bits else []

    def set_positions(row):
        for j, word in enumerate(row):
            value = int(word)
            while value:
                lowest = value & -value
                yield j * brot + lowest.bit_length() - 1
                value ^= lowest

    targets = output + scratch
    def load(control, row):
        for pos in set_positions(row):
            builder.cx(control, targets[pos])

    _unary_lookup(builder, high, workspace, rows, load)
    if low_bits:
        for bit in range(low_bits):
            count = block_size >> (bit + 1)
            start = (count - 1) * word_bits
            swaps = []
            for i in range(low_bits - bit - 1):
                step = 1 << i
                for left in range(0, count, 2 * step):
                    a = start + left * word_bits
                    b = a + step * word_bits
                    swaps.append((selection[bit + i + 1], a, b))
            for control, a, b in swaps:
                for j in range(word_bits):
                    builder.cswap(control, scratch[a + j], scratch[b + j])
            for j, q in enumerate(output):
                builder.ccx(selection[bit], scratch[start + j], q)
            for control, a, b in reversed(swaps):
                for j in range(word_bits):
                    builder.cswap(control, scratch[a + j], scratch[b + j])

        measured = list(builder.alloc_bits(len(scratch)))
        builder.hmr(scratch, measured)
        _phase_fixup(builder, high, workspace, scratch, rows[:, batch_size:], measured, set_positions)

    return builder.finish_circuit()


def _set_bits(bits):
    while bits:
        lowest = bits & -bits
        yield lowest.bit_length() - 1
        bits ^= lowest


def _bit_rows(matrix):
    return [int.from_bytes(row.tobytes(), "little")
            for row in np.packbits(matrix, axis=1, bitorder="little")]


def _rank_terms(rows):
    rows = rows.copy()
    for i, q in enumerate(rows):
        if not q:
            continue
        pivot = q & -q
        p = 0
        for j in range(i, len(rows)):
            if rows[j] & pivot:
                rows[j] ^= q
                p |= 1 << j
        yield p, q


def _shared_products(mixed):
    """Compare rank elimination with Four Russians blocks in both orientations."""
    def accumulate(matrices, block=0, transpose=False):
        products = {}
        for m, rows in enumerate(matrices):
            def add(p, q):
                key = (q, p) if transpose else (p, q)
                products[key] = products.get(key, 0) ^ (1 << m)

            if not block:
                for p, q in _rank_terms(rows):
                    add(p, q)
            else:
                width = max(rows, default=0).bit_length()
                for start in range(0, width, block):
                    groups = {}
                    for row, value in enumerate(rows):
                        pattern = (value >> start) & ((1 << block) - 1)
                        if pattern:
                            groups[pattern] = groups.get(pattern, 0) | (1 << row)
                    for pattern, p in groups.items():
                        add(p, pattern << start)
        return {product: outputs for product, outputs in products.items() if outputs}

    best = None
    for transpose in (False, True):
        matrices = [_bit_rows(m.T if transpose else m) for m in mixed]
        for block in range(6):
            products = accumulate(matrices, block, transpose)
            if best is None or len(products) < len(best):
                best = products
        slices = mixed.transpose(2, 0, 1) if transpose else mixed.transpose(1, 0, 2)
        products = {}
        for i, matrix in enumerate(slices):
            for fanout, parity in _rank_terms(_bit_rows(matrix)):
                key = (parity, 1 << i) if transpose else (1 << i, parity)
                products[key] = fanout
        if len(products) < len(best):
            best = products
    return best


def _compile_bilinear(delta, brot):
    addresses, batch_size = delta.shape
    address_bits = (addresses - 1).bit_length()
    low_bits = address_bits // 2
    low_count = 1 << low_bits
    high_count = (addresses + low_count - 1) // low_count
    word_bits = brot * batch_size
    basis_width = low_count + high_count - 2 - address_bits
    if address_bits + word_bits + basis_width + 3 > MAX_QUBITS:
        raise ValueError("bilinear basis and scratch exceed the 128-qubit budget")

    padded = np.zeros((high_count * low_count, batch_size), dtype=np.uint64)
    padded[:addresses] = delta
    coeff = ((padded[:, :, None] >> np.arange(brot, dtype=np.uint64)) & 1).astype(np.uint8)
    coeff = coeff.reshape(high_count, low_count, word_bits)
    # Boolean Möbius transform on each side; the truncated high range is
    # closed under submasks, so no unused high-address monomials are needed.
    for axis, count in ((0, high_count), (1, low_count)):
        view = coeff.swapaxes(0, axis)
        addresses_axis = np.arange(count)
        for bit in range((count - 1).bit_length()):
            mask = 1 << bit
            upper = addresses_axis[(addresses_axis & mask) != 0]
            view[upper] ^= view[upper ^ mask]
    products = _shared_products(coeff[1:, 1:, :].transpose(2, 0, 1))

    builder = km.CircuitBuilder()
    selection = list(builder.create_quantum_register(address_bits, "selection"))
    output = [q for j in range(batch_size)
              for q in builder.create_quantum_register(brot, f"word_{j}")]
    work = iter(builder.alloc_qubits(basis_width + 3))
    computed = []

    def basis(inputs, count):
        wires = [True]
        for m in range(1, count):
            bit = m & -m
            wire = inputs[bit.bit_length() - 1]
            if m != bit:
                parent, wire, target = wires[m ^ bit], wire, next(work)
                builder.init_and(parent, wire, target)
                computed.append((parent, wire, target))
                wire = target
            wires.append(wire)
        return wires

    low = basis(selection[:low_bits], low_count)
    high = basis(selection[low_bits:], high_count)
    high_tmp, low_tmp, shared = work
    for m, target in enumerate(output):
        for h in np.flatnonzero(coeff[:, 0, m]):
            builder.cx(high[h], target)
        for l in np.flatnonzero(coeff[0, 1:, m]):
            builder.cx(low[l + 1], target)

    def parity(bits, wires, tmp):
        controls = [wires[i + 1] for i in _set_bits(bits)]
        if len(controls) == 1:
            return controls[0], ()
        for q in controls:
            builder.cx(q, tmp)
        return tmp, controls

    for (p, q), fanout in products.items():
        a, undo_a = parity(p, high, high_tmp)
        b, undo_b = parity(q, low, low_tmp)
        targets = [output[m] for m in _set_bits(fanout)]
        if len(targets) == 1:
            builder.ccx(a, b, targets[0])
        else:
            builder.init_and(a, b, shared)
            for t in targets:
                builder.cx(shared, t)
            builder.del_and(a, b, shared)
        for wire in undo_b:
            builder.cx(wire, low_tmp)
        for wire in undo_a:
            builder.cx(wire, high_tmp)
    for parent, wire, target in reversed(computed):
        builder.del_and(parent, wire, target)
    return builder.finish_circuit()


def _paired_passes(count, high_bits, budget):
    """Choose between balanced low-first and contiguous high-first banks."""
    def schedule(bits):
        passes = []

        def visit(rows, remaining, fixed):
            size = len(rows)
            if not size:
                return True
            workspace = size - 1
            workspace += len(fixed) - 1 if fixed else -(size - 1).bit_length()
            if workspace <= budget:
                passes.append((rows, sorted(remaining), fixed, workspace))
                return True
            if not remaining:
                return False
            bit, *rest = remaining
            upper = (rows & (1 << bit)) != 0
            return (visit(rows[~upper], rest, fixed + [(bit, False)])
                    and visit(rows[upper], rest, fixed + [(bit, True)]))

        if visit(np.arange(count), bits, []):
            return passes
        return None

    bits = list(range(high_bits))
    candidates = [p for order in (bits, bits[::-1]) if (p := schedule(order)) is not None]
    return min(candidates, key=lambda p: (len(p), sum(bank[3] for bank in p)), default=None)


def _paired_plan(addresses, word_bits, low_bits):
    address_bits = (addresses - 1).bit_length()
    low_bits = min(low_bits, address_bits)
    low_count = 1 << low_bits
    high_count = (addresses + low_count - 1) // low_count
    low_workspace = low_count - 1 - low_bits
    budget = MAX_QUBITS - address_bits - word_bits - low_workspace
    passes = _paired_passes(high_count, address_bits - low_bits, budget) if budget >= 0 else None
    return (low_bits, passes) if passes is not None else None


def _paired_products(cross, high_count):
    """Return products with one or two low-side parities and an output mask."""
    high_mask = (1 << high_count) - 1
    low_count = len(cross[0])

    def pack(row, j, k):
        return row[j] | (row[k] << high_count if k < low_count else 0)

    def reduce_groups(groups):
        jobs = []
        for (j, k), rows in groups.items():
            for fanout, pattern in _rank_terms(rows):
                jobs.append((1 << (j + 1), 1 << (k + 1), pattern & high_mask,
                             pattern >> high_count, fanout))
        return jobs

    # Preserve the sparse per-output pairing as a candidate, but share the
    # span of its paired coefficient vectors, not just identical vectors.
    groups = {}
    for m, row in enumerate(cross):
        active = [j for j, h in enumerate(row) if h]
        if len(active) & 1:
            active.append(low_count)
        for j, k in zip(active[::2], active[1::2]):
            rows = groups.setdefault((j, k), [0] * len(cross))
            rows[m] = pack(row, j, k)
    sparse = reduce_groups(groups)

    # A common pairing can expose sharing that is hidden when zero columns
    # cause different outputs to choose different partners.
    pairs = {(j, k): [pack(row, j, k) for row in cross]
             for j in range(low_count) for k in range(j + 1, low_count + 1)}
    ranks = {key: sum(1 for _ in _rank_terms(rows)) for key, rows in pairs.items()}

    @lru_cache(None)
    def match(mask):
        if not mask:
            return 0, ()
        j, *rest = _set_bits(mask)
        mask ^= 1 << j
        return min((cost + ranks[j, k], ((j, k),) + keys)
                   for k in rest for cost, keys in [match(mask ^ (1 << k))])

    cost, keys = match((2 << low_count) - 1)
    best = reduce_groups({key: pairs[key] for key in keys}) if cost < len(sparse) else sparse
    return min(best, _greedy_paired_products(cross), key=len)


def _greedy_paired_products(cross):
    """Reduce each output's bilinear rank, then try cheaper XOR row operations."""
    def terms(rows):
        return [(l << 1, h) for l, h in _rank_terms(rows)]

    rows = cross.copy()
    decompositions = [terms(row) for row in rows]
    outputs = [1 << m for m in range(len(rows))]
    costs = [(len(parts) + 1) // 2 for parts in decompositions]
    changed = True
    while changed:
        changed = False
        for m in range(len(rows)):
            if not costs[m]:
                continue
            for n in range(len(rows)):
                if m == n or not costs[n]:
                    continue
                trial = [a ^ b for a, b in zip(rows[m], rows[n])]
                parts = terms(trial)
                cost = (len(parts) + 1) // 2
                if cost < costs[m]:
                    rows[m], decompositions[m], costs[m] = trial, parts, cost
                    outputs[n] ^= outputs[m]
                    changed = True

    products = {}
    for parts, fanout in zip(decompositions, outputs):
        for i in range(0, len(parts), 2):
            j, p = parts[i]
            k, q = parts[i + 1] if i + 1 < len(parts) else (0, 0)
            key = (j, k, p, q)
            products[key] = products.get(key, 0) ^ fanout
    return [(*key, fanout) for key, fanout in products.items() if fanout]


def _cp_step(signs, rng, seeds):
    """Find a rank-two product by alternating exact block updates."""
    choices = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.int32)
    outputs, _, lows = signs.shape
    best_gain = 0
    best = None
    for seed in seeds:
        low = ((np.array(seed) >> np.arange(1, lows + 1)[:, None]) & 1).astype(np.int32)
        fanout = np.zeros(outputs, dtype=bool)
        fanout[rng.integers(outputs)] = True
        previous = 0
        for _ in range(8):
            weights = signs[fanout].sum(axis=0, dtype=np.int32)
            low_patterns = (low @ choices.T) & 1
            high = choices[np.argmax(weights @ low_patterns, axis=1)]
            high_patterns = (high @ choices.T) & 1
            low = choices[np.argmax(weights.T @ high_patterns, axis=1)]
            patch = ((high @ low.T) & 1).astype(bool)
            gains = signs[:, patch].sum(axis=1, dtype=np.int32)
            fanout = gains > 0
            gain = int(gains[fanout].sum())
            if gain > best_gain:
                best_gain = gain
                best = (fanout, patch)
            if gain <= previous:
                break
            previous = gain
    return best


def _cp_paired_products(tensor):
    """Keep the cheapest exact finish of a greedy paired-CP residual path."""
    high_count = tensor.shape[1]

    def finish(residual):
        return _paired_products([_bit_rows(v.T) for v in residual], high_count)

    def mask(bits):
        return _bit_rows(bits[None, :])[0]

    best = finish(tensor)
    residual = tensor.copy()
    prefix = []
    stale = 0
    rng = np.random.default_rng(0)
    low_count = tensor.shape[2]
    while stale < 8 and len(prefix) + 1 < len(best):
        limit = 1 << (low_count + 1)
        seeds = rng.integers(0, limit, size=(8, 2)).tolist()
        step = _cp_step(2 * residual.astype(np.int32) - 1, rng, seeds)
        if step is None:
            break
        fanout, patch = step
        residual[fanout] ^= patch
        terms = [(l << 1, h) for l, h in _rank_terms(_bit_rows(patch.T))]
        j, p = terms[0]
        k, q = terms[1] if len(terms) == 2 else (0, 0)
        prefix.append((j, k, p, q, mask(fanout)))
        tail = finish(residual)
        if len(prefix) + len(tail) < len(best):
            best = prefix + tail
            stale = 0
        else:
            stale += 1
    return best


def _low_mobius(table):
    coeff = table.copy()
    low = np.arange(coeff.shape[-2])
    for bit in range((len(low) - 1).bit_length()):
        mask = 1 << bit
        upper = low[(low & mask) != 0]
        coeff[..., upper, :] ^= coeff[..., upper ^ mask, :]
    return coeff


def _complete_low_tail(coeff, length):
    tail = coeff[-1].copy()
    tail[length:] = 0
    return _low_mobius(tail)


def _translated_products(table, baseline_table, baseline_products):
    """Try high-dependent low translations that remove coefficient columns."""
    high_count, low_count, word_bits = table.shape
    high = np.arange(high_count)
    low = np.arange(low_count)
    coeff = _low_mobius(table[:, low[:, None] ^ low])
    zeros = coeff[:, :, 1:] == 0
    baseline_zeros = zeros[:, 0].all(axis=0)
    fixed = np.all(zeros[..., baseline_zeros], axis=2)
    options = np.argwhere(~baseline_zeros)
    best = (None, baseline_table, baseline_products)
    seen = {bytes(high_count)}
    rng = np.random.default_rng(193)
    for _ in range(20):
        feasible = fixed.copy()
        used = set()
        for pos in rng.permutation(len(options)):
            col, word = options[pos]
            if word in used:
                continue
            trial = feasible & zeros[:, :, col, word]
            if trial.any(axis=1).all():
                feasible = trial
                used.add(word)
        shift = feasible.argmax(axis=1).astype(np.uint8)
        key = shift.tobytes()
        if key in seen:
            continue
        seen.add(key)
        bits = [_bit_rows(values) for values in coeff[high, shift].transpose(2, 1, 0)]
        products = _paired_products([values[1:] for values in bits], high_count)
        if len(products) < len(best[2]):
            best = shift, bits, products
    return best


def _binary_span(vectors, masks):
    pivots = {}
    dependencies = []

    def reduce(vector, mask=0):
        while vector:
            entry = pivots.get(vector.bit_length())
            if entry is None:
                break
            pivot, combination = entry
            vector ^= pivot
            mask ^= combination
        return vector, mask

    for vector, mask in zip(vectors, masks):
        vector, mask = reduce(vector, mask)
        if vector:
            pivots[vector.bit_length()] = vector, mask
        else:
            dependencies.append(mask)
    return reduce, dependencies


def _batch_parity_span(delta, previous):
    word_bits = delta.shape[1]
    _, kernel = _binary_span(_bit_rows(delta.T), (1 << j for j in range(word_bits)))
    columns = _bit_rows(previous.T)
    parities = []
    for mask in kernel:
        parity = 0
        for j in _set_bits(mask):
            parity ^= columns[j]
        if parity:
            parities.append((parity, mask))
    return _binary_span((v for v, _ in parities), (m for _, m in parities))[0]


def _compile_paired(delta, brot, plan, *, tensor=False, mixed=False, previous=None):
    addresses, batch_size = delta.shape
    address_bits = (addresses - 1).bit_length()
    low_bits, passes = plan
    low_count = 1 << low_bits
    high_count = (addresses + low_count - 1) // low_count
    word_bits = batch_size * brot
    low_workspace = low_count - 1 - low_bits

    padded = np.zeros((high_count * low_count, batch_size), dtype=np.uint64)
    padded[:addresses] = delta
    truth = ((padded[:, :, None] >> np.arange(brot, dtype=np.uint64)) & 1).astype(np.uint8)
    truth = truth.reshape(high_count, low_count, word_bits)
    coeff = _low_mobius(truth)
    search_translation = mixed and low_bits == 4 and len(passes) == 1 and high_count > 1
    parity_span = None
    if previous is not None and search_translation:
        previous_bits = ((previous.astype(np.uint64)[..., None]
                          >> np.arange(brot, dtype=np.uint64)) & 1)
        parity_span = _batch_parity_span(truth.reshape(-1, word_bits)[:addresses],
                                        previous_bits.reshape(addresses, word_bits))

    builder = km.CircuitBuilder()
    selection = list(builder.create_quantum_register(address_bits, "selection"))
    output = [q for j in range(batch_size)
              for q in builder.create_quantum_register(brot, f"word_{j}")]
    work = list(builder.alloc_qubits(low_workspace + max(p[3] for p in passes)))
    high_selection = selection[low_bits:]

    def low_reuse(shift):
        if parity_span is None:
            return {}
        coords = np.arange(addresses)
        coords = (coords & (low_count - 1)) ^ (0 if shift is None else shift[coords >> low_bits])
        indices = [m for m in range(low_count) if m.bit_count() > 1]
        monomials = _bit_rows((coords[None, :] & np.array(indices)[:, None])
                              == np.array(indices)[:, None])
        reused = {}
        for index, vector in zip(indices, monomials):
            remainder, mask = parity_span(vector)
            if not remainder and mask:
                reused[index] = mask
        return reused

    def and_wire(a, b, pool, computed):
        target = next(pool)
        builder.init_and(a, b, target)
        computed.append((a, b, target))
        return target

    def monomials(inputs, size, prefix, pool, computed, reused=None, copied=None):
        wires = [prefix]
        for m in range(1, size):
            bit = m & -m
            q = inputs[bit.bit_length() - 1]
            parent = wires[m ^ bit]
            if reused and m in reused:
                target = next(pool)
                copied.append((reused[m], target))
                for j in _set_bits(reused[m]):
                    builder.cx(output[j], target)
                wires.append(target)
            else:
                wires.append(q if parent is True else and_wire(parent, q, pool, computed))
        return wires

    def cleanup(computed):
        for a, b, t in reversed(computed):
            builder.del_and(a, b, t)

    low_computed = []
    if not search_translation:
        low = monomials(selection[:low_bits], low_count, True, iter(work[:low_workspace]), low_computed)
    for rows, free_bits, fixed_bits, _ in passes:
        pool = iter(work[low_workspace:])
        prefix = True
        negated = []
        computed = []
        for bit, positive in fixed_bits:
            q = high_selection[bit]
            if not positive:
                builder.x(q)
                negated.append(q)
            prefix = q if prefix is True else and_wire(prefix, q, pool, computed)
        size = len(rows)
        high = monomials([high_selection[bit] for bit in free_bits], size, prefix, pool, computed)
        submasks = [sum(1 << j for j in range(i + 1) if j & i == j) for i in range(size)]

        def high_wires(truth):
            return [q for mask, q in zip(submasks, high) if (mask & truth).bit_count() & 1]

        table = coeff[rows].transpose(2, 1, 0)
        bit_tables = [_bit_rows(values) for values in table]
        if tensor:
            products = _cp_paired_products(table[:, 1:, :].transpose(0, 2, 1))
        else:
            products = _paired_products([values[1:] for values in bit_tables], size)
        translation = []
        if search_translation:
            candidates = [(None, bit_tables, products),
                          _translated_products(truth[rows], bit_tables, products)]
            if addresses % low_count:
                completed = truth[rows]
                completed[-1] = _complete_low_tail(coeff[rows], addresses % low_count)
                completed_coeff = _low_mobius(completed).transpose(2, 1, 0)
                completed_bits = [_bit_rows(values) for values in completed_coeff]
                completed_products = _paired_products([values[1:] for values in completed_bits], size)
                candidates.extend([(None, completed_bits, completed_products),
                                   _translated_products(completed, completed_bits, completed_products)])
            shift, bit_tables, products, reused = min(
                ((*candidate, low_reuse(candidate[0])) for candidate in candidates),
                key=lambda candidate: len(candidate[2]) - len(candidate[3]),
            )
            if shift is not None:
                for q, mask in zip(selection[:low_bits], _bit_rows(
                        ((shift[None, :] >> np.arange(low_bits)[:, None]) & 1))):
                    translation.extend((wire, q) for wire in high_wires(mask))
                for control, target in translation:
                    builder.cx(control, target)
            copied = []
            low = monomials(selection[:low_bits], low_count, True,
                            iter(work[:low_workspace]), low_computed, reused, copied)
        high_corrections = [values[0] for values in bit_tables]
        low_corrections = [0] * word_bits
        for j, k, p, q, fanout in products:
            outputs = list(_set_bits(fanout))
            if p and q:
                a_wires = high_wires(p) + [low[l] for l in _set_bits(k)]
                b_wires = high_wires(q) + [low[l] for l in _set_bits(j)]
                # Cancel the two same-side products on precisely the same outputs.
                low_product = 0
                for l in _set_bits(j):
                    for r in _set_bits(k):
                        low_product ^= 1 << (l | r)
                for m in outputs:
                    high_corrections[m] ^= p & q
                    low_corrections[m] ^= low_product
            else:
                a_wires = high_wires(p or q)
                b_wires = [low[l] for l in _set_bits(j if p else k)]
            target, *copies = [output[m] for m in outputs]
            # A constant-one wire becomes an X on the summed form.
            a_flip = any(q is True for q in a_wires)
            b_flip = any(q is True for q in b_wires)
            a_wires = [q for q in a_wires if q is not True]
            b_wires = [q for q in b_wires if q is not True]
            if set(a_wires) == set(b_wires):
                # A form times itself is the form; times its complement, zero.
                if a_flip == b_flip:
                    for m in outputs:
                        for q in a_wires:
                            builder.cx(q, output[m])
                        if a_flip:
                            builder.x(output[m])
                continue
            # Sum each form into one of its own wires. The wire holding the
            # first sum must not feed the second.
            if set(b_wires) <= set(a_wires):
                a_wires, b_wires, a_flip, b_flip = b_wires, a_wires, b_flip, a_flip
            b = next(q for q in b_wires if q not in a_wires)
            a = next((q for q in a_wires if q is not b), True)
            b_rest = [q for q in b_wires if q is not b]
            a_rest = [q for q in a_wires if q is not a]
            for q in b_rest:
                builder.cx(q, b)
            for q in a_rest:
                builder.cx(q, a)
            flips = [q for q, flip in ((a, a_flip), (b, b_flip)) if flip and q is not True]
            for q in flips:
                builder.x(q)
            # Conjugating the product with CNOTs spreads only its XOR delta.
            for q in copies:
                builder.cx(target, q)
            builder.ccx(a, b, target)
            for q in copies:
                builder.cx(target, q)
            for q in flips:
                builder.x(q)
            for q in a_rest:
                builder.cx(q, a)
            for q in b_rest:
                builder.cx(q, b)
        for m, (hi, lo) in enumerate(zip(high_corrections, low_corrections)):
            for q in high_wires(hi):
                builder.cx(q, output[m])
            for j in _set_bits(lo):
                builder.cx(low[j], output[m])
        if search_translation:
            cleanup(low_computed)
            for mask, target in reversed(copied):
                for j in _set_bits(mask):
                    builder.cx(output[j], target)
            for control, target in reversed(translation):
                builder.cx(control, target)
        cleanup(computed)
        for q in reversed(negated):
            builder.x(q)
    if not search_translation:
        cleanup(low_computed)
    return builder.finish_circuit()


def canonical_angle_gauge(angle_words, tree_edges, brot):
    """Return an equivalent angle table whose words all have a clear top bit.

    Adding pi to a Givens angle negates the pair it writes. That sign is
    absorbed by the preceding rotation on the same parent (theta -> pi - theta)
    or, for a parent's first rotation, by the one that created the parent
    (theta -> -theta); at the root it negates the whole vector, which the
    factorization only uses through outer products. Sweeping from the last
    angle to the first therefore clears every top bit, leaving one constant
    zero output per word for the loaders.
    """
    table = np.asarray(angle_words)
    words = table.astype(np.int64)
    edges = np.asarray(tree_edges)
    brot = index(brot)
    if table.ndim != 2 or not np.issubdtype(table.dtype, np.integer):
        raise ValueError("angle_words must be a 2-D integer array")
    if edges.shape != (words.shape[1], 2):
        raise ValueError("tree_edges must have shape (num_angles, 2)")
    if words.size and (int(words.min()) < 0 or int(words.max()) >= 1 << brot):
        raise ValueError("angle_words contains values outside the brot-bit range")
    half, mask = 1 << (brot - 1), (1 << brot) - 1
    last, created, previous = {}, {}, []
    for k, (parent, child) in enumerate(edges.tolist()):
        if parent in last:
            previous.append((last[parent], half))
        elif parent in created:
            previous.append((created[parent], 0))
        else:
            previous.append(None)
        last[parent] = created[child] = k
    for k in reversed(range(words.shape[1])):
        rows = words[:, k] >= half
        words[rows, k] -= half
        if previous[k] is not None:
            j, offset = previous[k]
            words[rows, j] = (offset - words[rows, j]) & mask
    return words.astype(table.dtype)


def build_angle_k_family(angle_words, brot, batch_size, *, block_size=None, method=None,
                         low_bits=None):
    """Return the padded XOR-delta circuit family for an integer angle table.

    By default, choose the cheapest fitting 3- or 4-bit paired split for each
    circuit, or fall back to QROAM. An explicit block_size selects QROAM.
    Paired modes accept low_bits=2, 3, or 4. Paired-CP also tries a greedy
    tensor decomposition before exact finishing. Paired-mixed tries a
    high-dependent coordinate translation for single-bank 4-bit splits.
    Paired-legal additionally specializes on adjacent batch states; it
    is experimental and does not promise XOR on arbitrary word inputs.
    """
    words = np.asarray(angle_words)
    brot, batch_size = index(brot), index(batch_size)
    if words.ndim != 2 or not np.issubdtype(words.dtype, np.integer):
        raise ValueError("angle_words must be a 2-D integer array")
    addresses, num_angles = words.shape
    if addresses < 2 or num_angles < 1:
        raise ValueError("angle_words needs at least two addresses and one angle")
    if not 1 <= brot <= 63 or batch_size < 1:
        raise ValueError("brot must be in [1, 63] and batch_size must be positive")
    if int(words.min()) < 0 or int(words.max()) >= 1 << brot:
        raise ValueError("angle_words contains values outside the brot-bit range")
    automatic = method is None and block_size is None and low_bits is None
    if method is None:
        method = "qroam" if block_size is not None else "paired"
    paired = method in ("paired", "paired-cp", "paired-mixed", "paired-legal")
    if (not paired and method not in ("qroam", "bilinear")
            or method != "qroam" and block_size is not None):
        raise ValueError("invalid compilation method or block_size is QROAM-only")
    if low_bits is not None and (not paired or index(low_bits) not in (2, 3, 4)):
        raise ValueError("low_bits must be 2, 3, or 4 and is paired-only")
    if paired:
        splits = (3, 4) if low_bits is None else (index(low_bits),)
        splits = dict.fromkeys(min(split, (addresses - 1).bit_length()) for split in splits)
        plans = [plan for split in splits
                 if (plan := _paired_plan(addresses, brot * batch_size, split)) is not None]
        if not plans:
            if not automatic:
                raise ValueError("paired address basis and scratch exceed the 128-qubit budget")
            method = "qroam"
    if method == "qroam":
        size = _block_size((addresses - 1).bit_length(), brot * batch_size, block_size)
    batches = (num_angles + batch_size - 1) // batch_size
    padded = np.zeros((addresses, batches * batch_size), dtype=words.dtype)
    padded[:, :num_angles] = words
    tables = padded.reshape(addresses, batches, batch_size).transpose(1, 0, 2)
    deltas = (table if k == 0 else table ^ tables[k - 1] for k, table in enumerate(tables))
    if method == "bilinear":
        return tuple(_compile_bilinear(delta, brot) for delta in deltas)
    if paired and method != "qroam":
        def cheapest(delta, previous):
            circuits = (_compile_paired(delta, brot, plan, tensor=method == "paired-cp",
                                        mixed=method in ("paired-mixed", "paired-legal"),
                                        previous=previous)
                        for plan in plans)
            return min(circuits, key=lambda c: (c.operation_statistics().num_toffoli_like,
                                                c.num_qubits))

        return tuple(cheapest(delta, tables[k - 1] if k and method == "paired-legal" else None)
                     for k, delta in enumerate(deltas))
    return tuple(_compile_delta(delta, brot, size) for delta in deltas)


def write_angle_k_family(angle_words, brot, batch_size, directory, *, block_size=None, method=None,
                         low_bits=None):
    """Write the compiled .kmb family without overwriting existing ANGLE files."""
    directory = Path(directory)
    if directory.exists():
        for path in directory.iterdir():
            if re.fullmatch(r"angle_k_\d+\.km[bx]", path.name):
                raise FileExistsError(f"ANGLE file already exists: {path}")
    circuits = build_angle_k_family(
        angle_words, brot, batch_size, block_size=block_size, method=method, low_bits=low_bits
    )
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, circuit in enumerate(circuits):
        path = directory / f"angle_k_{k}.kmb"
        circuit.to_file(path, format="kmb")
        paths.append(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help=".npy or .npz with angle_words")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--brot", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--block-size", type=int)
    parser.add_argument("--method", choices=("qroam", "bilinear", "paired", "paired-cp", "paired-mixed",
                                             "paired-legal"),
                        help="default: paired, with QROAM fallback when the bank does not fit")
    parser.add_argument("--low-bits", type=int, choices=(2, 3, 4))
    parser.add_argument("--canonical-gauge", action="store_true",
                        help="clear every word's top bit using tree_edges from the input .npz, "
                             "and write the regauged table to DIRECTORY/submission.npz")
    args = parser.parse_args()
    words = np.load(args.input, allow_pickle=False)
    arrays = None
    if isinstance(words, np.lib.npyio.NpzFile):
        with words as archive:
            if args.canonical_gauge:
                arrays = dict(archive)
            words = archive["angle_words"]
    if args.canonical_gauge:
        if arrays is None or "tree_edges" not in arrays:
            parser.error("--canonical-gauge needs an .npz input with tree_edges")
        if (args.directory / "submission.npz").exists():
            parser.error(f"submission file already exists: {args.directory / 'submission.npz'}")
        words = canonical_angle_gauge(words, arrays["tree_edges"], args.brot)
    paths = write_angle_k_family(
        words, args.brot, args.batch_size, args.directory, block_size=args.block_size,
        method=args.method, low_bits=args.low_bits,
    )
    if args.canonical_gauge:
        np.savez(args.directory / "submission.npz", **{**arrays, "angle_words": words})
    print(f"wrote {len(paths)} ANGLE circuits to {args.directory}")


if __name__ == "__main__":
    main()
