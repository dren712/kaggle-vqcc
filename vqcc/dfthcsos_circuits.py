"""Compile DF-THC angle words into width-bounded binary ANGLE circuits."""

import argparse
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


def build_angle_k_family(angle_words, brot, batch_size, *, block_size=None):
    """Return the padded XOR-delta circuit family for an integer angle table.

    The default block size is the largest fitting power of two. Pass a smaller
    block_size explicitly to trade unary lookup work against routing work.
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
    size = _block_size((addresses - 1).bit_length(), brot * batch_size, block_size)
    batches = (num_angles + batch_size - 1) // batch_size
    padded = np.zeros((addresses, batches * batch_size), dtype=words.dtype)
    padded[:, :num_angles] = words
    tables = padded.reshape(addresses, batches, batch_size).transpose(1, 0, 2)
    return tuple(
        _compile_delta(table if k == 0 else table ^ tables[k - 1], brot, size)
        for k, table in enumerate(tables)
    )


def write_angle_k_family(angle_words, brot, batch_size, directory, *, block_size=None):
    """Write the compiled .kmb family without overwriting existing ANGLE files."""
    directory = Path(directory)
    if directory.exists():
        for path in directory.iterdir():
            if re.fullmatch(r"angle_k_\d+\.km[bx]", path.name):
                raise FileExistsError(f"ANGLE file already exists: {path}")
    circuits = build_angle_k_family(angle_words, brot, batch_size, block_size=block_size)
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
    args = parser.parse_args()
    words = np.load(args.input, allow_pickle=False)
    if isinstance(words, np.lib.npyio.NpzFile):
        with words as archive:
            words = archive["angle_words"]
    paths = write_angle_k_family(
        words, args.brot, args.batch_size, args.directory, block_size=args.block_size
    )
    print(f"wrote {len(paths)} ANGLE circuits to {args.directory}")


if __name__ == "__main__":
    main()
