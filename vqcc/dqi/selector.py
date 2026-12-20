"""Emit the compact PA001 lambda-only classical gauge selector as native KMX."""
import itertools
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent / "selector"
WIDTH = 12
ROOTS = 4024
PADDED = 4096
WORDS = 105732
SELECTED = WORDS + PADDED * WIDTH
COUNT = SELECTED + WIDTH
BEST = COUNT + WIDTH
DIFF, GREATER, RUN = BEST + WIDTH, BEST + WIDTH + 1, BEST + WIDTH + 2
LAMBDA = RUN + 1
MU = LAMBDA + WIDTH
SCORE = MU + WIDTH
NORMAL = SCORE + WIDTH
CACHE = NORMAL + WIDTH * (ROOTS + 2)
COMPARE_WORK = 489069


class Classical:
    def __init__(self, stream):
        self.write = stream.write

    def zero(self, bit):
        self.write(f"BIT_STORE0 b{bit}\n".encode())

    def one(self, bit):
        self.write(f"BIT_STORE1 b{bit}\n".encode())

    def flip(self, bit):
        self.write(f"BIT_INVERT b{bit}\n".encode())

    def xor(self, source, target):
        self.write(f"BIT_INVERT b{target} if b{source}\n".encode())

    def clear_if(self, target, condition):
        self.write(f"BIT_STORE0 b{target} if b{condition}\n".encode())

    def push(self, bit):
        self.write(f"PUSH_CONDITION if b{bit}\n".encode())

    def pop(self):
        self.write(b"POP_CONDITION\n")

    def copy_word(self, source, target):
        for k in range(WIDTH):
            self.zero(target + k)
            self.xor(source + k, target + k)


def matrix_rows():
    with (DATA / "residual_maps.tsv").open(encoding="ascii") as source:
        for line in source:
            if line.startswith("#"):
                continue
            index, word, *masks = line.split()
            yield int(index), int(word), [int(x, 16) for x in masks]


def prepare_residuals(emit):
    """Apply the 12-by-12 binary maps, caching parities of frequent input words."""
    hot_words = set(json.loads((DATA / "cached_words.json").read_text()))
    cache = {}

    def parity(word, mask):
        low = mask & -mask
        source_bit = WIDTH * word + low.bit_length() - 1
        if mask == low:
            return source_bit
        key = (word, mask)
        if key not in cache:
            previous = parity(word, mask ^ low)
            bit = CACHE + len(cache)
            emit.zero(bit)
            emit.xor(previous, bit)
            emit.xor(source_bit, bit)
            cache[key] = bit
        return cache[key]

    for index, contributions in itertools.groupby(matrix_rows(), key=lambda row: row[0]):
        dest = NORMAL + index * WIDTH
        for k in range(WIDTH):
            emit.zero(dest + k)
        for _, word, masks in contributions:
            for k, mask in enumerate(masks):
                if not mask:
                    continue
                if word in hot_words:
                    emit.xor(parity(word, mask), dest + k)
                else:
                    while mask:
                        low = mask & -mask
                        emit.xor(WIDTH * word + low.bit_length() - 1, dest + k)
                        mask ^= low
    for bit in range(CACHE, CACHE + len(cache)):
        emit.zero(bit)


def compare(emit, left, right):
    """Keep the most significant differing bit and cache each XOR for exchange."""
    emit.zero(GREATER)
    for k in range(WIDTH):
        diff = COMPARE_WORK + k
        emit.zero(diff)
        emit.xor(left + k, diff)
        emit.xor(right + k, diff)
        emit.xor(left + k, GREATER)
        emit.clear_if(GREATER, diff)
        emit.xor(left + k, GREATER)


def odd_even_sort(emit):
    def exchange(i, j):
        a, b = WORDS + WIDTH * i, WORDS + WIDTH * j
        compare(emit, a, b)
        emit.push(GREATER)
        for k in range(WIDTH):
            emit.xor(COMPARE_WORK + k, a + k)
            emit.xor(COMPARE_WORK + k, b + k)
        emit.pop()

    def merge(first, size, gap):
        step = 2 * gap
        if step == size:
            exchange(first, first + gap)
        else:
            merge(first, size, step)
            merge(first + gap, size, step)
            for i in range(first + gap, first + size - gap, step):
                exchange(i, i + gap)

    def sort(first, size):
        if size > 1:
            sort(first, size // 2)
            sort(first + size // 2, size // 2)
            merge(first, size, 1)

    sort(0, PADDED)


def increment(emit, word):
    for k in range(WIDTH - 1):
        emit.push(word + k)
    emit.flip(word + WIDTH - 1)
    for k in reversed(range(WIDTH - 1)):
        emit.pop()
        emit.flip(word + k)


def select_mode(emit, roots=ROOTS, *, anchor=False):
    """Scan sorted runs, giving either the zero value or every value one bonus."""
    for i in range(roots):
        word = WORDS + WIDTH * i
        emit.one(RUN)
        if i:
            for k in range(WIDTH):
                emit.zero(DIFF)
                emit.xor(word + k, DIFF)
                emit.xor(word - WIDTH + k, DIFF)
                emit.clear_if(RUN, DIFF)
            emit.flip(RUN)
        emit.push(RUN)
        for k in range(WIDTH):
            emit.zero(COUNT + k)
        emit.one(COUNT)
        if not anchor:
            for k in range(WIDTH):
                emit.clear_if(COUNT, word + k)
        emit.pop()
        emit.flip(RUN)
        emit.push(RUN)
        increment(emit, COUNT)
        emit.pop()
        compare(emit, COUNT, BEST)
        emit.push(GREATER)
        emit.copy_word(COUNT, BEST)
        emit.copy_word(word, SELECTED)
        emit.pop()


def gauges(emit, restore=False):
    for k in range(WIDTH):
        emit.xor(LAMBDA + k, 1330 * WIDTH + k)
        emit.xor(MU + k, k)
        if restore:
            emit.zero(LAMBDA + k)
            emit.zero(MU + k)


def emit_selector(stream):
    emit = Classical(stream)
    prepare_residuals(emit)
    for i in range(ROOTS):
        emit.copy_word(NORMAL + WIDTH * i, WORDS + WIDTH * i)
    for bit in range(WORDS + WIDTH * ROOTS, SELECTED):
        emit.one(bit)
    for base in (SELECTED, BEST):
        for k in range(WIDTH):
            emit.zero(base + k)
    odd_even_sort(emit)
    select_mode(emit)
    emit.copy_word(SELECTED, LAMBDA)
    for k in range(WIDTH):
        emit.zero(MU + k)
    emit.copy_word(BEST, SCORE)
    for bits in (range(WORDS, LAMBDA), range(SCORE, CACHE),
                 range(COMPARE_WORK, COMPARE_WORK + WIDTH)):
        for bit in bits:
            emit.zero(bit)
    gauges(emit)


def inverse_rows(rows):
    matrix = [row | (1 << (WIDTH + i)) for i, row in enumerate(rows)]
    for i in range(WIDTH):
        pivot = next((j for j in range(i, WIDTH) if matrix[j] >> i & 1), None)
        if pivot is None:
            raise ValueError("Singular root-zero response")
        matrix[i], matrix[pivot] = matrix[pivot], matrix[i]
        for j in range(WIDTH):
            if i != j and matrix[j] >> i & 1:
                matrix[j] ^= matrix[i]
    return [row >> WIDTH for row in matrix]


def xor_mapped(emit, source, target, rows):
    for j, mask in enumerate(rows):
        while mask:
            low = mask & -mask
            emit.xor(source + low.bit_length() - 1, target + j)
            mask ^= low


def residual_responses():
    responses = [None] * ROOTS
    for index, word, rows in matrix_rows():
        if word == 0:
            responses[index] = rows
    if any(rows is None for rows in responses):
        raise ValueError("Missing root-zero response")
    return responses


def emit_gauge_search(stream):
    """Search gauge pairs that cancel the residual at one of eight anchors."""
    emit = Classical(stream)
    responses = residual_responses()
    work = COMPARE_WORK + WIDTH
    prepare_residuals(emit)

    def fill_padding(length):
        for bit in range(WORDS + WIDTH * length, SELECTED):
            emit.one(bit)

    def find_mode(length, anchor=False):
        fill_padding(length)
        for k in range(WIDTH):
            emit.zero(BEST + k)
            emit.zero(SELECTED + k)
        odd_even_sort(emit)
        select_mode(emit, length, anchor=anchor)

    for i in range(ROOTS):
        emit.copy_word(NORMAL + WIDTH * i, WORDS + WIDTH * i)
    find_mode(ROOTS)
    emit.copy_word(SELECTED, LAMBDA)
    increment(emit, BEST)
    emit.copy_word(BEST, SCORE)
    for k in range(WIDTH):
        emit.zero(MU + k)

    for pivot in ((179 * i) % ROOTS for i in range(8)):
        # Eliminating lambda with the anchor equation leaves one candidate mu per root.
        anchor_word = NORMAL + WIDTH * pivot
        slot = 0
        for i, response in enumerate(responses):
            if i == pivot:
                continue
            dest = WORDS + WIDTH * slot
            emit.copy_word(NORMAL + WIDTH * i, work)
            for k in range(WIDTH):
                emit.xor(anchor_word + k, work + k)
                emit.zero(dest + k)
            difference = [a ^ b for a, b in zip(response, responses[pivot], strict=True)]
            xor_mapped(emit, work, dest, inverse_rows(difference))
            slot += 1
        for k in range(WIDTH):
            emit.zero(WORDS + WIDTH * slot + k)
            emit.zero(WORDS + WIDTH * (slot + 1) + k)
        # Count one more skipped phase block for each zero gauge.
        xor_mapped(emit, anchor_word, WORDS + WIDTH * (slot + 1), inverse_rows(responses[pivot]))
        find_mode(slot + 2, anchor=True)
        compare(emit, BEST, SCORE)
        emit.push(GREATER)
        emit.copy_word(BEST, SCORE)
        emit.copy_word(SELECTED, MU)
        emit.copy_word(anchor_word, LAMBDA)
        xor_mapped(emit, MU, LAMBDA, responses[pivot])
        emit.pop()

    for bits in (range(WORDS, LAMBDA), range(SCORE, CACHE),
                 range(COMPARE_WORK, work + WIDTH)):
        for bit in bits:
            emit.zero(bit)
    gauges(emit)


def emit_lambda_phase(stream):
    """Map the stored gauge through the inverse root-1330 phase response."""
    inverse_columns = (3993, 2861, 3364, 232, 3325, 4092, 18, 666, 2395, 1827, 164, 3119)
    emit = Classical(stream)
    for k, mask in enumerate(inverse_columns):
        for j in range(WIDTH):
            if mask >> j & 1:
                emit.xor(LAMBDA + k, 49146 + j)
