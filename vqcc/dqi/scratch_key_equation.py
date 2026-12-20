"""Fraction-free Berlekamp–Massey reference and coefficient arithmetic."""
from functools import cache
from typing import NamedTuple

from arithmetic import product_term, support
from scratch_chien import ORDER, WIDTH, alpha_power, multiply


class ProductCount(NamedTuple):
    discrepancy: int
    scaling: int
    shifted: int
    evaluator: int


def key_equation(syndromes):
    """Return the projective locator, evaluator, and direct-schedule product count."""
    locator, previous = [1], [1]
    length, shift, pivot = 0, 1, 1
    discrepancy_products = scaling_products = shifted_products = evaluator_products = 0
    for k, syndrome in enumerate(syndromes):
        discrepancy = multiply(locator[0], syndrome)
        discrepancy_products += length + 1
        for i in range(1, length + 1):
            discrepancy ^= multiply(locator[i], syndromes[k - i])
        if discrepancy == 0:
            shift += 1
            continue
        grow = 2 * length <= k
        old = locator.copy() if grow else None
        scaling_products += len(locator)
        shifted_products += len(previous)
        for i in range(len(locator)):
            locator[i] = multiply(pivot, locator[i])
        locator.extend([0] * max(0, shift + len(previous) - len(locator)))
        for i, coefficient in enumerate(previous, shift):
            locator[i] ^= multiply(discrepancy, coefficient)
        if grow:
            previous, pivot = old, discrepancy
            length, shift = k + 1 - length, 1
        else:
            shift += 1
    evaluator = [0] * length
    for i in range(length):
        for j in range(i + 1):
            evaluator[i] ^= multiply(locator[j], syndromes[i - j])
            evaluator_products += 1
    count = ProductCount(discrepancy_products, scaling_products, shifted_products, evaluator_products)
    return tuple(locator), tuple(evaluator), count


def evaluate(coefficients, point):
    value = 0
    for coefficient in reversed(coefficients):
        value = multiply(value, point) ^ coefficient
    return value


def derivative(coefficients):
    """Formal derivative in characteristic two, in ascending degree order."""
    return tuple(value if i & 1 else 0 for i, value in enumerate(coefficients[1:], 1))


def _mul8(a, b):
    product = 0
    while b:
        if b & 1:
            product ^= a
        b >>= 1
        a <<= 1
        if a & 8:
            a ^= 0b1011
    return product


def _small_tensor():
    for omitted in range(1, 8):
        forms = tuple(i for i in range(1, 8) if i != omitted)
        pivots = {}
        for i in (1, 2, 4):
            for j in (1, 2, 4):
                lhs = sum(1 << k for k, mask in enumerate(forms)
                          if (mask & i) and (mask & j))
                rhs = _mul8(i, j)
                while lhs and lhs.bit_length() in pivots:
                    mask, value = pivots[lhs.bit_length()]
                    lhs ^= mask
                    rhs ^= value
                if lhs:
                    pivots[lhs.bit_length()] = lhs, rhs
                elif rhs:
                    break
            else:
                continue
            break
        else:
            outputs = []
            for k in range(6):
                mask, value = pivots[k + 1]
                for j in range(k):
                    if mask >> j & 1:
                        value ^= outputs[j]
                outputs.append(value)
            return tuple(zip(forms, outputs, strict=True))
    raise ValueError("No six-product GF(8) tensor")


@cache
def multiplication_terms():
    """Interpolate the product of two cubic GF(8) polynomials at seven sites."""
    for i in range(1, 7):
        g = alpha_power(i * (ORDER // 7))
        square = multiply(g, g)
        if multiply(square, g) ^ g ^ 1 == 0:
            subfield = tuple((1 if x & 1 else 0) ^ (g if x & 2 else 0)
                              ^ (square if x & 4 else 0) for x in range(8))
            break
    else:
        raise ValueError("GF(8) embedding not found")

    coordinates = {0: 0}
    for i in range(4):
        for j in range(3):
            bit = 1 << (3 * i + j)
            image = multiply(alpha_power(i), subfield[1 << j])
            coordinates.update({value ^ image: field_word | bit
                                for value, field_word in coordinates.items()})
    if len(coordinates) != ORDER + 1:
        raise ValueError("Invalid extension basis")

    def evaluate_at(word, point):
        result = 0
        for i in range(3, -1, -1):
            result = _mul8(result, point) ^ ((word >> (3 * i)) & 7)
        return result

    terms = []
    small = _small_tensor()
    for p in range(7):
        weight = 1
        for q in range(7):
            if p != q:
                inverse = next(x for x in range(1, 8) if _mul8(p ^ q, x) == 1)
                weight = multiply(weight, multiply(2 ^ subfield[q], subfield[inverse]))
        values = [evaluate_at(coordinates[1 << i], p) for i in range(WIDTH)]
        for form, output in small:
            mask = sum(((form & value).bit_count() & 1) << i for i, value in enumerate(values))
            terms.append((mask, mask, multiply(weight, subfield[output])))
    return tuple(terms)


def emit_product_accumulate(stream, lhs, rhs, target):
    """Emit target ^= lhs * rhs, preserving both inputs and using no ancilla."""
    wires = [q for word in (lhs, rhs, target) for q in word]
    if any(len(word) != WIDTH for word in (lhs, rhs, target)) or len(set(wires)) != len(wires):
        raise ValueError("Product needs three disjoint field words")
    for a, b, out in multiplication_terms():
        product_term(stream, support(a, lhs), support(b, rhs), support(out, target))


def emit_product_phase(stream, lhs, rhs, masks):
    """Apply the parity of the field product against a classical mask."""
    if (any(len(word) != WIDTH for word in (lhs, rhs, masks))
            or len(set((*lhs, *rhs))) != 2 * WIDTH):
        raise ValueError("Product phase needs disjoint field words")

    def emit(line):
        stream.write((line + "\n").encode("ascii"))

    for a, b, mask in multiplication_terms():
        left, *left_rest = sorted(support(a, lhs))
        right, *right_rest = sorted(support(b, rhs))
        basis = [(q, left) for q in left_rest] + [(q, right) for q in right_rest]
        for src, dst in basis:
            emit(f"CX q{src} q{dst}")
        for outcome in sorted(support(mask, masks)):
            emit(f"CZ q{left} q{right} if b{outcome}")
        for src, dst in reversed(basis):
            emit(f"CX q{src} q{dst}")


def emit_erase_products(stream, operands, target, outcomes):
    """Erase target=sum(lhs*rhs) with HMR and classically controlled CZs."""
    operands = tuple(operands)
    reserved = set(target)
    if (len(target) != WIDTH or len(reserved) != WIDTH
            or len(outcomes) != WIDTH or len(set(outcomes)) != WIDTH):
        raise ValueError("Erase needs a field word and distinct outcome bits")
    for lhs, rhs in operands:
        wires = [*lhs, *rhs, *target]
        if len(lhs) != WIDTH or len(rhs) != WIDTH or len(set(wires)) != len(wires):
            raise ValueError("Each erase term needs disjoint words")

    def emit(line):
        stream.write((line + "\n").encode("ascii"))

    for q, b in zip(target, outcomes, strict=True):
        emit(f"HMR q{q} b{b}")
    for lhs, rhs in operands:
        emit_product_phase(stream, lhs, rhs, outcomes)
    for b in outcomes:
        emit(f"BIT_STORE0 b{b}")


def emit_coefficient_update(stream, coefficient, previous, pivot, inverse, discrepancy, scratch,
                            outcomes):
    """Overwrite C with b*C + d*B; b*b_inverse == 1, scratch enters and leaves zero."""
    words = coefficient, previous, pivot, inverse, discrepancy, scratch
    wires = [q for word in words for q in word]
    if (any(len(word) != WIDTH for word in words) or len(set(wires)) != len(wires)
            or len(outcomes) != WIDTH or len(set(outcomes)) != WIDTH):
        raise ValueError("Coefficient update needs six disjoint field words")
    emit_product_accumulate(stream, pivot, coefficient, scratch)
    emit_erase_products(stream, ((inverse, scratch),), coefficient, outcomes)
    for a, b in zip(coefficient, scratch, strict=True):
        stream.write(f"SWAP q{a} q{b}\n".encode("ascii"))
    emit_product_accumulate(stream, discrepancy, previous, coefficient)
