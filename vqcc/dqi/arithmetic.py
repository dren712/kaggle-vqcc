"""Lower binary rank-one products in the four physical D16 register layouts."""
import json
from pathlib import Path


def masks(path):
    with path.open(encoding="ascii") as source:
        for line in source:
            if line.strip() and not line.startswith("#"):
                yield tuple(int(x, 16) for x in line.split())


def support(mask, wires):
    if mask <= 0 or mask.bit_length() > len(wires):
        raise ValueError(f"Invalid mask {mask:x} for {len(wires)} wires")
    return {wire for i, wire in enumerate(wires) if mask >> i & 1}


def product_term(stream, lhs, rhs, outputs):
    """Add parity(lhs) AND parity(rhs) to each selected output over GF(2)."""
    a = min(lhs)
    # Once a holds lhs parity, compensate its old coordinate in the second form.
    if a in rhs:
        rhs = rhs ^ (lhs - {a})
    b = min(rhs - {a})
    target = min(outputs)

    basis = [(source, a) for source in sorted(lhs - {a})]
    basis.extend((source, b) for source in sorted(rhs - {b}))
    basis.extend((target, dest) for dest in sorted(outputs - {target}))
    setup = [f"CX q{x} q{y}\n".encode() for x, y in basis]
    stream.writelines(setup)
    stream.write(f"CCX q{a} q{b} q{target}\n".encode())
    stream.writelines(reversed(setup))


def emit_product(stream, path: Path):
    wiring = json.loads(path.read_text())
    inputs, outputs = wiring["input_wires"], wiring["output_wires"]
    if set(inputs) & set(outputs):
        raise ValueError(f"Overlapping input and output registers in {path.name}")
    arguments = masks(path.parent / wiring["input_forms"])
    destinations = masks(path.parent / wiring["output_forms"])
    for (left, right), (out,) in zip(arguments, destinations, strict=True):
        product_term(stream, support(left, inputs), support(right, inputs), support(out, outputs))
