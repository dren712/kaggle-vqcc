import argparse
import itertools
import json
from pathlib import Path


def router(size=26, flags=4):
    layers = []
    centre = 1
    for j in range(flags + 1):
        mask = (1 << (j - 1) if j else 0) ^ (1 << j if j < flags else 0)
        layers.append([(a, (centre - a) % size, mask) for a in range(size)
                       if a < (centre - a) % size])
        centre += 1 << j
    order = [1]
    while len(order) < size:
        left = (1 - order[-1]) % size
        if left not in order:
            order.append(left)
        right = (2 - order[-1]) % size
        if right not in order:
            order.append(right)
    for exponent in range(1 << flags):
        positions = list(range(size))
        for layer in layers:
            for a, b, mask in layer:
                if (exponent & mask).bit_count() & 1:
                    positions[a], positions[b] = positions[b], positions[a]
        assert positions == [(j - exponent) % size for j in range(size)]
    return dict(layers=layers, order=order)


def interpolate(rows, n):
    points = sorted(rows)
    rhs = sum(rows[p] << i for i, p in enumerate(points))
    basis = {}
    for degree in range(n + 1):
        for indices in itertools.combinations(range(n), degree):
            mask = sum(1 << j for j in indices)
            column = sum(1 << i for i, p in enumerate(points) if p & mask == mask)
            code = 1 << mask
            while column:
                pivot = column.bit_length() - 1
                if pivot not in basis:
                    basis[pivot] = column, code
                    break
                v, c = basis[pivot]
                column ^= v
                code ^= c
        solution = 0
        remainder = rhs
        while remainder and remainder.bit_length() - 1 in basis:
            v, c = basis[remainder.bit_length() - 1]
            remainder ^= v
            solution ^= c
        if not remainder:
            return [mask for mask in range(1 << n) if solution >> mask & 1]
    raise AssertionError("inconsistent truth rows")


def staged(spec, *, group=False):
    columns = [int(v["tt"], 16) for v in spec["inputs"]]
    target = int(spec["target"], 16)
    rows = {
        sum(((c >> i) & 1) << j for j, c in enumerate(columns)): (target >> i) & 1
        for i in range(spec["rows"])
    }
    assert len(rows) == spec["rows"]
    names = [v["name"] for v in spec["inputs"]]
    n = len(names)
    stages, affine = [], []
    masks = interpolate(rows, n)
    affine = [m.bit_length() - 1 for m in masks if m.bit_count() <= 1]
    products = {m for m in masks if m.bit_count() > 1}
    while products:
        choices = {}
        for m in sorted(products):
            vars_ = [j for j in range(n) if m >> j & 1]
            for j in vars_:
                choices.setdefault(m ^ (1 << j), []).append(j)
        if group:
            prefix, factors = max(choices.items(), key=lambda kv: (len(kv[1]), -kv[0]))
        else:
            first = min(products)
            j = first.bit_length() - 1
            prefix, factors = first ^ (1 << j), [j]
        variables = [[j] for j in range(n) if prefix >> j & 1] + [factors]
        gates = [dict(left=variables[0], right=variables[1])]
        for j, v in enumerate(variables[2:]):
            gates.append(dict(left=[n + j], right=v))
        stages.append(dict(gates=gates, internal=len(gates) - 1, out=[]))
        products.difference_update(prefix | (1 << j) for j in factors)
    if not stages:
        stages.append(dict(gates=[], internal=0, out=[]))
    stages[0]["out"] = affine
    for p, expected in rows.items():
        value = 0
        for s in stages:
            values = [(p >> j) & 1 for j in range(n)]
            for g in s["gates"]:
                values.append((sum(values[j] for j in g["left"]) & 1) &
                              (sum(values[j] for j in g["right"]) & 1))
            value ^= sum(1 if j < 0 else values[j] for j in s["out"]) & 1
            if s["gates"]:
                value ^= values[-1]
        assert value == expected
    return dict(inputs=names, internal=0, stages=stages, outputs=[[]], target_name=spec["target_name"])


def flat(rows, n):
    gates = []
    products = {}

    def emit(masks):
        affine = {mask.bit_length() - 1 for mask in masks if mask.bit_count() <= 1}
        nonlinear = [mask for mask in masks if mask.bit_count() > 1]
        while nonlinear:
            i = max(range(n), key=lambda j: (sum(bool(t >> j & 1) for t in nonlinear), -j))
            bit = 1 << i
            factor = emit([m ^ bit for m in nonlinear if m & bit])
            key = (i, tuple(sorted(factor - {-1})))
            if key not in products:
                products[key] = n + len(gates)
                gates.append(dict(left=[i], right=list(key[1])))
            affine ^= {products[key]}
            if -1 in factor:
                affine ^= {i}
            nonlinear = [m for m in nonlinear if not m & bit]
        return affine

    output = sorted(emit(interpolate(rows, n)))
    return dict(gates=gates, outputs=[output])


def factored_terms(rows, n):
    gates, output = [], []
    prefix = {}
    masks = interpolate(rows, n)
    remaining = {m for m in masks if m.bit_count() > 1}
    terms = [[[m.bit_length() - 1]] for m in masks if m.bit_count() <= 1]
    while remaining:
        choices = {}
        for m in sorted(remaining):
            for i in range(n):
                if m >> i & 1:
                    choices.setdefault(m ^ (1 << i), []).append(i)
        common, factors = max(choices.items(), key=lambda kv: (
            (len(kv[1]) - 1) * kv[0].bit_count(), -kv[0]))
        terms.append([[i] for i in range(n) if common >> i & 1] + [factors])
        remaining.difference_update(common | (1 << i) for i in factors)
    for factors in terms:
        lhs = factors[0][0]
        for rhs in factors[1:]:
            key = (lhs, tuple(rhs))
            if key not in prefix:
                prefix[key] = n + len(gates)
                gates.append({"left": [lhs], "right": rhs})
            lhs = prefix[key]
        output.append(lhs)
    return dict(gates=gates, outputs=[output], serial=1)


def table_stages(values, nout, *, cleanup=False, serial=False):
    nin = (len(values) - 1).bit_length()
    remaining = set(range(nout))
    finished = set()
    result = []
    while remaining:
        options = []
        for bit in sorted(remaining):
            known = sorted((remaining - {bit}) if cleanup else finished)
            rows = {
                pattern | (sum(((v >> k) & 1) << j for j, k in enumerate(known)) << nin): (v >> bit) & 1
                for pattern, v in enumerate(values)
            }
            n = nin + len(known)
            if serial:
                program = factored_terms(rows, n)
                depths = [0] * n
                for gate in program["gates"]:
                    depths.append(1 + max(depths[j] for j in gate["left"] + gate["right"]))
                cost = sum(depths[j] - bool(cleanup and j >= n) for j in program["outputs"][0] if j >= 0)
            else:
                program = flat(rows, n)
                cost = len(program["gates"])
            names = set(range(nin, nin + len(known)))
            used = {
                j
                for controls in [g[s] for g in program["gates"] for s in ("left", "right")] + program["outputs"]
                for j in controls
                if j in names
            }
            mapping = {j: nin + i for i, j in enumerate(sorted(used))}
            removed = len(names - used)

            def renumber(indices):
                return [mapping[j] if j in names else j - removed if j >= nin + len(known) else j for j in indices]

            program["gates"] = [{s: renumber(g[s]) for s in ("left", "right")} for g in program["gates"]]
            program["outputs"] = [renumber(p) for p in program["outputs"]]
            options.append((cost, bit, [known[j - nin] for j in sorted(used)], program))
        _, bit, given, program = min(options)
        result.append([bit, given, program])
        remaining.remove(bit)
        finished.add(bit)
    return result


def folded_columns(o, parts):
    sw = o["sw"]
    lo = int(sw.get("lo", 2))
    merged = set(o["merge"])
    return [
        (p, [i - lo, j - lo]) for i, j, p in parts
        if (p - i == j - 8 and (j in merged or (sw.get("row7") and j == 7)))
        or (p - i == j - 9 and j - 1 in merged)
    ] + [(0, [i - lo for i in form]) for form in sw["fold"]]


def folded_values(o, parts):
    sw = o["sw"]
    lo = int(sw.get("lo", 2))
    columns = folded_columns(o, parts)
    vals = []
    for r in range(1 << int(sw["nin"])):
        def parity(form):
            return sum((r >> j) & 1 for j in form) & 1
        total = sum(parity(form) << p for p, form in columns)
        vals.append(((total + 1) >> 1) - parity([j - lo for j in sw.get("cinp", [])]))
    return vals


def folded_program(o, parts, network):
    sw = o["sw"]
    lo = int(sw.get("lo", 2))
    columns = [[] for _ in range(8)]
    for p, form in folded_columns(o, parts):
        columns[p].append(frozenset(form))
    net = network(sw["nin"])
    one = frozenset([-1])

    def product(a, b):
        a0, b0 = a - one, b - one
        result = net.AND(a0, b0) if a0 and b0 else frozenset()
        if -1 in a:
            result ^= b0
        if -1 in b:
            result ^= a0
        if -1 in a and -1 in b:
            result ^= one
        return result

    columns[0].append(one)
    outputs = []
    for col in range(len(columns) - 1):
        live = columns[col]
        while len(live) > 2:
            a, b, c = live[:3]
            live[:3] = [a ^ b ^ c]
            columns[col + 1].append(product(a ^ c, b ^ c) ^ c)
        if len(live) == 2:
            a, b = live
            columns[col + 1].append(product(a, b))
            live[:] = [a ^ b]
        outputs.append(live[0] if live else frozenset())
    borrow = frozenset(j - lo for j in sw["cinp"])
    bits = []
    for bit in outputs[1:]:
        bits.append(sorted(bit ^ borrow))
        borrow = product(borrow, bit ^ one)
    return dict(gates=net.gates, outputs=bits)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--truth", type=Path)
    args = parser.parse_args()
    result = staged(json.loads(args.truth.read_text())) if args.truth else router()
    args.output.write_text(json.dumps(result, indent=1) + "\n")
