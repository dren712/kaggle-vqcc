import argparse
import itertools
import json
from functools import cache
from pathlib import Path


def router():
    from pysat.card import CardEnc, EncType
    from pysat.formula import IDPool
    from pysat.solvers import Solver

    size, flags, max_shift = 26, 4, 10
    half = size // 2
    # Liston's six reflection centres constrain the candidate matchings, not their switches or controls.
    centres = (10, 1, 5, 2, 3, 4)
    penultimate, final = 2 * centres[-1], 2 * centres[-1] + 1
    pool = IDPool()
    clauses, enabled, controls, active = [], [], {}, {}
    for step, centre in enumerate(centres):
        for a in range(half):
            b = (centre - a) % half
            if a >= b:
                continue
            bits = controls[step, a, b] = [pool.id() for _ in range(flags)]
            present = pool.id()
            enabled.append(present)
            clauses.append([-present, *bits])
            clauses.extend([-bit, present] for bit in bits)
            for shift in range(1, max_shift + 1):
                on = active[step, a, shift] = pool.id()
                support = [bit for j, bit in enumerate(bits) if shift >> j & 1]
                for state in range(1 << len(support)):
                    clause = [-bit if state >> j & 1 else bit for j, bit in enumerate(support)]
                    clauses.append([*clause, on if state.bit_count() & 1 else -on])
    clauses.extend(CardEnc.atmost(enabled, 23, vpool=pool, encoding=EncType.seqcounter).clauses)

    for shift in range(1, max_shift + 1):
        for start in range(half):
            end = (2 * start + shift) % size
            target = ((final - end) % size if shift & 1 else end) // 2
            paths = [(start, ())]
            for step, centre in enumerate(centres):
                next_paths = []
                for a, cond in paths:
                    b = (centre - a) % half
                    if a == b:
                        next_paths.append((a, cond))
                    else:
                        on = active[step, min(a, b), shift]
                        next_paths.extend(((a, (*cond, -on)), (b, (*cond, on))))
                paths = next_paths
            valid = [cond for end, cond in paths if end == target]
            if len(valid) == 1:
                clauses.extend([lit] for lit in valid[0])
            else:
                selectors = [pool.id() for _ in valid]
                for select, cond in zip(selectors, valid):
                    clauses.extend([-select, lit] for lit in cond)
                clauses.append(selectors)

    with Solver(name="cadical195", bootstrap_with=clauses) as solver:
        solver.configure({"seed": 0})
        solver.conf_budget(100_000)
        if solver.solve_limited() is not True:
            raise RuntimeError("no 23-pair coset router found within the solver budget")
        model = {lit for lit in solver.get_model() if lit > 0}
    layers = [[] for _ in centres]
    for (step, a, b), bits in controls.items():
        mask = sum(1 << j for j, bit in enumerate(bits) if bit in model)
        if mask:
            for offset in (0, half):
                u, v = sorted(((2 * a + offset) % size, (2 * b + offset) % size))
                layers[step].append((u, v, mask))
    layers.append([(a, (final - a) % size, 1) for a in range(size) if a < (final - a) % size])
    order = [penultimate // 2]
    for i in range(size - 1):
        centre = penultimate if i & 1 else final
        order.append((centre - order[-1]) % size)
    assert len(set(order)) == size
    for exponent in range(max_shift + 1):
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
    return factor_masks(interpolate(rows, n), n)


def factor_masks(masks, n):
    gates, output = [], []
    prefix = {}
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


def share_terms(parts, n, nout):
    gates, outputs, products = [], [set() for _ in range(nout)], {}
    for masks, targets in parts:
        program = factor_masks(masks, n)
        indices = list(range(n))
        for gate in program["gates"]:
            key = tuple(sorted(tuple(sorted(indices[i] for i in gate[side])) for side in ("left", "right")))
            if key not in products:
                products[key] = n + len(gates)
                gates.append(dict(left=list(key[0]), right=list(key[1])))
            indices.append(products[key])
        out = set()
        for i in program["outputs"][0]:
            out ^= {indices[i] if i >= 0 else -1}
        for target in targets:
            outputs[target] ^= out
    return dict(gates=gates, outputs=[sorted(out) for out in outputs], shared=1)


def shared_table_stages(values, nout, scratch, schedule):
    nin = (len(values) - 1).bit_length()
    all_bits = frozenset(range(nout))

    @cache
    def solve(done, need_share):
        if done == all_bits:
            return None if need_share else (0, [])
        known = sorted(done)
        n = nin + len(known)
        bits = sorted(all_bits - done)
        best = None
        cols = [row | (sum((v >> k & 1) << j for j, k in enumerate(known)) << nin)
                for row, v in enumerate(values)]
        inputs, outputs = list(range(nin)), list(range(nin, n))
        orders = [inputs + outputs, inputs[::-1] + outputs]
        if known:
            orders.extend([outputs + inputs, outputs + inputs[::-1]])
        for order in orders:
            keys = [sum((col >> i & 1) << j for j, i in enumerate(order)) for col in cols]
            polys = {b: set(interpolate(dict(zip(keys, (v >> b & 1 for v in values))), n)) for b in bits}
            for size in (1, 2):
                for targets in itertools.combinations(bits, size):
                    if size == 1:
                        partitions = [(polys[targets[0]], (0,))]
                    else:
                        a, b = (polys[i] for i in targets)
                        partitions = [(a - b, (0,)), (b - a, (1,)), (a & b, (0, 1))]
                    program = share_terms(partitions, n, size)

                    def remap(i):
                        return order[i] if 0 <= i < n else i

                    program["gates"] = [{side: [remap(i) for i in form] for side, form in gate.items()}
                                        for gate in program["gates"]]
                    program["outputs"] = [[remap(i) for i in form] for form in program["outputs"]]
                    sched = schedule(program, n, scratch + len(bits) - size)
                    if sched is None:
                        continue
                    common = 0
                    if size == 2:
                        cones = [set(out) for out in program["outputs"]]
                        for i in reversed(range(n, n + len(program["gates"]))):
                            for cone in cones:
                                if i in cone:
                                    cone.update(j for side in program["gates"][i - n].values() for j in side if j >= n)
                        common = sum(i >= n for i in cones[0] & cones[1])
                    rest = solve(done.union(targets), need_share and not common)
                    if rest is None:
                        continue
                    cost = sched[0] + rest[0]
                    if best is None or cost < best[0]:
                        best = cost, [[list(targets), known, program], *rest[1]]
        return best

    solution = solve(frozenset(), True) or solve(frozenset(), False)
    assert solution is not None, "no shared table schedule within the scratch budget"
    return solution[1]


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
