import json
import sys
from pathlib import Path

import numpy as np

from invsqrt_fc2_patch_h1c import opts
from r37_inv_40_ref import h_table, stage_ref
import r57_inv_arch2_model as model


def correction(o, effective):
    return dict(o, cubtab=[5, effective.tolist()])


def main(cfg, targets, output):
    cfg = json.loads(Path(cfg).read_text())
    o = opts(cfg)
    o.pop("cubtab", None)
    n, k, d, _, y = model.chain_y({})
    u, _ = stage_ref(y, o)
    t = y >> 9
    group = np.where(t < 0, ~t, t) >> (o["nb"] - 5)
    sign = np.where(t < 0, -1, 1)
    target = np.load(targets, allow_pickle=False)
    tgt, tol = target["target"], target["tol"].astype(float)
    codes = np.arange(32)
    carry = np.zeros(32, dtype=np.int64)
    for j in o.get("cubcin", []):
        carry ^= (codes >> j) & 1
    rows = [np.flatnonzero(group == j) for j in codes]
    _, nominal, _ = model.DC.ring_fast(model.main_word(u, d, {}), k, 26)
    nominal = np.array(nominal, dtype=np.uint64)

    def evaluate(word, shift, aim, *, bits=False):
        f, _, fixed = model.DC.ring_fast(word, shift, 26)
        for a, r in zip(aim, f):
            fixed[r != 0] += a
        return (fixed, f) if bits else fixed

    def fit(table):
        word = model.main_word(u + sign * table[group], d, {})
        phases, f = evaluate(word, k, nominal, bits=True)
        err = (phases - tgt).view(np.int64).astype(float)
        return model.DC.lp_dv(err, tol, f)

    def select(angles):
        table = []
        margins = []
        for j, row in enumerate(rows):
            if not len(row):
                table.append(0)
                margins.append(float("inf"))
                continue
            candidates = []
            for val in range(int(carry[j]), int(carry[j]) + 32):
                word = model.main_word(u[row] + sign[row] * val, d[row], {})
                phase = evaluate(word, k[row], angles)
                errors = (phase - tgt[row]).view(np.int64).astype(float)
                candidates.append((np.min(tol[row] - np.abs(errors)), -val))
            margin, value = max(candidates)
            table.append(-value)
            margins.append(margin)
        return np.array(table), min(margins)

    angles = nominal
    for iteration in range(12):
        table, before = select(angles)
        margin, _, _, dv = fit(table)
        print(iteration, table.tolist(), before, margin, flush=True)
        if margin > 0:
            stored = table - carry
            assert 16 <= stored.max() < 32 and stored.min() >= 0
            Path(output).write_text(json.dumps([5, stored.tolist()]) + "\n")
            tab = h_table(correction(o, table))
            np.savez(Path(output).with_suffix(".npz"), h=np.concatenate([tab[1, ::-1], tab[0]]),
                     seen=np.ones(2 << o["nb"], dtype=bool))
            break
        angles = nominal + dv.astype(np.int64).astype(np.uint64)
    else:
        raise SystemExit("No positive-margin cubic table")


if __name__ == "__main__":
    main(*sys.argv[3:])
