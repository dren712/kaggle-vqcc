# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 the authors of this kit. Licensed under the Apache License, Version 2.0 (../../LICENSE).
"""Regenerate the m9 spec (input of tools/invsqrt_fc_s18m9q.py) from an emit of the patched source.
Locates row 24's m9 HMR as the last HMR on wire TOP before the first op where the emit with a placeholder device and the
emit without the "_fc18m9" key differ; simulates (bundle's invsqrt_gen_circ.Sim, outcomes 0, as m9frame) to that HMR and
writes the measured wire as a function of the generator's 16 role wires (names = roles, so ROLEMAP is the identity).
  m9spec.py TOOLS KMX_DUMMY KMX_NOKEY TOP ROLES(json name->wire) OUT.json"""
import json, sys
import numpy as np
tools, kd, kn, top, roles, out = sys.argv[1:7]
sys.path.insert(0, tools)
import invsqrt_gen_circ as C, invsqrt_lib as L
top = int(top); roles = json.loads(roles)
_, od = L.parse_kmx(kd); _, on = L.parse_kmx(kn)
od = [o for o in od if o[0] != "INFO_TAG"]; on = [o for o in on if o[0] != "INFO_TAG"]
first = next(i for i in range(min(len(od), len(on))) if od[i] != on[i])
hm = max(i for i in range(first) if od[i][0] == "HMR" and od[i][1][0] == top)
print("first differing op", first, "HMR at", hm, od[hm], "ops between:", od[hm + 1:first][:6])
n = 3133452
xs = np.arange(1, n + 1, dtype=np.uint64)
nq = 1 + max(q for op in od for q in op[1])
sim = C.Sim(xs, nq, hmr="zero")
sim.run(od, 0, hm)
names = list(roles)
cols = [C.unpack(sim.q[roles[k]], n).astype(np.int64) for k in names]
tg = C.unpack(sim.q[top], n).astype(np.int64)
key = np.zeros(n, dtype=np.int64)
for j, c in enumerate(cols):
    key |= c << j
o = np.argsort(key, kind="stable"); ks, ts = key[o], tg[o]
st = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
mx, mn = np.maximum.reduceat(ts, st), np.minimum.reduceat(ts, st)
print("patterns", len(st), "function:", bool(np.array_equal(mx, mn)))
# rank of the quadratic monomial matrix on the reached patterns (137 = unique Q)
import itertools
m = len(names); mons = [()] + [(j,) for j in range(m)] + list(itertools.combinations(range(m), 2))
piv = {}
for p in ks[st].tolist():
    b = [(p >> j) & 1 for j in range(m)]
    vec = sum(1 << i for i, mm in enumerate(mons) if all(b[j] for j in mm))
    while vec:
        h = vec.bit_length() - 1
        if h not in piv: piv[h] = vec; break
        vec ^= piv[h]
print("monomial rank", len(piv), "of", len(mons))
json.dump(dict(inputs=names, rows=list(zip(ks[st].tolist(), mn.tolist())), target="q%d" % top, op=hm), open(out, "w"))
print("spec", out)
