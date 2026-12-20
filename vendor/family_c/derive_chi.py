import json
import sys
from pathlib import Path

import numpy as np

from derive_logic import flat
from invsqrt_fc2_patch_h1c import opts
from r37_inv_40_ref import stage_ref
from r57_inv_arch2_model import chain_y


def programs(o, y):
    n, vals = o["cubtab"]
    table = [v + (sum((i >> k) & 1 for k in o["cubcin"]) & 1) for i, v in enumerate(vals)]
    u, carry = stage_ref(y, dict(o, cubtab=[n, table]))
    nb = o["nb"]
    l = ((u >> 7) & 3) | ((carry & 1) << 2)
    chi = carry >> 1

    def key(a):
        return ((np.where(a < 0, ~(a >> 9), a >> 9) >> (nb - 4)) & 15) | (l << 4)

    control = {}
    forward = {}
    for values, target in ((key(y), forward), (key(u), control)):
        for code in np.unique((values << 2) | chi):
            k, v = divmod(int(code), 4)
            assert target.setdefault(k, v) == v
    for k, v in forward.items():
        assert control.setdefault(k, v) == v
    out1 = {k: v & 1 for k, v in control.items()}
    out2 = {k | ((v & 1) << 7): v >> 1 for k, v in control.items()}
    p1 = flat(out1, 7)
    p2 = flat(out2, 8)
    return [p1, p2], control


if __name__ == "__main__":
    cfg, out = map(Path, sys.argv[3:])
    *_, y = chain_y({})
    out_programs, care = programs(opts(json.loads(cfg.read_text())), y)
    print("chi", len(care), "patterns, gate counts", [len(p["gates"]) for p in out_programs])
    out.write_text(json.dumps(out_programs))
