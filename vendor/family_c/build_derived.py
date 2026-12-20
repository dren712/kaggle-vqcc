import json
import os
import shutil
import site
import subprocess
import sys
from pathlib import Path

from derive_m9 import isolated_command

POOLS = {
    "q18": "q17,w20,w21,w22,w23,w24,w25",
    "q19": "q18,w21,w22,w23,w24,w25",
    "q20": "q18,q19,w23,w24,w25",
    "q21": "q20,w24,w25",
    "w22": "q16,q17,q18,q19,q20,q21,w21",
    "w23": "q17,q18,q19,q20,q21,w22",
    "w24": "q18,q19,q20,q21,w23",
}


def configure(source, tools, recipe, out):
    sys.path[:0] = [str(source), str(tools)]
    from derive_logic import folded_values, router, shared_table_stages, staged, table_stages
    from invsqrt_fc2_patch_h1c import active_parts, opts
    from invsqrt_fk_angles import reference
    from invsqrt_fw_chiprog import schedule_shared_terms
    from fit_cubic import main as fit
    from derive_chi import programs
    from r57_inv_arch2_model import chain_y
    from r63_inv_ghost_state import build, problem, replay, col

    cfg = json.loads(recipe.read_text())
    cfg.pop("r91_splitdebt", None)
    cfg.pop("_fc18m9", None)
    cfg.pop("fc2_src", None)
    reference(out / "ref_all.npz")
    fit(recipe, out / "ref_all.npz", out / "cubic.json")
    o = opts(cfg)
    o["cubtab"] = json.loads((out / "cubic.json").read_text())
    o["cubprog"] = str(out / "cubic-program.json")
    o["cubphase"] = "staged"
    (out / "cubic-program.json").write_text(json.dumps(table_stages(o["cubtab"][1], 5)))
    sw = o["sw"]
    values = folded_values(o, active_parts(o))
    sw["vals"] = values
    sw["stages"] = shared_table_stages(values, 6, scratch=2, schedule=schedule_shared_terms)
    sw["clear"] = table_stages(values, 6, cleanup=True, serial=True)
    sw.pop("prog", None)
    sw["span"] = 0
    *_, y = chain_y({})
    o["chi_programs"], _ = programs(o, y)
    cfg["h1c"] = o
    names, code, *_ = build(out / "cubic.npz")
    stage_dir = source / "fcsup"
    stage_dir.mkdir(exist_ok=True)
    for name, pool in POOLS.items():
        truth = out / f"{name}-truth.json"
        problem(names, code, name, pool.split(","), truth)
        if name[0] == "q" or name == "w22":
            prog = staged(json.loads(truth.read_text()), group=True)
            assert (replay(names, code, prog)[0] == col(names, code, name)).all()
            destination = stage_dir / f"sc8_{name}.prog.json" if name[0] == "q" else out / "w22.json"
            destination.write_text(json.dumps(prog))
        else:
            shape = {"w23": "5:2", "w24": "3:2"}[name]
            path = out / f"{name}.json"
            subprocess.run([sys.executable, "-u", str(tools / "inv_i39_ssat.py"), shape, str(truth),
                            "solver=cadical195", "seed=0", "conflicts=1000000", f"name={name}", f"out={path}"],
                           check=True)
            prog = json.loads(path.read_text())
            assert (replay(names, code, prog)[0] == col(names, code, name)).all()
    cfg["_w22ret"] = str(out / "w22.json")
    cfg["_m7progs"] = {str(i - 1): str(out / f"w{i}.json") for i in (23, 24)}
    (out / "config.json").write_text(json.dumps(cfg))
    (out / "router.json").write_text(json.dumps(router()))
    (out / "nominal.json").write_text(json.dumps({
        "ang": [1 << (p + 28) for p in range(27)],
        "feat": [(1 << (p + 54)) - (1 << (p + 28)) for p in range(7)],
    }))


def main(out):
    here = Path(__file__).resolve()
    tools = here.parent / "tools"
    recipe = here.parent / "recipe.json"
    spec = tools / "m9spec.py"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir()
    source = out / "source"
    shutil.copytree(here.parent / "source", source)
    env = dict(os.environ, HOME=str(out), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               NUMBA_CACHE_DIR=str(out / "numba"), PYTHONPATH=os.pathsep.join(map(str, (source, tools))),
               S5LEND="1", R41_XT="MAIN", C1ADD="1", C1PRED="ctop", C1UNDO="1", C1MIX="1",
               C1CCZ="1", C1MIXBEST="1", FCGEN="7,3,0;9,3,1", R41_XC="DIV1", FXACCCAP="30",
               R55_NET=str(out / "router.json"), I39_CAPS="MAIN=40,MAIN2=40")
    if site.ENABLE_USER_SITE:
        env["PYTHONUSERBASE"] = site.getuserbase()
    else:
        env["PYTHONNOUSERSITE"] = "1"

    def run(path, *args, isolated=False):
        command = isolated_command(path, *args) if isolated else [sys.executable, str(path), *map(str, args)]
        subprocess.run(command, env=env, check=True)

    run(source / "invsqrt_fc_narrow.py", "r32cache")
    run(here, source, tools, recipe, out, "configure")
    work = out / "m9"
    run(here.with_name("derive_m9.py"), work, tools, spec, source, out / "nominal.json", out / "config.json")
    run(tools / "r64_inv_stack_xcrun.py", "emit", source, out / "raw", out / "nominal.json",
        work / "cfg.json", isolated=True)
    angle = tools / "invsqrt_fk_angles.py"
    run(angle, "extract", out / "raw" / "invsqrt.kmx", out / "phase.npz")
    run(angle, "lp", out / "phase.npz", "start=10000", "rounds=20")
    run(angle, "apply", out / "raw" / "invsqrt.kmx", out / "phase.angles.json", out / "invsqrt.kmx", out / "invsqrt.kmb")


if __name__ == "__main__":
    if sys.argv[-1] == "configure":
        configure(*(Path(p).resolve() for p in sys.argv[1:5]))
    else:
        if len(sys.argv) != 2:
            raise SystemExit("usage: build_derived.py OUTPUT_DIRECTORY")
        main(Path(sys.argv[1]).resolve())
