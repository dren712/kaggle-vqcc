import json
import os
import re
import site
import subprocess
import sys
from pathlib import Path


def isolated_command(path, *args):
    user_site = site.getusersitepackages() if site.ENABLE_USER_SITE else ""
    bootstrap = (
        "import runpy, site, sys; "
        "user_site = sys.argv.pop(1); "
        "user_site and site.addsitedir(user_site); "
        "sys.argv.pop(0); "
        "runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    return [sys.executable, "-I", "-c", bootstrap, user_site, str(path), *map(str, args)]


def main(out, tools, spec, source, angles, config):
    out.mkdir(exist_ok=True)
    cfg = json.loads(config.read_text())
    cfg.pop("r91_splitdebt", None)
    for i in range(2):
        placeholder = out / f"placeholder-{i}.json"
        placeholder.write_text(json.dumps(dict(forms=[[[f"v{k}"], 0] for k in range(3)],
                                               quad=[], lin=["v6"] if i else [], const=0)))
        cfg["_fc18m9"] = str(placeholder)
        cfg_file = out / f"cfg-{i}.json"
        cfg_file.write_text(json.dumps(cfg))
        env = dict(os.environ, FC18_M9DBG="1")
        with (out / f"emit-{i}.log").open("w") as log:
            subprocess.run(isolated_command(tools / "r64_inv_stack_xcrun.py", "emit",
                            source, out / f"emit-{i}", angles, cfg_file),
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    top, d, v, t = re.findall(
        r"FC18-M9 wires: top (\d+) t8 \d+ d (\d+) v (\[[^]]*\]) tgt (\[[^]]*\])",
        (out / "emit-0.log").read_text(),
    )[-1]
    roles = {f"v{i}": wire for i, wire in enumerate(json.loads(v)[:7])}
    roles["d"] = int(d)
    roles.update({f"t{i}": wire for i, wire in enumerate(json.loads(t)[:8])})
    subprocess.run(isolated_command(spec, tools, *(out / f"emit-{i}" / "invsqrt.kmx" for i in range(2)),
                    top, json.dumps(roles), out / "spec.json"), check=True)
    subprocess.run(isolated_command(tools / "invsqrt_fc_s18m9q.py", out / "spec.json",
                    "v4^d", "v4^v5^t7^d^1", "v3^v4", ",".join(f"{r}={r}" for r in roles),
                    out / "device.json"), check=True)
    cfg["_fc18m9"] = str(out / "device.json")
    (out / "cfg.json").write_text(json.dumps(cfg))


if __name__ == "__main__":
    main(*(Path(p).resolve() for p in sys.argv[1:]))
