"""Run the official verifiers on a submission directory and print the competition score."""
import argparse
import dataclasses
import importlib.util
import json
import math
import sys
from pathlib import Path

import kickmix as km

REFERENCE = {'invsqrt': 2076774.233715282, 'dqi': 24439474177519.598, 'dfthcsos': 3355599588.3155365}
INVSQRT_BATCH = 84  # divides the 3,133,452 legal inputs


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _circuit(sub: Path, stem: str) -> km.Circuit:
    for ext in ('kmb', 'kmx'):
        p = sub / f'{stem}.{ext}'
        if p.exists():
            return km.Circuit.from_file(str(p), format=ext)
    raise FileNotFoundError(f'{stem}.kmb/.kmx not in {sub}')


def verify_all(sub: Path, verifiers: Path, tasks, *, shots_per_x=None, dqi_shots=None, salt='', workers=None):
    results = {}
    if 'invsqrt' in tasks:
        V = _load(verifiers / 'invsqrt' / 'verify_submission_invsqrt.py', 'vqcc_v_invsqrt')
        spec = V.ProblemSpecInvSqrt.benchmark_instance()
        if shots_per_x:
            spec = dataclasses.replace(spec, shots_per_x=shots_per_x)
        results['invsqrt'] = V.verify(_circuit(sub, 'invsqrt'), spec, salt=salt,
                                      batch_size=INVSQRT_BATCH, max_workers=workers)
    if 'dqi' in tasks:
        V = _load(verifiers / 'dqi' / 'verify_submission_dqi.py', 'vqcc_v_dqi')
        spec = V.ProblemSpecDQI.benchmark_instance()
        if dqi_shots:
            spec = dataclasses.replace(spec, num_shots=dqi_shots)
        results['dqi'] = V.verify(_circuit(sub, 'dqi'), spec, salt=salt, max_workers=workers)
    if 'dfthcsos' in tasks:
        V = _load(verifiers / 'dfthcsos' / 'verify.py', 'vqcc_v_dfthcsos')
        results['dfthcsos'] = V.verify(str(sub / 'dfthcsos'), salt=salt)
    return results


def summarize(results) -> dict:
    out = {k: {'cost': r['score'], 'ratio': REFERENCE[k] / r['score']} for k, r in results.items()}
    if len(out) == 3:
        out['score'] = math.prod(v['ratio'] for v in out.values()) ** (1 / 3)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('submission', type=Path)
    ap.add_argument('--verifiers', type=Path, default=Path('data/verifiers'))
    ap.add_argument('--tasks', default='invsqrt,dqi,dfthcsos')
    ap.add_argument('--shots-per-x', type=int, help='invsqrt shots per x (official: 64)')
    ap.add_argument('--dqi-shots', type=int, help='DQI shots (official: 102400)')
    ap.add_argument('--salt', default='')
    ap.add_argument('--workers', type=int)
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    tasks = [t.strip() for t in a.tasks.split(',') if t.strip()]
    bad = set(tasks) - set(REFERENCE)
    if bad or not tasks:
        ap.error(f'--tasks must name some of {sorted(REFERENCE)}, got {a.tasks!r}')
    res = verify_all(a.submission, a.verifiers, tasks, shots_per_x=a.shots_per_x,
                     dqi_shots=a.dqi_shots, salt=a.salt, workers=a.workers)
    summary = summarize(res)
    if a.out:
        a.out.write_text(json.dumps({'results': res, 'summary': summary}, indent=1, default=str))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
