"""Package a submission directory into the zip layout Kaggle expects."""
import argparse
import re
import zipfile
from pathlib import Path


def check_layout(sub: Path) -> list[Path]:
    files = []
    for stem in ('invsqrt', 'dqi'):
        found = [sub / f'{stem}.{e}' for e in ('kmb', 'kmx') if (sub / f'{stem}.{e}').is_file()]
        if len(found) != 1:
            raise ValueError(f'need exactly one {stem}.kmb/.kmx, found {found}')
        files += found
    d = sub / 'dfthcsos'
    angles = sorted((p for p in d.iterdir() if re.fullmatch(r'angle_k_\d+\.km[bx]', p.name)),
                    key=lambda p: int(p.stem.split('_')[-1]))
    idx = [int(p.stem.split('_')[-1]) for p in angles]
    if idx != list(range(len(idx))) or not idx:
        raise ValueError(f'angle_k_* must be numbered 0..n-1 without gaps, got {idx}')
    if not (d / 'submission.npz').is_file():
        raise ValueError('dfthcsos/submission.npz missing')
    return files + angles + [d / 'submission.npz']


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('submission', type=Path)
    ap.add_argument('out', type=Path)
    a = ap.parse_args()
    files = check_layout(a.submission)
    with zipfile.ZipFile(a.out, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for p in files:
            zf.write(p, p.relative_to(a.submission).as_posix())
    print(f'wrote {a.out} ({len(files)} files, {a.out.stat().st_size / 2**20:.1f} MiB)')


if __name__ == '__main__':
    main()
