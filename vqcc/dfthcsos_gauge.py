"""Reduce the DF-THC LCU norm without changing its angle words."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar


def minimize_lcu_gauge(weights, end_weights, sweeps):
    """Orthogonally rotate each ensemble's weights and identity coefficient."""
    combined = np.concatenate((weights, end_weights[:, None, :]), axis=1)
    grid = np.linspace(-np.pi / 4, np.pi / 4, 17)
    sin, cos = np.sin(grid)[:, None], np.cos(grid)[:, None]

    for block in combined:
        for _ in range(sweeps):
            changed = False
            for i in range(block.shape[1] - 1):
                for j in range(i + 1, block.shape[1]):
                    a, b = block[:, i].copy(), block[:, j].copy()

                    def objective(theta):
                        s, c = np.sin(theta), np.cos(theta)
                        return np.abs(c * a + s * b).sum()**2 + np.abs(c * b - s * a).sum()**2

                    scores = np.abs(cos * a + sin * b).sum(axis=1)**2
                    scores += np.abs(cos * b - sin * a).sum(axis=1)**2
                    k = int(np.argmin(scores))
                    result = minimize_scalar(
                        objective, method="bounded",
                        bounds=(grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]),
                    )
                    angle = result.x if result.fun < scores[k] else grid[k]
                    if objective(angle) < scores[len(grid) // 2] * (1 - 1e-12):
                        s, c = np.sin(angle), np.cos(angle)
                        block[:, i], block[:, j] = c * a + s * b, c * b - s * a
                        changed = True
            if not changed:
                break
    return combined[:, :-1, :], combined[:, -1, :]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sweeps", type=int, default=4)
    args = parser.parse_args()
    if args.sweeps < 1:
        parser.error("--sweeps must be positive")
    with np.load(args.input) as archive:
        arrays = dict(archive)
    arrays["W"], arrays["H2_I"] = minimize_lcu_gauge(arrays["W"], arrays["H2_I"], args.sweeps)
    with args.output.open("xb") as output:
        np.savez(output, **arrays)


if __name__ == "__main__":
    main()
