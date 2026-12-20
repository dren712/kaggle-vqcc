"""Round DF-THC angle columns to the coarsest grids the accuracy test allows.

A word bit that is zero in every row costs the ANGLE loaders nothing, so each
angle column is rounded to a multiple of ``2**shift``. The shifts are chosen
from the measured error_2 sensitivity of each column, the one-body rows are
re-solved for the rounded two-body rows and kept at full precision, and the
official verifier's word metrics decide how far the rounding goes.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import evaluate_words, load_inputs, passes_accuracy
from vqcc.dfthcsos_circuits import canonical_angle_gauge, write_angle_k_family
from vqcc.dfthcsos_factorize import dictionary, encode_vectors, unpack_pairs

PROBE_SHIFT = 3


def round_columns(words, shifts, brot):
    """Round column ``k`` of ``words`` to the nearest multiple of ``2**shifts[k]``."""
    words = np.asarray(words, dtype=np.int64)
    shifts = np.asarray(shifts, dtype=np.int64)
    if words.ndim != 2 or shifts.shape != (words.shape[1],):
        raise ValueError("shifts must have one entry per angle column")
    if shifts.min(initial=0) < 0 or shifts.max(initial=0) >= brot:
        raise ValueError("shifts must be in [0, brot)")
    half = (1 << shifts) >> 1
    return (((words + half) >> shifts) << shifts) & ((1 << brot) - 1)


def allocate_shifts(sensitivity, budget, max_shift):
    """Spend ``budget`` on shifts, taking the cheapest next bit first.

    ``sensitivity[k]`` is the cost of ``PROBE_SHIFT`` on column ``k``; each
    further bit is modelled as four times the cost.
    """
    sensitivity = np.asarray(sensitivity, dtype=float)
    shifts = np.zeros(len(sensitivity), dtype=np.int64)

    def cost(k, shift):
        return sensitivity[k] * 4.0 ** (shift - PROBE_SHIFT) if shift else 0.0

    while True:
        steps = [
            (cost(k, shifts[k] + 1) - cost(k, shifts[k]), k)
            for k in range(len(shifts)) if shifts[k] < max_shift
        ]
        if not steps:
            return shifts
        step, k = min(steps)
        if step > budget:
            return shifts
        budget -= step
        shifts[k] += 1


def one_body_words(inputs, two_body, edges, brot):
    """Angle words of the one-body eigenvectors implied by the two-body rows."""
    n = inputs.num_orbitals
    leaves = reconstruct_u_vectors(two_body / (1 << (brot - 1)), edges)
    leaves /= np.linalg.norm(leaves, axis=-1, keepdims=True)
    x = inputs.w.swapaxes(-1, -2) @ dictionary(leaves.reshape(inputs.params["U"].shape))
    h = (
        inputs.ref["h1_thc"] - 0.5 * inputs.ref["electrons"] * inputs.S
        + inputs.beta_1 * np.eye(n) - unpack_pairs(inputs.W.ravel() @ x.reshape(inputs.W.size, -1), n)
    )
    return encode_vectors(np.linalg.eigh(h)[1].T, edges, brot)


def plant_low_bits(inputs, words, edges, brot, max_error_2, steps=10):
    """Return ``(words, shifts, metrics)`` for the coarsest passing rounding."""
    n = inputs.num_orbitals
    words = canonical_angle_gauge(words, edges, brot)
    one, two = words[:n], words[n:]

    def table(shifts, resolve=True):
        rounded = round_columns(two, shifts, brot)
        top = one_body_words(inputs, rounded, edges, brot) if resolve else one
        return canonical_angle_gauge(np.vstack((top, rounded)), edges, brot)

    def metrics(candidate):
        return evaluate_words(inputs, candidate, edges, brot)

    def passes(m):
        return passes_accuracy(m) and m["error_2"] <= max_error_2

    best = (words, np.zeros(two.shape[1], dtype=np.int64), metrics(words))
    if not passes(best[2]):
        raise ValueError("input table does not pass accuracy")
    base = best[2]["error_2"] ** 2
    sensitivity = np.empty(two.shape[1])
    for k in range(two.shape[1]):
        shifts = np.zeros(two.shape[1], dtype=np.int64)
        shifts[k] = min(PROBE_SHIFT, brot - 1)
        sensitivity[k] = max(metrics(table(shifts, resolve=False))["error_2"] ** 2 - base, 1e-12)
    low, high = 0.0, 2 * (max_error_2**2 - base)
    for _ in range(steps):
        budget = (low + high) / 2
        shifts = allocate_shifts(sensitivity, budget, brot - 1)
        candidate = table(shifts)
        m = metrics(candidate)
        if passes(m):
            low, best = budget, (candidate, shifts, m)
        else:
            high = budget
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="submission .npz with angle_words and tree_edges")
    parser.add_argument("directory", type=Path, help="output submission directory")
    parser.add_argument("--brot", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--max-error-2", type=float, default=0.0199,
                        help="largest accepted error_2 in Hartree (default: 0.0199)")
    args = parser.parse_args()
    submission = args.directory / "submission.npz"
    if submission.exists():
        parser.error(f"submission file already exists: {submission}")
    inputs = load_inputs(args.input)
    with np.load(args.input, allow_pickle=False) as archive:
        arrays = dict(archive)
    edges = arrays["tree_edges"]
    words, shifts, metrics = plant_low_bits(
        inputs, arrays["angle_words"], edges, args.brot, args.max_error_2)
    paths = write_angle_k_family(words, args.brot, args.batch_size, args.directory)
    np.savez(submission, **{**arrays, "angle_words": words})
    print(json.dumps({"circuits": len(paths), "shifts": shifts.tolist(),
                      "zero_bits": int(shifts.sum()), "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
