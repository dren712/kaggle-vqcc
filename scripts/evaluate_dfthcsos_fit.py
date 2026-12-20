"""Quantize a continuous DF-THC fit and screen its circuit cost with the verifier."""

import argparse
import json
from pathlib import Path

import numpy as np

from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors
from dfthcsos.verify import evaluate_circuits, evaluate_words, load_inputs, passes_accuracy
from vqcc.dfthcsos_circuits import write_angle_k_family
from vqcc.dfthcsos_factorize import angle_archive, balanced_tree, dictionary, encode_vectors, unpack_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--brot", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--shots-per-address", type=int, default=1)
    args = parser.parse_args()
    if not 1 <= args.brot <= 53 or min(args.batch_size, args.shots_per_address) < 1:
        parser.error("brot must be in [1, 53]; batch size and shots must be positive")
    submission = args.out / "submission.npz"
    if submission.exists():
        raise FileExistsError(submission)
    inputs = load_inputs(args.fit)
    n = inputs.num_orbitals
    edges = balanced_tree(n)
    two = encode_vectors(inputs.params["U"].reshape(-1, n), edges, args.brot)
    decoded = reconstruct_u_vectors(two / (1 << (args.brot - 1)), edges)
    decoded /= np.linalg.norm(decoded, axis=-1, keepdims=True)
    decoded = decoded.reshape(inputs.params["U"].shape)
    x = inputs.w.swapaxes(-1, -2) @ dictionary(decoded)
    h = (
        inputs.ref["h1_thc"] - 0.5 * inputs.ref["electrons"] * inputs.S
        + inputs.beta_1 * np.eye(n) - unpack_pairs(inputs.W.ravel() @ x.reshape(inputs.W.size, -1), n)
    )
    one = encode_vectors(np.linalg.eigh(h)[1].T, edges, args.brot)
    words = np.vstack((one, two))
    metrics = evaluate_words(inputs, words, edges, args.brot)
    if not passes_accuracy(metrics):
        print(json.dumps({"status": "FAIL", "metrics": metrics}, indent=2))
        return 1

    family = write_angle_k_family(words, args.brot, args.batch_size, args.out)
    np.savez(submission, **{**inputs.params, "U": decoded, **angle_archive(words, edges, args.brot)})
    result = evaluate_circuits(load_inputs(submission), family, edges,
                               shots_per_address=args.shots_per_address)
    del result["angle_words"]
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
