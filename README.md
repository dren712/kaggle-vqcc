# Google Verifiable Quantum Circuit Compilation (Kaggle)

Tooling for [the competition](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation).

## Setup

```bash
pip install kickmix numpy scipy
uv tool install kaggle --with six          # Kaggle CLI 2.x reads KAGGLE_API_TOKEN
kaggle competitions download -c google-verifiable-quantum-circuit-compilation -p data && (cd data && unzip -q *.zip)
scripts/fetch_public.sh                     # public baseline artifacts -> public/
```

Submitting needs the Kaggle account to be identity-verified (kaggle.com/settings); otherwise `CreateSubmission` returns 403.

## Usage

```bash
python -m vqcc.verify_all <submission_dir> [--shots-per-x 1] [--dqi-shots 4096]   # official verifiers + score
python -m vqcc.make_zip <submission_dir> submission.zip                           # checks layout, writes zip
kaggle competitions submit -c google-verifiable-quantum-circuit-compilation -f submission.zip -m "..."
```

Full verification uses 64 shots per x for invsqrt (about 200M shots) and 102,400 shots for DQI.

### Generate a DF-THC submission

```bash
PYTHONPATH=data/verifiers python -m vqcc.dfthcsos_factorize candidate/dfthcsos --emit-circuits
python -m vqcc.verify_all candidate --tasks dfthcsos
```

The generator writes `submission.npz` and `angle_k_*.kmb`; omit
`--emit-circuits` and pass an NPZ path to write only the factorization.
It writes the candidate even when the accuracy targets are missed, then
reports `FAIL` and exits nonzero. The default fit is experimental and is
not known to pass the verifier or beat the public baseline.
Quantized archives store `tree_edges` and `angle_words` in verifier order:
the first `N` rows are one-body vectors, followed by `R × B` leaf rows in
block-major order. The Boolean `zero_angle_mask` marks zero words, and
`zero_vector_mask` marks mathematically zero decoded orbital coordinates,
including quadrantal rotations that may leave floating-point roundoff.

To run just the continuous fit with PyTorch (tested version: 2.5.1;
use a CUDA build for GPU runs), set `--backend auto` for CUDA when available
or CPU otherwise. Use `--backend cuda` to require a GPU. For example:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 PYTHONPATH=data/verifiers \
  python -m vqcc.dfthcsos_factorize continuous.npz --backend auto --continuous-only \
  --r 9 --b 127 --c 45 --seed 0 --iters 3000
```

This reports `continuous_error_2_mHa` and the official vector evaluator's
`lambda_eff`. The NPZ contains unquantized factors, not circuits. Resume the
Gram fit with `--initial-factors continuous.npz`; omit `--continuous-only` to
run the existing CPU energy optimization, angle quantization and refit after
the Gram fit. Add `--adam-iterations N` to warm up with Adam before L-BFGS.
To reproduce factors exactly, keep the same command, reference data, device,
thread settings and software versions; CPU and GPU results can differ.

## Score

Score = geometric mean over tasks of `reference_cost / cost`.

| Task | Cost | Reference | Public best (apex, LB 33.636) | Ratio |
|---|---|---|---|---|
| invsqrt | Q × (Toffoli + T/4) | 2,076,774 (Q 260) | 60,112 (Q 36, 1,669.8 Toffoli-eq) | 34.55 |
| dqi | R(ε₊) × Q² × Toffoli | 2.444e13 (Q 1,893) | 3.05e11 (Q 900, 316k Toffoli) | 80.1 |
| dfthcsos | λ_eff × Toffoli × Q | 3.356e9 (Q 730) | 2.441e8 (Q 405, 12,862 Toffoli, λ_eff 46.862) | 13.75 |

The public leaderboard top is 36.40, so the product of ratios has to improve about 27% over the public baseline.

## Prize eligibility

The host requires winners to provide a generator that reproduces the exact submitted circuits. Public `.kmb`
files are only used here as a baseline; the generators under `vqcc/` are the path to an eligible submission.
