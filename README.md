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

### Inverse-square-root generator prototype

The generator computes a fixed-point piecewise quadratic from source, with no
public circuit files as inputs. It normalizes in radix 4, uses measured carry
cleanup and reuses carry ancillas between blocks, then applies phase rotations
to the computed word and reverses the arithmetic.

```bash
python -m vqcc.invsqrt invsqrt.kmb
python -m vqcc.invsqrt invsqrt-repeat.kmb
diff -s invsqrt.kmb invsqrt-repeat.kmb
bash scripts/verify_invsqrt.sh invsqrt.kmb --batch-size 6132
```

Two independent generations with Kickmix 0.1 were byte-identical (SHA-256
`e93dd63c0d63a0d1f9af50e54c93d62772434400f3a46533ca225ddd7e9de821`).
The official verifier passed on all 3,133,452 inputs with 64 shots per input:
cost **456,606.45499**, **84 qubits**, **5,164 Toffolis** and **38 rotations**.
This is **7.595915×** the public target of 60,112.10585, not an improvement over it.
Use `--shots-per-x 1` for that quicker check; the script defaults to 64 shots per input.

### In-place arithmetic rebuild (work in progress)

`vqcc/invsqrt_recurrence.py` emits the radix-4 normalization, centered
digit-by-digit square root, and two corrective divisions used by the public
family-C approach. The [published root construction](https://www.kaggle.com/code/manwithacat/vqcc-invsqrt-the-square-root-stage-opened-up)
describes the interface from the square root to the divisions. The arithmetic
uses measured temporary-AND cleanup where scratch fits and in-place carries
where it does not. This part takes **36 qubits** and **950 Toffoli-like
operations** for the forward and inverse stages combined.

```bash
python -m unittest vqcc.test_invsqrt_recurrence
```

The test checks the exponent, signed centered remainder, divisor, both division
words, and a clean inverse with no residual phase. The inverse here is the
arithmetic stage's inverse, **not** the final seven-predicate shift. The
higher-order correction, final reciprocal division, and 33-rotation phase
router are not integrated, so this module does not yet replace the complete
interpolation prototype above or produce a verifier submission.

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
