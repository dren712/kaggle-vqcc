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

### Recurrence-based inverse-square-root generator

`vqcc/invsqrt_recurrence.py` emits a complete circuit without reading a public
circuit file. It uses radix-4 normalization and the
[published centered square-root recurrence](https://www.kaggle.com/code/manwithacat/vqcc-invsqrt-the-square-root-stage-opened-up),
followed by two corrective divisions, a higher-order correction on the signed
digits, and the final reciprocal division. The correction changes parity basis
in place and reuses temporary-AND carries through measurement-based cleanup.
The circuit applies 33 rotations with fitted phase angles, then reverses the
route and arithmetic to restore the input and clear scratch.

```bash
python -m vqcc.invsqrt_recurrence invsqrt.kmb
python -m vqcc.invsqrt_recurrence invsqrt-repeat.kmb
diff -s invsqrt.kmb invsqrt-repeat.kmb
bash scripts/verify_invsqrt.sh invsqrt.kmb --batch-size 6132
python -m unittest vqcc.test_invsqrt_recurrence -v
```

The official verifier returned **PASS** on **200,540,928 shots**: score
**161,435.7489051457**, **53 qubits**, **2,814 Toffolis**, and **33 rotations**.
That is **2.685578×** the public target of 60,112.10585. Two independent
generations were byte-identical (SHA-256
`b1103dfc05ad3f79fe5aed767fcbfa7f91c7a298cb2131ac7f8411efd537c600`).

This is not the 36-qubit apex layout. The first two divisions fit within 36
qubits, but the full circuit uses 53. The final division alone holds 42 live
lanes (including its sign extension), and the correction's adders raise the
peak to 53. Phase routing uses a cyclic rotation controlled by the four
exponent bits and ten wrap thresholds, not the published seven-predicate
network.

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
