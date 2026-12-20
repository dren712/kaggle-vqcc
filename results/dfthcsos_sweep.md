# FeMoCo DF-THC sweep

Runs used a Tesla T4 (driver 580.196.07), Python 3.10, PyTorch 2.5.1+cu121,
NumPy 2.2.6, SciPy 1.15.3, and kickmix 1.0.0. The reference is the
competition archive's FCIDUMP and fixed shifts. Continuous metrics are
float64 and do not include angular quantization.

| R | B | C | Seed | L-BFGS budget | Adam steps | Start | Rank floor (mHa) | Initial error₂ (mHa) | Continuous error₂ (mHa) | Continuous λ_eff |
|--:|--:|--:|--:|--:|--:|:--|--:|--:|--:|--:|
| 8 | 200 | 48 | 0 | 3000 | 0 | spectral | 4.984117 | 917.609076 | 39.901386 | 105.116022 |
| 9 | 127 | 45 | 0 | 3000 | 0 | spectral | 3.895500 | 1336.589647 | 53.865432 | 93.965514 |
| 9 | 127 | 45 | 0 | 2000 | 0 | warm from 3000-step row | 3.895500 | 53.865432 | 42.925064 | 94.858068 |
| 9 | 127 | 45 | 0 | 7000 | 0 | warm from 2000-step row, sparsity 0 | 3.895500 | 42.925064 | 32.271411 | 104.853871 |
| 9 | 127 | 45 | 0 | 6000 | 0 | warm from 2000-step row, sparsity 1e-5 | 3.895500 | 42.925064 | 32.444156 | 53.202072 |
| 9 | 127 | 45 | 0 | 12000 | 0 | warm from 6000-step row, sparsity 3e-6 | 3.895500 | 32.444156 | 25.121324 | 51.752035 |
| 9 | 127 | 45 | 0 | 12000 | 0 | warm from 3e-6 row, sparsity 1e-6 | 3.895500 | 25.121324 | 22.782202 | 52.071213 |
| 9 | 127 | 45 | 0 | 16000 | 0 | warm from 1e-6 row, sparsity 3e-7 | 3.895500 | 22.782202 | 21.267387 | 52.775359 |
| 9 | 127 | 45 | 0 | 22000 | 0 | warm from 3e-7 row, sparsity 5e-8 | 3.895499 | 21.267387 | 20.411681 | 54.089959 |
| 9 | 127 | 45 | 0 | 26000 | 0 | warm from 5e-8 row, sparsity 1e-8 | 3.895499 | 20.411681 | 20.322013 | 54.251261 |
| 9 | 127 | 45 | 0 | 28000 | 0 | warm from 1e-8 row, sparsity 0 | 3.895499 | 20.322013 | 20.321934 | 54.254390 |
| 9 | 127 | 45 | 0 | 12000 | 0 | warm from 3e-6 row, joint offsets, sparsity 1e-6 | 3.895500 | 25.121324 | 25.157698 | 50.653603 |
| 9 | 127 | 45 | 1 | 2500 | 600 | spectral | 3.895500 | 1336.589647 | 49.377079 | 95.628102 |
| 9 | 127 | 50 | 2 | 11000 | 600 | spectral, sparsity 5e-6 | 2.296247 | 1501.511761 | 29.913901 | 52.454551 |
| 9 | 192 | 50 | 0 | 3000 | 400 | spectral | 2.296247 | 958.300160 | 32.475180 | 104.599175 |
| 10 | 127 | 45 | 1 | 10500 | 500 | spectral, sparsity 5e-6 | 2.296247 | 1462.269326 | 27.289689 | 52.229232 |
| 10 | 127 | 45 | 0 | 10000 | 0 | expanded 1e-6 apex row, sparsity 7e-7 | 2.296247 | 22.782202 | 21.809833 | 52.074223 |
| 10 | 127 | 45 | 0 | 14000 | 0 | warm from preceding row, sparsity 2e-7 | 2.296247 | 21.809833 | 20.811530 | 53.119873 |
| 10 | 160 | 45 | 0 | 14000 | 0 | expanded 10000-step 10-block row, sparsity 2e-7 | 2.296247 | 21.809833 | 16.226074 | 52.753788 |
| 9 | 160 | 45 | 0 | 14000 | 0 | appended zero-weight leaves to the `1e-8` apex row, sparsity 2e-7 | 3.895499 | 20.322013 | 15.656340 | 54.505620 |
| 10 | 127 | 45 | 0 | 22000 | 0 | warm from 20.811530 mHa row, sparsity 2e-8 | 2.296247 | 20.811530 | 20.236096 | 54.860613 |
| 9 | 127 | 45 | 0 | 16000 | 1400 | warm from unpenalized apex row, sparsity 1e-8 | 3.895499 | 20.321934 | 20.310078 | 54.285953 |
| 10 | 127 | 45 | 0 | 16000 | 1400 | warm from 22000-step row, sparsity 1e-8 | 2.296247 | 20.236096 | 20.212753 | 54.881251 |
| 10 | 127 | 40 | 0 | 14000 | 0 | truncated ensemble rank, sparsity 2e-7 | 4.125368 | 79.713194 | 23.668593 | 58.312150 |
| 10 | 160 | 40 | 0 | 14000 | 0 | truncated ensemble rank, sparsity 2e-7 | 4.125368 | 74.297854 | 17.877466 | 57.130352 |
| 10 | 160 | 36 | 0 | 14000 | 0 | truncated ensemble rank, sparsity 2e-7 | 6.675631 | 128.547004 | 21.659646 | 58.475921 |
| 12 | 160 | 45 | 0 | 3000 | 0 | spectral | 0.864122 | 1103.973210 | 37.484177 | 97.363515 |
| 12 | 160 | 45 | 0 | 10000 | 0 | expanded 1e-6 apex row, sparsity 7e-7 | 0.864122 | 22.782202 | 17.680975 | 52.251019 |
| 12 | 160 | 45 | 0 | 14000 | 0 | warm from preceding row, sparsity 1e-7 | 0.864121 | 17.680975 | 15.844658 | 53.025561 |
| 16 | 200 | 45 | 0 | 3500 | 500 | spectral | 0.327567 | 797.910616 | 23.720532 | 97.103003 |
| 16 | 200 | 45 | 0 | 2500 | 0 | warm from 3500-step row | 0.327567 | 23.720532 | 18.820176 | 96.373347 |
| 16 | 200 | 45 | 0 | not retained | 0 | warm from gauge-polished archive, sparsity 3e-6 | 0.327566 | 19.061637 | 18.333314 | 53.914861 |
| 80 | 250 | 4 | 0 | 12 | 0 | spectral | 11.743128 | 59.083250 | 48.066294 | 77.384896 |
| 160 | 152 | 2 | 0 | 1 | 0 | spectral | 11.743128 | 11.743137 | 11.743141 | 117.309157 |
| 290 | 76 | 1 | 0 | 1 | 0 | spectral | 19.858426 | 19.858426 | 19.858428 | 117.629988 |
| 300 | 76 | 1 | 0 | 1 | 0 | spectral | 16.697068 | 16.697068 | 16.697070 | 116.299556 |
| 320 | 48 | 1 | 0 | 1 | 0 | spectral | 11.743128 | 4756.231325 | 4736.114821 | 707.386942 |
| 320 | 60 | 1 | 0 | 1 | 0 | spectral | 11.743128 | 3112.233989 | 3100.772304 | 542.753934 |
| 320 | 76 | 1 | 0 | 1 | 0 | spectral | 11.743128 | 11.743128 | 11.743131 | 118.498869 |
| 320 | 76 | 1 | 0 | 1 | 0 | spectral repeat | 11.743128 | 11.743128 | 11.743131 | 118.498869 |
| 350 | 76 | 1 | 0 | 1 | 0 | spectral | 7.551698 | 7.551698 | 7.551701 | 117.821966 |

For the near-apex shape the rank floor does not explain the residual:
the achievable rank-only error is 3.90 mHa, yet two restricted-basis
optimizations ended at 49–54 mHa. A warm restart improved the 54 mHa run
to 43 mHa, so it had not exhausted progress. Larger `B` and `C` improved
the error to 32 mHa. The Adam and non-Adam runs used different
seeds but had the same spectral starting error; the initializer only uses
random draws if the pivoted candidates do not fill a block. The runs do not
distinguish an optimizer limitation from the expressivity of this shape.

The higher-R alternative recovers low residuals by letting one DF mode use
its own full orbital eigendecomposition (`B=N=76`, `C=1`). With two modes per
block, `B=152` can represent the union of the two eigendecompositions. This
nearly attains the spectral floor at initialization; it is not evidence
that the optimizer escaped the smaller-R plateau. Low error by this route
comes at the cost of many more rotation rows.

## Quantized circuit screening

These scores use the official resource model and the existing ANGLE circuit
builder. The screening pass simulates every address in both directions with
one shot per address; full verification uses 64.

| R | B | C | brot | J | Error₁ (mHa) | Error₂ (mHa) | λ_eff | Total Toffoli | Total qubits | Cost |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 16 | 200 | 45 | 15 | 3 | 0.442236 | 19.061637 | 96.392199 | 101536 | 740 | 7,242,585,927.14 |
| 16 | 200 | 45 | 15 | 6 | 0.442236 | 19.061637 | 96.392199 | 96590 | 785 | 7,308,760,135.42 |
| 16 | 200 | 45 | 15 | 5 | 0.442236 | 19.061637 | 96.392199 | 109706 | 770 | 8,142,597,957.89 |
| 16 | 200 | 45 | 14 | 4 | 0.864489 | 19.803496 | 96.336291 | 135638 | 751 | 9,813,213,278.44 |
| 16 | 200 | 45 | 15 | 2 | 0.442236 | 19.061637 | 96.392199 | 147300 | 725 | 10,293,963,872.01 |
| 290 | 76 | 1 | 16 | 3 | 0.457629 | 19.946175 | 117.632199 | 597793 | 709 | 49,856,670,898.95 |
| 320 | 76 | 1 | 15 | 3 | 0.925940 | 12.291495 | 118.503735 | 657857 | 706 | 55,038,709,221.53 |
| 300 | 76 | 1 | 14 | 4 | 1.713850 | 18.271775 | 116.294320 | 875721 | 717 | 73,020,268,235.56 |
| 160 | 152 | 2 | 13 | 4 | 3.687204 | 18.611354 | 117.440352 | 934052 | 747 | 81,942,460,564.09 |
| 320 | 76 | 1 | 17 | 3 | 0.236303 | 11.779114 | 118.499869 | 1227207 | 712 | 103,541,794,877.09 |
| 320 | 76 | 1 | 19 | 3 | 0.059404 | 11.745469 | 118.500070 | 1227807 | 718 | 104,465,564,984.74 |

The `(16,200,45)` candidate failed the two-body check at brot 13 and 12:
22.229570 mHa (λ_eff 96.627026) and 30.269163 mHa (λ_eff 96.851658),
respectively.

## Reproduce the full-verifier passing fit

The official 64-shot-per-address verifier passed `(16,200,45)` with
`brot=15, J=3` over 209,664 shots. It reported a cost of
7,242,585,927.14, about 29.7× higher than the public apex's 244.1M.
This is an accuracy result, not a leaderboard improvement.

```bash
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=.:data/verifiers
python -m vqcc.dfthcsos_factorize first.npz --backend cuda --continuous-only \
  --r 16 --b 200 --c 45 --seed 0 --iters 3500 --adam-iterations 500
python -m vqcc.dfthcsos_factorize r16.npz --backend cuda --continuous-only \
  --r 16 --b 200 --c 45 --seed 0 --iters 2500 --initial-factors first.npz
python scripts/evaluate_dfthcsos_fit.py results/dfthcsos_r16_b200_c45.npz candidate/dfthcsos \
  --brot 15 --batch-size 3
python -m vqcc.verify_all candidate --tasks dfthcsos
```

The included continuous factors have SHA-256
`bd127d55725df2c85f04feb467ef1f6db8b89454d0a85557759b0c63659dbfe0`.
The exact verified factor and angle-word archive is included as
`dfthcsos_r16_b200_c45_submission.npz` (SHA-256
`6de4201be70dca5d881288e1cc8f46327e234d017bb7c760a58c835bd95eeeb0`).
The full verifier reported submission digest
`8afae276a0889f1bebf2cc6c45de46c73dedf0aba5a6d538c159c461a3fe51a9`.

## Reproduce the rank-floor fit

```bash
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4
export PYTHONPATH=.:data/verifiers
python -m vqcc.dfthcsos_factorize r290.npz --backend cuda --continuous-only \
  --r 290 --b 76 --c 1 --seed 0 --iters 1 --sparsity 0
python scripts/evaluate_dfthcsos_fit.py r290.npz candidate-r290/dfthcsos \
  --brot 16 --batch-size 3
python -m vqcc.verify_all candidate-r290 --tasks dfthcsos
```

The rank-290 continuous archive from this run had SHA-256
`fa591f2992570a1803aed7b96a2186c3536d12a6f93ff6e41489866f63d22135`.
The rank-290 and rank-320 alternatives were screened with one shot per
address; their longer reruns were stopped after the lower-cost rank-16
candidate passed full verification.
The separate rank-320 reproduction run produced a byte-identical
archive (SHA-256 `03fb8a81e9e705be212c28fe181aeed57b2589602e986c0b3a1103582dd9a913`).
For other spectral rows use the dimensions, seed and budgets in the table;
the high-R runs used `--sparsity 0`, and the remaining runs used the
default `1e-8`.

## Pre-sweep smoke checks

All smoke fits used `(1,8,3)`, seed 17, 8 L-BFGS iterations and 3 Adam
steps. The continuous-only CPU run measured 11,392.204471 mHa and
λ_eff 712.178278; both CUDA repeats measured 11,392.204678 mHa and
λ_eff 712.178170. The CUDA run through the joint energy optimizer and
7-bit quantizer measured 11,382.968263 mHa continuously and 11,385.173037
mHa with the recovered circuit words (quantized λ_eff 712.830135); the
official verifier rejected that deliberately infeasible smoke candidate.

## Public apex comparison

The official verifier passes the public apex at `(R,B,C)=(9,127,45)`,
`brot=7`, `J=5`: error₁ and error₂ are both 19.99999997 mHa,
`E_gap=3.914898000039 Ha`, `Lambda=282.432235 Ha`, and
`λ_eff=46.862142`. The circuit costs 12,862 Toffolis (6,440 ANGLE
and 6,422 from the resource model) and 405 qubits, for a score cost
of 244,110,052.71 over 78,016 verifier shots.

It uses the same fixed shifts, normalized rank-one projectors, signed
weights, and one-body offset formula. Its archived two-body vectors
already coincide with the decoded 7-bit vectors. The angles use a
different orbital tree: rounding the same decoded apex vectors on our
balanced tree increases error₁ to 1,671 mHa and error₂ to 337 mHa.
The apex ensemble weights are also much sparser: about 22% have
absolute value below 1e-9 versus none in our warm-started fit at the
same shape. Our fit has `Lambda=1102.584228 Ha`, but a gap of
`4.088016 Ha`, close to the apex's; the LCU norm, not the gap, explains
most of the difference in λ_eff. The final artifacts do not establish
how the apex initialized or optimized its fit.

The ANGLE compiler is a separate bottleneck. For diagnosis only, screening
our unchanged compiler on the public angle table at the same precision
and batch size cost 21,090 ANGLE Toffolis (block size 2) instead of 6,440.
The public data was not used to initialize or generate any of our fits.

## Verified improvement: optimize the ensemble gauge

An orthogonal change of basis among the `C` terms in each block preserves
the two-body Gram matrix, the one-body correction, and the SOS gap when
applied to both the signed weights and the identity coefficients. Twelve
sweeps minimizing the LCU norm in this gauge on our own `(16,200,45)`
archive lowered `Lambda` from 1139.234618 to 825.757049 Ha without
changing the angle words or their circuit resources.

The official verifier passed over 209,664 shots: error₁ = 0.442236 mHa,
error₂ = 19.061637 mHa, λ_eff = 82.037671, 101,536 Toffolis, 740 qubits,
and cost **6,164,034,983.35** (14.9% below the previous fit; 25.25× the apex).

```bash
mkdir -p gauge/dfthcsos
python -m vqcc.dfthcsos_gauge results/dfthcsos_r16_b200_c45_submission.npz \
  gauge/dfthcsos/submission.npz --sweeps 12
python -m vqcc.dfthcsos_circuits gauge/dfthcsos/submission.npz gauge/dfthcsos \
  --brot 15 --batch-size 3
python -m vqcc.verify_all gauge --tasks dfthcsos
```

The gauge-polished archive SHA-256 is
`cc85e2e5f63e8f280bb17c6b712dfaf43cc662a5977a12694d4e30c694a396a4`.
The verifier submission digest is
`b76d1b6a1c64697b821a84259b1c3ccac89bc1f7dfffb961694f39367a4b2cf7`.

### Recompiled on PR #3 head `2a44f6d`

Rebuilding the same gauge-polished archive with the updated default ANGLE
compiler and the commands above passed again over 209,664 shots. The fit
is unchanged (error₂ = 19.061637 mHa, error₁ = 0.442236 mHa,
λ_eff = 82.037671), while ANGLE Toffolis fell to 80,160. The verifier
reported 91,496 total Toffolis, 740 total qubits and cost
**5,554,527,899.82385**, 9.9% below the earlier gauge result.
The verifier submission digest for this compiler is
`1b9805234b2417e2e629dc82e6ccde74756c28ae92336c74029a813659ece962`.
The 21,090-Toffoli apex comparison above is historical, not a measurement
of this updated compiler.

Using the same compiler and archive with `--batch-size 7` instead of 3
passed over 209,664 shots with 72,138 ANGLE Toffolis, 83,474 total
Toffolis, and 800 total qubits. The cost was **5,478,410,066.780601**,
1.37% below the `J=3` result; the fit metrics are unchanged.
The verifier digest was
`4539eced7e897186c74b4dff954acb54a52d50a7fa56c85026a1e69e3fcb1f58`.

### Verified sparse continuation of the fallback

Continuing the gauge-polished `(16,200,45)` fit on the T4 with sparsity
`3e-6` reached 18.333314 mHa continuous error₂ and λ_eff = 53.914861.
On PR #3 head `2a44f6d`, rounding on the balanced tree at `brot=14`
and compiling at `J=7` gave error₁ = 0.817124 mHa, error₂ = 18.656673
mHa, λ_eff = 53.884565, 87,794 total Toffolis and 793 qubits. The
official verifier reported a cost of **3,751,477,991.2110476**, 31.5%
below the previous verified best. This is still 15.4× the public apex.
Our best apex-shape run reached 22.782202 mHa continuous error₂ and
has not passed the verifier.

Rebuild the exact circuits from the checked-in factor and angle-word
archive (SHA-256
`55eab8502186d8c36a1e8420ed15cfb8c3f201c154aa375644db588c060c8354`):

```bash
mkdir -p sparse/dfthcsos
cp results/dfthcsos_r16_b200_c45_sparse_submission.npz sparse/dfthcsos/submission.npz
python -m vqcc.dfthcsos_circuits sparse/dfthcsos/submission.npz sparse/dfthcsos \
  --brot 14 --batch-size 7
python -m vqcc.verify_all sparse --tasks dfthcsos
```

### Lower-precision sparse fallback

Rounding the same continuous fit at `brot=13` and recomputing the
one-body eigenvectors from the decoded leaves passed at `J=8` using
PR #3 head `2a44f6d`. The official verifier ran 209,664 shots and
reported error₁ = 1.711515 mHa, error₂ = 19.528434 mHa,
λ_eff = 53.933982, 76,316 total Toffolis and 799 total qubits. The
cost was **3,288,704,606.989155**, 12.3% below the 14-bit result.
At 12 bits, direct rounding failed even before circuit compilation
(error₂ = 23.171968 mHa).

To rebuild, use the preceding commands with the archive
`results/dfthcsos_r16_b200_c45_sparse_b13_submission.npz` and
`--brot 13 --batch-size 8`. The archive SHA-256 is
`a19e69a41ffe242f349b2b9e9779ec000148f5f8d8cb3e598e051cd383c811b9`;
the verifier digest is
`d09a70a63203a89967a6cff7f8deef0adc80b6a3a3d9fbd809eddfebec88b2ff`.

### Verified intermediate shape: (12,160,45)

To warm-start the two expanded shapes in the table, copy the leaves and
weights of the `(9,127,45)` sparsity-`1e-6` fit into the first 9
blocks and 127 leaves of the new arrays. Fill the remaining leaves
from the corresponding positions in the continuous sparse fallback
and set their weights to zero. This preserves the initial Gram matrix.

The `(12,160,45)` continuation reached 17.680975 mHa continuous error₂
and λ_eff = 52.251019. Rounding on the balanced tree and recomputing
the one-body eigenvectors from the decoded leaves gave the following
results on PR #3 head `2a44f6d`:

| brot | J | Error₁ (mHa) | Error₂ (mHa) | λ_eff | Toffolis | Qubits | Verified cost |
|--:|--:|--:|--:|--:|--:|--:|--:|
| 12 | 8 | 3.278800 | 23.413503 | 52.371824 | — | — | Failed word accuracy |
| 13 | 8 | 1.818726 | 19.479335 | 52.290371 | 60,835 | 798 | 2,538,505,609.0262837 |
| 14 | 7 | 0.832928 | 18.038032 | 52.271658 | 55,081 | 792 | **2,280,306,769.5023994** |

Both verified runs used 127,744 shots. The 14-bit result is 30.7%
below the previous best, but still 9.34× the public apex cost. To
rebuild the exact circuits:

```bash
mkdir -p intermediate/dfthcsos
cp results/dfthcsos_r12_b160_c45_b14_submission.npz intermediate/dfthcsos/submission.npz
python -m vqcc.dfthcsos_circuits intermediate/dfthcsos/submission.npz intermediate/dfthcsos \
  --brot 14 --batch-size 7
python -m vqcc.verify_all intermediate --tasks dfthcsos
```

The archive SHA-256 is
`4f256de178c3c4d8ab4d889d0fdea987e6b7cefdad4b48a95bd5d35569cdf8ce`;
the verifier digest is
`8b1d27a366171c417551d6252381d3af22e16401799e6a41cf7d524dcbeb1d48`.

A separate `(16,200,45)` trial (seed 0, 300 L-BFGS iterations, no
Adam warmup, sparsity `3e-6`, warm from the continuous sparse fallback)
reached 17.877353 mHa continuous error₂. At 12 bits, rounding gave
22.832157 mHa; fixed-word refitting reduced that to 20.344290 mHa
at λ_eff = 59.992097, still outside the accuracy limit.

### Compiler handoff: zero support, precision, and margins

Best verified tables on this branch (each includes `angle_words` and
`tree_edges`, with the 76 one-body rows before the block-major leaves):

| Archive in `results/` | Error₂ (mHa) | Slack to 20 mHa | E_gap (Ha) | Slack above 3.914898 Ha | Verified cost |
|:--|--:|--:|--:|--:|--:|
| `dfthcsos_r10_b160_c45_b14_submission.npz` | 16.670390 | 3.329610 | 4.101535092 | 0.186637092 | 1,972,407,042.52 |
| `dfthcsos_r12_b160_c45_b14_submission.npz` | 18.038032 | 1.961968 | 4.100071574 | 0.185173574 | 2,280,306,769.50 |
| `dfthcsos_r16_b200_c45_sparse_b13_submission.npz` | 19.528434 | 0.471566 | 4.106511453 | 0.191613453 | 3,288,704,606.99 |

For the 14-bit intermediate table, 41 leaf words are zero, but no word
column has 16 zero leaf entries even if the compiler can choose groups.
The 14-bit rounded apex-shape table has 36 such entries and likewise no
group of 16. Choosing the least disruptive nonzero columns to hard-zero
in each contiguous group of 16 leaves and refitting weights (150
L-BFGS iterations, fixed leaves and identity offsets) did not preserve
accuracy. The 5- and 6-bit runs used seed 0, sparsity `7e-7`, 150
L-BFGS iterations per fit stage, and 2,000 straight-through Adam steps
starting from the latest continuous fit for each shape.

| Shape | brot | Treatment | Shared zero columns summed over groups of 16 | Continuous error₂ (mHa) | Word error₂ (mHa) | Slack (mHa) | Word λ_eff | Verified cost |
|:--|--:|:--|--:|--:|--:|--:|--:|--:|
| (12,160,45) | 14 | Round | 0 | 17.681 | 18.038 | 1.962 | 52.272 | 2,280,306,769.50 |
| (12,160,45) | 14 | Zero 1 column/group | 120 | 17.681 | 111.995 | −91.995 | 110.265 | — |
| (12,160,45) | 14 | Zero 3 columns/group | 360 | 17.681 | 277.208 | −257.208 | 172.799 | — |
| (9,127,45) | 14 | Round | 0 | 20.322 | 20.701 | −0.701 | 54.268 | — |
| (9,127,45) | 14 | Zero 1 column/group | 71 | 20.322 | 124.371 | −104.371 | 138.821 | — |
| (9,127,45) | 14 | Zero 3 columns/group | 213 | 20.322 | 294.989 | −274.989 | 222.039 | — |
| (9,127,45) | 5 | Straight-through/refit | 0 | 20.591 | 684.130 | −664.130 | 151.949 | — |
| (9,127,45) | 6 | Straight-through/refit | 0 | 20.591 | 449.652 | −429.652 | 116.206 | — |
| (12,160,45) | 5 | Straight-through/refit | 0 | 18.023 | 549.736 | −529.736 | 138.271 | — |
| (12,160,45) | 6 | Straight-through/refit | 0 | 18.023 | 370.097 | −350.097 | 104.749 | — |

Changing 1,024 distinct nonzero leaf words by +1 LSB at 14 bits
(seed 0, without refitting) raised the intermediate table's word
error₂ from 18.038032 to 18.060684 mHa and error₁ to 4.190107 mHa.
This is a word-accuracy screen, not a compiled or verified cost.

### Verified 10-block continuation

The `(10,160,45)` continuation kept the earlier 10-block, 127-leaf
fit and appended 33 leaves per block from the corresponding positions
of the `(12,160,45)` continuous fit, with initial weights zero. It
reached 16.226074 mHa continuous error₂ and λ_eff = 52.753788.

| brot | J | Error₁ (mHa) | Error₂ (mHa) | λ_eff | Toffolis | Qubits | Cost |
|--:|--:|--:|--:|--:|--:|--:|:--|
| 12 | 8 | 3.166645 | 22.145672 | 52.849501 | — | — | Failed word accuracy |
| 13 | 8 | 1.686811 | 17.996166 | 52.846340 | 49,025 | 798 | 2,067,451,865.14 (screen) |
| 14 | 7 | 0.934589 | 16.670390 | 52.799901 | 47,167 | 792 | **1,972,407,042.52076** (verified) |

The official verifier used 107,264 shots on PR #3 compiler head
`2a44f6d`. The cost is 13.5% below the preceding best. The archive
contains both zero masks: 47 leaf words and 269 decoded leaf vector
coordinates are exactly zero. No word column has 16 zero leaf entries.

```bash
mkdir -p ten-block/dfthcsos
cp results/dfthcsos_r10_b160_c45_b14_submission.npz ten-block/dfthcsos/submission.npz
python -m vqcc.dfthcsos_circuits ten-block/dfthcsos/submission.npz ten-block/dfthcsos \
  --brot 14 --batch-size 7
python -m vqcc.verify_all ten-block --tasks dfthcsos
```

The archive SHA-256 is
`b0e6e6baf1dadc821f58aa764c80cfe125505959bf228c240afd17afa092c4d5`;
the verifier digest is
`25fb904d4da557ba2a07d927fa3a552da2c43e92d60cf757fc626438632e4f10`.

### PR #7 grid and eight-bit experiments

PR #7's ANGLE compiler was used from a detached worktree at `f5af26c`;
neither the fit branch's compiler nor PR #7's files were changed. The
baseline was reproduced at PR #7 revision `4c7de86` with its low-bit
planting CLI, `--brot 14 --batch-size 3 --max-error-2 0.0198`, starting
from the checked-in `(10,160,45)` table.

| Shape | brot | J | Leaf low-bit columns zeroed | Continuous error₂ (mHa) | Word/verifier error₂ (mHa) | Slack (mHa) | E_gap (Ha) | Gap margin (Ha) | λ_eff | Cost |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|:--|
| (10,160,45), PR #7 reproduction | 14 | 3 | 133 | 16.226074 | 19.795663 | 0.204337 | 4.115976 | 0.201078 | 52.893330 | 1,646,600,665.5560086 (verified) |
| (10,160,45), fixed PR #7 grid | 14 | — | 133 | — | 19.600366 | 0.399634 | 5.541498 | 1.626600 | 59.062032 | — (word screen only) |
| (10,160,45), one extra bit per leaf column | 14 | — | 208 | — | 23.566300 | -3.566300 | 5.862837 | 1.947939 | 60.915116 | Failed word accuracy |
| (10,160,45), STE and fixed-word refit | 8 | — | — | 16.979466 | 166.383411 | -146.383411 | 5.291959 | 1.377061 | 71.224288 | Failed word accuracy |
| (12,160,45), STE and fixed-word refit | 8 | — | — | 16.689407 | 165.851934 | -145.851934 | 5.310232 | 1.395334 | 71.821594 | Failed word accuracy |

The grid refits held the leaf words fixed, refitted weights and offsets
for 700 iterations with a 19.3 mHa error target, then polished offsets
and applied 24 LCU gauge sweeps. The same grid improved error₂ by
0.195297 mHa but raised λ_eff; an extra bit on every column was too
coarse. The 8-bit runs used the balanced tree, seed 0, sparsity `2e-7`,
250 L-BFGS iterations and 4,200 STE steps, warm-starting from the
16.226074 and 15.844658 mHa continuous rows, respectively.

### Verified wider nine-block and lower-C tables with PR #7

The `(9,160,45)` and `(10,160,40)` CUDA fits reached 15.656340
and 17.877466 mHa continuous error₂, respectively. We rounded each fit
on the balanced tree, recomputed the one-body eigenvectors, applied
12 LCU gauge sweeps, then used PR #7's sign gauge and low-bit planting
at `f5af26c` with `--batch-size 3 --max-error-2 0.01995`.
The archived `U` and both zero masks were regenerated from the
final words, and these exact archives passed the official verifier.

| Shape | brot | Rows | Leaf low-bit columns zeroed | Error₂ (mHa) | Slack (mHa) | E_gap (Ha) | Gap margin (Ha) | λ_eff | Toffolis | Qubits | Verified cost |
|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| (9,160,45) | 13 | 1516 | 48 | 19.837595 | 0.162405 | 4.103170 | 0.188272 | 52.904216 | 38533 | 731 | **1,490,186,009.6888745** |
| (9,160,45) | 14 | 1516 | 140 | 19.873773 | 0.126227 | 4.122168 | 0.207270 | 53.027293 | 39123 | 734 | 1,522,746,706.7910485 |
| (10,160,40) | 13 | 1676 | 18 | 19.926576 | 0.073424 | 4.105484 | 0.190586 | 51.749462 | 41977 | 731 | 1,587,941,931.3307283 |
| (10,160,40) | 14 | 1676 | 98 | 19.949464 | 0.050536 | 4.094460 | 0.179562 | 51.679501 | 42963 | 734 | 1,629,704,893.6668227 |

Rebuild with PR #7 at `f5af26c` using the final words as stored; do
not reapply the plant or sign gauge. From that checkout, with
`FIT_REPO` pointing to the fit checkout:

```bash
mkdir -p run/dfthcsos
cp "$FIT_REPO/results/dfthcsos_r9_b160_c45_b13_pr7_submission.npz" run/dfthcsos/submission.npz
python -m vqcc.dfthcsos_circuits run/dfthcsos/submission.npz run/dfthcsos \
  --brot 13 --batch-size 3
PYTHONPATH="$FIT_REPO/data/verifiers" python -m vqcc.verify_all run \
  --verifiers "$FIT_REPO/data/verifiers" --tasks dfthcsos
```

For the other rows, substitute the matching shape and brot in the
archive name and command. The best archive SHA-256 is
`e325ee66c235b26241dd6c7eed1d9f0e0a0c8b710e492433cd052bfa9f02a77b`;
the verifier digest is
`56ad25414d167acf0a284307dccbdb28909514072da30c841314fc26710c1f73`
(97,024 shots).

### Compact tables with PR #9

| Shape | Seed | L-BFGS | Adam | Initialization | Seed error₂ (mHa) | Continuous error₂ (mHa) | λ_eff |
|:--|--:|--:|--:|:--|--:|--:|--:|
| (6,158,70) | 0 | 16000 | 600 | spectral, sparsity 3e-7 | 1364.690203 | 29.199703 | 61.826143 |
| (7,160,62) | 0 | 16000 | 600 | spectral, sparsity 3e-7 | 1314.741186 | 25.746272 | 62.074747 |
| (8,142,57) | 0 | 16000 | 600 | spectral, sparsity 3e-7 | 2120.358463 | 29.089682 | 59.735931 |
| (9,126,45) | 0 | 14000 | 0 | drop lowest-weight leaf per block from (9,127,45), sparsity 1e-8 | 87.037650 | 20.398142 | 55.088710 |
| (9,142,45) | 0 | 10000 | 0 | prune (9,160,45) by leaf weight norm, sparsity 1e-8 | 128.563868 | 16.521626 | 55.438490 |
| (9,126,45) | 0 | 10000 | 0 | prune the (9,142,45) continuation by leaf weight norm, sparsity 1e-8 | 504.782384 | 20.389724 | 55.946304 |
| (9,148,45) | 0 | 14000 | 600 | prune (9,160,45) by leaf weight norm, sparsity 1e-7 | 87.148851 | 15.422556 | 54.049090 |
| (8,160,45) | 0 | 14000 | 600 | drop lowest-weight block from (9,160,45), sparsity 1e-7 | 887.119232 | 19.848360 | 56.372597 |

A separate (9,126,45) 13-bit QAT run from the same pruned (9,127,45) seed
(seed 0, sparsity 1e-8, 500 L-BFGS iterations, 3,600 STE steps and
fixed-word refit) reached 20.963997 mHa continuously and 21.816218 mHa
in the word accuracy check, with final λ_eff 65.670726; no circuit verified.
The (8,160,45) fit missed word accuracy at both 13 and 14 bits
(21.336798 and 20.217225 mHa, respectively).

The (9,142,45) fit has 1,354 rows. We rounded on the balanced tree,
recomputed one-body words, applied 12 ensemble-gauge sweeps, then used
PR #9's sign gauge and low-bit planting with a 20 mHa cap. Both tables
passed the official verifier using PR #9 head `9f803bd` at J=2.

| brot | Leaf low-bit columns zeroed | Verified error₂ (mHa) | Slack (mHa) | E_gap (Ha) | Gap margin (Ha) | λ_eff | Toffolis | Qubits | Verified cost |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 13 | 45 | 19.954213 | 0.045787 | 4.113395 | 0.198497 | 53.588912 | 28308 | 717 | **1,087,685,367.6262186** |
| 14 | 120 | 19.900252 | 0.099748 | 4.097768 | 0.182870 | 53.486424 | 29142 | 719 | 1,120,706,294.186141 |

From the PR #9 checkout, set `FIT_REPO` to the fit checkout and rebuild
the stored words directly (no further sign gauge or rounding):

```bash
mkdir -p run/dfthcsos
cp "$FIT_REPO/results/dfthcsos_r9_b142_c45_b13_pr9_submission.npz" run/dfthcsos/submission.npz
python -m vqcc.dfthcsos_circuits run/dfthcsos/submission.npz run/dfthcsos \
  --brot 13 --batch-size 2
PYTHONPATH="$FIT_REPO/data/verifiers" python -m vqcc.verify_all run \
  --verifiers "$FIT_REPO/data/verifiers" --tasks dfthcsos
```

For the 14-bit variant, substitute `b14` in the archive path and
`--brot 14` in the command. The 13-bit archive SHA-256 is
`68e6b62655532f04bf7e3d842733783ed63bdc2fc17884c130cbd14664b88e63`;
the verifier digest is
`09618ccdd1c641e2140d02cc8f6798bb18b9873715fe4ada3a909b33d9400971`
(86,656 shots).

#### 1,408-row (9,148,45) table for low-bit planting

`results/dfthcsos_r9_b148_c45_b13_preplant.npz` contains the continuous
factors and the nearest 13-bit words on the balanced tree, with the
one-body words recomputed from the decoded leaves. No low-bit planting
or ensemble gauge has been applied. The continuous fit reached
15.422556 mHa error₂ and E_gap = 4.094857 Ha (0.179959 Ha above the
floor). The pre-plant word check gives error₂ = 17.136635 mHa
(2.863365 mHa slack) and E_gap = 4.089652 Ha (0.174754 Ha above the
floor). To plant low bits from the PR #9 checkout:

```bash
PYTHONPATH="$FIT_REPO/data/verifiers" python -m vqcc.dfthcsos_plant \
  "$FIT_REPO/results/dfthcsos_r9_b148_c45_b13_preplant.npz" run/dfthcsos \
  --brot 13 --batch-size 2
```

Separately, applying 12 ensemble-gauge sweeps before sign gauging and
planting to a 20 mHa cap produced the following official verification
results on PR #9 head `9f803bd`. The two final archives are
`results/dfthcsos_r9_b148_c45_b13_pr9_submission.npz` and
`results/dfthcsos_r9_b148_c45_b14_pr9_submission.npz`; rebuild with the
same J=2 command as above for the 1,354-row tables, substituting the
archive and brot. The 1,408 rows fit the single-pass row limit at 13
bits but exceed it at 14 bits.

| brot | Leaf low-bit columns zeroed | Verified error₂ (mHa) | Slack (mHa) | E_gap (Ha) | Gap margin (Ha) | λ_eff | Toffolis | Qubits | Verified cost |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 13 | 51 | 19.983180 | 0.016820 | 4.097702 | 0.182804 | 52.417664 | 28504 | 717 | 1,071,279,079.8370078 |
| 14 | 141 | 19.990037 | 0.009963 | 4.098934 | 0.184036 | 52.425591 | 42752 | 719 | 1,611,493,878.1382072 |

### Seven-bit fitting experiment

Warm-starting from the 6,000-step sparse `(9,127,45)` row (seed 0,
42.925064 mHa at the start of that row; 32.444156 mHa and λ_eff 53.202072
at the end), we tried 200 L-BFGS iterations with sparsity `3e-6`, an
orbital-affinity tree derived from our own leaves and weights, and
6,500 annealed straight-through Adam steps on the 7-bit grid.
The continuous stage reached 31.963384 mHa; the final refitted 7-bit
words gave error₁ = 147.235480 mHa, error₂ = 298.355066 mHa and
λ_eff = 96.448319. The word metrics failed accuracy, so no circuit cost
was assigned. The reported λ_eff is for the quantized fit.

```bash
python -m vqcc.dfthcsos_factorize qat7.npz --backend cuda --tree affinity \
  --brot 7 --quantization-steps 6500 --r 9 --b 127 --c 45 --iters 200 \
  --seed 0 --sparsity 3e-6 --initial-factors sparse-6000.npz
```
