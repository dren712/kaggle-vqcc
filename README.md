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
circuit file. It uses radix-4 normalization with a zero-pruned butterfly
and prefix-predicate cleanup (adapted from ThemBones' family-C normalizer,
which credits Syed Asad Ali's Apache-2.0 zero-supported butterfly), and the
[published centered square-root recurrence](https://www.kaggle.com/code/manwithacat/vqcc-invsqrt-the-square-root-stage-opened-up),
followed by two corrective divisions, a higher-order correction on the signed
digits, and the final reciprocal division. The correction packs signed parity
terms into shared addends and reuses temporary-AND carries through
measurement-based cleanup. When a correction add would exceed the lane
budget, the generator splits the carry chain and recomputes the segment
boundaries from the sums to clear them. The circuit applies 33 rotations with fitted phase
angles, then reverses the route and arithmetic to restore the input and clear
scratch.

```bash
python -m vqcc.invsqrt_recurrence invsqrt.kmb
python -m vqcc.invsqrt_recurrence invsqrt-repeat.kmb
diff -s invsqrt.kmb invsqrt-repeat.kmb
bash scripts/verify_invsqrt.sh invsqrt.kmb --batch-size 6132
python -m unittest vqcc.test_invsqrt_recurrence -v
```

The official verifier returned **PASS** on **200,540,928 shots**: score
**124,041.12618133862**, **48 qubits**, **2,350 Toffolis**, and **33 rotations**.
That is **2.063497×** the public target of 60,112.10585. Two independent
generations were byte-identical (SHA-256
`cefe8bfec3304330892a0b385289f311e2934767636d5efa6dc27e073a4612e5`).

Toffoli counts include uncomputation; each peak counts live lanes in that
stage, including values held from earlier stages.

| Stage | Toffolis before → after | Peak live qubits before → after |
|---|---:|---:|
| Normalize, centered root, two corrective divisions | 738 → 676 | 40 → 40 |
| Higher-order correction | 1,149 → 1,149 | 48 → 48 |
| Final reciprocal division | 408 → 408 | 48 → 48 |
| Phase route, kickback, and inverse route | 117 → 117 | 48 → 48 |
| **Total / peak** | **2,412 → 2,350** | **48 → 48** |

The final divider holds 41 live lanes at exit. It clears the sign from
row 24 after its last use and rebuilds it from the next quotient sign and
the two high divisor bits. The phase stage adapts the five-reflection ring
from the published family-C generator (ThemBones, building on Syed Asad Ali's
Apache-2.0 ring design). It schedules the swaps around individual phase
rotations and uses measurement to erase saved swap controls. This is not
the published seven-predicate inverse shift: the circuit retains ten wrap
corrections, three of them at fixed angles.

### Correction-free 14-digit inverse-square-root generator

`vqcc/invsqrt_linear.py` extends the centered root to 14 digits and omits the
higher-order correction. It uses two tapered corrective divisions, then
drops two low quotient bits from the final divider and fills them with their
midpoint. The generator uses 32 non-Clifford phase angles refitted over the
full input domain and emits the circuit entirely from source.

```bash
python -m vqcc.invsqrt_linear invsqrt.kmb
python -m vqcc.invsqrt_linear invsqrt-repeat.kmb
diff -s invsqrt.kmb invsqrt-repeat.kmb
bash scripts/verify_invsqrt.sh invsqrt.kmb --batch-size 6132
python -m unittest vqcc.test_invsqrt_recurrence -v
```

The official verifier returned **PASS** on **200,540,928 shots** at
**94,351.65157662067**: **50 qubits**, **1,660 Toffolis**, and **32 rotations**.
The worst phase error was **0.877347×** tolerance (rounded up). The score is
**1.569595×** the public target and **0.31% lower** than the 53-qubit version.
Two independent generations were byte-identical (SHA-256
`5916533f2b5c79f0d48056a49e1055d354258fd9458c2a5c361aa16682f89f8e`).

The generator overwrites the input in place. These are the persistent lanes
at stage boundaries, excluding temporary carries:

| Boundary | Live words | Reclaimed or recomputed |
|---|---|---|
| Normalization (26) | 22-bit normalized input, 4 exponent bits | Prefix predicates |
| Root (32) | 16-bit centered remainder, 12 variable divisor bits, exponent | Root carry scratch; no separate input copy |
| First correction (33) | 15 quotient digits, divisor, exponent, 2 residual lanes | One residual bit from a tail sign and a divisor bit |
| Second correction (34) | 16 numerator bits, divisor, exponent, 2 residual lanes from the first division | One residual bit from a tail sign |
| Final divider, initial subtraction (45) | 27-bit dividend register, divisor, exponent, 2 residual lanes | High result bits allocated on demand, without sign-extension copies |
| Final divider output (45) | 24 variable quotient bits, divisor, exponent, 5 lanes needed by the inverse | Two high digits measurement-cleaned during division and rebuilt for phase routing; one affine tail bit never allocated |

When it saves scratch, a divider adder XORs the last carry directly into
the high sum bit instead of allocating a carry lane. The phase stage releases
the fixed zero and routes the 24 variable digits and the remaining fixed bit
in place. It computes each wrap predicate only for the phase that uses it and
then measurement-cleans it. The reverse circuit rebuilds cleared bits from
the same identities before undoing the divisions.

An exhaustive live-lane replay found that at a budget of 48, both the
arithmetic and phase now peak at 48 live lanes, with rank 48 at each peak.
That configuration passed the verifier at one shot per input, but its
score was 95,185.58551355584: the tighter carry and swap schedules add
96 Toffolis. At a budget of 45 the unchanged divider still peaks at 47
and phase at 48, so lowering the allocation budget alone does not get
this layout to 45 qubits.

Over all official inputs, the 45 lanes after the initial subtraction have no
affine dependency, including constants. Keeping that divider representation
and using only affine lane cleanup cannot reach the 35 qubits needed to beat
the public target at the current gate count.
The 56-qubit version reached 56 nonzero lanes at 128 forward tape positions.
Of these, 84 had affine rank 56: 78 in divider carry sweeps and six in the
phase ring. The affine relations in the initial sign extension and tapered
tail offered local savings, not 11 interchangeable scratch lanes.
Even if every residual and scratch lane could be eliminated, keeping the
24 quotient bits, 12 divisor bits, and four exponent bits materialized at once
requires 40 lanes. At 1,660 Toffolis that is a cost of 66,400 before rotation
synthesis. This bound applies to the current word layout and gate count; it
does not rule out interleaving digit reconstruction with phase routing or
changing the front-end precision.

### Family-C inverse-square-root generator

The Apache-2.0 [Family-C adaptation](vendor/family_c/NOTICE) builds the circuit
from source. It derives the Boolean programs, routing, and fitted angles rather
than loading the published circuit or its saved witnesses. See the
[source and eligibility audit](docs/family-c-audit.md).

With Python 3.10 and the official verifier data installed, run:

```bash
python -m pip install -r vendor/family_c/requirements.txt
python vendor/family_c/build_derived.py public/family-c
python vendor/family_c/build_derived.py public/family-c-repeat
diff -s public/family-c/invsqrt.kmb public/family-c-repeat/invsqrt.kmb
bash scripts/verify_invsqrt.sh public/family-c/invsqrt.kmb --batch-size 6132 --max-workers 6
```

The build directories must not already exist. The official verifier passed on
all **200,540,928 shots** at **77,949.92214426587**, with **41 qubits**,
**1,659.13 mean Toffolis**, and **33 rotations**. The rebuilt KMB matches
the verified artifact byte for byte. This improves on the 50-qubit generator
above but does not beat the public apex.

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
files are only used here as a baseline; submitted circuits must be rebuildable
from the corresponding generator.
