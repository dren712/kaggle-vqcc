# DQI generator for the 32.85306 package

Source: [Tony Li's task generators](https://www.kaggle.com/datasets/tonylica/quantum-ai-32-85306-task-generators)
(Apache-2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE)). This checkout accepts other Kickmix builds
only if they reproduce the pinned output bytes.

From the repository root, with Kickmix, NumPy, and the competition data
installed as described in the top-level README:

```sh
scripts/regenerate_verify_dqi.sh data/dqi-build
```

This rebuilds `dqi.kmb` and writes the official verifier's 102,400-shot reports
for the default salt and `private_audit_1` in the output directory.
Override the Python executable with `PYTHON` or the verifier path with
`DQI_VERIFIER`. The 32.85306 release is a baseline, not an apex improvement.

`python build.py OUTPUT_FILE` builds the release DQI from source. The pinned bytes were reproduced with the PyPI `kickmix==1.0.0` wheel under CPython 3.10. Tony's original build used the competition SDK (Linux x86-64, CPython 3.13.6, SDK SHA-256 `c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e`).

```sh
export PYTHONPATH=/path/to/competition/kickmix
python build.py /path/to/output/dqi.kmb
python build.py --pa001 /path/to/output/compact-pa001.kmb
```

The second command builds the compact lambda-only PA001 parent from submission 58622653. Both commands resolve sources relative to the script, assemble offline, check the expected digest, and place temporary files beside the output. Allow about 2 GB of free disk and 1.5 GiB of memory for one build.

| Variant | Instructions | Static Toffoli-like gates | SHA-256 |
| --- | ---: | ---: | --- |
| Release | 69,782,188 | 318,972 | `4b5721411adc239f61fc11c773a2358b75dfe7cb15586efae4f0459c77d77e52` |
| Compact PA001 | 69,650,533 | 319,028 | `3e07963167749b42bcffe51a6e6a441bdcc0cf1009e1a7439ef189e9a981e730` |

## Baseline verification

The official verifier returned `PASS` for the 900-qubit release on both salts
with 102,400 shots each:

| Salt | Mean Toffolis | Value / phase errors | Repetition factor | Cost |
| --- | ---: | ---: | ---: | ---: |
| Default | 316131.2215625 | 0 / 0 | 1.1912604648115832 | 305041647011.3978 |
| `private_audit_1` | 316134.294921875 | 1 / 0 | 1.1967314991687559 | 306445573647.4156 |

The default cost is 1.0002279367× the target public apex of 304972132671.94635.

## Public-apex structural comparison

The optional apex-derived variant builds from the same source with local
decoder rewrites, not from the public KMB:

```sh
scripts/regenerate_verify_dqi.sh data/dqi-aligned --apex-derived
```

The comparison uses the ordered `CCX`/`CCZ` sequences, then aligns all
instructions around the edits. The first 105,679 Toffoli-like operations
match. Lines below are one-based in the release's canonical Kickmix KMX
dump, not in the compressed stage files.

| Release location | Static Toffolis saved | Change |
| --- | ---: | --- |
| Field 2 to root-1330 phase, 34,475,313 | 1 | Reuse an AND carrier with measurement and a conditional phase correction |
| Field 3 to field 4, 46,966,615 | 1 | Remove one measurement-conditioned cubic phase term |
| Field 3 to field 4, 49,422,944–49,429,541 | 9 | Reuse nine AND carriers using Clifford basis changes and measurement |
| Return, 53,727,130–53,729,444 | 21 | Phase producer rewrites |
| Return, 55,071,988–55,072,816 | 21 | Phase producer rewrites |
| Return, 60,194,116–60,194,149 | 12 | Replace the tail of an AND chain with a CNOT |
| Return, 60,242,538–60,246,210 | 17 | Phase producer rewrites |
| Return, 60,277,989–60,278,332 | 9 | Phase producer rewrites |
| Return, 60,980,918–60,993,254 | 23 | Phase producer rewrites |
| Return, 60,994,049–60,994,126 | 3 | Omit three product toggles |
| **Total** | **117** | **318,972 → 318,855** |

The return also replaces 19 CCX operations with measurement-based
uncomputation plus a guarded CCX fallback. Those fallbacks are not
constant-zero: whether the compute ran and whether the uncompute is reached
can differ. The 117-gate total counts them. Changes such as omitting a
zero-test tail are not claimed equivalent on every input.

The files in `rewrites/` contain stage-local edits: one-based original
line, removed and replacement line counts, SHA-256 of the removed bytes,
then the replacement KMX lines. The generator checks the replaced bytes
and the final KMB hash. The public comparison circuit is Youichi Wada's
`52c16613d889` (see [NOTICE](NOTICE)); the apex-derived variant retains
the release selector and gauge stages and is not byte-identical to it.

Official verification of the apex-derived build
(`f3685541e9f6046dbd642a2c561901bbd8f5ac4b3773335f3c1d50e50ef4b494`):

| Salt (102,400 shots) | Status | Value / phase errors | Qubits | Mean / static Toffolis | Repetition factor | Cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Default | PASS | 0 / 0 | 900 | 316069.4809960938 / 318855 | 1.1912604648115832 | 304982072243.77167 |
| `private_audit_1` | PASS | 0 / 0 | 900 | 316067.3907324219 / 318855 | 1.1912604648115832 | 304980055304.50824 |

The default cost is **1.0000325917×** the public-apex default cost. Matching
its static count did not match its mean of 316059.180078125 Toffolis per
shot. The verifier seeds the shot and measurement draws from the circuit
hash, so equal static counts do not imply equal scores.

## Apex-derived stage budget

The boundaries below are the byte-matched assembly boundaries in
`stages.json`, not inferred boundaries between mathematical algorithms.
In particular, the native stages interleave key computation, field
arithmetic, root tests, phase application, and uncomputation; there is no
standalone Berlekamp–Massey or Chien blob to swap out. The verifier supplies
the syndrome registers; the first row covers their setup and the classical
gauge selector, not syndrome generation.

The means count executed CCX and CCZ gates using the pinned apex-derived
circuit's seeds on both 102,400-shot salts. The resulting totals and error
counts match the official runs above. Live width is a conservative
first-use-to-reset interval count, not a lower bound. A window is a maximal
contiguous KMX range where that count reaches 900. Windows that cross a
stage boundary are counted once, in the stage where they start.

| Assembly stage | Static | Mean default | Mean audit | Peak live width | 900-wide window starts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Registers, gauge selector, classical entry | 0 | 0 | 0 | 840 | 0 |
| Quantum entry → field 1 (forward decoder) | 90,766 | 90,686.485 | 90,686.512 | 900 | 275 |
| Field 1 | 196 | 196.000 | 196.000 | 900 | 1 |
| Field 1 → field 2 | 2,893 | 2,893.000 | 2,893.000 | 900 | 14 |
| Field 2 | 250 | 250.000 | 250.000 | 890 | 0 |
| Field 2 → root-1330 phase (mixed arithmetic and root/phase scan) | 77,035 | 76,944.857 | 76,944.887 | 900 | 4,112 |
| Generated root-1330 gauge phase | 0 | 0 | 0 | 890 | 0 |
| Root-1330 phase → field 3 | 23,844 | 23,843.955 | 23,843.951 | 900 | 47 |
| Field 3 | 208 | 208.000 | 208.000 | 899 | 0 |
| Field 3 → field 4 | 14,058 | 14,017.970 | 14,017.964 | 900 | 21 |
| Field 4 | 196 | 196.000 | 196.000 | 864 | 0 |
| Decoder return (including phase repayment and uncomputation) | 109,409 | 106,833.214 | 106,831.077 | 900 | 480 |
| Restore gauges | 0 | 0 | 0 | 900 | 0 |
| **Total** | **318,855** | **316,069.481** | **316,067.391** | **900** | **4,950** |

The forward decoder and return together account for **62.5%** of default
executed Toffolis. The return has the most KMX lines at the conservative
peak (4,962,378), but the field-2-to-root-1330 stage starts **4,112 of 4,950**
peak windows. It also owns all 4,024 instances of the `q81` AND chain
(canonical KMX lines 37,528,513–42,437,377 for its terminal CCX). Those
instances account for 40,240 static / 40,178.052 mean root-test CCXs and
4,024 static / 4,017.805 mean phase CCZs on default, already included in
that row. Their HMR/CZ repayments do not count as Toffolis.

### Quotient and derivative fusion

The return block at canonical KMX lines 65,940,480–65,954,103 uses
two 42-product `GF(2^12)` multipliers. Each uses 24 dimensions of
operand parities; together they use 48, even after propagating the
preceding affine setup. Their products feed phase repayment, not nonlinear
output wires. With the 36 local measurement outcomes modeled as independent
symbols, the 84 cubic phase contributions are linearly independent in the
existing product basis. There is no product to reuse between these two
multipliers in that basis.

Other return blocks do share an operand. A scan of consecutive
42-product windows separated by at most 10,000 KMX lines, without crossing
an explicit condition-block boundary, found a 12-dimensional shared
operand space in 47 of 109 return pairs. Across 39 of those pairs, 1,638
common control forms also match up to Clifford corrections. The other
input parities and the destinations do not merge: tracing each product
through CX/SWAP to its value outputs, phase uses, and measurements gave
full rank for every matched control, so factoring out that control did
not remove a CCX. For example, the pair beginning at lines 51,070,572 and
51,071,460 has 42 matched controls, but 144 measurement-conditioned CZs
read the first multiplication's result before the second multiplication.
Combining just the final value updates would omit that intermediate
phase repayment.

The same scan found a 12-dimensional shared operand space in 16 of 44
forward pairs, but no matching control forms across the selected windows
in the existing decompositions. These checks rule out direct sharing of
the existing products in the scanned windows, not a different joint
decomposition or a redesign that changes when the measurement masks are
created and repaid. Neither stage was replaced.

## Experimental two-gauge search

```sh
scripts/regenerate_verify_dqi.sh data/dqi-gauge-search --gauge-search
```

The apex and `--apex-derived` builds have identical ordered Toffoli gates
and guards. A same-seed fire-count trace found differences in the root
phase blocks and a fallback block, even though their textual guards
match. The new selector changes the gauge inputs to the decoder rather
than editing the guards.

For normalized residual `r_i` and root-zero response matrix `A_i`, the
selector tries to make `r_i + lambda + A_i mu = 0` at as many roots as
possible. Fixing an anchor `p` enforces `lambda = r_p + A_p mu`. Each
other root then votes for the unique `mu` satisfying
`(A_i + A_p) mu = r_i + r_p`. The selector scores the mode for eight
fixed anchors and compares it with the lambda-only incumbent. A zero
gauge scores one extra vote because it skips that gauge's phase block.
The search adds classical instructions, but no qubits or Toffolis.

The regeneration script rebuilt and ran the official verifier on
`2c1633d12b494c6dcb144e8f3c203d42c009869cca6f617c6776d7161de10801`
at 900 qubits and 318,855 static Toffolis:

| Salt (102,400 shots) | Status | Value / phase errors | Mean Toffolis | Cost |
| --- | --- | ---: | ---: | ---: |
| Default | PASS | 2 / 0 | 316056.7120996094 | 307562475833.02234 |
| `private_audit_1` | PASS | 2 / 0 | 316057.57438476564 | 307563314943.68634 |

The mean Toffoli count fell below the apex on both salts, but the value
errors increased the default cost to **1.0084937045×** the apex cost.
This variant does not meet the zero-error target. Use `--apex-derived`
to reproduce the byte-identical `6ecc723` build above, which had zero
errors on both of its official salts.

To separate changes in the decoder from changes in hash-derived draws,
we replayed the gauge-search build's two official runs on all three
circuits with identical inputs, simulator seeds, and 256-shot batches.
All three had value errors on exactly the same four shots (zero-based):
`26775` and `91894` on default, and `5549` and `48386` on
`private_audit_1`. No other value or phase errors were reported.

| Matched inputs (102,400 shots per salt) | Gauge search mean Toffolis | `6ecc723` mean Toffolis | Apex mean Toffolis | Gauge search / apex cost |
| --- | ---: | ---: | ---: | ---: |
| Default | 316056.71210 | 316068.33751 | 316057.99665 | 0.999995935712× |
| `private_audit_1` | 316057.57438 | 316069.17724 | 316058.84271 | 0.999995987044× |

The ratios use unrounded means: all three circuits have the same qubit
count and repetition factor on each matched run. These ratios are not a
comparison of the circuits on their separately seeded official runs.

## Leaderboard targets and the width floor

The official verifier requires 70 disjoint quantum syndrome registers of
12 qubits each and checks that all are restored. Thus every valid circuit
uses at least 840 physical qubits; 700 or 525 qubits cannot meet this
interface. At 840 qubits, keeping the public-apex Toffoli mean and
repetition factor would reach only **0.8711×** the apex cost.

Holding the zero-error repetition factor fixed, these are the approximate
mean-Toffoli budgets for the requested DQI cost ratios:

| Target ratio | At 900 qubits | At the 840-qubit floor |
| --- | ---: | ---: |
| 0.61× | 192,796 | 221,322 |
| 0.34× | 107,460 | 123,360 |

## What would beat the apex

At 900 qubits and zero errors on both 102,400-shot salts, the
`--apex-derived` build needs to save **more than 10.301 mean Toffolis**
to beat the public default cost. A 300-Toffoli saving would put it at
about **0.99908×**. The following results distinguish executed savings
from static reductions and isolated equivalence from full-circuit
verification.

| Route tried | Result and blocker |
| --- | --- |
| Port the apex's gate reductions | Saved 117 static Toffolis and passed both salts with zero errors; the default cost is still 1.00003259×. Aligned Toffoli operands and guards are identical to the apex's, so there is no further textual guard change to port. |
| Delete or Cliffordize isolated Toffolis | A 337-gate deletion trial gave 45 value errors; deleting the 19 return fallback CCXs gave 27,253 phase errors. Searches for known controls, canceling ANDs, and additional measurement-only uncomputation did not establish a safe executed saving. Deleting branches that never fire would not improve the mean. |
| Replace field multipliers or fuse repayment | The standalone return census found 202 24-input/12-output windows already at 42 products. The first 84-product repayment block has disjoint operands; the other shared-input windows have separate value/phase destinations. A Python synthesis of the representative return pair preserved all quantum outputs (including scratch), classical outputs, and phase on 8,192 matched inputs, but both implementations executed 84 Toffolis. There was no saving to apply to the other pairs. |
| Search the two global gauges | Eight anchors saved 1.2846 mean Toffolis on matched default inputs, but the separately seeded official runs had two value errors on each salt. Replay reproduced all four failures on the apex and on `--apex-derived`, pointing to the shared decoder rather than the gauge selector. |
| Change guard polarity | The existing circuit uses 50,935 guarded CCX/CCZ gates across 292 textual guard stacks. In a root-test cell, inverting just the guard swapped the phase results for guard inputs 0 and 1 from `[0, 1]` to `[1, 0]`. Re-encoding the guard with the opposite polarity while preserving the predicate leaves the firing probability unchanged. |
| Reallocate 900 → 899 qubits | Parity encoding lowered isolated windows, but not all 4,950 peak windows. The dirty-wire `q81` alternative adds about 8,036 mean Toffolis; early HMR with one fewer scratch adds about 2,009. Both exceed the **693.23** extra mean Toffolis that a 899-qubit build could afford, even if the other windows were free. |

The dominant guard families are `b49158` and `b49159`: 44,275
static gates and 44,206.813 mean default executions between them. The
separate 11-gate `b489082` block tests whether the selected `mu` is
nonzero and never fired in either lambda-only baseline run. On the
4,096-shot same-seed comparison, the three families' net execution
differences versus the apex were +43,758, +29,271, and −30,910,
respectively. The first two labels are reused for changing predicates;
the aggregate counts are not three fixed measurement-bias estimates.

Tracing writes to all 50,935 guarded sites, with the two gauges,
classical inputs, and HMR outcomes treated as separate sources, gives
33,187 sites potentially dependent on both gauges and classical inputs,
11,088 additionally dependent on HMR, and 11 dependent only on `mu`.
Of the 6,649 sites outside those families, 6,638 had HMR-only guard
provenance and 11 had no tracked variable source. This is a conservative
dependency classification, not a claim that every dependency is active
on every input.

Doubling the search from eight to 16 anchors kept 900 qubits and
318,855 static Toffolis, but increased the build from 191.2 million
to 312.6 million instructions. Matched-input Kickmix replay of 4,096
shots from each salt gave zero value and phase errors for all three
circuits:

| Matched inputs | Public apex | Eight anchors | 16 anchors |
| --- | ---: | ---: | ---: |
| Default mean Toffolis | 316058.80542 | 316057.44385 | 316054.57031 |
| `private_audit_1` mean Toffolis | 316063.69922 | 316062.52563 | 316059.67627 |

The 16-anchor build saved 4.235 and 4.023 mean Toffolis versus the apex
on those matched draws. Both full official-salt runs for
`8551bfcc8af314fb4eb53d926add31bd138493a2c6fbb062459937406d1f2c0b`
reached the verifier's report assembly but failed at
`circuit.reaction_depth()` with `MemoryError: std::bad_alloc`, leaving
no official errors or scores to compare. This expansion is not a
verifier-qualified build.

**Remaining routes and potential payoff:**

- The exact 12-bit response matrices allow both stored gauges to be
  optimized jointly by enumerating all 4,096 `mu` values and, for each,
  finding the best `lambda`. On 256 offline inputs the selector's
  surrogate score was 8.219 for eight anchors, 8.520 for 16, 9.363 for
  128, and 9.902 for exhaustive search. At 11 Toffolis per additional
  skipped root phase, exhaustive search offers roughly 19 more mean
  Toffolis than eight anchors **if** those extra votes turn into skipped
  phases. This is an objective estimate, not a measured verifier saving.
  There is no proven independent per-block gauge or cheaper equivalent
  complement for the guard predicates. A larger search also needs a
  more compact classical mode finder so it can produce an official
  report on the verifier's memory budget.
- Fixing the shared decoder failures would make small gate savings
  visible in the official score. On the matched two-salt replay, the
  failure estimate was 4/204,800 (about 1 in 51,200). One error on a
  102,400-shot official salt raises the repetition factor from 1.19126 to
  1.19673 (roughly a 0.46% cost penalty).
- A complete 899-qubit schedule with unchanged mean and errors would
  cost about **0.99781×** the apex; reaching the 840-qubit interface floor
  at unchanged mean would reach about **0.8711×**. The missing step is a
  cheap reallocation across *all* peak windows, especially the repeated
  root tests.
- A different joint decomposition that preserves or reschedules the
  measurement-dependent repayment is still open. Saving one executed
  Toffoli per each of the 47 shared-operand return sites would already be
  useful if each scheduled site executes once per shot; a 0.61× result
  needs roughly 94,700 fewer mean Toffolis even at 840 qubits.

## Source layout

- `selector.py` maps input bits to 4,024 twelve-bit residuals and sorts them with an odd-even sorting network to select the gauges. It also emits the gauge application, root-1330 phase contribution, and final gauge restoration. Each row of `selector/residual_maps.tsv` gives one input word’s twelve GF(2) parity masks for one residual.
- `arithmetic.py` synthesizes the four D16 substitutions. Each row of an input-form table defines two XOR parities. Their product toggles the outputs selected by the matching output mask. All four sites reuse the same 70-term formula. They also share the input forms of an 84-term companion block with site-specific output masks. Each wiring JSON maps mask positions to physical qubits.
- `stages.json` orders the decoder and selects the original or replacement source at each field site. The inherited decoder and the instructions around the generated products, including measurement and phase handling, are recovered native KMX assembly. The upstream optimizer that chose the formulas was not recovered. Use `xz -dc` to read a KMX stage or decompress, edit, and recompress it.
