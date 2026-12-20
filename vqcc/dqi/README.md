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

## Source layout

- `selector.py` maps input bits to 4,024 twelve-bit residuals and sorts them with an odd-even sorting network to select the gauges. It also emits the gauge application, root-1330 phase contribution, and final gauge restoration. Each row of `selector/residual_maps.tsv` gives one input word’s twelve GF(2) parity masks for one residual.
- `arithmetic.py` synthesizes the four D16 substitutions. Each row of an input-form table defines two XOR parities. Their product toggles the outputs selected by the matching output mask. All four sites reuse the same 70-term formula. They also share the input forms of an 84-term companion block with site-specific output masks. Each wiring JSON maps mask positions to physical qubits.
- `stages.json` orders the decoder and selects the original or replacement source at each field site. The inherited decoder and the instructions around the generated products, including measurement and phase handling, are recovered native KMX assembly. The upstream optimizer that chose the formulas was not recovered. Use `xz -dc` to read a KMX stage or decompress, edit, and recompress it.
