# Family-C inverse-square-root generator audit

**Status: upstream reference rebuilt; source-only replacement integrated.**
The build under `vendor/family_c/` uses a different schedule and does not aim
for byte identity with the published circuit.

## Rules and attribution

- [Competition rules, B.5, B.6 and B.7](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/rules):
  the winning submission and its generator must be licensed under Apache 2.0;
  external data must be “publicly available and equally accessible to use by all
  Participants of the Competition for purposes of the competition at no cost”
  or meet the Reasonableness Standard; delivered code “must be capable of
  generating the winning Submission.”
- [Pinned host ruling](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/discussion/768065):
  the artifact must “programmatically generate[] every submitted `.kmx` /
  `.kmb` file.” The host allows compatible public open-source generators with
  their license, notices and attribution preserved, but excludes external
  precompiled circuits, embedded raw circuit text and unexplained gate/table
  dumps. Saved fit parameters require the optimization/search source and
  deterministic generation of the exact submission. The generator rule applies
  to all three tasks even for a single-task cash prize.
- [Matt Liston's combo-m4 kit](https://www.kaggle.com/datasets/mliston/vqcc-milestone-generators-32-30740)
  includes an Apache-2.0 `LICENSE`, `NOTICE` and `CREDITS.md`. It applies
  `invsqrt/recipe/sp/x0g8.py` to a working copy of
  [Team ThemBones' version 2 release](https://www.kaggle.com/datasets/danishlynxthembones/vqcc-thembones-milestone-generators).
  The patch implements Almond Labs' guard-lending change, as credited in the
  Liston kit. ThemBones supplies its own Apache-2.0 `LICENSE` and `NOTICE`
  and the inherited `third_party__syed3000_invsqrt__LICENSE` and
  `third_party__syed3000_invsqrt__NOTICE` from
  [Syed Asad Ali's generator](https://www.kaggle.com/datasets/syed3000/vqcc-own-circuit-portfolio).
  Preserve these materials and mark local modifications when vendoring the
  audited source. This audit covers invsqrt only, not either kit's other tasks.

## Inputs that affect the circuit

Paths in this table are relative to the kit's `thembones_generators/invsqrt/`
unless otherwise indicated.

| Input | What the build does | Required before adoption |
| --- | --- | --- |
| Published circuit binaries | Liston's `invsqrt/build_driver.sh` synthesizes two placeholder circuits, builds a real emit, and uses copies of that emit as both comparison bases. The width, affine, post-chain and split-debt passes operate on generated intermediates; the driver does not populate its workspace from `thembones_set/`. | Keep verification and published comparison artifacts out of the build inputs. Do not vendor `.kmx` or `.kmb` files. |
| Row-24 M9 phase device | Liston's `ours/m9spec.py` finds the reached wire patterns from the two placeholder emits; `tools/invsqrt_fc_s18m9q.py` solves the residual phase repair on those patterns. The device is generated and not shipped. | Retain this derivation and check the content digest excluding its local path. |
| `data/r59b0/router.json` | `src_s18_srcM/invsqrt_fk_epN.py:_r55_net` computes cone windows and schedules which controls to hold, but it reads the endpoints, masks, and visit order. The first six full-router layers are a mechanical lift of the stored 13-slot `coset23b_full.json`: each pair `(a,b,m)` yields `((2a+h)%26,(2b+h)%26,m)` for `h=0,13`. The final reflection completes the cyclic shift. Replaying all 11 classes checked the shifts, and an alternating path through the last two layers from slot 4 reproduced the visit order. | Generate the coset matchings and masks from the shift constraints; lifting the stored coset merely moves the gate list upstream. `tools/invsqrt_fk_rtsat.py` is a related matching search, not a demonstrated replay of the recorded `cal_L7_T23.json` search. |
| `prog/dq18c.staged.json` | `tools/f9_i1_stack.sh` copies this six-AND q18 network into `fcsup/sc8_q18.prog.json`. Liston's driver skips `tools/invsqrt_fc_s19stage.py` because the flat `ctl_f1_q18k6.json` witness is not included. The stage converter validates a network; it does not discover one. | Generate the truth specification from the arithmetic model and synthesize the network. `tools/inv_i39_ssat.py` can search for staged networks against a truth specification; it is not invoked by this recipe. |
| `cfg/cfg_M.json:h1c.sw` and `cub_rot2e6e_acc.json` | `_sword_g0` consumes 128 word values, a 10-AND six-output forward program, and six per-bit measured cleanup programs. It checks the forward program against the stored values and schedules the supplied ANDs. The folded rounding word has an exact arithmetic derivation, detailed below; the saved networks are not regenerated. The cubic correction has a separate saved table and gate program; `data/r59b0/SOURCE.txt` attributes the fitted cubic and its search history. | Use the arithmetic derivation for the word values. Derive the cubic table from the fitting objective, and synthesize the forward and cleanup programs from the resulting truth functions. Replay the generated networks on the full table domains. |
| Other saved arithmetic networks | The emitted stack also reads `fcsup/sc8_q19.prog.json` through `sc8_q21.prog.json`, `w22_k6_m7_fc16.json`, `m7_prog_w23_fc16.json`, and `m7_prog_w24.json`. These are saved Boolean networks, not the synthesis input functions. | Derive their truth specifications and replay a deterministic synthesis step; do not just transcribe their gates into Python. |
| `src_s18_srcM/invsqrt_fc_narrow_r32.json` | Saved carry-pebbling main lines. `invsqrt_fc_narrow.py:r32cache` calls the included `r32_inv-clean_pebble.py` solver for this cache. A regeneration in a fresh copy matched byte for byte (SHA-256 `1a414e44cce439730464ab4fae8818f026b18f0b59146de2ed1cebaf6178ad82`). | Invoke this derivation in the build; the upstream build only reads the cache. |
| `data/r59b0/angles.json` | `invsqrt_fw_fcpolrun.py` passes the saved `ang` and `feat` integer coefficients (27 and seven entries) to `build_full`. Both the README and `SOURCE.txt` trace them to the k9f fit; no LP runs on this path. `tools/invsqrt_fk_angles.py` can refit an emitted circuit, but has not been shown to produce the exact saved coefficients from an independent analytic seed. | Fit deterministically against the official target and full input domain, starting without the saved angles; record solver inputs and versions, and compare the resulting coefficient or circuit hashes. Do not attribute an exact published replay to the generic LP without running it. |
| `cfg/cfg_b312g.json:r91_splitdebt` | Saved phase-repair terms and patterns used to locate the rewrite. The pass `invsqrt_fc_s19r91pass.py` matches them against the freshly generated circuit; it does not copy a compiled circuit. Running `r91_inv_step_build_exact.py` on the pre-repair intermediate at coin `b269` and operation `16772` reproduced the eight early and two late terms exactly and reported zero mismatches over 3,133,452 inputs. | Invoke the included derivation after identifying the rewrite site, instead of reading the saved coefficients. |

### Folded rounding word

For the published `h1c.sw` configuration, take the half-unit pair
contributions `(i, j, p)` returned by
`invsqrt_fc2_patch_h1c.active_parts`: part 2 of merged rows 5 and 6,
part 1 of rows 6 and 7, and part 2 of row 7 (the `row7` option).
Sum `(Tf[i] XOR Tf[j]) << p` over those contributions and add the
parity of each literal in `sw.fold` to get the half-unit correction.
Round it up to whole units, then subtract the parity of `sw.cinp`;
`_sword_g0` injects that parity separately as the adder carry-in.
Enumerating `Tf[1:8]` reproduced **128/128** saved values exactly.
This explains the table values, not the choice or scheduling of the
10-AND network and the cleanup programs.

### Endpoint truth specifications

Using the published cubic table plus the separate `cubcin` parity,
`tools/r37_inv_40_ref.py:h_table` computes the signed H1 correction table.
`tools/r63_inv_ghost_state.py dump` then models the divider and endpoint
state over all 3,133,452 inputs. Running `prob` on that state with
target `q18` and support `q17,w20-w25` produced 95 care classes and
matched `prog/q18_p7.json` byte for byte (SHA-256
`cd9962f2d80a7256176f605923feb842a9c7c08d720185a6af21ac925b0f897c`).
The same modeled state replayed the q19, q20, and q21 programs with zero
mismatches. This derives the q18 truth specification conditional on the
published cubic table; it does not regenerate the gate witnesses or
explain how the cubic table was selected.
The included staged SAT solver with the published six-AND,
three-temporary shape and no first-gate restriction hit a 90-second
timeout; that run establishes neither satisfiability nor a lower bound.

### Independent angle fit

Starting from `ang[p] = 2^(p+28)` and
`feat[p] = 2^(p+54) - 2^(p+28)` in units of 2^-64 turns, the included
`invsqrt_fk_angles.py` extracted the 33 generic rotation features and
fit them over all 3,133,452 inputs. The nominal minimum margin was
`-804261424`; the fit reached `51917279` units. The helper needed a
reporting-only change in the scratch build because its logarithmic
cost comparison assumes a positive nominal margin. With `start=10000`,
the refit changed four of 37 emitted rotation instructions relative to
the published emit; the largest difference was `678708008` units.
The default start size also differed at four rotations. This is a
working independent fit, not a byte-exact derivation of the saved
coefficients or a verification of a refitted final circuit.

No replacements have been integrated into the build. The exact originating
search inputs and tie-breaking for several saved networks and fits were not
found in the release; a new deterministic derivation may produce a different
baseline.
The upstream reference was rebuilt separately to distinguish compatibility or
tuning differences from the changes made for eligibility.

The kit's whole-tree manifest check also reads unrelated chemistry circuit
files; those are checksummed, not passed to the invsqrt emitter. An invsqrt-only
vendor build should use a manifest limited to its own source and derivation
inputs.

## Source replacement experiments (not integrated)

- **Cubic correction:** `public/liston-nominal2/fit_cubic.py` derives the
  32 bins by testing integer corrections against the exact divider/word
  model and official integer phase targets. It selects the smallest
  correction on a maximin tie, accounts for the carry-in parity separately,
  and refits the angles with single-threaded SciPy 1.15.3 HiGHS, rounding
  offsets to integer units of 2^-64 turns. The model found a positive
  margin of `20112877` in those units without reading the published
  correction values or angles. A second run produced identical JSON
  (SHA-256 `da6e733f4a23e04a35ff51ab602fa03bc9bcc24eb66bdf1b8a5bb0f128ce4907`).
  This is a fit in the arithmetic model, not an official verification
  of the emitted circuit.
- **Router:** consecutive reflections with centers `1, 2, 4, 8, 16`
  turn each run of set exponent bits into a translation by the sum
  of the bits' weights. The controls are XORs of adjacent exponent bits
  (zero outside the word). The constructive 61-pair router in
  `public/liston-nominal2/derive_logic.py` passes all 16 permutation
  checks; it was not verified as part of a complete circuit. An earlier
  97-pair construction plus a newly synthesized q18, retaining all other
  upstream inputs, passed the official CLI at one shot per input:
  3,133,452 shots, 40 qubits, score `72401.98654882438`.
- **Staged rebuilds:** the fixed-seed, symmetry-broken CaDiCaL 1.9.5
  q18 search exhausted a 1,000,000-conflict budget, not an UNSAT proof.
  Deterministic Reed–Muller interpolation on the care rows produced
  82/32/15/1-AND q18/q19/q20/q21 programs. Each matched the updated
  model on all 3,133,452 inputs. Bounded SAT also produced 5- and 3-AND
  word-convention w23 and w24 programs; the 6-AND, one-temporary and
  7-AND, two-temporary w22 attempts both exhausted their conflict budgets.
- **Folded word:** a 24-AND carry-save derivation reproduces the entire
  128-row rounding word but does not fit the upstream two-temporary
  schedule as one block. Splitting into synthesized per-bit programs
  let the raw emitter finish at 44 qubits and about 2,088 expected
  Toffolis. The final emitted-angle fit had positive margin
  `26742673`, but a one-shot-per-input run of the official CLI rejected
  this scratch build: `x was not restored.` The scratch build still
  reused upstream word rebuilds and the upstream M9 device. A smaller
  factored Boolean program was exact on the table but failed to schedule
  in three temporaries; raising the H1 cap to 42 made the emit fail at
  the H1 row-adder block-shape assertion.

## Source-only build

`vendor/family_c/build_derived.py` copies only Python source to its working
directory. Its recipe contains arithmetic and scheduling choices, not
table values, gate lists, fitted angles, or circuit bytes.

| Active input | Derivation used by the build |
| --- | --- |
| Reference targets and cubic table | Integer square-root reference and deterministic per-bin fit over all official inputs; the staged emitter generates the cubic program from those values. |
| Folded word and cleanup | Enumerate 128 rows from the H1 pair weights and folded carry terms. Interpolate the folded word in single- or two-output stages, sharing ANDs across outputs when possible. Price candidate stage orders with the same prefix-tree scheduler used at emission, with two scratch wires plus any still-unwritten output wires. The separate measurement-cleanup programs factor products with a common prefix. |
| H1 Chi | Build 105 reachable control patterns from the forward and post-increment arithmetic and interpolate both functions. |
| q18–q21 and w22 | Grouped Reed–Muller interpolation produces 38/15/6/1 and 31 ANDs respectively; all are replayed on the 3,133,452 modeled inputs. |
| w23 and w24 | Fixed-seed CaDiCaL search for 5- and 3-AND witnesses, with bounded conflicts and full-domain replay. |
| Router | On a 13-slot ring, enumerate the candidate pairs from Liston's six reflection centres. Fixed-seed CaDiCaL derives which pairs to include and their linear controls from the exact shift constraints, with at most 23 pairs. Lift to both parity classes and add the odd-shift reflection to obtain 59 pairs; generate the walk by alternating the last two reflection centres. No saved pair, control, or visit-order list is read. Replay all 11 reachable shifts (0 through 10; the normalizer shifts by two bits up to bit 20). |
| M9 | Compare two source-emitted placeholders, extract 1,554 reached patterns, then solve and replay the residual quadratic phase repair. |
| R32 | Run the upstream carry-pebbling solver on every clean build; no saved cache is shipped. |
| Phase angles | Start from analytical dyadic angles, extract each rotation's truth column from the generated circuit, and refit with a single-threaded LP rounded to integer units. |
| R91 split-debt | Not used: this route emits a complete circuit without the upstream R91 post-pass or its saved terms. |

The earlier restore trace first diverged across the final MAIN undo rather
than across folded-word cleanup in isolation. The earlier witness set used
physical `q28`/`q32` references despite changed wire allocation. Replacing
the MAIN retire/rebuild programs with logical-wire witnesses left no sampled
mirrored-boundary differences, including H1. That witness replacement kept
the then-current folded-word programs. This localizes the old failure to the
retire/rebuild path; it does not isolate one stale reference as the sole cause.

### Source-emission cost profile

The counts below include each region's emitted forward and mirrored
operations, with measurement-conditioned ANDs weighted at one half. They
precede Liston's post-emission passes, which reduce the reference further.

| Region | Liston source emit | Initial derived emit | Per-output factoring | Shared H1 | 59-pair router |
| --- | ---: | ---: | ---: | ---: | ---: |
| NORM | 95.25 | 95.25 | 95.25 | 95.25 | 95.25 |
| ROOT | 70 | 70 | 70 | 70 | 70 |
| CENTRE | 18 | 18 | 18 | 18 | 18 |
| DIV1 | 250 | 250 | 250 | 250 | 250 |
| DIV2 | 246 | 246 | 246 | 246 | 246 |
| H1 | 195 | 702 | 418 | 366 | 366 |
| Final MAIN | 404.125 | 419.875 | 419.875 | 419.875 | 419.875 |
| END (including router) | 123 | 194 | 194 | 194 | 170 |
| Total | 1,401.375 | 1,995.125 | 1,711.125 | 1,659.125 | 1,635.125 |

Per-output factoring saved 284 expected Toffolis. Joint synthesis and stage
reordering save another 52 at unchanged width: the folded-word program
costs 51 Toffolis instead of 77, both forward and in the rebuild. The
joint stage for bits 2 and 4 costs 21 Toffolis, versus 25 if its same
output cones are emitted independently. The 59-pair router reduces the
modeled router cost from 121 to 99 by holding 19 controls instead of one.
The derived q18 rebuild uses 38 ANDs, and w22 uses 31 rather than the
upstream 6.

Streaming the folded-word outputs as the adder consumes them and reusing
measured Chi outputs during phase repayment removes the 41-qubit H1 peak.
The cubic stages also lend pending outputs and release each measured output
before its phase repayment. The H1 cost drops from 366 to 364, and the
full circuit peaks at 40 qubits with 1,633.125 expected Toffolis. An H1 cap
of 38 still emitted 40 qubits with MAIN at 40; reducing both caps to 38
failed to schedule the digit-23 recreation in MAIN.

### Official verification

The vendored build in a fresh directory reproduced the verified circuit byte
for byte (SHA-256 `a793fbd5b5f575f701744ac2883e89d47e2806a48300a0117d5cb79ae204490b`).
The official verifier, with batch size 6132 and six workers, returned
`PASS` on 200,540,928 shots: score `75008.73682165648`, 40 qubits,
1,633.125830189636 mean Toffolis, 1,875.218420541412 Toffoli-equivalent,
33 rotations, and worst error/tolerance `0.9997111884482361`.
The new bytes differ from the upstream 39-qubit reference because the
build uses new programs, routing, and angles and skips the R91 rewrite.

## Unmodified upstream reference

Running Liston's `invsqrt/rebuild.sh` in a fresh output directory printed
`MATCH 50f0140e0b6f37d4728047fc0791cc85958ee40977a54d84ad597f94ee5c0e19`,
the published 39-qubit, 63,035.54 reference. This used the upstream driver in
`--no-sandbox` mode with an isolated Python 3.10 environment, NumPy 2.2.6,
SciPy 1.15.3, Numba 0.68.1 and Kickmix 1.0.0 from PyPI. The competition's
bundled Kickmix extension did not load against this machine's libstdc++:
`GLIBCXX_3.4.32` was missing. The matching hash shows that this substitution
did not affect the circuit bytes. A second full rebuild in a fresh output
directory printed the same `MATCH` hash, and `diff -s` reported the two
generated KMB files identical.

The official local verifier passed the unmodified rebuilt circuit on
200,540,928 shots: score `63035.51763067109`, 39 qubits,
`1378.874401862746` mean Toffolis, `1616.2953238633613` Toffoli-equivalent,
33 rotations and `0.9995545416459666` worst error/tolerance. The score is
about 0.0214 below the published value, but the circuit bytes match. The
verifier samples measurement outcomes when counting Toffolis; this run
used a batch size of 6132 with default salt, and the published run's
verifier parameters have not been established.
