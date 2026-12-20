# Scratch DQI decoder

This design is independent of the native decoder blobs. PR #4 remains the
fallback; its release, apex-derived, and gauge-search variants are unchanged.

## Verifier contract

- The default instance is `m=4095, n=70, degree=12, r=2016`, over
  `GF(2^12)` with modulus `0x1053` and primitive element `alpha=2`.
  The verifier samples error weights up to 35, with distinct positions
  and nonzero values, and independently samples the classical masks.
- The only declared registers are little-endian, disjoint 12-qubit
  `S0..S69` and disjoint 12-bit classical `E0..E4094`. The verifier
  supplies `S_i = XOR_j e_j alpha^((i+1)j)` and masks `E_j=M_j`.
  There is no quantum error-word output. Restore every syndrome bit,
  return every other qubit to zero, and apply the global sign
  `(-1)^XOR_j (popcount(e_j & M_j) mod 2)`. The verifier does not check
  the final classical bit values. The syndrome interface alone forces
  at least 840 physical qubits.
- KMX measurements, resets and classical control are allowed; `Z_POW`
  is not. An HMR records a random X-basis outcome and resets its wire:
  any input-dependent sign from the measurement still has to be paid.
  In particular, `HMR(a AND b)` followed by `CZ(a,b) if outcome`
  uncomputes a clean temporary AND without another Toffoli.
- On each salt, use 102,400 shots, in batches of 256. Seeds derive from
  the binary KMB SHA-256 and salt. The scored error count is bad values
  (including dirty ancillae) plus bad phases on value-correct shots.
  `eps_plus` is the one-sided Clopper–Pearson upper bound with tail
  probability `2^-128`; passing requires `eps_plus < 1/16`.
  Cost is `ln(2)/(-ln(1/2 + 2 sqrt(eps_plus))) * Q^2 * mean(CCX+CCZ)`.
  Require zero value and phase errors on both default and
  `private_audit_1`; at zero errors `R=1.1912604648`. The final build
  needs a pinned KMB hash and unmodified verifier reports for both salts.

## Architecture and budget

Choose a fraction-free projective key equation followed by a linear
Chien scan as the starting architecture. For `X_j=alpha^j` and
`S(z)=S_0+S_1 z+...`, use a locator proportional to
`Lambda(z)=product_j (1+X_j z)`. The evaluator is
`Omega=(Lambda*S) mod z^70`. At a root `z=X_j^-1`,
`e_j=Omega(z)/Lambda'(z)` with this syndrome convention. A common
nonzero projective scale cancels in the ratio. Verify all orders,
including the zero-error word and degenerate pivots; never assume a
particular error weight based on the verifier's sampling distribution.

| Candidate component | Budget / decision |
| --- | --- |
| Rectangular Berlekamp–Massey | A reference with 70 iterations, 35 discrepancy products and 36 update products per iteration would schedule 4,970 multiplications (about 208,740 Toffolis at 42 per product) before pivot control, phase, or cleanup. Reject that schedule for the target; count the actual live triangular schedule before committing to a key-equation implementation. |
| Projective Euclid or bounded-degree in-place BM | Reuse coefficient slots as the two polynomial degrees change; avoid normalizing by a field inverse at every step. Represent multiplication by public constants, squaring, and Frobenius with binary linear maps. Use a degree-12 bilinear multiplication as the priced primitive (42 CCX is the existing comparison point, not an optimality claim). The storage map must borrow syndrome slots reversibly: even a separate 36-word locator would add 432 qubits by itself. |
| Chien scan and mask phase | At position `j`, maintain coefficient `i` scaled by `alpha^(-ij)`. XOR the words into a field accumulator; advance each coefficient with a fixed CNOT/SWAP map. The kernel in `scratch_chien.py` applies the mask parity of a supplied value only at a zero locator evaluation, using 10 CCX and one CCZ plus HMR/CZ cleanup. A full sweep prices that kernel at 45,045 Toffolis and 23 reusable scratch wires beyond the supplied locator and value. It does **not** yet produce the value or supply a compact whole-scan schedule. |
| Root values | Do not insert a coherent field inversion at each of 4,095 positions. Investigate a locator-dependent transform that computes amplitudes only on the support and a batched inversion over at most 35 nonzero derivatives. The cost of representing and retrieving a coherent location, and of coherently indexing the arbitrary masks, belongs in this budget. |
| Return | Uncompute products at the point of last use. For any irreversible overwrite of a syndrome-derived value, derive its measurement-dependent phase correction in the surviving representation before counting the overwrite as a saving. The existing 106,833-mean decoder return is a comparison, not an amount assumed recoverable. |

At `0.61 * 304972132671.94635` and zero errors, the mean-Toffoli budget is
about 209,200 at 864 qubits (221,322 at the 840-qubit floor). After the
root-phase kernel, the 864-qubit budget leaves about 164,200 mean Toffolis
for the key equation, values and any return work. The width and remaining
budget are design gates, not predicted results.

## Key-equation milestone

`scratch_key_equation.py` implements a scalar fraction-free BM reference
and an independently generated GF(2^12) multiply-accumulate. The
multiplier evaluates cubic polynomials at seven GF(8) points, uses six
binary products at each point, and folds interpolation and reduction
into the output parities. It uses 42 CCX without scratch. The in-place
coefficient update `C <- b*C + d*B` uses 126 CCX per call: one
multiplication to compute `b*C`, one with the supplied inverse of `b`
to clear the old `C`, and one to accumulate `d*B`. Kickmix measured
126 Toffolis per shot at 72 qubits for the isolated update (five input
words and one reusable 12-qubit scratch word). This is not a width
measurement of the key equation: it excludes the rest of the
polynomials, pivot, discrepancy and branch history storage.

The reference checks the locator and amplitude identity at known roots
for every supported weight, including a word with zero first
discrepancy. The KMX test separately compares the coefficient update
against field arithmetic on 256 matched inputs and checks that the
scratch and phase are clean. The full key-equation schedule has not
been emitted or compared against the fallback decoder.

On 256 samples from the verifier's input distribution (NumPy seed
`20261220`), the scalar reference counted mean field products of
1,274.0625 for discrepancies, 1,032.0625 for pivot scaling, 970.9141
for shifted updates, and 500.6875 for the evaluator. The running budget
adds 45,045 Toffolis for Chien phase, assumes zero errors and treats 864
qubits as a target, not a measured full width:

| Partial schedule | Projected mean Toffolis | At 840 qubits | At 864 qubits |
| --- | ---: | ---: | ---: |
| Reference arithmetic with one product per scale | 203,709.52 | 0.56146× | 0.59400× |
| Same schedule priced with the measured in-place scale-and-clear kernel | 247,056.14 | 0.68093× | 0.72039× |

These projections omit reversible degree and shift logic, pivot inverse
generation, root amplitude production and global restoration. They
price the reference's input-dependent arithmetic counts, not the mean
of an emitted controlled circuit. **The direct in-place schedule is
over the 0.61× target even at the 840-qubit floor.** Do not expand it
into a full emitter as-is.

The next design gate is a reversible shear schedule: instead of
rescaling all coefficients, normalize one discrepancy per iteration
and update by `C <- C + ratio * z^shift * B`, or obtain the same
kind of update from a Euclidean representation. That trades whole
polynomial scaling for a reciprocal and the storage/repayment of pivot
information. The old discrepancy cannot generally be recovered by
re-evaluating it on the updated locator, since the update cancels it.
Account for the storage and phase of that information, including how
the original syndrome is recovered, before projecting a full cost.
After a complete key-equation stage passes, integrate coherent root
values, phase application and restoration, then run both official
salts on the assembled circuit.

## Root-value and phase milestone

Compute a value polynomial `V = Omega / Lambda' mod Lambda` once,
rather than performing a field division at every Chien site. The
locator for a valid syndrome has distinct roots, so the derivative is
invertible modulo the locator. At each root, `V` evaluates to the
amplitude expected by the verifier. `scratch_root_values.py` checks
this route in scalar arithmetic and emits a reversible monic
polynomial-division block: the quotient occupies the cleared leading
slots, and division is reversed without storing a second dividend.
This block has a public degree and does not yet implement the
data-dependent Euclidean chain.

`emit_value_phase_sweep` takes the locator and value coefficients,
uses the locator's constant-term word temporarily for the site
evaluation, and computes the mask parity directly from the rotated
value coefficients. It needs 11 clean scratch qubits, including the
parity target. Its HMR/CZ cleanup does not repeat the root-test
Toffolis; a final CNOT-only map restores both polynomial banks.
Kickmix measured 863 wires and 11 Toffolis per site in the degree-35
layout. Emitting all 4,095 sites in that layout produced 24,946,741
instructions, 350,421,803 KMX bytes, and 45,045 Toffolis. The 863-wire
measurement is for this phase stage, not a full circuit; the stage
does not retain a separate copy of the syndrome.

On the same 256 input samples, direct scalar value interpolation
scheduled 3,372.01 field products and 17.79 field inverses on average.
Charging 42 Toffolis per scheduled product and ignoring inversions,
reversible storage and restoration gives this partial budget:

| Partial schedule at the phase stage's width (863 qubits) | Projected mean Toffolis | Projected cost / apex |
| --- | ---: | ---: |
| Direct in-place key-equation pricing and root phase | 247,056 | 0.71873× |
| Above plus direct scalar value interpolation | 388,680 | 1.13074× |

The second row prices a particular schedule, not a lower bound.
Expanding that schedule directly would miss even the relaxed
below-apex milestone before global restoration. For the next
interpolation design, write `Lambda=A^2+z B^2`, so `Lambda'=B^2`.
A half-degree Bezout relation `u A+v B=1` gives
`(v^2+z u^2) B^2 = 1 mod Lambda`. This avoids a full-degree
Euclidean solve; bulk products can also use field evaluation and
interpolation instead of coefficient-pair multiplication. Both
changes still need a reversible storage and cleanup schedule.

## Forney sweep pricing and measurement cleanup

The Forney sweep can evaluate `Lambda`, `Omega` and `x Lambda'`
using only CNOTs and fixed field scales. In the rotated locator the
odd coefficients XOR to `x Lambda'(x)`; multiplying by the known
`x^-1` yields the derivative. The bottleneck is the reciprocal, not
evaluation. A root flag is quantum; using it as a control does not
turn the gates into classically skipped instructions. Reading the flag
in the computational basis would distinguish syndrome branches.

The following prices use the existing 42-CCX multiplier and count
all 4,095 sites. They are specific constructions, not lower bounds.
The five-product zero-safe field inverse uses a Frobenius addition
chain for exponent 4094; linear maps and scratch are not priced here.

| Forney construction | Toffolis per site | Full sweep |
| --- | ---: | ---: |
| Explicit value, mirrored inversion and value cleanup | 515 | 2,108,925 |
| Explicit value, measurement-based value cleanup and mirrored inversion | 473 | 1,936,935 |
| Fused mask product, mirrored inversion | 443 | 1,814,085 |
| Fused mask product, ignoring inversion cleanup | 233 | 954,135 |

For the fused product, the classical mask induces the bilinear form
`(a,b) -> mask · (a*b)`, where `a=Omega(x)` and
`b=Lambda'(x)^-1`. A mask-dependent linear basis change implements
it with at most twelve CZs, or twelve CCZs controlled by the root
flag. This avoids the quotient word but not the inverse. A full
12-bit inverse lookup using a unary traversal of the binary address
tree would also cost 4,094 prefix ANDs per site before phase or
cleanup. Dividing only at the at most 35 roots would require a
separate coherent support-extraction and mask-lookup schedule; this
table does not price that architecture.

Instead, the scalar interpolation reference now solves the
half-degree Bezout relation described above. On the same 256-sample
draw it schedules 2,650.94 field products (down from 3,372.01) and
17.79 field inverses on average. The multiply-accumulate emitter
also has measurement-based cleanup: for a live word
`t=sum_i a_i*b_i`, HMR leaves a phase that is bilinear in its
still-live operands and removable with outcome-conditioned CZs.
The coefficient-update emitter uses this to clear old `C` as
`b^-1 * (b*C)`, dropping the earlier measured 126 CCX to **84**
at the same 72 quantum wires. The pivot inverse must already be live.
This cleanup is not valid after overwriting the operands unless the
erased value has another known bilinear representation.

| Updated partial schedule at 863 qubits | Projected mean Toffolis | Projected cost / apex |
| --- | ---: | ---: |
| New coefficient-update pricing, key equation and root phase | 203,710 | 0.59262× |
| Above plus half-degree value interpolation | 315,049 | 0.91653× |

The projected headroom is about 28,700 mean Toffolis at 863 qubits
before reaching the apex. This excludes reversibly generating
reciprocals, recovering the syndrome and managing coherent
degree/branch history. Neither the full width nor restoration cost
is measured. Landing below the apex still needs full key-equation
and value-conversion emitters with an in-place storage schedule and
a valid global phase correction.
