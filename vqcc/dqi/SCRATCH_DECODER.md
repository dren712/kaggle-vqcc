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

## Public-apex design check

The executable comparison is against Youichi Wada's public
`52c16613d889`, not an assumed source build. Its official default
result was 900 qubits, 318,855 static Toffolis, and 316,059.180078
mean Toffolis. The byte-aligned local build has the same ordered
Toffoli operations and guard scopes. Mapping the 318,855 gate
ordinals to the public apex's 4,096-shot guard trace recovers its
independent same-seed verifier mean of 316,058.460693. That trace is
the source for the measured rows below; it is not a new full-salt run.

The public source lineage implements **projective rational
interpolation**, not a Berlekamp–Massey recurrence. A fixed linear
map of the syndromes forms node evaluations. A confluent Thiele
continued fraction consumes value/derivative data at quadratic
extension-field nodes. It stores linear heads and a projective
carry, then synthesizes the locator/numerator pair with
`(N,D) <- (D, q_i N + P_i D)`. The source models differ in their
endpoint and exceptional-pivot handling. For scale, the older
v12 model's `seed_and_synthesis` schedules 663 base-field products
for its synthesis alone; the v8 model's `extractor_old` lists 456
quadratic-extension products for the complete ordinary extraction
path, plus inverses, before endpoint passes and synthesis. These
are **model counts**, not calibrated product counts for the apex.

For values the source lineage converts the whole pair before
scanning: solve a Bézout system for `(D,D')`, exploiting the
characteristic-two even/odd split to reduce it to a half-degree
Euclidean solve with two payloads. A Horner transform yields
`R = N/D' mod D`; a variant folds an additional public factor
into the scan coefficients. Known position-dependent geometry is
absorbed into the classical masks. Thus the root/value sweep
evaluates two polynomials by linear maps and tests the locator;
it does **not** run a field inverse per root. The source return
reconstructs the old representation, including recovering heads
as endpoint quotients, undoes the value conversion, and pays
measurement-dependent quotient/product phases. It is neither a
pure time reversal of the instruction list nor a free HMR reset
of the decoded state.

These algorithm identifications are supported by the upstream
mathematical models (`dqi_v8/v8_model.py`: `extractor_old`, `synth`,
`native_return`; `dqi_math/model.py`: `conversion`, `horner_R`;
and the source-to-scan `fusion_hook.py` / `emit_finish_member.py`
in the Liston source snapshot). They explain the source family,
not every optimized circuit block. The gate trace does **not**
uniquely identify the individual field operations: fused tensors,
different field sizes, zero tests, and phase repayments overlap.
In particular, dividing a Toffoli total by 42 does not count field
products. The best available split is:

| Logical work | Public source / apex evidence | Scratch pricing on the 256-shot draw |
| --- | --- | --- |
| Syndrome transform | Fixed linear transform; no field products. Gauges and register setup have 0 Toffolis. | Verifier supplies the syndrome; 0 Toffolis. |
| Key equation and evaluator | Projective confluent Thiele heads, endpoint jets and rational synthesis. Combined with value preparation: **126,876 static / 126,782.13 mean** before the first ordinary root cell. | Fraction-free BM plus evaluator: **3,777.73 products / 158,664.52 mean-equivalent Toffolis**, excluding inverses and branch logic. |
| Value conversion | Half-degree two-payload Bézout factorization and scan-coordinate conversion. The last **32,771 static / 32,756.55 mean** before the root cells is the prefix of the mixed assembly stage, not a complete standalone conversion bill; it is included in the previous row. | Half-degree Bézout, schoolbook products: **2,650.94 products / 111,339.54 mean-equivalent Toffolis**, plus 17.79 unpriced inverses. |
| Ordinary roots and mask phase | **4,024** identified `q81` cells, 10 CCX plus 1 CCZ each, followed by HMR/CZ correction. **44,264 static / 44,180.39 mean** (40,163.99 CCX + 4,016.40 CCZ); no field multiply in these cells. Special-position handling is not isolated by this row. | Full 4,095-site sweep: **0 field products / 45,045 Toffolis**, 863 wires for the coefficient-and-phase layout alone. |
| Post-scan and restoration | **147,715 static / 145,095.94 mean** after the identified sweep, including **106,832.22 mean** in the final return blob. In the aligned local return, 202 windows have 24 input dimensions, 12 output dimensions and 42 CCX, consistent with standalone base-field products; this is a shape census, not a complete product count. | Local bilinear HMR cleanup works with live operands; global reversible control, value conversion and syndrome restoration are unpriced. |
| **Total** | **318,855 static / 316,058.46 matched mean**. | **315,049.05** partial projected mean, **0.91653×** at an assumed 863 wires, before the missing work. |

### Hybrid price and decision

At unchanged apex mean and zero errors, 863 wires would cost
**0.91947×** the apex. Substituting the scratch sweep's gate count
for the identified guarded cells gives **0.92198×** as a count-only
proxy. It leaves about **9,630 mean Toffolis** for all additional
work while staying under 0.95×. This comparison does not establish
that the phase cells have interchangeable coordinates, masks, or
phase debts. The 863-wire phase layout uses **11** scratch wires
with 71 field words, not the earlier **23**-scratch kernel. Adding
23 scratch to those same 852 coefficient wires gives **875**,
even without another separate value word. The unchanged-arithmetic
875-wire price is **0.94522×**, or **0.94780×** with the same sweep
proxy.

The proposed hybrid has no demonstrated 863-wire schedule. Applying
the existing conservative liveness census at that threshold finds
42,397,692 aligned KMX lines above 863, including 10,375,118 before
field 2 ends and 23,276,438 after the identified sweep. The forward
and final return each have 900-wire peaks independent of the root
cell. The local 84-CCX update still needs 72 wires around a supplied
inverse and demonstrates no way of reusing 37 of the native wires.
The tested native root-cell contraction removes just one scratch
wire (10 to 9), adds about 2,009 mean Toffolis over the scan, and
does not fix the other peaks. With 900 wires still required elsewhere,
that isolated change prices at **1.00636×**. These checks disprove
a drop-in width reduction, not a full native reschedule.

**Continue the scratch arithmetic line; do not build the hybrid by
substituting 863 into the native score.** Replacing schoolbook
convolutions in the existing half-degree conversion with evaluation
at public points and linear interpolation schedules one product
per point (or retains schoolbook for shorter cases). Repricing the
same 256-sample draw that way reduces mean scheduled convolution
products from 1,424.52 to 333.07. Keeping division unchanged brings
the partial total to **269,208.52 mean-equivalent Toffolis**, or
**0.78317×** at 863 wires, before inverses, allocation, and restore.
The next build gate is a reversible evaluation/interpolation
primitive and its width, followed by the control and restoration
layout. No hybrid or scratch circuit was assembled for official
verification in this design check.

## Evaluation/interpolation emitter

`scratch_polynomial.py` evaluates each input at a public field point
by borrowing its constant-term register, multiplies into one clean
word, and XORs the corresponding Lagrange interpolation column into
the output. HMR/CZ erases the product while its operands are still
live, so the whole primitive costs exactly 42 Toffolis per point
with no mirrored products. It restores the input polynomials and
can accumulate into an already populated, disjoint output bank.

| Operand words | Output words | Toffolis | KMX instructions | Allocated wires |
| ---: | ---: | ---: | ---: | ---: |
| 5 × 4 | 8 | 336 | 27,058 | 216 |
| 35 × 35 | 69 | 2,898 | 1,148,587 | 1,680 |

Kickmix matched the first row against independently computed
products and checked that all phase and scratch corrections cancel.
The second row is an emitted instruction count. Only 12 quantum
wires are workspace, but all input and output wires are simultaneously
allocated in this standalone layout. Directly using the padded
35 × 35 layout raises the previous 269,209-Toffoli partial budget
from **0.78317× at 863 wires** to **2.97× at 1,680 wires**, before
inverses or restoration. The 863-wire row remains a target, not
a realizable layout for this emitter. To use the faster
multiplication at the final value-conversion dimensions, the caller
needs an in-place or reduced-output representation rather than
allocating three polynomial banks.

## Reciprocal emitter

`scratch_inverse.py` computes the zero-safe reciprocal with five
field products and CNOT-only Frobenius maps. Each intermediate
`x^(2^k-1)` is measured only while its producing operands can
still be recovered from live words; bilinear phase repayment
therefore uses no extra Toffolis. Exhaustive Kickmix testing of all
4,096 inputs measured **210 Toffolis**, **84 quantum wires**
(input, output and five scratch words), clean scratch and no
residual phase. This clears internal addition-chain work, not
the exposed reciprocal output after a caller uses it.

| Updated partial budget at assumed 863 wires | Mean-equivalent Toffolis | Projected ratio |
| --- | ---: | ---: |
| Eval/interpolation arithmetic and root sweep | 269,208.52 | 0.78317× |
| Above plus 17.79 forward value-conversion reciprocals | 272,944.22 | 0.79404× |
| Above plus one forward key-equation reciprocal per round (70) | 287,644.22 | 0.83680× |

The value reciprocal frequency comes from the scalar schedule;
70 key-equation reciprocals is a fixed budgeting assumption, not
a measured coherent schedule. None of these rows allocates the
required whole-circuit storage or clears the exposed reciprocals
and degree history.

## Coherent degree and return costs

`scratch_degree.py` computes a one-hot degree flag, including a
separate zero-polynomial flag, and can route the leading coefficient
to a fixed word under those quantum flags. For a bank of 36 words,
Kickmix measured **432 Toffolis** for degree detection and **420**
for the controlled routing, in either direction, at **480 wires**
including the coefficient bank. Routing back before clearing the
flags restores the whole input. This is not a mechanism to clear
old flags after taking an irreversible degree drop; nor can
coherent routing make the following field operations execute only
on selected shots.

The running projection crosses the apex with a straightforward
rescan in every key-equation round:

| Illustrative partial budget at assumed 863 wires | Mean-equivalent Toffolis | Projected ratio |
| --- | ---: | ---: |
| Eval/interpolation and forward reciprocals, no coherent control | 287,644.22 | 0.83680× |
| Above plus one 36-word degree scan and clear per round (70 rounds) | 348,124.22 | 1.01275× |
| Above plus routing and un-routing the leading word per round | 406,924.22 | 1.18381× |

Those are priced schedules, not lower bounds. They still omit the
key-equation arithmetic's extra gates needed to replace the scalar
input-dependent loops with a coherent schedule. Keeping the degree
encoded and updating it from the pivot state may avoid full
rescans; the live history and its cleanup would need to be priced.

`emit_erase_convolution` forms one concrete return primitive. It
measures a pure product bank in the X basis, applies the transpose
of the interpolation map to the classical outcomes, and pays the
resulting quadratic phase on the still-live operands. Kickmix
verified a four-word product-bank erase with **0 Toffolis**, no
quantum scratch beyond the operands and bank being erased, and
no residual phase. This can put the phase on syndrome words
when those words are the operands. It is not a license to
measure arbitrary nonlinear decoder state: after overwritten
operands or branch decisions are lost, the outcome-dependent
phase must be re-expressed in retained registers or those
operands must be reconstructed. Global syndrome restoration,
reciprocal-output disposal, and the full key/Bezout control
schedules are not assembled, and no official salt was run.

## Why the scratch route can't beat the apex with this schedule

Track degree from the pivot instead of scanning coefficients.
At round `k`, `scratch_bm_control.py` retains the quantum bit
`g = (d != 0) & (2L <= k)` and applies the controlled involution
`L <- k+1-L`. The six-bit degree kernel takes 30 wires including the
discrepancy and 11 temporary bits. All 70 rounds cost **3,461
Toffolis forward** and the same on return, versus 60,480 round-trip
Toffolis for rescans. The return clears `g` once the old discrepancy
is available. Storing it independently in each round needs 70
retained bits; recovering it instead would need a separate schedule.

`emit_packed_division` reuses the dividend: high slots become
quotient coefficients and low slots become the remainder. The
divisor is preserved, so this division has two coefficient banks,
not a separate quotient/remainder bank. The leading-coefficient
rescaling uses one work word and HMR/CZ to erase the old word.
Kickmix verified the forward and return at 120 wires and 378
Toffolis each for five dividend words and a degree-two divisor.
At the padded maximum value-reduction dimensions (69 dividend
words, degree-35 divisor), emission gives **51,408 Toffolis in
each direction**. This kernel alone needs **1,284 wires**:
`12 × (69 + 36 + 1 reciprocal + 1 work)`. The bound below gives it
all possible syndrome-register reuse; it does not add 840 wires.

| Fixed direct BM + packed-reduction schedule | Toffolis charged |
| --- | ---: |
| BM discrepancy, nonconstant terms only: `42 × sum(min(k,35), k=0..69)` | 76,440 |
| Pivot tracking, forward | 3,461 |
| Packed final value reduction, forward | 51,408 |
| Chien phase sweep | 45,045 |
| **Lower bound before restoration at 1,284 wires** | **176,354 (1.136× apex)** |
| Packed reduction return and pivot-counter return | 54,869 |
| One divisor reciprocal: forward 210, output erase by prefix reconstruction 168 | 378 |
| **Subtotal with those return steps, not a full decoder** | **231,601 (1.491× apex)** |

At 1,284 wires the zero-error 0.95× ceiling is **147,519 mean
Toffolis**. The first subtotal already exceeds it with a free
return, free coefficient updates and evaluator, and a gift of
the full convolution product in the dividend bank. The second
subtotal charges only the identified return steps. A pure
convolution output can be erased with zero Toffolis while its two
operands are live. The isolated reciprocal output can be measured
after undoing the final linear squaring, with its phase paid using
the four reconstructed prefix products. Neither method pays the
phase of arbitrary overwritten BM state on the syndrome for
free. Routing and restoring the actual BM coefficients and
all pivot history, and producing the final product within the
packed layout, remain unpriced; they cannot improve this bound.

This rules out the **fixed direct discrepancy loop plus padded
packed final reduction**, not every scratch decoder. A different
route would need a reduced-output modular product that never
holds all 69 dividend words alongside the locator, or a materially
cheaper key-equation schedule. No demonstrated full-width layout
met 0.95×, so no circuit was assembled or officially verified.

## Reduced-output modular product: no-go projection

For the final value reduction, stream the coefficients of one
operand `A` in descending order and update a degree-<35 remainder
`R <- (xR mod L) + A[i]·B`. This never allocates the 69-word
dividend. Give this design a monic locator `L` with nonzero
constant term and a precomputed inverse of that term. Multiplying
`R` by `x` modulo `L` drops its high word, shifts the other words,
then adds the high word times the 35 locator coefficients. This
uses 34 field multiply-accumulates plus one rescale with HMR/CZ
to erase the old word, priced from the existing 42-Toffoli
product and packed-division kernels. The first shift is free
because `R` is zero. Each of 35 coefficient steps then adds a
35-word scalar multiple of `B`. The fixed padded product
therefore costs `42 × (34 × 35 + 35 × 35) = 101,430` Toffolis
forward. Scalar checks matched schoolbook reduction and inverted
the shift in 140 cases across degrees 1–35; no new circuit was
emitted.

Even with the monic head implicit, retaining both operands
requires four 35-word banks (locator tail, `A`, `B`, `R`):
**1,680 qubits before scratch**. Even granting free streaming
of `A` and complete reuse of the syndrome wires, this schedule
still needs `L`, `B`, and `R` simultaneously: **1,260 qubits
before scratch**. These are layout floors for the streaming
schedule, not measured whole-circuit widths. The 863-qubit
measurement was for the root sweep alone; it has no banks for
the modular product's operands.

| Direct BM + streaming modular product | Toffolis charged |
| --- | ---: |
| BM discrepancy (nonconstant terms) and forward pivot tracker | 79,901 |
| Streaming modular product | 101,430 |
| Root phase sweep | 45,045 |
| **Floor with completely free restoration** | **226,376** |
| Inverse product replay and pivot return | 104,891 |
| **Subtotal with those return steps** | **331,267** |

At 1,260 qubits, the zero-error apex budget is **161,255 mean
Toffolis**. Even free restoration leaves this schedule at
**1.404× apex**; the priced return steps raise it to **2.054×**.
With both operands retained the corresponding floors are
**2.496×** and **3.652×**. The return subtotal uses inverse Horner
steps with local HMR/CZ cleanup. Measuring `R` directly does not
give the earlier zero-Toffoli pure-convolution erase: reduction
depends on the quantum locator, so the phase is not just a
quadratic in the retained operand bits. Full BM/syndrome
restoration, locator normalization/reciprocals, and the cost of
computing the streamed coefficients are omitted. None is
needed for the rejection: the forward floor already exceeds apex
at the optimistic layout. No candidate was built or officially
verified; PR #4 remains the decoder entry.
