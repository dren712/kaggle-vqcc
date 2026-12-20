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

The first milestone tests the source-generated kernel with supplied value
words against an independent field/phase reference. Next, validate a
key-equation stage on all supported degrees with matched Kickmix inputs,
then integrate coherent root-value production and repayment. Do not
publish official numbers until the assembled circuit restores its inputs
and passes both salts.
