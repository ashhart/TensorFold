# Shared-Gumbel verifier core, Slice 1

`core.gumbel_verify` and `tensorfold.gumbel_verify` expose an independent host
reference core. These exports do not select it in any serving backend.

## Sampling contract

`philox.block` implements ten integer Philox4x32 rounds. The key is the low and
high halves of the seed; counter words are token-low, token-high, position-low,
position-high. The first two result words form the uniform's 64-bit source.
`uniform52` discards twelve low bits and maps the remaining 52 bits to odd
multiples of 2^-53. Both extreme midpoints are finite and strictly inside (0,1).

`gumbel` uses fixed binary64 log reduction and series, strict scalar operations,
and no platform libm. The range reduction centers the mantissa around one to
avoid cancellation at the upper uniform endpoint. The log and softmax exp are
deterministic finite-precision functions, not correctly rounded transcendental
APIs. Distribution exactness here means the defined 52-bit finite sampler and
its deterministic filter policy; finite random bits cannot implement a truly
continuous Gumbel law.

`verifier.draw` rejects nonfinite logits and invalid settings. Temperature is
finite and nonnegative; top-k zero disables that filter; top-p lies in [0,1].
Greedy selection uses ascending token IDs for ties. Sampling sorts by descending
logit and ascending ID, applies top-k, then includes the smallest nonempty
nucleus reaching top-p times the binary64 retained softmax mass. Top-p one
retains every top-k survivor without computing mass. Top-p zero retains one.

Ranking compares `z_a-z_b` against `T*(g_b-g_a)`, avoiding division overflow and
loss of noise when logits are equal and huge. Directed binary128 intervals
resolve ordinary comparisons. Ambiguous comparisons use exact signed 4352-bit
integers on the binary64 lattice, including exact ties and subnormal products.
The result is the exact ordering of the represented logits and Gumbel values.

`verifyDraftSequence` borrows k+1 target rows. Row i must represent the target
conditioned on the prefix followed by draft[0..i]. The returned owned tokens
contain the accepted prefix and one correction or bonus. Only reachable rows
are sampled. Absolute positions, seed and token IDs select every draw, without
consuming mutable RNG state. The caller owns target computation and rollback.

## Certified lazy refinement

`bitplane.Row(F)` supplies signed coarse integers, one scale, and conservative
real residual L1 and L2 norms; F is f32 or f64. Decode each coarse weight by one
F multiplication of its integer value and scale. The envelopes must bound the
difference between each decoded coarse row and the full F weights. Envelopes
are caller certificates, not estimates learned from a subset of fine weights.

`upperBound` rounds every coarse product and sum toward positive infinity using
`nextAfter`. It adds the minimum of the upward-rounded Holder and Cauchy-Schwarz
bounds: max(abs(h))*residual_l1 and norm2(h)*residual_l2. To also bound the
computed fine dot, it adds gamma_(2n) times an upper bound on the absolute full
product sum, plus a gradual-underflow allowance. Here u=epsilon(F)/2 and
gamma_m=m*u/(1-m*u); numerator, denominator and final sums round outward.
Overflow, invalid geometry, invalid envelopes and nonfinite inputs return +inf.

`select` keeps k exact candidates and refines a row only when its bound can
still reach the floor. Pruning requires strict inequality; equality remains
eligible. The callback returns the serial F multiply-then-add dot over full
weights satisfying the certificates. Nonfinite callback results return an
error with scratch released. The returned selected logits retain their bits.
Separate callback reads make skipping fine storage observable.

Scoring supports logit top-k and unfiltered Gumbel top-k/argmax. Nucleus mass
depends on the complete retained support; this primitive does not prune that
mass away. Filtered draft verification uses the complete exact target rows.

## Gates and limits

Run `zig build -j2 test-gumbel-verify-host` for Debug and repeat with
`-Doptimize=ReleaseSafe`. The named test defaults to Debug independently of the
server's default optimization. `compile-gumbel-verify-aarch64` and
`compile-gumbel-verify-windows` compile the complete tests in ReleaseSafe.
Cross-compilation alone is not evidence of execution on either architecture.

The tests cover fixed PRNG and Gumbel bits, independent exhaustive selection,
all acceptance prefixes under greedy and filtered sampling, residual and
rounding adversaries, nonfinite refusal, and every allocation failure with
resize disabled. Synthetic separated rows require over 70 percent skipped
fine evaluations. This is a correctness workload, not a served speed receipt.
