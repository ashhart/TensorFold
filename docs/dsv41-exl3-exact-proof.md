# Why TF_DSV41_EXL3_EXACT's sums equal the default walk's in every bit

`TF_DSV41_EXL3_EXACT=1` forms DeepSeek-V4.1's dense `mcg` EXL3 sums on the M5 tensor units from exact int8
products and rounds each once. This note is the argument that the result has the bits of the default lane's
compensated walk ("main" below). Kernels: `zig/kernels/metal/deepseek_v41/exl3_exact_units.metal` (digits,
certificate, int8 matmul, rounding) and `exl3_exact_walk.metal` (column norms, fallback); encoder:
`zig/src/families/deepseek_v41/metal/exl3_exact_dense.zig`; device test: `zig build test-dsv41-metal-exl3-exact`.
Section 9 lists what is proven, assumed and only tested; section 10 has the launch choice and the timings it
came from, which no test of this change re-measures.

Notation: `u = 2^-24` (fp32 unit roundoff), `fl(.)` = fp32 round to nearest even, `RN(t)` = the fp32
nearest to the real `t`. One sum is one (row, column) pair: `S = sum_k x_k w_k` over the K inputs.
"Unit" means `2^-37`.

## 0. Assumptions

- A1. fp32 `+`, `-`, `*` in main's walk are IEEE 754 round to nearest even, evaluated in source order.
  Main's walk library and this lane's two libraries are compiled with the same options,
  `mtl.CompileOptions.mlx()` (`zig/src/metal/library.zig`): math mode `safe`, which allows no reassociation
  and no assumption that NaN or Inf are absent, and Metal's default (`fast`) precision for math functions,
  of which the lane calls only the certificate's two square roots (section 5): the rounding of section 6
  scales by powers of two built from their bits, not by `ldexp`. An FMA contraction of
  `x*w + hi` would change nothing, because the product is exact (fact F1).
- A2. Unflagged rows have finite inputs with `|x| * 2^24 <= 0x7F7F7F7F` (`|x| < 127.5`). `tf_dsv41_x3x_prep` checks
  every element; a row that fails gets an infinite certificate and every sum of it goes to the fallback.
- A3. Weights are mcg codebook values: every one of the 65,536 states is an integer multiple of `2^-13` with
  `|w| <= wmax = 3.94921875 = 32352 * 2^-13` (a host test enumerates the host decoder's values).
  `tf_dsv41_x3x_colnorm` re-checks both for every weight the walk decodes on the GPU and gives a column an
  infinite norm (all its sums flagged) if one fails.
- A4. `K <= 65536`, slices `W <= 32`, chain length `n <= 4096`. (The lane takes K <= 8192 at W = 16 only:
  n <= 128. The release's widest K is 8192, wo_b.)
- A5. The int8 x int8 -> int32 `matmul2d` returns exact integer dot products (no overflow by F5).
- A6. The K-contiguous copy holds the trellis tiles unchanged and the tensor lane decodes the same weight
  for (k, column) as the walk does. This is the existing tensor lane's premise; it is tested, not proven.

## 1. Main's tree for one sum

From `exl3_row_walk.metal` / `exl3_rows_walk.metal` (`tf_exl3_walk_loop`, `tf_exl3_walk_store_sg`,
`tf_exl3_walk_reduce`); the multi-row kernels run the same adds per row.

- K is cut in 16-element blocks, the blocks in W slices: slice s has blocks `[blocks*s/W, blocks*(s+1)/W)`.
- In a slice, lane class q = 0..3 owns the elements `16*bb + 2q + {0, 1, 8, 9}` of each block, in that order.
  That is a *chain* of `n = 4 * (blocks in the slice)` exact products `p_1..p_n`:
  `hi = lo = 0; for each p: s = fl(hi+p); v = fl(s-hi); lo = fl(lo + fl(fl(hi-fl(s-v)) + fl(p-v))); hi = s`.
- Merges inside a slice, each `(hi,lo) <- (hi,lo) + (bh,bl)`:
  `s = fl(hi+bh); e = [TwoSum error]; lo = fl(lo + fl(e + bl)); hi = s`, first q0 <- q1 and q2 <- q3, then
  q0 <- q2.
- Normalisation of the slice: `n_s = fl(hi+lo)`, `y_s` = its TwoSum error.
- Fold over the slices in order: `high = low = 0; for s: next = fl(high+n_s); e = [TwoSum error];
  low = fl(low + fl(e + y_s)); high = next`. Result: `fl(high + low)`.

A CPU model of exactly this tree equalled the GPU's bits on every sum tried (section 8).

## 2. Basic facts

- F1 (exact products). x and w are fp16 values (at most 11 significant bits each), so `x*w` has at most 22
  and is exact in fp32. `|x*w| >= 2^-24 * 2^-13 = 2^-37` when nonzero, far above the subnormal range.
- F2 (grid). Let Q be a power of two. If floats a, b are multiples of Q then so is `fl(a+b)`, and
  `fl(a+b) = a+b` whenever `|a+b| <= 2^24 Q`. (If `|a+b| <= 2^24 Q` it is `mQ` with `|m| <= 2^24`,
  representable; otherwise the rounded value has magnitude `>= 2^24 Q`, so its ulp is a multiple of Q.)
  Every product is a multiple of one unit (x of `2^-24`, w of `2^-13`), hence so is every value main forms.
  No operation underflows and none produces a subnormal, so flush-to-zero cannot matter.
- F3 (TwoSum). For round to nearest without overflow, Knuth's six operations give `e = a + b - fl(a+b)`
  exactly. So the only rounding errors that separate `high + low` from S are those of the additions *into
  the low parts* (`lo = fl(lo + ...)`, `fl(e + bl)`, `fl(e + y)`). Write `T = high + low` (exact, before
  the last add) and `delta = S - T`, the sum of those rounding errors.
- F4. `delta` is an integer number of units (F2). So `|delta| < 1 unit` implies `delta = 0`.
- F5 (no overflow). `|x| < 128`, `|w| < 4`, `K <= 2^16`: every magnitude in main is below `2^26`; the
  int32 accumulators hold at most `128 * 128 * K/8 < 2^31`; `|S| < 2^16 * 2^31 * 2^15 = 2^62` units fits
  a signed 64-bit integer.
- F6 (zero sign). hi, lo, high and low start at +0 and only ever receive sums; a sum is -0 only if both
  operands are -0, and `a - b` is -0 only for `a = -0, b = +0`. By induction none of them is ever -0, so
  main's result is never -0, and it is +0 exactly when `T = 0`.

## 3. Bounds on main's low-part error

`|fl(a+b) - (a+b)| <= u |a+b|` throughout. For a chain with products `p_1..p_n` put `P_j = sum_{l<=j} |p_l|`,
`A = P_n`, `Lam = sum_j P_j = sum_l (n-l+1) |p_l|`.

Chain. `|hi_j| <= (1+u)^(j-1) P_j`, TwoSum error `|e_j| <= u (1+u)^(j-1) P_j`.
`|lo_j| <= (1+u)(|lo_(j-1)| + |e_j|)` gives `|lo_(j-1)| + |e_j| <= (1+u)^j sum_{i<=j} |e_i|`.
The rounding error of the j-th low add is `|r_j| <= u (|lo_(j-1)| + |e_j|) <= u^2 (1+u)^(2n) sum_{i<=j} P_i`.
Summing over j, element l is counted once for every pair `l <= i <= j <= n`:

    |rho_chain| <= u^2 (1+u)^(2n) sum_l a_l |p_l|,   a_l = (n-l+1)(n-l+2)/2          (C)

and at the end `|hi| <= (1+u)^(n-1) A`, `|lo| <= u (1+u)^(2n) Lam`, `hi + lo = sum p - rho_chain`.

Merge `(a) <- (b)`: `|e| <= u (|ha|+|hb|)`. `t = fl(e + lb)` errs by at most `u(|e|+|lb|)`, `fl(la + t)` by
at most `u(|la| + (1+u)(|e|+|lb|))`; together at most `u (2+u) (|la| + |lb| + |e|)`. New `|lo| <= (1+u)^2
(|la|+|lb|+|e|)`. With the chain bounds, for a slice with chains a,b,c,d (`A_s`, `Lam_s` their sums):

    level 1 (two merges):  <= u^2 (2+u)(1+u)^(2n)   (Lam_s + A_s)
    level 2 (one merge):   <= u^2 (2+u)(1+u)^(2n+2) (Lam_s + 2 A_s)                  (M)

and `|hi_s| <= (1+u)^(n+1) A_s`, `|lo_s| <= u (1+u)^(2n+4) (Lam_s + 2 A_s) <= u (1+u)^(2n+4) (n+2) A_s`.

Normalisation is error free (F3): `n_s + y_s = hi_s + lo_s` with `n_s = fl(hi_s + lo_s)`, whose rounding is
one more factor `1+u`: `|n_s| <= (1+th) A_s`, `|y_s| <= u (1+th) A_s`
with `1 + th = (1+u)^(2n+5) (1 + (n+2) u) <= 1.00075` (A4: at n = 4096 it is below 1.00074).

Fold, step w (slices 1..W, `A_(<=w)` = sum of `A_v`, v <= w): `|e_w| <= u (1+u)^W (1+th) A_(<=w)`,
`|low_w| <= (1+u)^(2W) sum_{v<=w} (|e_v| + |y_v|)`, and the step's two low adds err by at most
`u ((2+u)(|e_w| + |y_w|) + |low_(w-1)|)`. Collecting the coefficient of `A_s` over all steps `w >= s`:

    |phi_fold| <= u^2 (1+th') sum_s f_s A_s,
    f_s = (2+u)(W-s+2) + (W-s)(W-s+1)/2 + (W-s)                                      (F)

Total. With `m` = the number of chain elements after element k in its chain, and s its slice:

    |delta| <= u^2 (1+eps) sum_k coef_k |x_k| |w_k|,
    coef_k = (m+1)(m+2)/2 + (4m + 10) + f_s,     1 + eps <= 1.0013                   (T)

(`4m + 10` is `2 (2 (m+1) + 3)` from (M); eps covers every `(1+u)^...`, `(2+u)/2` and `th'` factor.)

## 4. Lemma: chains whose low sums are exact

For a chain let `X_l = |x_l| * 2^24` (an integer), `g` = the lowest set bit of the OR of all `X_l`, and
`LamX = sum_l (n-l+1) X_l`. If `LamX <= 2^33 g` then every low add of the chain is exact: `rho_chain = 0`.

Proof. Every `x_l` is a multiple of `g * 2^-24`, every product of `Q = g * 2^-37`, hence (F2) so are all
`hi_j`, `e_j`, `lo_j` of the chain. From section 3, `|lo_(j-1) + e_j| <= u (1+u)^(2n) sum_{i<=j} P_i
<= u (1+u)^(2n) wmax 2^-24 LamX`. As `(1+u)^(2n) wmax <= 1.0005 * 3.9493 < 4`, this is at most
`2^-46 LamX <= 2^-13 g = 2^24 Q`, and F2 makes the add exact. The bound on `|lo_(j-1)| + |e_j|` does not
depend on earlier adds being exact, so there is no circularity.

The test depends on the row alone. For such a chain the term `(m+1)(m+2)/2` of (T) is dropped.

## 5. The certificate

By Cauchy-Schwarz over the K elements,

    |delta| <= B := u^2 (1+eps) ||coef o x||_2 ||w_col||_2
             = 2^-48 (1+eps) ||coef o X||_2 ||w_col 2^13||_2   units,

with `coef_k = [chain of k fails the lemma] (m+1)(m+2)/2 + 4m + 10 + f_s`.

- `tf_dsv41_x3x_prep` computes, per row and slice, `sum coef_k^2 X_k^2` in fp32 (`rowS`), with the lemma's test in
  exact 64-bit integers. The coefficients are integers below `2^24`, exact in fp32.
- `tf_dsv41_x3x_colnorm` computes, once per matrix, `colW = 1.002 * sqrt(float(sum_k (w 2^13)^2))` from the
  weights the walk itself decodes (the integer sum is exact).
- The kernel uses `E = 1.01 * 2^-48 * sqrt(sum_s rowS) * colW`.

`E >= B`: the factors 1.01 and 1.002 (together 1.012) cover `1 + eps <= 1.0013`, the fp32 evaluation
(fewer than `2^13` adds of non-negative terms, each within u: below `2^-11`; two square roots, assumed
within `2^-10` relative, far looser than Metal's; conversions and products within a few u) — together below
1.004. So `E >= (1.012 / 1.004) 2^-48 ||coef o X|| ||w_col 2^13|| >= 1.0079 B / (1+eps) >= 1.006 B`. The final
comparison's conversion of an integer to fp32 is in section 6.

The kernel sets `E = +inf` itself when the row sum or the column norm is not finite (a row out of range, a
weight off the grid), so those sums are flagged by a stated test and not by the product `inf * 0` being NaN.

## 6. From the bound to equal bits

The lane has S exactly (section 7) and returns `RN(S)` computed in integers (ties to even), +0 for S = 0.
Main returns `RN(T)`, `T = S - delta`, `|delta| <= B <= E/1.006` (section 5).

- `E < 1`: then `|delta| < 1`, so `delta = 0` (F4), `T = S`, and main returns `RN(S)`; for S = 0 that is +0
  (F6). Equal, including exact ties. Not flagged.
- `E >= 1` and `|S| < 2^24` units (S itself is an fp32 value): flagged.
- `E >= 1`, `2^(e-1) <= |S| < 2^e` units with `e >= 25`: fp32 spacing there is `ulp = 2^(e-24)` and the
  rounding breakpoints inside the binade are the midpoints `(j + 1/2) ulp`. Let `dist` be the distance from
  `|S|` to the midpoint of its own cell; every other midpoint is at least as far. The nearest breakpoint
  below the binade is `2^(e-1) - ulp/4`; the nearest above `2^e` is `2^e + ulp`. If `dist > E` and
  `ulp/4 > E`, then T lies strictly between the same two consecutive breakpoints as S, so `RN(T) = RN(S)`.
  Otherwise flagged. The kernel compares `fl(dist) > E`, the 64-bit integer `dist` converted to fp32:
  `fl(dist) <= (1+u) dist`, so `fl(dist) > E` gives `dist > E/(1+u) >= 1.006 B/(1+u) > B >= |delta|`, which is
  all the argument uses. `ulp/4` is a power of two and converts exactly.

A flagged sum is recomputed by `tf_dsv41_x3x_redo`, which runs section 1's operations with main's own
`tf_exl3_walk_tsum` / `tf_exl3_walk_merge` and main's fold statements, in main's order, with main's
`tf_exl3_value` on the same tile bytes. Its floating-point operations are main's by construction; its
extraction of the 16 state bits (one 64-bit window a block for even widths) is its own and is tested
against main by running every sum through it.

The list cannot overflow: a launch has `rows * N` sums, each handled by one thread once, and the list holds
`rows * N` entries. The count is the indirect dispatch's threadgroup count.

## 7. The exact sum

`X_k = x_k 2^24` (sign included) is an integer with `|X_k| <= 0x7F7F7F7F` (A2), which is exactly the range of
four balanced base-256 digits in [-128, 127]. `n_k = w_k 2^13` is an integer with `|n_k| <= 32352` (A3;
`tf_dsv41_x3x_colnorm` flags the column of any weight past it), two such digits (the high digit is at most
126). Each int32 accumulator is an exact sum of digit products (A5, F5); the kernel recombines them in 64-bit
integers with the digits' weights `256^(i+j)`, so it holds `sum_k X_k n_k = S / 2^-37` exactly (F5). If the
cooperative tensor's element layout is not the one the kernel assumes (checked per element against
`get_multidimensional_index`; in the half block of 4 rows, where a lane also uses the elements of lane ^ 16,
over every lane of the simdgroup), every sum is flagged.

## 8. What the tests show

`zig build test-dsv41-metal-exl3-exact` (M5 tensor units), against the default lane's own launches:

- Every dense shape of the release (wq_a, wkv, wq_b, a wo_a group, wo_b, ix_wq_b, the index key, the shared
  expert's w1/w3 and w2, Engram's projection, the 5120 x 129280 head at 8 bpw) and three small ones, rows
  1..16, four input families (uniform, tiny, mixed scales with a zero row, a row past the digits' range and a
  row holding Inf, and small values under sparse outliers): 0 of 78.0 million fp32 sums differ.
- The shared gate/up pair through the default SwiGLU epilogue, a staged wave, and decode's dispatch: equal
  bytes at 1..16 rows.
- Controls on edited kernel text: certificate off, 20,482 sums differ; every sum sent to the fallback, 0 of
  696,320 differ; the fallback without its low part, 120,834 differ; the int8 sums shifted, 122,979 differ.
- With `TF_EXL3_PREFILL_TENSOROPS=twosum` loaded the default lane runs its own tensor kernels from 16 rows. The
  dispatch leaves those launches to the default lane (it takes 15 rows and not 16), and its bytes equal the
  default lane's at both counts. This matters where those kernels' bits are not the walk's: in this run 13,459
  of 20,480 fp32 outputs differed (the test prints the count and does not require it).
- Decode's call sites (`attn.zig`, `moe_exl3.zig`, the head) on the test fixture at 1, 2, 4, 8 and 16 rows, each
  stage against the launch main encodes: 0 stages differ with the switch off (three loads) and with it on (with
  and without the fast decode). The fixture's widths are 2 to 4 bits, so with the switch on no launch is taken
  there: this shows that a launch the lane leaves is main's own, not the lane's kernels at those sites.

`zig build kernel-contract` holds the same launches to the walk's bytes at its own shapes and edges, with five
planted controls, and checks every column norm against the host decoder's weights in float64
([kernel contract](kernel-contract.md)).

Not reproducible from this change (a prototype harness that is not in the tree ran the same kernel arithmetic;
these are background, not evidence offered for review): 70.5 million certified sums over 22 input families
with 0 differing; with the certificate off on in-range mixtures of large and tiny inputs, 21 of 17.2 million
sums differing from main (main's `hi + lo` is then not the correctly rounded sum); a CPU model of section 1
with `|delta| <= E` on 7,680 sums and the largest `|delta| / E` at 0.0015.

## 9. Proven, assumed, tested

Proven (given A1-A6): sections 2-7, i.e. an unflagged sum has main's bits, for any finite input in range,
including zero sums (+0), tiny sums, exact ties and heavy cancellation (those are flagged unless `E < 1`).
Flagged sums, out-of-range x, Inf and NaN go through main's own arithmetic.

Assumed: A1 (IEEE fp32 on the GPU, source order), A5 (exact int32 matmul), the square root within `2^-10`.

Tested only: A6 (same weights in both decodes); the fallback's state extraction; that the fallback
reproduces main's NaN and Inf bit patterns (it runs the same operation sequence; equal on the test rows);
that the separate rotate_in stage gives the rotated rows of main's fused one-row launch.

Not covered: codebooks other than mcg (mul1's values are off the `2^-13` grid), routed experts (main sums
them with ordered FMA, not this tree), `K > 65536`, a slice count other than the one the walk is launched
with (the certificate and the fallback take W as a parameter, but only W = 16 was run; the load refuses
any other `TF_EXL3_ROW_SPLIT_K`), widths other than 6 and 8 bits a weight, K off the 256 grid, prompts, and
16-row launches while `TF_EXL3_PREFILL_TENSOROPS` is on (the default lane's tensor kernels keep them).
A row with any rotated `|x| >= 127.5` is recomputed whole by the fallback, which costs more than main's walk
for that row (section 10).

The copies cost memory: every eligible matrix is held twice, about 5.5 GiB more on the 2.5 bpw release pack.

The bound is a worst case, and the flagged share is its price. In the device test 5.2% of the sums (3.1% to
7.1% by shape) are redone over the four input families, which include a zero row, a row out of range and a row
holding Inf on purpose; on its uniform family in [-1, 1) the share is 0.2% to 1.4% by shape, and 4.5% at K =
8192. The prototype's figure for normal inputs with sigma 0.1 was about 1% at K = 5120, 0.3% at K = 1280 and
4% at K = 8192; this change has no test that reproduces it.

## 10. Timings and the launch choice

These timings were taken on the prototype harness, which is not in the tree: no test or tool of this change
re-measures them, and they are here only to show where `faster`'s thresholds came from. GPU milliseconds a
matrix on an M5 Ultra (best of 7, random weights, normal x with sigma 0.1), the default walk against this lane
with its fallback stage included. "Staged": four matrices share each stage.

| K x N (bpw)        | lane         | 1 row | 2     | 3     | 4     | 5     | 8     | 9     | 16    |
|--------------------|--------------|-------|-------|-------|-------|-------|-------|-------|-------|
| 5120 x 129280 (8)  | walk         | 1.432 | 2.277 | 2.851 | 2.859 | 4.221 | 4.239 | 8.387 | 8.418 |
|                    | exact        | 0.764 | 0.807 | 0.841 | 0.876 | 1.123 | 1.248 | 1.634 | 2.563 |
| 4096 x 25600 (6)   | walk         | 0.114 | 0.180 | 0.314 | 0.315 | 0.604 | 0.609 | 1.168 | 1.177 |
|                    | exact        | 0.154 | 0.155 | 0.155 | 0.157 | 0.195 | 0.208 | 0.297 | 0.422 |
| 1280 x 32768 (6)   | walk         | 0.055 | 0.083 | 0.141 | 0.142 | 0.265 | 0.272 | 0.526 | 0.539 |
|                    | exact        | 0.081 | 0.082 | 0.081 | 0.082 | 0.100 | 0.102 | 0.149 | 0.220 |
| 8192 x 5120 (6)    | walk         | 0.047 | 0.074 | 0.125 | 0.126 | 0.245 | 0.249 | 0.503 | 0.510 |
|                    | exact        | 0.095 | 0.095 | 0.094 | 0.102 | 0.125 | 0.137 | 0.181 | 0.262 |
| 5120 x 2304 (6)    | walk         | 0.020 | 0.032 | 0.053 | 0.054 | 0.101 | 0.104 | 0.155 | 0.161 |
|                    | exact        | 0.056 | 0.055 | 0.055 | 0.056 | 0.059 | 0.059 | 0.078 | 0.091 |
|                    | walk staged  | 0.014 | 0.023 | 0.039 | 0.039 | 0.075 | 0.075 | 0.136 | 0.138 |
|                    | exact staged | 0.022 | 0.022 | 0.022 | 0.023 | 0.028 | 0.029 | 0.045 | 0.061 |
| 5120 x 1280 (6)    | walk         | 0.018 | 0.023 | 0.038 | 0.039 | 0.073 | 0.076 | 0.099 | 0.105 |
|                    | exact        | 0.047 | 0.047 | 0.049 | 0.050 | 0.056 | 0.055 | 0.076 | 0.086 |
|                    | walk staged  | 0.008 | 0.012 | 0.020 | 0.021 | 0.040 | 0.040 | 0.081 | 0.082 |
|                    | exact staged | 0.017 | 0.017 | 0.017 | 0.017 | 0.021 | 0.020 | 0.025 | 0.038 |
| 4096 x 1024 (6)    | walk         | 0.010 | 0.013 | 0.019 | 0.020 | 0.034 | 0.036 | 0.059 | 0.064 |
|                    | exact        | 0.043 | 0.043 | 0.041 | 0.040 | 0.047 | 0.047 | 0.066 | 0.073 |
|                    | walk staged  | 0.006 | 0.008 | 0.014 | 0.014 | 0.027 | 0.028 | 0.054 | 0.055 |
|                    | exact staged | 0.012 | 0.012 | 0.012 | 0.013 | 0.013 | 0.014 | 0.018 | 0.022 |
| 5120 x 512 (6)     | walk staged  | 0.004 | 0.006 | 0.010 | 0.010 | 0.019 | 0.019 | 0.033 | 0.034 |
|                    | exact staged | 0.012 | 0.012 | 0.012 | 0.012 | 0.014 | 0.014 | 0.019 | 0.021 |

The lane has five stages (rotate_in, digits, sums, fallback, rotate_out) against the walk's three, so a small
matrix alone is slower here at every row count (5120 x 512 and 512 x 128 never win alone). `faster` in
`exl3_exact_dense.zig` therefore takes a launch by its K x N (summed over a staged wave) and its rows: from
1 row at 2^28 weights and more (the head), 2 rows at 2^26, 3 rows at 2^25; a staged wave from 3 rows at
2^22 and from 5 at 2^21; one matrix alone from 5 rows at 5 x 2^20. Everything else keeps the walk. Both lanes
give the same bits, so the choice changes speed only. With every sum sent to the fallback, 16 rows cost about
2.7 times the walk on the same harness (0.286 ms against 0.105 ms at 5120 x 1280; 23.4 ms against 8.4 ms for
the head).
