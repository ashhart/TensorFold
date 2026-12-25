# Why TF_DSV41_EXL3_ROUND's sums are the exact sum rounded once

`TF_DSV41_EXL3_ROUND=1` forms DeepSeek-V4.1's dense `mcg` EXL3 sums from exact integer products and rounds
each once to fp32. This note is the argument that every sum the lane writes is `RN(S)`, the fp32 nearest to
the real sum `S = sum_k x_k w_k` with ties to even, at every row count, and it says how that differs from the
default lane ("main" below). Kernels: `zig/kernels/metal/deepseek_v41/exl3_round_units.metal` (flags, digits,
int8 matmul, rounding) and `exl3_round_wide.metal` (64-bit limbs, Inf and NaN); encoder:
`zig/src/families/deepseek_v41/metal/exl3_round_dense.zig`; host reference and load check:
`exl3_round_check.zig`; device test: `zig build test-dsv41-metal-exl3-round`. Section 9 lists what is proven,
assumed and only tested; section 10 has the timings, which no test of this change re-measures.

Notation: one sum is one (row, column) pair over the K inputs of a launch's row. `x_k` is the row's k-th
rotated input, an fp16 value (main's `rotate_in` writes it and is not changed here); `w_k` is the column's
k-th weight. `X_k = x_k * 2^24` and `n_k = w_k * 2^13`; "unit" means `2^-37`, so `S = (sum_k X_k n_k)` units.
`RN(t)` is the fp32 nearest to the real `t`, ties to even.

## 0. Assumptions

- A1. Weights are mcg codebook values: every one of the 65,536 states is an integer multiple of `2^-13` with
  `|w| <= 32352 * 2^-13 = 3.94921875`, and is an fp16 value (a host test enumerates the host decoder's
  values; `dsv41-exl3-exact-proof.md` uses the same fact as its A3). So `n_k` is an integer, `|n_k| <= 32352`.
- A2. The GPU's two decoders give the host decoder's weights: `tf_exl3_nax_decode` in the tensor kernels and
  `tf_exl3_walk_general_state` with `tf_exl3_value` in the wide kernel, both main's, reading the K-contiguous
  copy main's repack kernel makes at load. This is tested, not proven (section 8), and load re-tests it on
  each GPU (section 7).
- A3. Metal's `matmul2d` on tensor units with int8 inputs and an int32 destination in `multiply_accumulate`
  mode adds the exact integer products into the destination, and the two cooperative tensors index their
  elements as the kernels assume. The index maps are read back at run time (section 6); the integer
  arithmetic is tested (sections 7 and 8).
- A4. `K <= 8192`, K a multiple of 256, N a multiple of 128, 6 or 8 bits a weight: `eligibleShape` admits no
  other matrix, and every other matrix keeps main's kernels.
- A5. 64-bit integer `+`, `*`, shifts and `clz` in the Metal shading language are exact (two's complement,
  arithmetic right shift of a signed value), and an fp32 multiply by a power of two is exact when the result
  is a normal number. Both libraries are compiled with `mtl.CompileOptions.mlx()` (math mode `safe`).

## 1. The digits of x are exact

An fp16 half `h` with exponent field `e < 31` and mantissa `m` is `(1024 + m) * 2^(e-25)` for `e >= 1` and
`m * 2^-24` for `e = 0`. So `|X| = |x| * 2^24` is the integer `(1024 + m) << (e - 1)`, or `m`: no rounding,
for every finite half, with `|X| < 2^40`.

`tf_dsv41_x3r_prep` takes a row for the tensor units when every element has `e <= 21` and
`|X| <= 0x7F7F7F7F` (that is `|x| < 127.5`); otherwise it flags the row (section 4). For an unflagged row it
writes `X` (with its sign) as four balanced base-256 digits: `c = int8(v & 255)`, `v = (v - c) >> 8`, four
times. Each step keeps `v_old = c + 256 * v_new` exactly with `c` in `[-128, 127]`. Four digits each at most
127 reach `127 * (1 + 256 + 256^2 + 256^3) = 0x7F7F7F7F` and four at least -128 reach `-0x80808080`, so for
`|X| <= 0x7F7F7F7F` the remainder after four steps is zero and `X = sum_{d<4} c_d 256^d` exactly.

The weight integer `n` is formed as `short(r * 8192)` from the decoded half `r`: a multiply by a power of two
below fp16's overflow, exact by A1. It is split as `lo = int8(n & 255)`, `hi = (n - lo) >> 8`, so
`n = lo + 256 * hi` with `lo` in `[-128, 127]` and `|hi| <= (32352 + 128) / 256 < 127`: both are int8.

## 2. The partial sums and their bounds

A threadgroup is 32 columns by one group of up to 16 rows; its 8 simdgroups each take one eighth of K, so one
simdgroup sums at most `8192 / 8 = 1024` k. A destination element of the tensor op is, for one digit row
(row, d) and one column, `sum_k c_{d,k} * lo_k` (tensor `c0`) or `sum_k c_{d,k} * hi_k` (tensor `c1`) over the
simdgroup's k. This is the same for every tile size: a tile of 16, 32, 48 or 64 digit rows (4, 8, 12 or 16
rows of x) only changes how many digit rows one op carries, not what an element sums.

- int32 elements: `|c * lo| <= 128 * 128 = 2^14`, at most 1024 terms: `|c0|, |c1| <= 2^24`. No overflow.
- one digit row: `val = c0 + (c1 << 8)`, `|val| <= 2^24 + 2^32 < 2^33`, equal to `sum_k c_{d,k} n_k`.
- one simdgroup's partial: `t = sum_d val_d << (8 d)`, `|t| < 2^33 * (1 + 2^8 + 2^16 + 2^24) < 2^58`, equal to
  `sum_k X_k n_k` over the simdgroup's k by section 1. In the last half block of a tile (4 rows) a row's even
  digits sit in one half of the simdgroup's lanes and its odd digits in the other: the kernel forms
  `u = val_0 + (val_2 << 16)` and `u' = val_1 + (val_3 << 16)` and adds `u + (u' << 8)`, the same integer.
- the sum: `v = sum` of the 8 partials, `|v| < 2^61`. Directly, `|X| < 2^31`, `|n| < 2^15` and 8192 terms give
  `|v| < 2^59`. Everything fits 64 bits, so `v` units is `S` exactly.

## 3. One rounding

`tf_dsv41_x3x_round(v, 0, .)` (shared with the exact lane; its certificate argument is unused here) returns
`+0` for `v = 0`. Otherwise with `a = |v|` and `L` its bit length: if `L <= 24`, `a` is an fp32 integer and the
result is `a * 2^-37`, exact. If `L > 24`, `drop = L - 24`, `keep = a >> drop` (24 bits), `rem` the dropped
bits and `hb = 2^(drop-1)`: `keep` is increased by one when `rem > hb`, or when `rem = hb` and `keep` is odd.
That is round to nearest, ties to even, of `a` to 24 significant bits; a carry to `2^24` is still an fp32
integer. The result `keep * 2^(drop-37)` is a product of an fp32 integer and a power of two built from its
bits, with `2^-37 <= result < 2^23`: normal, exact (A5). The sign is put back last. So the tensor path writes
`RN(S)`, after exactly one rounding, and never overflows.

## 4. The wide path

A row is flagged when an element is an infinity or a NaN (`e = 31`), has `e >= 22` (`|x| >= 128`) or has
`|X| > 0x7F7F7F7F`. `tf_dsv41_x3r_prep` sets the row's flag with an atomic OR and the first threadgroup to set
it appends the row to a list with an atomic counter, so each flagged row is listed once. The list's order
depends on scheduling; no sum depends on it. The tensor kernels write nothing for a flagged row and
`tf_dsv41_x3r_wide` runs over the listed rows only, so the two share a stage without writing the same word.

For a listed row the wide kernel takes every finite `X` (`|X| < 2^40`, section 1) as
`X = Xh * 2^20 + Xl` with `Xh = X >> 20` (floor) and `0 <= Xl < 2^20`, and each of the 32 threads adds
`Xh * n` and `Xl * n` over its K/32 terms into two 64-bit limbs:

- a term: `|Xh * n| <= 2^20 * 2^15 = 2^35`, `|Xl * n| < 2^35`; a thread's limb over 256 terms: `< 2^43`.
- the 32 threads' totals `Hs` and `Ls`: `< 2^48` each, and `S = Hs * 2^20 + Ls` units exactly.
- `T = Hs + (Ls >> 20)`, `r = Ls & 0xFFFFF`: `S = T * 2^20 + r` with `0 <= r < 2^20` and `|T| < 2^49`. For
  `T < 0` the magnitude is `(-T) * 2^20 - r`, written as `A * 2^20 + r'` with `0 <= r' < 2^20`.
- `A < 2^43`: `A * 2^20 + r'` is below `2^63` and is rounded as in section 3. Otherwise the magnitude has
  more than 63 bits; the 24 kept bits and the half bit then lie in `A`'s upper bits, and everything below is
  only asked "is it zero", so rounding `2A + (r' != 0)` in units of `2^-18` gives the same float.

A finite row's largest sum is `65504 * 3.95 * 8192 < 2^32`, far from fp32's overflow, so a finite row always
gets a finite `RN(S)`. The wide kernel's arithmetic does not depend on the digits' range: tests also run it
alone on every row (section 8) and it must give the tensor path's bits.

## 5. NaN, infinities and zero

- a NaN among the row's inputs gives the quiet NaN `0x7FC00000` in every column;
- an infinity times a zero weight gives that NaN in that column;
- infinities whose products have both signs give that NaN; of one sign, that infinity. The other terms are
  finite and their sum cannot overflow (section 4), so this is IEEE 754's value of the plain sum `sum x w` in
  any order of evaluation;
- an exactly zero sum is `+0`, also when every term is `-0 * w` (IEEE would give `-0` there);
- finite inputs never give an infinity or a NaN.

IEEE leaves a NaN's payload open; the lane always writes `0x7FC00000`.

## 6. The tensors' element order

The right-hand cooperative tensor is filled element by element from the decoded weights, and the destination
is read element by element, so the result depends on which (k, column) or (digit row, column) each element
index stands for. That order is not something this lane may assume for a future GPU. The sums kernels read
`get_multidimensional_index` of all 16 right-hand elements and of every destination element they use and
compare it with the layout the code is written for. A mismatch anywhere in a simdgroup (the right-hand
tensor) or at an element (the destination) poisons the partial sums it touches, and each sum with a poisoned
partial is written as the NaN `0x7FC0DEAD`: a layout the kernel does not know cannot give a wrong finite sum.
Load's check (section 7) would refuse such a GPU first, so no launch should reach this.

## 7. The load check

`Lane.load` refuses a GPU without tensor units, and then runs every pipeline once on a 1024 x 128 matrix:
random trellis words at 6 and at 8 bits, and at 6 bits one byte throughout, whose weights are all near -1.93.
Each is launched at 4, 8, 12 and 16 rows through the tensor kernels (the four tile sizes, four 256-steps of K
so the kernels' read-ahead runs) and at 16 rows through the wide kernel alone. The rows hold plain values,
values past the digits' range, an infinity, a NaN, both infinities, subnormals, 127.4375 (the last half the
digits take) and 127.5 (the first the wide kernel takes) with both signs, and a row of the largest half, whose
sums on the third matrix pass 2^26 (section 4's second case). Each of the 21,504 sums must equal the host's
integer sum rounded once (`rounded` in `exl3_round_check.zig`: the same integers summed in 128 bits, one
rounding by the compiler's integer to fp32 conversion). One wrong sum refuses the load by name. The copies and
buffers of the check are freed before the model's copies are made.

With `TF_DSV41_EXL3_EXACT=1` also set the load is refused: that switch promises main's bits and this one the
exact sum rounded once, and a sum cannot be both where they differ.

## 8. Row-count invariance, and what the tests show

Sections 1 to 5 use nothing but the row's own K halves and the column's K weights: the digits of a row do
not depend on other rows, an int32 element sums one digit row with one column exactly whatever the tile, the
flag is a property of the row, and the wide kernel is one threadgroup a (row, column). So a row's sums are
the same bits in a launch of 1 row or of 256, at any place in the launch, in a wave beside other
projections, and however a prompt is cut into launches.

On an M5 Ultra:

- device test, 12 shapes (the release's dense shapes, the 8-bit head, small K and N, a one-weight matrix),
  three input families (plain; cancelling pairs over a wide range; rows past the digits, infinities, NaN,
  subnormals, the largest half everywhere): 10,147,584 sums of 256-row launches against the host's integer
  sums, 0 wrong; launches of 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 63, 64, 65 and 128 rows, and up to 16 rows the
  wide kernel alone on every row, 213,500,928 sums against the 256-row launch's, 0 differing; 6,882 rows of
  the tensor launches went through the wide kernel, and 8,192 of the checked sums are past 2^26 (section 4's
  second case).
- sweep: every row count from 1 to 255 on three shapes and two families, 108,625,920 sums against the
  256-row launch's, 0 differing.
- controls: a sum rounded toward zero, a dropped digit, the wide kernel without its low limb and with
  `Inf - Inf` as `+Inf` are each caught by the host comparison.
- call sites: on a tiny pack whose dense groups are all 6 or 8 bit mcg, a decode layer's 107 launches (every
  dense group, the shared expert's pair, the head) at 1, 2, 3, 4, 5, 8, 9 and 16 rows equal main's
  `rotate_in`, the host's sums and main's `rotate_out`, in bf16 where decode stores bf16 and in fp32 for every
  one of them; with sums kernels that negate, all 97 launches compared with the host differ. A prompt of 80
  rows gives the same logits bit for bit at chunks of 80, 16 and 5 rows, and other logits with the negating
  kernels.
- kernel contract: four registrations (tensor kernels at 6 bits to bf16 and 8 bits to fp32, the wide kernel
  alone at both) pass gates 1 to 4 against the host's sums at 23 shapes each; five controls go red.

## 9. Proven, assumed, tested

Proven here, given A1 to A5: for an eligible matrix, every finite row's sum is `RN(S)`; rows with infinities
or NaN follow section 5; no sum depends on the row count.

Assumed and tested: A2 (the GPU decoders against the host decoder, by every comparison of section 8 and the
load check), A3's integer arithmetic (the same), A5. Assumed and checked at run time: A3's element order
(section 6). Not covered: `rotate_in`, `rotate_out` and the scales are main's kernels, unchanged, and their
own rounding is outside this note; routed experts, other codebooks, widths below 6 bits and other shapes
keep main's sums.

## 10. How this differs from the default, and timings

Main's default forms a sum by compensated fp32 additions: a 16-slice walk for launches of 1 to 16 rows and
one serial chain for 17 to 256 rows. Both are almost always `RN(S)`, not always, and the two need not agree
with each other, so main's bits can depend on the row count. On the 2.5 bpw release pack (dense groups at
6 and 8 bits), with main's lane run beside this one on single projections: of 367,808,512 sums in launches of
1 to 16 rows none differed from `RN(S)`; in launches of 17 to 256 rows, 9 of the 4,025,896,960 sums up to the
end of a 2,248-token prompt did, and 137 of about 4 x 10^10 over that prompt and two more of 8,892 and 20,431
tokens. That count was made with a development build; the counter is not part of this change. Main gives
`-0` and NaN payloads by its own chain; this lane as section 5 says. With the switch on, replies to the
prompts measured below were byte-identical to main's.

Memory: load copies every eligible trellis of the backbone K-contiguous (5,534 MiB on that pack, 622 of its
622 dense matrices) before the KV pool is sized, so the fit check counts those copies. A drafter's weights
are loaded after that check, on main too, and so are the copies of a drafter's eligible matrices: the fit
check counts neither. The release pack's drafter has no EXL3 dense matrix, so nothing is copied for it there.

The shared expert's `w1` and `w3` feed one SwiGLU launch, and the lane takes that launch only with copies of
both: when only one of the two is eligible, neither is copied and both keep the default sums.

M5 Ultra, 2.5 bpw mcg pack, a build of main without this change beside this change with the switch set, one
run each:

| measure | main | `TF_DSV41_EXL3_ROUND=1` |
| --- | --- | --- |
| first word after a 2,248-token prompt | 15.8 s | 7.2 s |
| first word after an 8,892-token prompt | 46.2 s | 20.6 s |
| first word after a 20,431-token prompt | 98.7 s | 44.0 s |
| verify of 1, 2, 4, 6, 8, 16 rows, ms | 22.6, 31.2, 46.4, 74.8, 81.4, 144.9 | 25.6, 28.2, 32.8, 41.5, 46.0, 82.7 |
| six 1,000-token replies, drafted | 53.0 tok/s | 65.0 and 65.0 tok/s |
| the same six, drafts off | 44.0 tok/s | 38.7 tok/s |
| one 256-token request, drafted, greedy: code, chat | 61.2, 56.8 tok/s | 90.5, 76.8 tok/s |
| two such requests at once, both streams together | 78.4, 69.6 tok/s | 128.3, 110.4 tok/s |

The replies were byte-identical between the two columns, drafted and plain.

At one row the switch is slower than the default: 25.6 ms a token against 22.6, so decoding with drafts off
loses about an eighth. The tensor kernels' smallest tile is four rows of x, so one row costs what four do,
and a launch has four stages where the default's walk has three; the default's one-row walk does one row's
work. The other exact path, the wide kernel on every row, is slower still at one row. From two rows up, and
so in drafted decode and in prompts, the switch is the faster one. The routed experts' sums, which this
change does not touch, are the larger part of what remains of the prompt encoder's time.
