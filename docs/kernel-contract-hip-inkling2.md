# HIP kernel contract: Inkling 2's short convolutions, rewind and router

HIP names three baselines for Inkling 2's short convolutions. HIP-CONV-S4 takes a static conv's four bf16 taps (stored
[C][4], oldest input first) against a channel's last three inputs and x: from +0, one `fmaf(w, a, s)` a tap in stored
order (the oldest input first, x last), then + x, then a correctly rounded division by binary32(sqrt 5), 0x400f1bbd.
HIP-CONV-D4 is a global layer's k and v conv: lag l's weight is the bf16 static_w[l][c] plus the bf16 tap of the
channel's head for that row (the dense projections' bf16 taps) in one f32 add, the taps go in lag order (x first, the
oldest input last), then + x and a division by 3. HIP-RESID names the three epilogues: mode y stores bf16(y); mode t
stores t = f32(p) + bf16(y), or bf16(y) itself at a block boundary, so a -0 stays -0; mode p stores bf16(t + bf16(y)).
Every bf16 rounds to nearest even and every NaN to 0x7fc0.

HIP checks Inkling 2's convs and their rewind (`inkling2/conv.hip`, `contract_inkling2_conv*.zig`, records in
`hip_records_inkling2_conv.zig`; `tf-hip-kernel-contract image inkling2_conv`), in their own group. `tf_ink2_conv` takes
one or two sites (a layer's k and v, or its attention or MLP conv) over up to 2,048 rows of one stream: x bf16
[rows][C], the f32 state [3][C] of the last three inputs, oldest first, read and written in place, the weights, a
dynamic site's taps bf16 [rows][heads][4], mode t's p (none at a boundary), the f32 t, the bf16 out, and when recording
each row's input in an f32 hist [rows][C]. A block walks 32 rows in order and a later block reads the three inputs
before its first row again, so no output depends on how a call's rows are blocked; block 0 leaves the state at the
call's last three inputs. `tf_ink2_conv_rewind` sets each site of a slot's table (its state, and byte offsets of its
rows in a backup and a hist) to the last three of the backup's three inputs and its first kept hist rows, 0 to 16 of
them: a copy. `hip_conv.zig`'s `geometry` reads hidden_size and both layer kinds' num_key_value_heads x head_dim from
the parsed config, with a global layer's key heads, so each head's channels share its taps; config.zig already refuses a
conv of other than 4 taps. The launches refuse no sites or more than two, no rows or more than 2,048, a site of no
channels, without x, state or weights or what its mode writes, of a mode past p, with x and out overlapping past 32
rows, or a dynamic site whose channels are not a whole number a head, and a rewind of no sites, no channels or more
than 16 kept rows (`Inkling2ConvShape`); and a bf16 base off 2 bytes, an f32 base off 4 or a rewind table off 8
(`Inkling2ConvAlign`). The host model in
`contract_inkling2_conv_ref.zig` restates the baselines with `@mulAdd(f32)`, f32 division and one row after another, and
`check` compares every output's bits (t's NaN as a class) and every state, hist and rewound word. The cells cover
Inkling 2 Mini's and tiny-inkling2-mini's sliding and global k and v convs (1,024 and 256 channels, 8 and 2 heads),
their attention conv with one site past a boundary and one at it, and their MLP conv (2,304 and 256 channels) at 1, 3,
16, 64 and 2,048 rows, recording up to 16 rows, with edges at 31, 32 and 33 rows and at 1, 255, 256 and 257 channels;
and a slot's 192 and 120 rewind sites keeping 0, 1, 2, 3, 15 and 16 rows. Row 0's state holds the cells. In a static
site: a chain cell (inputs 2^24, 1 and -2^24, then x = 1, weights 1) gives 2 / sqrt 5 in stored order, 3 / sqrt 5 with
the taps reversed and 1 / sqrt 5 with x added first; an overflow cell ends at 2^127 / sqrt 5 through `fmaf` and at inf
with the products rounded first; a cell whose y is -0, which a boundary's t keeps; a cell whose v / sqrt 5 is a bf16 tie
and v * (1 / sqrt 5) just past it; and a mode p cell where t + bf16(y) and t + y round apart. In a global layer: a cell
whose weights 1 + 2^-20 and -1 - 2^-20 are not bf16, so `fmaf` leaves -2^-27 where bf16 weights or products rounded
first leave 0, then the chain and division cells in head 1. Gate 4 runs a conv's sites in mode t at a boundary on a row
whose products and x are +1, +2^16, +1, -2^16 and -1: exact in fp32 in any order, an overflow in fp16 and the ones lost
in bf16. Eighteen controls go red at `shapes`, at each checkpoint: x added first, the taps reversed, x * (1 / sqrt 5)
for the division, products rounded before their add, dynamic weights rounded to bf16, y added unrounded, +0 added at a
boundary, the state kept one row behind, and a rewind reading one row past the kept ones.

HIP names two baselines for Inkling 2's router. HIP-SIGMOID-Z scores an expert's f32 dot (the dense projections' router
output) as 1 / (1 + zexp(-d)), `zexp` from `inkling2/zmath.hpp` (Zig 0.17's f32 `@exp`) and the division correctly
rounded: the sigmoid of HIP3's expert activation. HIP-ROUTE-ID ranks the keys score + bias (one f32 add) by the same
total order as HIP-TOP1 (`argmaxBetter` in `ops/common.hpp`): a NaN key ahead of every number (the lower id among NaNs),
then the larger key, then the lower id; it stores a row's top k in ascending id, each with the weight
(score / den) * route_scale, den summed from +0 over the picks' scores in ascending id, then + binary32(1e-20).

HIP checks the router in the same group. `tf_ink2_route` takes a wave a row of f32 dots [rows][experts] and the f32 bias
[experts], and writes ids i32 [rows][k] and weights f32 [rows][k], the layout HIP3's expert launches read. The geometry
also reads n_routed_experts, num_experts_per_tok and route_scale, and refuses by name more than 512 experts
(`UnsupportedRouterExperts`: 16 a lane of the wave) and more than 16 picks a token (`UnsupportedRouterTopk`: the most
HIP3's expert launches take), each message naming the field and its value; config.zig already refuses more picks than
experts. The launch refuses no experts or more than 512 and no picks, more than 16 or more than the experts by those
names, no rows or more than 2,048 (`Inkling2ConvShape`), and a base off 4 bytes (`Inkling2ConvAlign`). The host model
restates both with `@exp`, f32 division and a serial rank, and `check` compares every id and every weight's bits, NaN as
a class. The cells cover Mini's top 8 of 128 and tiny-inkling2-mini's top 4 of 16 at 1, 4, 16, 128 and 2,048 rows with
edges at 7, 8 and 9 rows, under a bias of five values a sixteenth apart. Rows 0 to 4 hold the cells: every dot 0, so the
keys tie in five groups and ties decide the picks; two NaN dots; one score of 1 at the last id over equal scores of
3e-8, whose sum changes with its order; every score 3.87e-21, where the epsilon's place shows; and eight dots where
gfx1151's `expf` and `zexp` give different sigmoids. Twelve controls go red at `shapes`, at each checkpoint: ties to the
higher id, a NaN key compared as the hardware does, the denominator in selection order or from 1e-20, the picks stored
in selection order, and the device's `expf` for `zexp`.
