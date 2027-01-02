# Kernel contract coverage

Metal also checks NemoChonk's DSA decode path on every chip: `nc_dsa_mqa_direct` (the kernel every M1-M4 decode row
runs), `nc_dsa_mqa_attend` and `nc_dsa_mqa_merge` (split-K long-context decode), each against a float64 online-softmax
reference, dense and past topk through the key index, with planted controls for a dropped NaN or infinity, a dropped last
key or split, an ignored key index, fp16 QK dots or merge sums, and a write past the output.

Metal: softmax, RMS norm, bf16 top-k, the row projection (3, 4, 6 and 8 bits), affine_mm (4 and 8 bits), simd_qmm (4
bits) and simd_qmm_bits (3, 6 and 8 bits), and the lane projection (6-bit groups of 32 on every chip; 4- and 8-bit
formats on the M5's tensor units, where its reg kernel must equal the cooperative one bit for bit), and tile_qmm's
prompt tiles and their decode twin (4, 6 and 8 bits; the twin bit-equal to the tiles). Gate 5 also holds the rest of
tile_qmm's pipelines and GLM-5.3-Flash's hc_expand_10.
On the M5's tensor units, Metal also checks what nax.h's `mma_16x32` keeps of an fp32 operand
(`metal_mma_operand.zig`): the left, the right and both (attention's fp32 P, `gemm_nax`'s f32 kernels), each output a
single product bit-equal to float64 on operands with their low 13 mantissa bits cleared. That is 10 bits kept, rounded
toward zero, fp32's exponents and subnormals kept, NaN and the infinities passed. Four controls state the operand as
fp32 or as rounded to nearest at 10 bits, on each side, and must go red at `shapes`. The cut was measured on the tensor
units only, so the cases run only there; what M1-M4 keep of an fp32 operand is not measured.
`core/attention_range.zig` names that cut (`operand_cut`, 2^-10) as a form's `p_cut`: one-sided, since each p only
shrinks, so it moves an output down by up to 2^-10 of its positive values' share and up by its negative values'. On the
M5, Nemotron's `tf_attention_nax` states its fp32 P with it, and MiniMax-M3.1-Flash's `mm_prompt_attention` does on
every chip (before the M5 that only widens its range); each bf16 output must lie between its range's ends rounded to
bf16. Nemotron's adds a case with P spread over about
[2^-6, 1] and values in [0, 1), where the cut's bias adds up; its control, the same range without the cut, goes red at
`shapes`. Before the M5, `tf_attention_nax` keeps attention_ref's bound.
Qwen3.8 Flash Next's prompt attention on the M5 does too: `tf_sattn_nax` (the indexer's dense and selected rows) and
`tf_attn256_nax` (the causal chunk without the indexer), head dim 256, 24 heads over 2. Each bf16 output,
bf16(bf16(o) * bsig(gate)), must lie between its range's ends rounded to bf16 and through the gate's rounded sigmoid.
Each adds a P-spread case whose cutless range is a planted control, and a source edit gate 3 must catch: `tf_sattn_nax`
counting its padding lane (key 0 again), `tf_attn256_nax` seeing one key past the row. Before the M5 neither is
registered.
On the M5, Nemotron's SSD steps (`prefill_mixers.zig`'s Mamba mixer) run `gemm_nax`'s five f32 kernels with both
operands fp32, so each product enters cut, smaller by up to 1 - (1 - 2^-10)^2. Their entries
(`metal_nemotron_ssd_gemm.zig`, y = sur x dtx and the state dd^T x bh^T a head, at the step's served row counts) state
it as a one-sided range: float64's value less that share of the positive terms and plus that of the negative, beside
the fp32 sums' `mma_step` roundings for every k16 step. Gate 4 runs 11-bit integers times 5-bit ones, which the cut
keeps. Two cases take operands in (0, 1], where the bias adds up; their controls state the operands as fp32 and go red
at `shapes`, as does a source edit dropping the ragged K tail's last column. Before the M5 they are not registered;
their launches are in `nemotron_ssd_records.zig`.
Spark-X2.6-4B's `sp_prompt_attention` registers both pipelines the engine builds (sliding layers over a 512-key window
in a 2,560-slot ring, and full layers), its fp32 P stated with the cut, each with a P spread case
and its cutless control, and one source edit each (a key past the window, a key past the row); before the M5 they are
not registered.
On the M5, Gemma 4's `gemma_prompt_attention` (the 31B's and 12B's sliding and global layers) and
`gemma_decode_attention` with `gemma_attention_merge` (their global layers; the 12B's assistant launches the 12B's)
state their fp32 P with the cut too, each form's counts taken from the kernel's own steps, at the sliding ring, image
rows and decode chunks the engine serves. A P-spread case on the 31B's global prompt and decode has a cutless control
each, red at `shapes`, and a score edit (2 log2e) in each kernel is a control. Their launches are in
`gemma_attention_records.zig`.
LFM2.5-24B-A2B's shared rounds: the greedy pick (`lfm2_argmax`) and the conv and attention kernels that run every
stream's rows in one dispatch, each bit-equal to the per-stream kernels it replaces. Four controls edit the source: a tie
to the highest id, a nonfinite logit not flagged, and every stream reading or writing the first stream's state or cache.
Their launches are in `lfm2_records.zig` with the M1 and M2 limits from `--offline`; `lfm2_attn_segs` reserves its 128
threads in its source, as Metal cannot build it for M1 or M2 at another count.
Metal also checks Nemotron's routed experts on the engine's route tables, one row to 128: `tf_xup_w3` and `tf_xdown_w3`
against float64 at tf_load16's bf16 x sums (up's relu2 as an interval over its two bf16 roundings), and the rows2, rows4
and six geometry pipelines of each projection bit-equal to them (two controls: member rows read from one row, and
w3's x sums without their bf16 steps).
Metal also checks DeepSeek V4.1's routed experts at hidden 5120, width 2304, rows 1 to 16: the gate/up (`tf_dsv41_xp_up`:
fp8 act_quant of the input, bf16 projections, clamped SwiGLU, route weight, bf16, act_quant of the result) against an
oracle in the kernel's fp32 order whose silu may move by exp's error, and the down (`tf_dsv41_xp_down_one`/`_rows`, a
DeepSeek-only copy of Kimi K3's chains with the full E8M0 scale range) against its bytes (also over the release's real
FP4 expert bytes), each with four controls. The copied plan and combine (`tf_dsv41_route_plan`, `tf_dsv41_xp_combine`)
are checked end to end through the GPU's own plan, and every launch is recorded for gate 5.
Metal also checks DeepSeek V4.1's FP8 rows tile (`fp8_tile.metal`, `tf_dsv41_fp8_tile_*`), which runs decode launches
of 6 to 16 rows on simdgroup MMA: one registration replaces `tf_dsv41_fp8_w*` run one row a launch and must be
bit-equal to it at every shape of its shapes gate (the seven release projections and every row count from 1 to 16),
beside f32, bf16, forced-form and release-fixture registrations against float64. A probe holds the tile byte-equal to
the row kernel one row a launch on every dense FP8 shape the decode forward runs, f32 and bf16, rows 1 to 16 from row 0
and 1 to 15 from row 1 at every form, the 16/17 seam and a three-launch batch, with NaN and Inf planted. Four controls
go red: non-finite inputs flushed, group and slice roots added in a chain, group roots rounded to fp16, and writes past
its output.
Metal also checks DeepSeek V4.1's one-row EXL3 projection (`core/exl3_projection.metal`, `tf_exl3_matmul_row`), which
takes a decode row instead of `tf_exl3_matmul_hoisted`: five registrations (mcg 2 and 8 bits, mul1 2.5 and 4 bits,
3inst 6 bits; bf16 and f32 out) must equal that kernel's bytes, all rows in one launch, at the eight dense decode
shapes (`wq_a`, `wkv`, `wq_b`, a `wo_a` group, `wo_b`, the shared expert's w1/w3 and w2, `ix_wq_b`) and the N and K
edges, each row launched alone. Its control drops the TwoSum error term and goes red at `shapes`.
Its 2 to 16 row kernels (`core/exl3_rows.metal`, `tf_exl3_matmul_rows{rp}x{q}`: q lanes share a column's decode and
each keeps rp rows) are held to the same five registrations' bytes at 2 to 16 rows, all rows in one launch, with every
count routed to them; their control drops the rows body's TwoSum error term and goes red at `shapes`. Two registrations
of `tf_exl3_swiglu` (w1 mul1 2.5 and w3 mcg 2 bits; w1 3inst 6 and w3 mul1 1.5 bits with biases) must equal the bytes
of w1 and w3 through `tf_exl3_matmul_hoisted` then `tf_dsv41_f_swiglu`, y then its act_quant round trip, at the shared
expert's 1, 2, 4 and 16 rows; their control drops the up clamp.
The decode gate/up and down for an expert's slot of 2 to 16 rows (`tf_dsv41_xp_upc_rows`, `tf_dsv41_xp_down_rows`)
decode its weights once for every row of a pass, each row in the one-row kernel's order: both run with every row on
the same six experts as well, and a probe holds a launch's act, out and combine output bit-equal to each row launched
alone at 1 to 16 rows on the same, disjoint and random experts, with NaN and Inf planted. Rows that read their pass's
first row are a control in the registrations (red at shapes) and in the probe.
DeepSeek V4.1's routed experts over EXL3 trellises (`deepseek_v41/experts_exl3.metal`, host `experts_exl3.zig`) run
main's route plan, `tf_exl3_rotate_in` for each (token, expert) pair, `tf_dsv41_x3_up` (gate and up) or
`tf_dsv41_x3_down` over each slot's pairs, in which a lane owns a column and adds a pair's products in
`tf_exl3_matmul_row`'s order, then `tf_dsv41_x3_act` (gate and up rotated out to bf16, main's clamped SwiGLU times the
route weight, rounded to bf16), `tf_exl3_rotate_out` into main's per-pair layout and main's combine. Four registrations
(up and down; mul1 at 2 to 5 bits by expert, and mul1, mcg and 3inst by expert; f32 and bf16 combine) must equal the
serial reference (`experts_exl3_ref.zig`: the one-row reference's dot per pair, flush-to-zero fp32 rotations and the
device's silu read as a table over every bf16 gate) byte for byte, slot sums included, at 1 to 16 rows and at the
5120 x 2304 release shape. A lane runs the whole chain at 1, 2, 3, 4, 8 and 16 rows, holding each pair's sums equal
to `tf_exl3_matmul_row` launched alone and to routed `tf_exl3_matmul_hoisted`. Three controls go red at shapes: the
up's and the down's TwoSum error term dropped, and the act without the route weight. A descriptor table shorter than
the call's experts is refused (`error.ShortExpertTable`) before any launch, its outputs left as they were.
The decode MoE's `tf_dsv41_route_gate_plan` (the router's matvec, route and plan in one launch: the last of its groups
to finish reads the logits as atomics, ranks the picks and plans) registers twice: its matvec in the matvec suite (exact
bytes at 384 experts, 1 to 16 rows, four controls under `TF_GCTL`), and its route and plan in the route suite on given
logits (k 0) with the route's four controls.
The row-split seam's four kernels (`pair_rows.metal`, launched by `pair_rows.zig`) move bf16 frames, never sums:
`pair_stage` copies this rank's half of a frame row into the slot the relay sends, and `pair_gather` writes both halves
of every row, its own natively and the peer's from the relayed frame. `pair_argmax` flags a row whose logits are not
finite (its id word carries bit 31, its value word a NaN) and takes the lower id on a tie; `pair_pick` turns a flagged
rank's word into the id sentinel, so both Macs refuse a non-finite round where one Mac does. Six controls edit the
source: a stage reading the peer's half, a gather writing its own half twice, and an argmax or pick tie to the higher
id must go red at `shapes`, and an argmax or pick that does not flag at `nonfinite`.
The Llama family's own kernels (`metal_llama*.zig`): its glue (embedding, the norms at HF's rounding points, the
residual add, RoPE with bf16 cos and sin, the SiLU gate, the decode attention's partials and their merge, the argmax
draw by its stated rule), its row projections (1 to 32 rows) and, on the M5's tensor units, its four GEMM forms and the
prompt attention at both served geometries; gate 5 reads their pipelines on this GPU. Twelve controls edit the
source, one a kernel group: an embedding reading its own row, a norm's mean over the threads, a subtracting add, an
add-norm dropping its residual, a SiLU with gate and up swapped, a rope at the window's first position, a decode that
never rescales, a merge dropping each block's scale, a row projection dropping its tail, a GEMM reading its weights
untransposed and a prompt attention seeing the next key go red at `shapes`, and an argmax never picking a NaN at
`nonfinite`. The INT4 release's row projections and dequantization have two more: every group taking its row's first
zero point, and a word's nibbles read in reverse, both red at `shapes`.
Ripple-65B's own kernels (`metal_ricursive*.zig`): its glue, each output inside float64's range at the release's bf16
rounding points over the spread its fp32 steps allow (the scaled embedding; the add-norm in the forms the forward runs,
the value residual's lerp, the sublayer's add and both; q and k's norms with RoPE and a ring slot on sliding layers,
without RoPE on global ones; the output gate's fp32 sigmoid; the clamped SwiGLU), the decode attention's partials over a
1,024-key window in a 3,072-slot ring and over a global layer's every key, and on the M5's tensor units the prompt
attention for both layer kinds; the NVFP4 MLP (E2M1 nibbles low first, an unsigned E4M3 scale a block of 16, the
tensor's fp32 global): its row kernels, bf16 of the global times the fp32 sum, the prompt's exact dequantization and the
GEMM taking the global before its one rounding. Llama's row projections, merge, argmax and GEMM forms register again at
Ripple's shapes (k to 40,960, 80 query heads, 100,352 logits), and Nemotron's `tf_sample_full`, Ripple's sampled draw,
is held to a stated rule: each draw equals lanes' `gpu_full` twin. Fifteen controls edit the source, each red at
`shapes`: an embedding reading its own row, an add-norm not writing its residual back, a lerp dropping its blend, a prep
rotating a global layer or writing one ring slot late, a gate rounding its sigmoid's exp to bf16, a clamp missing its
lower bound, a decode seeing the key before its window, a prompt attention seeing the 64 keys before it, one whose keys
wrap 64 slots early, nibbles read high first, a scale's exponent bias off by one, the global applied after the sum
rounds, a dequantization leaving out a block's scale, and a GEMM never taking the global. Their launches are in
`ricursive_records.zig`.
Metal also checks mlx_tf's fused Ergo down-projection, `tfq5_moe_down_rmsnorm_sum_bf16` (`metal_tfq5_moe.zig`), at
uniform and mixed TFQ5 rates. Without the residual add, and with a residual of zeros, it must equal the bytes of the
two kernels serving runs, `tfq5_moe_down_f32` then `ergo_expert_rmsnorm_weighted_sum_f32`, each compiled as its loader
compiles it. Those kernels take no residual, so a random residual is checked twice: against float64 in place, and for
bytes against a test-only copy of the second kernel whose store adds its fp32 sum onto the residual before rounding to
bf16. Seven controls go red at `shapes`: one drops the slot accumulation, one the cross-lane RMS sum, two the residual
add, one rounds the sum to bf16 before adding the residual, and two flip a bit of the two kernels' bytes at K = 4,096.
Seeds 15 and 29 at 2 x 8,192 x 256 are pinned, with a control that restores the unqualified `rsqrt` and must differ on
both (`metal_tfq5_moe_checks.zig`).
Metal also checks the clean-room `utq.v1` trellis suite (`utq_proj.metal`, `utq_moe.metal`, `utq_aux.metal`,
`utq_fused.metal`; host `metal_utq_proj.zig`, `metal_utq_kernels_gpu.zig`, `utq_metal_records.zig`): `utq_rot_bf16` and
`utq_proj_bf16` across all three codebooks (`cb0` at 1.5/3.0 bpw, `cb1` at 4.0/6.0 bpw, `cb2` at 4.0/5.0 bpw) against the
float64/strided FP32 oracle with three planted controls (dropped NaN in rotation, dropped partial tile, and fp16
accumulation), plus 0-ULP row-invariance checks across dense (`rows`/`wide`), int8-gs64, BF16, uniform and per-expert
routed MoE (`rows`/`wide`, mixed-codebook K=2..5 across cb0/cb1/cb2), packed multi-output, and fused hyper-connection
kernels over 23 tensors and 32 expert slices, with all 23 UTQ pipelines checked under Gate 5 for M1-M5 threadgroup and
thread limits. `metal_utq_pe_perf_gpu.zig` covers specialized and generic per-expert codebook dispatch across all 15
core pairs. It checks that skipping padded dot products for groups of one to three rows matches the narrow kernels
bit-for-bit on SwiGLU and down outputs, matches the chunked FP32 reference bit-for-bit on down and within the exp
tolerance on SwiGLU, with four rows as the unchanged-path baseline.
CUDA: the RMS norm rows (16-byte form and the fp32-out tree), the bf16 residual's norm tails (MLX's rounded rows and
the once-rounded ones, each checked on its residual and its output, with four controls each dropping a rounding point), Nemotron's router logits (and their 128-row tiles,
bit-equal to them) and top-k, the latent top-k's decode form (bit-equal to `tf_super_topk`), the latent combine and
shared add over bf16 share sums (bit-equal to `tf_super_combine` and `tf_super_moe_out` over the fp32 shares), the
Mamba scan of a verify window (its host twin's bytes), qmm_group's cluster tile, lane_gemv and its split-K form (both
bit-equal to it), the split-K form segmented over projections of one input (bit-equal to `decode()` on each), prompt16's FP4 tile with bf16 and fp32 out and its gate/up SwiGLU pair (bit-equal to two lean products then `tf_q35_mlp_act`; controls: gate and up swapped, the gate's scale one fp32 ulp up), qmmf's FP4 tiles with fp32 out (K slices met in a
cluster, fused, or by `reduce_kernel<true>`), the checkpoint math's FP8 128-row prompt tiles (both slice meetings,
bit-equal to the 64-row tiles) and NVFP4 experts: the decode-sized forms and the prompt tiles (up to down's NVFP4
rows, fp32 down and the down summing two width shares, each bit-equal to the kernels it replaces; sm_120 up), and the
reduce-scatter's `tf_rank_sum`, GLM-5.3-Flash's float32 norm weight forms `tf_glm_rmsnorm_4096_f32w` (its rows and
64-sums) and `tf_glm_hc_finish_f32w` (its normed rows, 64-sums, post and Sinkhorn comb), full GLM-5.3's bf16-weight
norms `tf_glm_rmsnorm_6144` and `tf_glm_rmsnorm_2048` (rows and 64-sums against float64; two controls, each width
launched with stride 0 so every row reads row 0), and the activation rows in
MLX's bf16 steps (GeGLU, and SwiGLU as DFlash drafters round it; twelve controls, each dropping one rounding point;
their 64-value sums bit-equal to the fp32 tree).
CUDA also checks the MLX affine token rows (4 bits, and 2 to 6 or 8 bits times a bf16 scale, each
output bit-equal to float64 at its rounding points; two controls, one dropping the rounding point, one folding the scale
into the group's scale and bias).
CUDA also checks qk_rows' attention inputs at head dims to 512 with a unit v norm and MLX's bf16
rows (three controls, each dropping one option).
CUDA also checks `window_attention`'s rows at head dims 256 and 512 (`window_rows.cu`: decode chunks and their merge,
prompt tiles with P as bf16 or in two halves, a row's last key, windows over a ring or none over a linear cache), each
output within float64's range over the spread its fp32 steps and tensor-core sums allow (`core/attention_range.zig`;
seven controls, each one planted fault).
CUDA also checks Dory's nGPT rows: the L2 norm rows with and without their bf16 add, and the normalized lerp residual
(`norms_l2.cuh`), each output within float64's range at its bf16 points (three controls, each dropping one point).
CUDA also checks the Qwen3.5 family's pending kept rows (`contract_qwen_pending.zig`): each `tf_q35_gdn_slots_*` scan
replaying them, written back or not, and `tf_q35k_apply_pend`, bit-equal to `tf_q35k_apply` and then the scan at the
27B's widths (two controls: the last pending row dropped, the last two swapped).
CUDA also checks Dory's paged caches (`window_pages.cu`): `tf_wrows_put` places rows in a shuffled arena bit for bit, and the
head dim 256 decode and prompt kernels read them through a page table, each output within float64's range (two controls:
swapped stream tables, a stale page id).
CUDA also checks Dory's attention inputs (`qk_l2.cuh`): RoPE first, each head's L2 norm, q times its scale vector, v as is, at
head dim 256 and positions past 199,800 (two controls, each dropping one rounding point).
CUDA also checks Dory's activation rows (`act_l2.cuh`): the scaled sigmoid output gate over all heads and the scaled SwiGLU,
each row then L2-normed, against float64's ranges at their bf16 points and expf's ulps (four controls, one point each).
CUDA also checks `dense_rows`' scaled epilogue (Dory's logits, fp32(bf16(x . w)) times a per-column scale), bit-equal to its
unscaled tile's outputs rounded and scaled on the host.
CUDA also checks EXL3's replacements of `linear_body` (`exl3_linear.cu`), each byte-equal to it at every row count it
takes: the mid-M kernels (3, 4, 5 and 6 bits) and `linear_wc` (4 and 6 bits) at 1-128 rows (`Linear.min_rows` 1 runs
them below 17 rows), the projection groups against each member's own launch, and `tf_exl3_rot_group` against
`tf_exl3_rot_in` (1-16 rows). Their served shapes reach every form `plan()` gives them (row passes, warps, split or
unsplit K, `linear_wc`'s tiles); a host test sweeps K and N to 16384 through `exl3.pick` and `groupable` and fails on a
form no registration runs. A fixed plan keeps the linear. Gate 4 proves an fp16 sum would overflow on a constant-weight
stress input (all-ones states: one weight at every width). Six controls: another K split (3, 4 and 5 bits; `linear_wc`),
swapped scales, a swapped suh.
HIP: the RMS norm rows, a wave a row (fp32, fp16 and bf16 out) and a block a row (fp16 and bf16 out).
HIP also checks the decode tail (`tf_tail`): the residual add, of a row of the activation kind or of nine slots' fp32
rows times their weights summed in slot order, and the RMS norm after it, against float64 at Qwen3.6-35B-A3B's and
Qwen3.8-27B's widths, decode rows and windows, and the widest row the launch takes.
HIP also checks the 64-row prompt attention tile (`prefill.hip`): `tf_fa_paged_bf16` and `tf_fa_paged_f16` over a
permuted page table at the 27B's, the 35B-A3B's and Nemotron's head counts, each output within attention_ref's float64
bound, and `tf_fa_wide_bf16` and `tf_fa_wide_f16`, which no model calls, bit-equal to them on flat keys. A build runs
its chip's cache type (fp16 on gfx1030, bf16 on the rest); gate 5 holds all four.
HIP's unquantized embedding gather (`tf_embed_dense`) reads a BF16 table byte for byte and an fp32 table bit-equal to
the gather before its table kind; two controls gather the next row and read a BF16 table as fp16.
HIP also checks Clef's joint schema head (`joint_schema.hip`, `contract_js_*.zig`): the affine layer norm, the row
softmax over FP32 scores to 16,384 keys, GELU, BF16 widening and rounding, the span sums over piece rows and over table
rows by id (FP32 in prompt row order) and their means, step 5's option summary, and step 7's logits (prior, cosine and
the scorer's input rows) and their gate, each within float64's bound at the head's BF16 points. Two controls: a layer
norm summed in bf16 and a softmax that skips non-finite scores.
CUDA checks the same head (`joint_schema.cu`, `zig/tests/cuda/contract_js_*.zig`) with the same cases, plus the
lexical sums read from the engine's packed or row-major BF16 lm_head (`tf_js_lex_sums_v2`) and the head's residual add and broadcast.
Every kernel has a planted control (`contract_js_controls.cuh`), each naming the gate that catches it.

HIP also checks the router over the rows a checkpoint already holds in bf16 (`tf_router_bf16`, and its fp16-activation
form), bit-equal to the fp32-rows router it replaces at 1 to 16 rows, with both kinds' non-finite plants through gate 1
and the exact sums of gate 4.

Metal also checks Idol (`metal_idol*.zig`, each part's controls in [its recipe](recipes/idol.md)): the denoiser's fp16
projections and GELU form, split-K fp32 rows, LayerNorms, RePo's angles, heads, elementwise steps and four attention
forms at idol-sdk's fp16 points, and `id_gemm32`'s true fp32 sums, the NAX fp32 path a gate-4 control (19 controls); the
decoders' point embedding, fp16 stem cast, `to_kv`, RMS-normed heads and attention, P V as fp16 P hi + lo, which a
control without the lo half must fail on heads whose O is that remainder alone (15); the FLUX.2 VAE encoder's
convolutions (direct, implicit GEMM, Winograd), GroupNorm, 512-wide attention and condition rows in fp32 against float64
(12); DINOv3's bf16 projections, LayerNorms, RoPE heads, LayerScale, SwiGLU and attention at transformers' bf16 points
(11); and BiRefNet's fp32 implicit GEMM convolutions in nine served forms, 3x3, LayerNorms, shifted-window attention,
align_corners resize, patch and tile copies, modulated deformable columns, pool, gate and head against float64 (21).

HIP also checks the DeltaNet prompt recurrence at half a value head a block (`tf_gdn_prompt_128`, its y and state),
bit-equal to the plain window scan `gated_delta_tile` on the same tokens.
Its prompt prework in one launch (`tf_gdn_prompt_prep`: conv, q and k head norms, v, gate, beta and the new conv state)
is bit-equal to the chain it replaces (`tf_conv_prefill`, `tf_copy_cols`, `tf_rms`, `tf_gdn_gate_prefill`).
Four controls: the recurrence one row short of the prompt and with one key head, and the prework norming q with k's
weights and writing gate and beta to each other's outputs.

HIP also checks Flash Next's indexer block score kernel (`tf_fn_idx_scores`, `contract_idx_scores.zig`, record in
`hip_records_sparse.zig`): staging each tile's rows of `q` in LDS when `heads * dims <= 512`, checked against the
fp64 relu-summed head dots with one control leaving out each row's last head (`shapes`).

CUDA also checks FITQ 2.0 on the EXL3 kernels (`contract_fitq2.zig`, `contract_fitq2_step.zig`,
`contract_fitq2_experts.zig`): dense layers at 4 and 6 bits and plain8 (`tf_exl3_linear_{72,76,80}`) with and without a
bias, the experts' grouped products at 2, 2.5 and 4 bits (`tf_exl3_grouped_fitq_{4,5,8}`) with uneven shares, gate's and
up's unequal too, and the two output steps, each against float64. The dense reference starts from the raw input and
core's own FITQ reader's FP32 weights, and takes nothing from the device. A sum is scaled in the reader's order, `(sum *
unit) * s_row`, as Metal's FITQ 2.0 kernels scale theirs. So raw inputs that rotate to a single 1 read the reader's
weights back bit for bit, and up to four active inputs give the bits of FITQ's own `s_row * unit * sum`, through the
output rotation, signs and bias. A sum over weights the reader rounds first is another sum, held to the float64 bound. A
projection group must equal its members alone, and the prompt kernels must equal decode, byte for byte, over scratch
filled with NaNs. Eleven controls: tiles in their stored word order (dense and experts), outputs without their signs
(dense and both output steps) or their bias, weights read back under one folded scale, a width table one block short, an
output step past its expert's share, and scales swapped in a group and between gate and up.
The kernels take neither a record's unit nor its rotations, and trust the experts' tables. So a dense weight carries its
record's terms and its buffers, and each launch checks them again: the width's own unit, rotations of 128, sizes,
alignment and the columns it covers (`fitq2_tiles.launches`). `Side.table` checks each expert's record and share, uploads
the tables itself, and decode and prompt launches take those addresses alone (`fitq2_launch_test.zig`,
`fitq2_admit_test.zig`). GLM's loader builds both from a FITQ 2.0 folder (`cuda_fitq_load.zig`).

HIP also checks EXL3's projections for decode rows (`exl3/exl3.hip`, CUDA's `exl3_block/linear.cu`): `tf_exl3_rot_in`
(bf16 rows times suh, rotated by 128 and rounded to fp16) and `tf_exl3_linear` at 2, 3, 4, 5, 6 and 8 bits (mul1) on 4
and 8 waves, each against float64 at deepseek_v41's indexer wk and Engram wkv (and its head at 8 bits) and the plan's
8-wave edge. The linear's gate 4 is exact: all-ones trellis states give one weight (-0.651 at every width), so 6144
terms of 4096 times it stay integers under 2^24 where fp16 overflows. Two controls: rot_in reading the next block's suh,
and the linear reading its input rows one row late.

HIP also checks DeepSeek-V4.1's indexer top-512 (`deepseek_v41/topk512.hip`, Metal's `topk512.metal` arithmetic:
`contract_dsv41_topk512.zig`, records in `hip_records_dsv41.zig`) at Metal's served shapes, rows and rule, each row against
the CPU's stable sort. Four controls, as on Metal: NaN ranked above +inf (`nonfinite`), ties going to the higher index
and the last visible score dropped (`shapes`), and a write into its input (`repeat`).

HIP also checks Inkling 2's attention at Mini's 24 query and 8 key heads (`inkling2/attention.hip`,
`contract_inkling2*.zig`, records in `hip_records_inkling2.zig`; `tf-hip-kernel-contract image inkling2`). It does not
match #4125's CUDA bits; it keeps CUDA's rounding points and is held to the same float64 reference
(`core.contract.inkling2_attn_ref`, with HIP's scalar fp32 chains): `tf_ink2_prep` (sliding and global, tau at n_floor
8,192), `tf_ink2_rel_table`, and the chunked attention and its merge on sliding layers (`tf_ink2_attn`) and global ones
(`tf_ink2_attn_fold`) to 1M keys on a ring that wraps. Every P is rounded to bf16 before its sum and P V, the sink enters
last as a raw logit and the merge takes the raw gate's sigmoid, rounding once. The split launch (a block a 1,024-key
sub-chunk) and the prompt launch (`tf_ink2_attn_prompt`: 8 pairs a block share one LDS stage while the next tile loads
into registers, 37,120 bytes or 36.25 KiB) are bit-equal to the fold, and three streams in one launch are bit-equal to
each stream alone, at its row and cache offsets (prep, sliding, fold and split). The float64 bound allows P's bf16
rounding either way, so two exact cases pin it (sliding and fold): rows below position 64 with q 0, no sink, a gate
whose sigmoid is 1 and integer values, and biases drawn so each bf16(exp2f) is certain, where every sum is exact in
fp32 and each output must equal bf16(fp32(sum P v / sum P)) bit for bit. Eight controls go red at `shapes`: a bias one
distance late, no sink, one q a bf16 step up (prompt), a window one key long, the sink and gate given after their
sigmoid (as #4387's glue did), tau off, a table read one column late, and a prep writing one stream's keys into
another's slots. `attend()` refuses a ring that is not whole 64-key tiles or is shorter than the window plus the
call's rows less one, a call with no streams (only one stream takes the prompt kernel), and partial buffers holding
fewer than rows x heads x stride partials. It does not refuse a global position past the ring, since the contract's
4,096-slot ring over 1M keys wraps on purpose: the engine glue keeps a global layer's positions inside its ring.

On gfx12, HIP also checks the WMMA dense tile (`dense_wmma12_gemm`, both block geometries, fp32 and BF16 out). The
small block meets its depth-k bound. The big block (64-deep K steps over swizzled LDS rows) replaces the 32-deep block
it was before #2245's second lever, byte for byte: gate 3 runs a frozen copy of that block (`tf_ref_wmma12_k32`, in the
controls' code object, with its own gate-5 record) on the same inputs, and the kernel tests hold both geometries to
float64. Three controls go red: the small block summing each 16-deep step in BF16 (`tf_ctl_wmma12_bf16_sum`) at gate 4,
and at gate 3 against the frozen block, the big block loading its operands without the stores' swizzle
(`tf_ctl_wmma12_unswizzled`) and the big block without its K loop's barriers (`tf_ctl_wmma12_unordered`). The last is a
race, so gate 3 launches it up to eight times a shape and counts it red if any launch differs.

On gfx12, HIP also checks the WMMA product with silu x up in its epilogue (`dense_wmma12_gemm_silu`, a 2-wave 16 x 64
block and the 128 x 128 block, BF16 out), over a gate/up weight interleaved in 16-row groups. Each block replaces the
plain WMMA product on that weight, its split into gate and up columns (`tf_copy_cols`) and `tf_silu_mul`, byte for
byte, at Qwen3-8B's served rows and each block's edges; gate 1 holds the unfused bytes and every float64 class, and
gate 4 negates the stress rows' x so that every gate and up sum is positive and silu keeps its error. One control goes
red at gate 3: the pair epilogue applying silu to the fp32 gate sum instead of its BF16 rounding
(`tf_ctl_silu_unrounded`), once the served kernel shows the unfused bytes on the same inputs.

RADIO's fused bias, activation and residual (`tf_vit_bias_act`) replaces `tf_vit_bias` then
`tf_vit_pointwise`, byte for byte.
CUDA also checks GLM-5.3-Flash's KV page kernels on a page table out of order: the latent write and the pooled keys
(`tf_glm_lat_write`, `tf_glm_pool_keys`), the index scores and the selected tokens' rows (`tf_glm_scores`,
`tf_glm_dsa_tokens`), and the MLA chunks through their merge (`tf_glm_chunks_16` and `tf_glm_chunks_32`, dense and
sparse). Its prompt indexer (`tf_glm_index_scores`, `tf_glm_index_pools`) is bit-equal to `tf_glm_scores` and
`tf_glm_select_rows`, its decode windows' scores (`tf_glm_index_scores` at the decode tiling) to `tf_glm_scores`,
and its decode select at a 1,024-thread block a row (`tf_glm_select_rows_wide`) and in spans over many blocks
(`tf_glm_dsel_scan`, then `tf_glm_dsel_merge` a block a row) to `tf_glm_select_rows`; both stated
rules rank any NaN above +inf, as the GPU's `s + 0` makes every NaN one positive NaN.
Full GLM-5.3's indexer values run on the same kernels (`contract_glm_full.zig`): `tf_glm_scores` at pools of 1 with
64 roped query dims against float64 (allowing the roped queries' bf16 rounding), `tf_glm_index_scores` bit-equal to
it, `tf_glm_dsa_tokens` at pools of 1, and `tf_glm_index_write`'s LayerNormed keys roped on 64 dims, with four
controls: queries or keys left unroped, keys read as pools of 4, and token lists one position late.
CUDA also checks GLM-5.4's loop (`contract_glm_loop.zig`): the second cycle's key lists (`tf_glm_loop_tokens`), after
the first cycle's picks and after every key, exact against the host's, and the gate (`tf_glm_loop_gate`) against
float64 through its sigmoid. A row launched alone gives the bytes it gives in its batch. Two controls: the second key
set read one row late, and bf16's epsilon in the gate's norm.
The second cycle's attention (`contract_glm_loop_attend.zig`) is launched as the engine launches it
(`cuda_loop.attend`): the key lists, the chunk tiles `tf_mla_chunks_r16_wp`, then `tf_glm_merge`. Each row's bytes
equal the same tiles' over the same keys laid in order, a row a launch. Rows with two weighted keys, at 64 score gaps,
give the bits the host computes with fp32 weights, also where the two cancel but for a weight's rounding. Four controls:
the second key set read one row late, laid before the first set and after it, and the host's weights kept as one and
as two bf16 parts.
CUDA also checks `TF_GLM_KV_HOST`'s gather (`tf_glm_kvh_*` in `glm_ops.cu`, launched by `cuda_kv_host.zig`): the
marks (a slot for each distinct pick; past its slots, the call flagged and no row left marked), the picked rows into
their slots from host pages or the layer's row cache, the token lists' slots, the marks cleared, the dense rows through
pages out of order, and the layer's cache kept, each exact against the host's replay (nine controls, one a kernel: a
stale mark, a dropped row or swapped slots).
CUDA also checks `TF_GLM_KV_RANKS`' kernels (`tf_glm_kvr_*` in `glm_kv_ranks.cu`, launched by `cuda_kv_ranks.zig`) at
three ranks: a window's rows into a rank's cache, a bit for each position the lists name, each rank's marked rows ahead
of each word, a rank's marked rows in order, and the lists as gathered rows, for a window and for a prompt chunk. Every
byte equals the host's replay (six controls, one a case: another rank's rows, a missed mark, or one row early or late).

Ornith-1.5-122B's routed block on Metal registers the experts' decode rows with the shared expert as an extra matrix
(`q27_rows_extra`, 4 and 8 bits), the router's softmax and top-k with renormalized bf16 weights (`q27_route`: picks
equal to the host's, each weight within float64's range at its bf16 points), the tensor units' expert sort and gather
(bit for bit), the experts' SwiGLU, and the weighted combine with the gated shared expert (in place and from its slot).
The same kernels register at Qwen3.6-35B-A3B's served widths (experts of 512 over 2,048).
qwen27's attention registers at the 27B's 24 query heads over 4 and the 35B-A3B's 16 over 2: a round's rows through the
engine's own plan and launcher against float64 attention, prompt rows through the prompt kernel on every chip that
builds it (`attention_prompt_sg` before the M5), and attention_io's packing, append and keep checked bit for bit (keep
a second time on the caches the first left). A plan check shows the decode shapes plan prefix_1 to _6 for chains and
_2 to _6 for trees, and a tree over two tail chunks. Its known finding: before the M5 a masked key's zero probability
times an infinite value gives NaN in P V. Its controls: a row seeing one key past its own, the one-Mac merge dropping
a round's later tail chunks, the prompt kernel losing its bounded last step, and an append one row late. prefix_5 and
_6 have no launch record yet: past 256 threads they need a reserved thread count before M1 and M2 can admit them.
GLM's Metal window projections register narrow and wide rows at 2, 3, 4, 5, 6 and 8 bits, plus both gathered paths.
Independent FP64 linear cases accompany byte replacements against frozen pre-window-optimization kernels.
The gathered SwiGLU keeps its predecessor's clipped BF16 output and nonfinite rules; gate/up taps qualify its dots separately.
Controls dispatch real source mutations that couple rows or select the wrong expert; host tests validate their witnesses.
GLM-5.3-Flash's other served Metal launches (`metal_glm_launch.zig`, names `metal glm launch ...`) each run the loader's
own library text beside the kernel they replace, on the same inputs, and must give its bytes in every written buffer,
untouched guards and poisoned padding included. The decode select's merge (rows within 3,072 blocks) and its mark and
merge (past 8,192 blocks, to rows past 65,536 blocks where the merge falls back to the whole row) keep
`glm_index_select`'s key lists over ties, signed zeros, NaNs, infinities and a floor that overshoots. The windowed KDA
step (`glm_kda_window`, 64 heads, and `glm_kda_window_tp`, 32) keeps `kda_rows`' outputs, next state and next conv
window at 2 to 16 rows. A window's dense attention as `attendRows` launches it (`glm_latent_scores_rows`,
`glm_softmax_rows`, `glm_latent_values_rows`) keeps main's one-row launches' scores, probabilities and outputs row by
row, 1 to 2,048 keys across the 256-key join and the 1,024-key split, against a frozen copy of main's `glm_attn.metal`.
The hyper-connection boundary as `core/hc.zig` launches it (the expand's parts on six groups a slice to 4 rows) keeps
main's expand and split (a frozen `hc_boundary.metal`) in the streams, partial sums, normed row, post and comb, as raw
words, for separate streams, in place and at a first read. The decode experts at `moe.zig`'s outputs a simdgroup keep
the four-output gate/up and down kernels' activations and outputs. On an Ultra's GPU the KDA step's two groups a head
with the norm after (`glm_kda_parts`, `glm_kda_norm`) keep `kda_rows`' bytes at 2 to 16 rows. The boundary's two-group
split runs in the same boundary entries, and the attention entry runs the prefetched score and value bodies with a
control that multiplies the prefetched block. The one-row router and indexer-gate logits (`glm_route_logits_one`, fp32
and bf16 out) also meet float64 at every gate, each row its own one-row launch, and give `tf_route_logits`' bits. The
core route select (`tf_route_select`, its picks by simd max and min and its groups' offsets by prefix sums) keeps main's
picks, weights, held groups, pick lists and counts at GLM's shape (every expert held, or either half) and Step-5's, over
ties, NaNs, signed zeros and -inf biases. `glm_mla_norms` (three roles, and four with the query norm) keeps main's
`glm_rms`, `glm_layer_norm` and `glm_scale` launches; the attention entry's scores kernel scales the queries by 1/16 as
it loads them, against main's `glm_scale` first. The boundary that combines a MoE block's picks (`tf_hc_expand_mix_moe`,
and its parts to 2 rows) keeps main's combine then expand, and a one-row MoE layer whose gate/up groups replay the
select keeps main's select then the one-row gathers (its picks held to the 16 experts given weights by -inf biases
elsewhere). A prompt chunk's routed experts and deep dense products in column groups (`glm_gather_glu_32`/`_64`,
`glm_gather_scatter_32`/`_64`, `glm_mm_grouped`) keep `core/affine_mm.metal`'s one-launch gathers and `tf_affine_mm` at
both gather heights, with a partial last column group in the dense entry. Gate 1 plants NaN and both infinities and
requires the predecessor's bytes, NaN payloads included; these
entries compare and keep sums rather than requalify them, so gate 4 does not apply. Each has a control, a planted source
fault red at `shapes`, and its launches are in `glm_launch_records.zig`.
GLM's Metal DFlash2 drafter also registers its ring-buffer block attention (`glm_draft_attend`, `glm_draft_attend_merge`), top-k selector (`glm_draft_topk`), candidate-subset gather head (`glm dflash2 head`, q4/q8 affine gather and row paths), same-buffer GPU accept (`glm_draft_accept`) and GPU follow (`glm_draft_follow`), with planted controls for ring overrun, masked-key leakage, stream-0 ring aliasing, candidate-score tie/drop faults, wrong accepted token, and oversized sliding window.
CUDA also checks LFM2.5-24B-A2B's kernels: the router's fp32 logits (`tf_lfm2m_route`) and its top-4 rule, Liquid's
3-tap short conv with its per-row state snapshots and the state commit (`liquid_conv.cuh`), each against the host's
replay of its fp32 and bf16 steps (three controls: ties to the higher expert, bx unrounded, every stream committing into
the first stream's slot). Their paged attention at head dim 64 runs over shuffled 512-key pages with several streams
a launch: the decode rows' chunks and merge (`tf_paged_attn_chunk_segs_64`, `tf_paged_attn_merge_segs_64`) and the
prompt rows (`pattn_kernel<64, 8, 4, 8>`), head by head within `attention_ref`'s float64 bound (two controls: the
decode reading its values from the neighbouring lane's dims, the prompt from the neighbouring 8 dims).
CUDA also checks the affine-3 experts' split decode pair, bit-equal to the pair kernel it replaces (two controls,
one dropping a last round of K groups short of the warps, one chaining the groups in reverse).
CUDA also checks Flash Next's NVFP4 experts on prompt tiles with the decode form's sums (SwiGLU gate-up and fp32
down, each bit-equal to the decode instance it replaces; the scaled-code prompt tile is the planted control).
CUDA also checks Flash Next's GPTQ int4 experts and head (`fn_int4.cu`, `zig/tests/cuda/contract_int4.zig`) at the
checkpoint's widths: gate/up with SwiGLU, down to fp32 and bf16, the head's dense rows and the two prompt forms
bit-equal to the plain ones, each output against float64 at the weights `qweight` and the fp16 scales store. A gate/up
output's allowance is its epilogue's own worst case (`int4_ref.zig`; the arithmetic is in
[int4 contract allowances](int4-contract-allowances.md)): the two fp32 sums through silu's slope and the up value,
then bf(g), bf(u), bf(silu) and the store, each at its own value's size, and the silu 0 that expf's fp32 overflow
leaves where float64 keeps a denormal-sized value. Gate 4's bf16 proof of that epilogue stops at 1 / (4.0393 u) =
63.4x, because the halves of a mirrored row cancel and a bf16 sum misses by want itself, so the registration states
60. The epilogue's scalar model (`tf_ctl_int4_swiglu` at fault 0) passes the same gates. Five controls: a group sum
rounded to bf16 before its scale (gate 4, the down), each group's sums rounded to bf16 (gate 4, the gate/up), a head
whose words are packed unshuffled (gate 3), and on the gate/up silu of the up sum times the gate sum (gate 3) and
gate, up and silu cut toward zero (gate 3).
A plan whose shared expert's slot is skipped must leave those rows untouched. The 21 launches' usage is in
`int4_records.zig`: nvcc 13.0's from each SM's cubin, the release fatbins' compiler, and nvcc 13.3's where it differs
(the `cuda_133` set).
CUDA also checks the bf16 experts (`experts_bf16.cu`, a checkpoint's own bf16 weights: Nemotron 3.5 Transcribe's routed
and shared experts): relu^2 up, fp32 down and bf16 down, in the decode and prompt forms, against float64 (two controls:
the fp32 down launched one 32-input group short, and a down summing in bf16). nvcc 13.2's prompt forms and 13.3's
decode forms on sm_120 and sm_121 take other registers than 13.0's and have their own records.
CUDA also checks the MXFP4 experts (`experts_mxfp4.cu`, E2M1 codes and E8M0 scales read as stored, each weight decoded
to bf16 in registers, then the bf16 experts' chain): SiTU's up (an expert's gate and up matrices, each sum rounded to
bf16, then ERNIE 5.5's SiTU at beta 4 and linear beta 25), fp32 down and bf16 down, in the decode and prompt forms,
against float64 on ERNIE 5.5's routed shapes (four controls: the fp32 down launched one 32-input group short, each
group's scale read from the next, the up's gate and up matrices swapped, and SiTU's up unclamped). The up's bound adds
SiTU's slopes times how far each sum's bf16 can move within the sum's error. Its records are nvcc 13.0's.
CUDA also checks GLM's NVFP4_NZ5 block 32 experts (`tf_nvfp4_nz5_*`), each bit-equal to the block 16 instance it
replaces on the same values: a planted +5 is a 4 there under its scale two e4m3 steps up (x1.25), and the E2M1
entry reading NVFP4_NZ5's codes, each +5 as -0, is the planted control. Gate 4's stress fill holds +5s among its 4s
and 6s, two on equal inputs mirrored by a -4 and a -6 (NVFP4_NZ5 has no -5), with the float64 reference reading
0b1000 as 5; the same E2M1 entry on that fill is a second control, red at gate 4.
CUDA also checks Nemotron's pocket (`nemotron_ops.cu`, the learned neurons the living-weights learner adds beside the
shared expert): relu^2 up into act rows and down added into the shared expert's slot, a block row a row and tiled, the
down to fp32 and bf16, against float64, the neurons past the count NaN so a read of one shows (two controls: the up's
relu by `fmaxf`, and the down launched one neuron short).

Metal also registers row products on entropy-coded weights (`core/entropy_weight_decode.metal`,
`metal_core_entropy.zig`; [the format](entropy-weight-decode.md)). `tf_ewd_mxfp4_rows` and `tf_ewd_fp8_rows` must equal
the fp32 order of Kimi K3's and DeepSeek V4.1's rows on the plain weights bit for bit, and `tf_ewd_mxfp4_unpack` and
`tf_ewd_fp8_unpack` must give back the checkpoint's bytes. Ten controls: lanes that all refill from one word, and signs
or FP8 mantissas taken from other codes (`shapes`); sums rounded to fp16 (`sums`); a write past the output (`repeat`).
No Mac has run them yet.

Metal also checks DeepSeek V4.1's CSA2 attention (`csa2_attn.metal`): decode rows (ring or linear windows) and prompt rows
(16-key tiles at absolute positions), fp32 and bf16 out, against float64's softmax over the window, the selected rows and
the sink with the inverse RoPE, and a row's bytes equal across chunk splits and between the two launches (four controls,
each one planted fault, and one on the row bytes). Its slot kernels (`*_segs`: the window key, the ratio-2 pool with
the inputs it keeps, the FP4 round trip, the key packing and the decode attention) run the rows of several slots in one
launch over a table of the slots' state, each bit-equal to its per-slot kernel launched a slot at a time at 1 to 4 slots
and 1 to 17 rows, NaN and infinities included; each but the prefetch attention has a control that reads or writes the
first slot's state for every row. The indexer's decode scores (`tf_dsv41_ix_scores_dec_segs`) and candidate blocks
(`tf_cand_segs`) do the same over each slot's keys, position and key count, bit-equal to the per-slot launches at
ratios 1 and 2, with and without a candidate mask, and a slot with no keys left alone; the top-512 runs unchanged over
score rows of one stride. Their controls score the first slot's keys and count the first slot's keys for every row.
The slot table entry `TfDsv41Seg` lives in one header (`segs.h`) the five sources start with; a kernel reads back its
size and field offsets against segs.zig's `Seg`. After the gates, every per-slot kernel these slot kernels share a body
with is checked byte-equal to the base's body, kept only in the tests (`dsv41_base`), on the same random and non-finite
inputs at one stream.

CUDA also checks the grouped EXL3 experts' `tf_exl3_plan_finish`: its bf16 and fp32 SwiGLU and its fp32 and bf16 down
epilogues bit-equal to main's kernel (kept in `contract_controls.cu`), and its SwiGLU-OAI (`act_mode` 2,
MiniMax-M3.1-Flash's) against float64 at its rounding points (two controls: the up without its + 1, alpha 1).
Its twin `tf_exl3_plan_finish_after` clamps silu's output instead, `min(silu(g), L) * clip(u, -L, L)` (Ling-3.1-flash's
order): its fp32 SwiGLU at limits 10 and 2 and without one, and its fp32 down, against float64 at Ling's widths. A
control runs `tf_exl3_plan_finish` against the after order at limit 2, where silu's term differs by up to L - silu(L)
(0.24; 4.5e-4 at limit 10).

CUDA also checks the grouped EXL3 experts (`tf_exl3_grouped_0`, `_1` and `_2`, one a codebook), which on sm_120 and
sm_121 load a warp's next k tile while the current one decodes: each bit-equal to main's loop (kept in
`contract_controls.cu`) at one, two and three k tiles a warp and at GLM-5.3-Flash's, MiMo-V2.6-Flash's and the Qwen3.5
EXL3 pack's widths (two controls: the next load reading tile i + 2, the last tile decoding the words before it).
Older SMs build main's loop, and their records are main's.

CUDA also checks MOSS-Image's glue (`moss_image.cu`: the norm, plain and modulated; q/k norm and rotary into packed
rows; situ; the gated add), each output within float64's range at its torch bf16 points (five controls, each dropping
one point), and `vision_kernel` at head dim 128 against `contract_attn.zig`'s float64 reference (`moss-contract`).

CUDA also checks Nemotron 3.5 Transcribe's audio encoder glue (`nemo_audio.cu`: log-mel frames, their per-feature
normalisation, q/k norm and rotary in both stacks' forms, the speaker head's taps, ReLU and predictions, and the fusion
of the two branches), each output within float64's range at its bf16 points, and its head-64 attention against
`contract_attn.zig`'s float64 reference (`audio-contract`; eight controls built from `nemo_audio.cuh` with one thing
dropped each).

CUDA also checks GLM-5.3-Flash's image tower on that attention: `vision_kernel` at head dim 64 against the same
float64 reference (`contract_vit_full.zig`, the MOSS-Image test's type at any head dim), and `glm_vis_qk`, which
norms and rotates q and k in place in the rows it reads, bit-equal to `glm_vis_qkv` at segments of one row (one
control: the rotation before a head's bf16 rounding).

CUDA also checks ERNIE 5.5's MultiMax (`ernie5_5/head.cu`, `tf_ernie55_multimax`), which rewrites the head's fp32
logits in place as x + t0 relu(r0 - x) + t1 relu(x - r1) + t2 relu(r2 - x)^2 + t3 relu(x - r3)^2, each step rounded
once in the vendor's order with nothing fused. Each output must be the host's replay of those fp32 steps
(`ernie5_5/multimax.zig`), at a decode row and a 16-row verify window over the 201,216-logit vocabulary and over a
TP=2 rank's half; gate 4 runs whole logits with whole ranges and power-of-two weights, where every step is exact
(`ernie5_5-head`; two controls: each term's multiply and add fused into an fma, and the last term's square dropped).

CUDA also checks ERNIE 5.5's DSA key lists (`ernie5_5/index.cu`, `tf_ernie55_window_merge`): each row's indexer
picks (`topk_rows`' out, `picked` of them held to [0, k] and ending at the first -1), then its sliding window's
min(seq, 128) positions up to seq - 1, then -1, as vLLM-ERNIE's `merge_swa_topk` lays them out for the sparse MLA,
with the count of entries a row. The lists must be the host's (`ernie5_5/window.zig`) to the byte, and every row's
entries, rows told a negative count or one past k included, are rows below seq that ascend to seq - 1 with its picks
below the window, from a decode row at the first position and deep in context, across seq = 128 and seq = k + 128,
to prompt chunks and the 1M context's last rows (`ernie5_5-index`; two controls: every row taking all k picks, and
the window's oldest position dropped).

CUDA also checks ERNIE 5.5's mHC pre side (`ernie5_5/mhc.cu`, `tf_ernie55_mhc_pre`): a row's 24 mixes of its 4 bf16
streams with fn's float32 rows (a thread's 64 terms in one fma chain, then the warps' butterflies), times ERNIE's mix
RMS 1 / (sqrt(mean) + eps); pre, post (2 sigmoid) and comb (each row's softmax plus hc_eps, then 20 rounds of
Sinkhorn's column and row sums); then the collapse sum_s pre_s x_s, its RMSNorm from the unrounded sums' squares, and
the norm's weight times the bf16 collapse, rounded to bf16 once. Each output is held to its float64 bound alone, as
GLM's float32-weight finish is: the normed rows, post and comb (`ernie5_5/mhc.zig`), from rows near unit RMS, offset
by 8 and below 1e-6, where the mix RMS's eps outweighs sqrt(mean); gate 4 runs pre at 1/2 on one stream, where every
fp32 sum is exact (`ernie5_5-mhc`; two controls: the plain mix RMS 1 / sqrt(mean + eps), and comb's softmax over a
column).

CUDA checks Ripple-65B's two-rank glue (`ricursive_tp2.cu`, `ricursive-tp2-contract`): the scaled embedding, the value
residual's lerp below and from one half, two ranks' fp32 partials added once in rank order, the query heads padded to 12
a key head and back, a drafter's tap rows, each bit for bit against a host rule; the output gate's fp32 sigmoid, the
clamped SwiGLU and the post-norm add into the fp32 residual, each inside float64's range at its rounding points. Eight
controls, each red at `shapes`: the embedding's product left unrounded, a lerp start-anchored past one half, the
sigmoid rounded to bf16, the up projection clamped above only, a / rms rounded to bf16, rank 1's partial rounded to
bf16, each head read from its neighbour, and taps rounded toward zero. Their launches are in `ricursive_tp2_records.zig`.

CUDA checks Ripple-65B's DFlash2 drafter glue (`ricursive_tp2_draft.cu`, `ricursive-tp2-draft-contract`; both Ripple
groups also run in `kernel-contract`): the tap ring's column gathers for either rank, the unscaled embedding into
fp32, fp32 values into bf16 and each 2,048-logit slice's 32 best (ties to the lower id, NaN read as -Inf), each by a
host rule; the norm (bf16 rows, and fp16 or bf16 over each block's drafts), the `__expf` SwiGLU, both 4-tap
convolutions, the query and key head norms with and without rotation, the ring writes of keys and values, and the
block attention with its chunk merge at a sliding and the full layer's reach, each inside float64's range at its
rounding points. Twelve controls, each red at `shapes` and kept beside the served kernel in the same image: rows read
from the ring's next row, the table read as fp16, values toward zero (fp32 to bf16 and the ring's values), lane ties
to the higher id, x / rms unrounded, silu(g) rounded to bf16, each convolution on the other branch's weights, heads
rotated the other way, ring keys read one row on, and the merge's running sum never rescaled. Their launches are in
`ricursive_tp2_draft_records.zig`.

CPU: Qwen3.5-2B's affine projection (4 bits, groups of 64, `cpu_kernels.zig`) at the widths the 2B calls it, one row
to a 128-row prompt chunk, registered once for each chain count of its projection classes (16; 32 for the delta rule's
a and b; 8 for the head), and its RMS norm over 2048-wide rows; each registration's runs take 1 to 8 threads in turn,
so gate 2's five runs are five thread counts (the 16-output a and b projections have two tiles, so all five of theirs
run on two). Eight controls: a projection zeroing a non-finite activation, writing its
activations, skipping the rows past its last block of eight, and summing each group in half; a norm taking a
non-finite input as zero, writing its output over its input, scaling by the next element's weight, and summing its
squares in bf16.

CUDA also checks the mla image (`mla.cu`, MLA over a 512-wide latent with 64 roped columns and 128-wide heads, on
GLM's chunk bodies): the head-wise gate, the rope (plain, and with YaRN's attention factor at 900,000 positions), the
128-wide absorb_q and expand_v, full GLM-5.3's 192-wide absorb_q (`tf_mla_absorb_q_192`, 21 and 22 heads), the
256-wide expand_v (`tf_mla_expand_v_256`), and the chunk tiles (`tf_mla_chunks_r16`, 576-wide q and keys over a linear
cache, through `tf_glm_merge`; the split form with `tf_mla_merge_part`; and through the sink merge,
`tf_mla_merge_sink`, which counts each head's fp32 sink once as a zero-value key, at four chunks of 32 heads, one of 64
and two of 32; and `tf_mla_chunks_r16_wp`, whose softmax weights stay fp32, held to a bound that `tf_mla_chunks_r16`
fails), each against float64 (thirteen controls, real launches each given one planted fault: the gate reading the
next head's column, the plain rope one position late, the YaRN rope without its factor, both absorb_q forms and both
expand_v forms reading the next head's weights, both r16 chunks the next head's queries, the split chunks reading a
rank's page z as chunk z, the per-rank merge one chunk short, and the sink merge with every sink left out). Its
body is Hy4-flash's (`tf_hy4_attend_merge`, which now instantiates it from `common/mla.cuh` in its own image), and
`tf-cuda-test mla-sink` checks the two give the same bytes at Hy4-flash's shapes.

CUDA also checks Ling-3.1-flash's own kernels (`tf-cuda-test ling-contract`): ling_glue's residual add, MoE combine (by
slot and by expert), row copy and expanded prompt MLA rows (`tf_ling_pattn`), and ling_act's SwiGLU in Ling's order at
both blocks with its 64-sums. The shared kernels the family calls (the mla image, the EXL3 finish-after, the
group-limited top-k) are checked with their own images.

CUDA also checks Qwen4's uniform and per-expert `utq.v1` kernels (`utq.cu` and `qwen4_hcn_rows.cuh`,
`contract_utq_*_cuda.zig`; `tf-cuda-test kernel-contract utq`): `utq_int8_gs64_bf16`
(decode, block-32, split-K and Tensor Core tile forms) against float64; trellis `utq_dense_dec_cb0_r4_b1`,
`utq_dense_rot1_cb0_r4_b1`, `utq_dense_rot2_cb0_r4_b1`, `utq_pre_bf16_cb0_r4`, `utq_deq_bf16_cb0_r4` +
`utq_bf16_gemm_scaled(_64)`, `utq_moe_gu_cb0_r4_b1` + `utq_splitk_reduce_swiglu_bf16` + `utq_moe_down_cb0_r4_b1`,
per-expert mixed-rate and mixed-codebook `K=2..5` `utq_dec_sk` (with `split_k=1..4` + `utq_splitk_reduce_f32`) and
`utq_pre_bf16`, `utq_bf16_pair_m1`, and `tf_qwen4_hcn_downinj_gs64_m1` / `tf_qwen4_hcn_upmix_gs64_m1` against float64
references (with FWHT-128 signs where rotated); `utq_route_ranked` bit-equal to `q4_route_ranked` and `utq_qwen4_mix`
bit-equal to `q4_mix_exl3`; and multi-row decode/verify row-invariance across M = 1..16 (and slabbed verify widths up to
M = 64) matching per-row M = 1 byte for byte. Every registration has a planted control with in-bounds inputs, red at
`shapes`. Their five-SM launch records live in `utq_cuda_records.zig`.

On SM120 and SM121 the suite requires six decode symbols. It compares each split plane of
`utq_mixed_lookup_64` with per-pair launches across eight rates and 8 to 128 routed slots.
`utq_mixed_grouped_64` must match the lookup result for both gathered and contiguous inputs.
The controls use the first expert's stride for every expert. For CB2 rates 8 through 12,
`utq_batch_b2_w4`, `utq_batch_b4_w4`, `utq_batch_b4_w8` and `utq_batch_b8_w8` must match
single-row decode byte for byte on eligible shapes from 2 to 16 rows. Each batch control
copies input row 1 over row 0. The eight-row router pair must match `utq_bf16_pair_m1`.
Five-SM nvcc 13.2 resource entries live in `utq_cuda_132.zig`.

CUDA UTQ prefill compares `utq_prefill_mixed_bf16` byte for byte with 64-row per-pair launches.
The schedule spans all 15 rate and codebook pairs, repeated rates at distinct word offsets, partial
and empty tiles, and both Qwen4 expert projection shapes. Its control reuses the first expert's words
for the last expert. Dense prefill compares bounded 32-row strips against full-width `utq_pre_bf16`,
including a 248320-column projection, an uneven tail, nonzero output offsets and untouched padding.
Its control shifts the output by one column. Both controls must fail the shapes gate.
