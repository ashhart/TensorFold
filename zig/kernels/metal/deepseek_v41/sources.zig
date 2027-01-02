//! DeepSeek-V4.1's Metal kernel sources, embedded in the executable (families/deepseek_v41/metal).

/// The slot table entry (segs.h) every slot kernel's source starts with.
pub const segs_h = @embedFile("segs.h");

/// DeepSeek V4.1's release FP8 dense prompt rows, decoded exactly into fp32 MMA groups.
pub const fp8_mma = @embedFile("fp8_mma.metal");
/// DeepSeek V4.1 release FP8 dense projections: 32x32 blocks and split-invariant row sums.
pub const fp8_rows = @embedFile("fp8_rows.metal");
/// DeepSeek V4.1 release FP8 dense projections of 2-16 rows on simdgroup MMA, bit-equal to fp8_rows.
pub const fp8_tile = @embedFile("fp8_tile.metal");
/// DeepSeek V4.1 CSA2 attention: window, selected compressed rows and the sink over one shared latent row.
pub const csa2_attn = segs_h ++ @embedFile("csa2_attn.metal");
/// DeepSeek V4.1 CSA2 attention with 1-SG sliding-window and 2-SG short-context decode specialisations.
pub const csa2_attn_dec = csa2_attn ++ @embedFile("csa2_attn_dec.metal");
/// DeepSeek V4.1 CSA2 sparse attention on pure Metal 3.2 simdgroup_matrix (M1-M5, single-pass and Split-K).
pub const csa2_sgmm = segs_h ++ @embedFile("csa2_sgmm.metal");
/// DeepSeek V4.1 opt-in Metal 4 NAX CSA2 prompt attention.
pub const csa2_nax = segs_h ++ @embedFile("csa2_attn_nax.metal");
/// DeepSeek V4.1 DSpark bidirectional block attention sharing KV loads across block rows.
pub const dspark_attn = @embedFile("dspark_attn.metal");
/// DeepSeek V4.1's copy of Kimi's expert plan, chains and combine: the E8M0 scale over its full range.
pub const experts_kimi =
    "#include <metal_stdlib>\nusing namespace metal;\n" ++
    "#define TF_MXFP4_E8M0_FULL 1\n" ++
    "#define TF_MXFP4_ROUTE_PLAN tf_dsv41_route_plan\n" ++
    "#define TF_MXFP4_XP_COMBINE tf_dsv41_xp_combine\n" ++
    "#define TF_MXFP4_XP_COMBINE_NAME \"tf_dsv41_xp_combine\"\n" ++
    "#define TF_MXFP4_XP_COMBINE_F32_NAME \"tf_dsv41_xp_combine_f32\"\n" ++
    @embedFile("../core/fp4_e8m0.h") ++ "\n" ++
    @embedFile("../core/mxfp4_experts.h");
/// DeepSeek V4.1's routed-expert gate/up (clamped SwiGLU, the reference's activation rounding) over the copy.
pub const experts = @embedFile("experts.metal");
/// DeepSeek V4.1's routed experts over EXL3 trellises: the slots' dots and the gate/up epilogue (after core EXL3).
pub const experts_exl3 = @embedFile("experts_exl3.metal");
/// DeepSeek V4.1's opt-in register-lean EXL3 slots (TF_DSV41_EXL3_REGLEAN), appended after experts_exl3.
pub const experts_exl3_lean = @embedFile("experts_exl3_lean.metal");
/// DeepSeek V4.1's opt-in bit-exact dense EXL3 sums on M5 tensor units (TF_DSV41_EXL3_EXACT), after core exl3_nax.
pub const exl3_exact_units = @embedFile("exl3_exact_units.metal");
/// The same switch's column norms and its fallback on the walk's own adds, appended after core's walk source.
pub const exl3_exact_walk = @embedFile("exl3_exact_walk.metal");
/// TF_DSV41_EXL3_ROUND's kernels: rounded-once dense sums after exl3_exact_units, the wide rows after core's walk.
pub const exl3_round_units = @embedFile("exl3_round_units.metal");
pub const exl3_round_wide = @embedFile("exl3_round_wide.metal");
pub const exl3_round_row = @embedFile("exl3_round_row.metal");
pub const xmma = @embedFile("experts_mma.metal");
/// DeepSeek V4.1's prompt experts on M5 tensor units, appended to xmma: exact groups there, the rest by decode fmas.
pub const xunits = @embedFile("experts_units.metal");
/// DeepSeek V4.1 native MXFP4 grouped MoE prefill on M5+ Metal 4 NAX (MT=128, 0-ULP bfloat16, indirect).
pub const xnax = @embedFile("experts_mxfp4_nax.metal");
/// DeepSeek V4.1 native MXFP4 unified decode on M5+ Metal 4 (r=1 lean GEMV + r>=2 NAX 8x32x32).
pub const xdec = @embedFile("experts_mxfp4_dec.metal");
/// DeepSeek V4.1 native 1-row FP8 decode GEMV on M5+ Metal 4 (fast1, the fp8_rows pair-tree).
pub const fp8_nax_dec = @embedFile("fp8_nax_dec.metal");
/// DeepSeek V4.1 M5+ dense FP8 NAX32 wq_b of the DSpark drafter (1..16 rows), a library apart from fast1.
pub const fp8_dec_turbo = @embedFile("fp8_dec_turbo.metal");
/// DeepSeek V4.1 M5+ lossless decode turbo: hcmix_part, LBF11 head, prenorm, combpost.
pub const decode_turbo = @embedFile("decode_turbo.metal");
/// DeepSeek V4.1 M5+ fused decode kernels (postnorm, combpost+prenorm, hcpre+norm, normq+kv, argmax, DSpark wq_b).
pub const decode_fused = segs_h ++ @embedFile("decode_fused.metal");
/// DeepSeek V4.1 M5+ lossless fused prefill kernels (prenorm+actq, post+prenorm+actq, joinpost).
pub const prefill_fused = @embedFile("prefill_fused.metal");
/// DeepSeek-V4.1 sparse-attention indexer top-512 over fp32 score rows.
pub const topk512 = @embedFile("topk512.metal");
/// The same top-512 of long rows, appended to topk512: chunk bounds, then the keys at or above the 512th bound.
pub const topk512_bounded = topk512 ++ @embedFile("topk512_bounded.metal");
pub const glue = @embedFile("glue.metal");
/// DeepSeek V4.1 decode launches that split or fuse the phase-1 glue at the same bits (deepseek_v41/fused.metal).
pub const fused = segs_h ++ @embedFile("fused.metal");
/// DeepSeek V4.1 decode kernels that fold a dependent glue launch into its neighbour (deepseek_v41/fold.metal).
pub const fold = @embedFile("fold.metal");
pub const compress = segs_h ++ @embedFile("compress.metal");
/// DeepSeek-V4.1 router, indexer, compressor and head matvecs: lane chains over K, one butterfly, any row count.
pub const mv = @embedFile("mv.metal");
/// DeepSeek-V4.1 prompt matvecs on simdgroup MMA: bit-identical to mv.metal.
pub const mv_mma = @embedFile("mv_mma.metal");
/// DeepSeek-V4.1 vectorized multi-row router gate (4 warps/TG, ushort4 loads, zero TG mem, bf16 & f16 weights).
pub const gate_fast = @embedFile("gate_fast.metal");
/// DeepSeek-V4.1 candidate blocks: block maxima, the newest block pinned, an exact top-2048 as a byte mask.
pub const cand = segs_h ++ @embedFile("cand.metal");
/// DeepSeek V4.1's indexer scores: FP4 query and key dots in one stated order, causal and block masks.
pub const index = segs_h ++ @embedFile("index.metal") ++ "\n" ++ @embedFile("index_nax.metal");
/// The INT8 prompt indexer, its own library beside the index helpers: the stated order, on integer group dots.
pub const index_i8 = segs_h ++ @embedFile("index.metal") ++ "\n" ++ @embedFile("index_i8.metal");
/// DeepSeek V4.1 Engram: FP8 row dequantisation, F16 wkv, the gate and the residual add.
pub const engram = @embedFile("engram.metal");
/// DeepSeek-V4.1's MoE route: the top-k of sqrt(softplus(logit)) + bias, per row (deepseek_v41/route.metal).
pub const route = @embedFile("route.metal");
/// DeepSeek-V4.1's hyper-connection boundary (deepseek_v41/hc.metal): the mixes, the collapse, the expand.
pub const hc = @embedFile("hc.metal");
/// DeepSeek-V4.1's phase-1 glue (deepseek_v41/glue_tmp.metal): the reference bits of the registered glue kernels.
pub const glue_tmp = @embedFile("glue_tmp.metal");
/// DeepSeek-V4.1 drafts behind a verify window: its greedy picks, the drafts they accept, the drafter's staging.
pub const early = @embedFile("early.metal");
/// DeepSeek-V4.1 behind-the-verify filtered picks (top_k/top_p/min_p) and multi-slot acceptance.
pub const early_filtered = @embedFile("early_filtered.metal");
/// DeepSeek-V4.1's DSpark GPU Markov chain: shared-w2 multi-ask full-vocab and top-K single-TG resident chain.
pub const markov = @embedFile("markov.metal") ++ "\n" ++ @embedFile("markov_topk.metal");
/// DeepSeek-V4.1's keyed draws on the GPU (the host sampler's keys and Gumbel noise), prepended to early and markov.
pub const keyed = @embedFile("keyed.metal");
/// DeepSeek V4.1's vision tower: epilogues, RoPE, attention, SwiGLU, the aligner's unshuffle and the stream merge.
pub const vision = @embedFile("vision.metal");
/// DeepSeek V4.1 Living Weights shared-expert SwiGLU pocket kernels (#1569), named over core/pocket.metal.
pub const pocket = "#define TF_POCKET_IN tf_dsv41_pocket_in\n#define TF_POCKET_OUT tf_dsv41_pocket_out\n" ++
    @embedFile("../core/pocket.metal");
pub const oqh = @embedFile("oqh.metal") ++ "\n" ++ @embedFile("oqh_dense16.metal");

/// DeepSeek V4.1 native Metal 4 TFQ routed MoE kernels (decode and NAX grouped prefill).
pub const tfq6 = @embedFile("tfq6_common.metal") ++ "\n" ++
    @embedFile("tfq6_dec_1sg.metal") ++ "\n" ++
    @embedFile("tfq6_dec_merged.metal") ++ "\n" ++
    @embedFile("tfq6_dec_split.metal") ++ "\n" ++
    @embedFile("tfq6_pf_nax.metal");
