//! Metal kernel sources the engine compiles at run time, embedded in the executable.

const std = @import("std");

/// DeepSeek-V4.1's sources live beside their kernels: users say sources.dsv41.NAME.
pub const dsv41 = @import("deepseek_v41/sources.zig");
pub const ltx2 = @import("ltx2/sources.zig");

pub const hy4_flash_indexpool = @embedFile("hy4_flash/indexpool.metal");
pub const hy4_flash_index_recall = @embedFile("hy4_flash/index_recall.metal");
pub const hy4_flash_index_build = @embedFile("hy4_flash/index_build.metal");
pub const hy4_flash_attention_sink = @embedFile("hy4_flash/attention_sink.metal");
pub const hy4_flash_mla_project = @embedFile("hy4_flash/mla_project.metal");
pub const hy4_flash_mla_attention = @embedFile("hy4_flash/mla_attention.metal");
pub const hy4_flash_ihc = @embedFile("hy4_flash/ihc.metal");
pub const hy4_flash_rows = @embedFile("hy4_flash/rows.metal");
pub const hy4_flash_expert_tiles = @embedFile("hy4_flash/expert_tiles.metal");
pub const hy4_flash_mla_nax = @embedFile("hy4_flash/mla_nax.metal");
pub const hy4_flash_mla_lists_nax = @embedFile("hy4_flash/mla_lists_nax.metal");
pub const hy4_flash_index_scores_nax = @embedFile("hy4_flash/index_scores_nax.metal");
pub const hy4_flash_route_rows = @embedFile("hy4_flash/route_rows.metal");
pub const hy4_flash_engram = @embedFile("hy4_flash/engram.metal");
pub const hy4_flash_affine_experts = @embedFile("hy4_flash/affine_experts.metal");
pub const hy4_flash_tensor_dispatch = @embedFile("hy4_flash/tensor_dispatch.metal");
pub const hy4_flash_bf16 = @embedFile("core/bf16_matvec.metal") ++ "\n" ++ @embedFile("hy4_flash/bf16_ops.metal");
pub const hy4_flash_fitq2 = @embedFile("hy4_flash/fitq2_experts.metal") ++ "\n" ++ @embedFile("hy4_flash/fitq2_experts_gemm.metal");

/// Nemotron's generated kernels (tools/zig/gen_nemotron_kernels.py).
pub const nemotron = @import("nemotron/kernels.zig");
/// Nemotron's KV in pages of the core pool: twins of its seven K/V kernels, each library beside its original.
pub const nemotron_paged = @import("nemotron/paged.zig");
/// The 27B's KV in pages of the core pool: its attention sources with the K/V address through a stream's table.
pub const qwen27_qk_cache = @import("qwen27/qk_cache.zig");
pub const qwen27_paged = @import("qwen27/paged.zig");
/// The 27B's DSpine drafter: its code bridge and exact-sender greedy table (families/qwen27/dspine/kernels.zig).
pub const qwen27_dspine = @embedFile("qwen27/dspine.metal");

pub const qwen35 = @import("qwen3_5/kernels.zig");
pub const qwen35_head_pair = @embedFile("qwen3_5/head_pair.metal");
pub const qwen35_layout = @embedFile("qwen3_5/layout.metal");
pub const qwen35_fused = @embedFile("qwen3_5/fused.metal");
/// The core KV pool's page address (core/metal_kv_pages.zig checks its page size).
pub const kv_pages = @embedFile("core/kv_pages.h");
/// Qwen3.5-2B's KV in pages of the core pool: its layout kernels' helpers, the page address, the paged kernels.
pub const qwen35_paged = @embedFile("qwen3_5/layout.metal") ++ kv_pages ++ @embedFile("qwen3_5/paged.metal");
/// Shared split-K attention merge accumulation (core/split_k_merge.metal), inlined into gemma4 and qwen3_5.
const core_split_k_merge = @embedFile("core/split_k_merge.metal");
/// Gemma 4 dense decode glue around the core lane projections (families/gemma4/kernels.zig).
pub const gemma4_glue = inlined(@embedFile("gemma4/glue.metal"), "../core/split_k_merge.metal", core_split_k_merge);
/// Gemma 4 decode glue as the reg lane kernel's prologues and epilogue (families/gemma4/weights.zig).
pub const gemma4_fused = @embedFile("gemma4/fused.metal");
/// Gemma 4 prompt attention on the tensor units (families/gemma4/kernels.zig).
pub const gemma4_prompt_attention = "#define TF_PROMPT_ATTENTION gemma_prompt_attention\n#define TF_HEAD_MAJOR 1\n" ++ prompt_attention_nax ++ "\n" ++ @embedFile("gemma4/prompt_attention.metal");
/// The u32 copy kernels' macros (core/copy_u32.metal), ahead of the glue that instantiates them.
pub const core_copy_u32 = @embedFile("core/copy_u32.metal");
pub const lbf11_pack = @embedFile("core/lbf11_common.h") ++ @embedFile("core/lbf11_pack.metal");
pub const lbf11_gemv = @embedFile("core/lbf11_common.h") ++ @embedFile("core/lbf11_gemv.metal");
/// A stream's RMS from partial sums (core/stream_rinv.metal), before the HC glue that calls it.
pub const core_stream_rinv = @embedFile("core/stream_rinv.metal");
/// The prefill GEMM template and its one kernel macro, ahead of every family's gemm_nax instantiations.
const gemm_nax = @embedFile("prefill/gemm_nax.metal") ++ @embedFile("prefill/gemm_nax_kernel.metal");
/// Shared pointwise activations (core/activations.metal): bf16 SiLU, the tanh GELU's inner term.
const core_activations = @embedFile("core/activations.metal");
/// The image towers' shared glue: bf16 rounding, threadgroup sum and max, row softmax, LayerNorm, bias.
const vision_helpers = core_activations ++ @embedFile("prefill/vision_glue.metal");
/// gemm_nax and the image towers' shared glue.
const vision_glue = gemm_nax ++ vision_helpers;
const vision_head_glue = vision_glue ++ @embedFile("prefill/vision_heads.h");
/// Gemma 4's image tower: gemm_nax and its glue (families/gemma4/vision.zig).
pub const gemma4_vision = vision_head_glue ++ @embedFile("gemma4/vision.metal");

/// LFM2-MoE: embedding, norms, the short conv, attention, the route and the experts' glue.
pub const lfm2 = @embedFile("lfm2/lfm2.metal") ++ @embedFile("lfm2/lfm2_segments.metal");
/// LFM2's prompt attention on the tensor units (nax.h inlined at load, after lfm2.metal's text).
pub const lfm2_attn_nax = @embedFile("lfm2/lfm2_attn_nax.metal");
pub const nemotron_prompt_masked = @import("nemotron/prompt_masked.zig");

pub const lfm3 = @embedFile("lfm3/ops.metal");
pub const lfm3_attention = @embedFile("lfm3/attention.metal");
pub const lfm3_image_rows = @embedFile("lfm3/image_rows.metal");
pub const lfm3_vision = @embedFile("prefill/vision_glue.metal") ++ @embedFile("lfm3/vision.metal");
pub const lfm3_projection_dual = @embedFile("lfm3/projectiondual.metal");
pub const lfm3_projection = @embedFile("lfm3/projection.metal");

/// Our glue kernels around them: embedding, MLX's RMS arithmetic, argmax, layout moves.
pub const nemotron_glue = core_copy_u32 ++ inlined(@embedFile("nemotron/glue.metal"), "rms_row.metal", rms_row);
pub const core_row_projection = rowProjection(@embedFile("core/row_projection.metal"));
pub const core_row_projection_legacy = rowProjection(@embedFile("core/row_projection_legacy.metal"));
/// A row projection source with the helpers and the indexed kernel and instances it shares with the other put in.
fn rowProjection(comptime text: []const u8) []const u8 {
    const helpers = inlined(text, "row_projection_helpers.metal", @embedFile("core/row_projection_helpers.metal"));
    return inlined(helpers, "row_projection_tail.metal", @embedFile("core/row_projection_tail.metal"));
}
pub const core_gguf_row_projection = inlined(@embedFile("core/gguf_row_projection.metal"), "row_projection_helpers.metal", @embedFile("core/row_projection_helpers.metal"));
pub const core_binned_projection = @embedFile("core/binned_projection.metal");
pub const core_tile_qmm = @embedFile("core/tile_qmm.metal") ++ @embedFile("core/tile_qmv.metal") ++
    @embedFile("core/tile_qmv_rows.metal");
pub const core_exl3_projection = @embedFile("core/exl3_projection.metal");
pub const core_exl3_nax = @embedFile("core/exl3_nax.metal");
pub const core_exl3_nax_int8 = @embedFile("core/exl3_nax_int8.metal");
pub const core_exl3_dequant = @embedFile("core/exl3_dequant.metal");
/// Metal 4 tensor-unit dense prefill over the stored trellis, the opt-in TF_EXL3_PREFILL_TENSOROPS path.
pub const core_exl3_tensorops_dense = @embedFile("core/exl3_tensorops_dense.metal");
/// Ozaki-II int8 CRT helpers, exact int96/non-finite math, and unpack primitives.
pub const ozaki_int8 = @embedFile("core/exl3_ozaki_int8.metal");
/// S=8 Ozaki-II int8 CRT dense kernels and zero-sync per-row GPU fixup.
pub const ozaki_int8_s8 = @embedFile("core/exl3_ozaki_int8_s8.metal");
/// Ozaki-II dense int8 GEMM and constant-grid LUT unpack/encode.
pub const ozaki_dense = @embedFile("core/exl3_ozaki_dense.metal");
/// Exact int64/int96 small-row EXL3 mul1 kernels (pure Metal 3.2, rows = 1..N).
pub const ozaki_small = @embedFile("core/exl3_ozaki_small.metal") ++ @embedFile("core/exl3_ozaki_small_fixup.metal") ++ @embedFile("core/exl3_ozaki_small_batch.metal") ++ @embedFile("core/exl3_ozaki_small_pre.metal");
/// Ozaki-II MoE radix-2048 B2 planner, rotate/encode, zero-sync fixup, and fused epilogues.
pub const ozaki_moe = @embedFile("core/exl3_ozaki_moe.metal") ++ @embedFile("core/exl3_ozaki_moe_fuse.metal");
/// Ozaki-II MoE radix-2048 B2 NAX GEMM kernels (h5/h6, BM=32/16, standard + high-exponent).
pub const ozaki_moe_b2 = @embedFile("core/exl3_ozaki_moe_b2.metal");
/// Pure Metal 3.2 exact int64/int96 small-row and decode routed MoE (h5/h6 mul1).
pub const ozaki_moe_small = @embedFile("core/exl3_ozaki_moe_small.metal") ++ @embedFile("core/exl3_ozaki_moe_small_multi.metal") ++ @embedFile("core/exl3_ozaki_moe_epilogue.metal");
/// Metal 4 tensor-unit grouped MoE over disk-native expert descriptors, the same opt-in path.
pub const core_exl3_tensorops_moe = @embedFile("core/exl3_tensorops_moe.metal") ++ @embedFile("core/exl3_tensorops_moe_mhalf.metal");
/// The EXL3 projection with its 2-16 row bodies and the gate/up pair's SwiGLU (`core/exl3_rows.metal`).
pub const core_exl3_rows = core_exl3_projection ++ @embedFile("core/exl3_rows.metal");
pub const core_exl3_small_m = core_exl3_rows ++ @embedFile("core/exl3_small_m.metal");
/// Optional split-K walk library; never compiled by the default row or gate/up loader.
pub const core_exl3_walk = core_exl3_projection ++ @embedFile("core/exl3_row_walk.metal") ++ @embedFile("core/exl3_rows_walk.metal");
/// Shared NaN-quieting round-to-nearest-even FP32 -> BF16 bits helper (core/bf16_round.metal).
const core_bf16_round = @embedFile("core/bf16_round.metal");
/// Pure Metal 3.2 EXL3 fast dense, indirect-bucketed MoE (16-col W=8 and 128-col), SGMM, and fused MoE epilogues.
pub const core_exl3_fast = @embedFile("core/exl3_fast_common.metal") ++
    "\n" ++ @embedFile("core/exl3_fast_dense.metal") ++
    "\n" ++ @embedFile("core/exl3_fast_moe.metal") ++
    "\n" ++ @embedFile("core/exl3_fast_moe_multi.metal") ++
    "\n" ++ @embedFile("core/exl3_fast_moe_rows.metal") ++
    "\n" ++ @embedFile("core/exl3_fast_moe128.metal") ++
    "\n" ++ @embedFile("core/exl3_fast_sgmm.metal") ++
    "\n" ++ inlined(@embedFile("core/exl3_fast_epilogue.metal"), "bf16_round.metal", core_bf16_round);
/// Opt-in compensated TwoSum mul1 SWAR decode for one to eight rows, separate from default libraries.
pub const core_exl3_fast_decode = inlined(@embedFile("core/exl3_fast_decode.metal"), "bf16_round.metal", core_bf16_round);
/// Native EXL3 quantizer Metal kernels (FWHT, factored 65,536-state Viterbi, LDLQ update).
pub const exl3_quant = @import("exl3_quant/sources.zig");
pub const core_exlr8_projection = @embedFile("core/exlr8_codebooks.h") ++ @embedFile("core/exlr8_projection.metal");
pub const core_exlr8_dense = @embedFile("core/exlr8_codebooks.h") ++ @embedFile("core/exlr8_dense_v4.h") ++ @embedFile("core/exlr8_dense.metal");
pub const core_exlr8_prompt = @embedFile("core/exlr8_prompt.metal");
pub const core_exlr8_dense_prompt = @embedFile("core/exlr8_dense_prompt.metal");
pub const core_tfq5 = @embedFile("core/tfq5.metal");
pub const core_tfq5_moe = @embedFile("core/tfq5_moe.metal");
/// The TFQ5 MoE kernels grouped by expert, compiled after the per-pair kernels whose helpers they call.
pub const core_tfq5_moe_grouped = core_tfq5_moe ++ @embedFile("core/tfq5_moe_grouped.metal");
pub const core_pair = @embedFile("core/pair.metal");
/// The row-split seam's kernels (see `pair_rows.zig`): `pair.metal` above stays as it is for glm_dsa.
pub const core_pair_rows = @embedFile("core/pair_rows.metal");

/// GLM-5.3 (glm_moe_dsa): MLA with rope over a bf16 latent cache, the DSA indexer and its top-k, fp32 glue.
pub const glm_dsa_mla = @embedFile("glm_dsa/mla.metal");
pub const glm_dsa_index = @embedFile("glm_dsa/index.metal");
pub const glm_dsa_glue = @embedFile("glm_dsa/glue.metal");
pub const glm_dsa_moe_jobs = @embedFile("glm_dsa/moe_jobs.metal");
pub const core_grammar_mask = @embedFile("core/grammar_mask.metal");
pub const counter_probe = @embedFile("core/counter_probe.metal");

/// Routed experts with an expert's member rows two or four at a time (each row's sums unchanged).
pub const nemotron_experts = @embedFile("nemotron/rowdot.h") ++ "\n" ++ @embedFile("nemotron/experts.metal");

/// Tree windows: Mamba by parent, attention by logical key position, KV compaction, row gathers, draft top-k.
pub const nemotron_tree = @embedFile("nemotron/tree.metal");

/// A lone stream's GPU-side round: the verify's arguments, the accept, the confidence stop, a row gather.
pub const nemotron_round = @embedFile("nemotron/round.metal");

/// The MTP head's one-row kernels fused (bit-identical to the kernels they replace).
pub const nemotron_head = @embedFile("nemotron/head.metal");

/// Keyed draws over the whole vocabulary where tf_gpu_sample would keep only its 1,024 candidates.
pub const nemotron_sample = @embedFile("nemotron/nemotron_sample.metal");

/// Sliding Weights: learned changes and bounded steps on captured rows, with low-rank per-layer gradients.
pub const train = @embedFile("train/train.metal");
pub const train_mixers = @embedFile("train/train_mixers.metal");

/// The NAX helpers the prefill files include (`#include "../nax.h"`, inlined before compiling).
pub const nax = @embedFile("nax.h");

/// MLX's single-row RMS norm shared by ops/embed_norm.metal and glm_glue.metal (`#include`d, inlined at load).
pub const rms_row = @embedFile("rms_row.metal");

/// Flash Next 6-bit (group 32) prompt projections on the tensor units: dense and sorted-expert gather.
pub const flashnext_qmm6 = @embedFile("prefill/qmm6_nax.metal") ++ @embedFile("prefill/qmm6_nax_b.metal");
/// Flash Next's prompt products at any MLX width (WB and WG defined before it; nax.h inlined at load).
pub const flashnext_qmmw = @embedFile("prefill/qmmw_nax.metal");
/// Flash Next prompt glue: hyper-connection pieces, router rows, top-k, expert sort, gathers and scatters.
pub const flashnext_prompt = core_copy_u32 ++ core_stream_rinv ++ @embedFile("prefill/fn_prompt.metal");

/// The shared expert's Neural Engine share: the fp16 plane pack and the activated-column merge.
pub const flashnext_ane = @embedFile("prefill/fn_ane.metal");
/// Flash Next block selection in GPU-side rounds: per-row metadata from the arena and pooling at absolute blocks.
pub const flashnext_select = withRotaryScalar(@embedFile("prefill/fn_select.metal"));
/// Flash Next indexer pooling at an image stream's block positions (the standard frame on the shared sessions).
pub const flashnext_pool_pos = withRotaryScalar(@embedFile("prefill/fn_pool_pos.metal"));
/// Flash Next prompt rows' block scores and sparse attention on the tensor units.
pub const flashnext_attn = @embedFile("prefill/fn_attn.metal");
/// Flash Next's attention prep at three positions a row, for prompt rows up to an image prompt's last image.
pub const flashnext_mrope = withRotaryScalar(@embedFile("prefill/fn_mrope.metal"));
pub const flashnext_rotary_sweep = @embedFile("prefill/fn_rotary_sweep.metal");
pub const flashnext_rotary_scalar = @embedFile("prefill/fn_rotary_scalar.metal");
/// `text` with its fn_rotary_scalar.metal include line replaced by that file.
fn withRotaryScalar(comptime text: []const u8) []const u8 {
    return inlined(text, "fn_rotary_scalar.metal", flashnext_rotary_scalar);
}
/// `text` with its `#include "<name>"` line replaced by `part`: the runtime compiler has no include path.
fn inlined(comptime text: []const u8, comptime name: []const u8, comptime part: []const u8) []const u8 {
    @setEvalBranchQuota(1_000_000);
    const include = "#include \"" ++ name ++ "\"\n";
    const at = std.mem.indexOf(u8, text, include).?;
    return text[0..at] ++ part ++ text[at + include.len ..];
}
pub const flashnext_rotary_lookup = @embedFile("prefill/fn_rotary_lookup.metal");
pub const flashnext_rotary_prepare = @embedFile("prefill/fn_rotary_prepare.metal");

/// A source file of MLX-exact kernels: compiled as one library, its kernels found by name.
pub const File = struct { name: []const u8, text: []const u8 };
pub const elementwise = @embedFile("ops/elementwise.metal");
pub const embed_norm = inlined(@embedFile("ops/embed_norm.metal"), "../rms_row.metal", rms_row);

/// Prompt-chunk kernels (tools/zig/prefill_*.py), bit-identical to MLX 0.32.3's prefill kernels.
pub const prefill = [_]File{
    .{ .name = "attention_nax", .text = @embedFile("prefill/attention_nax.metal") },
    .{ .name = "conv", .text = @embedFile("prefill/conv.metal") },
    .{ .name = "gemm_nax", .text = @embedFile("prefill/gemm_nax.metal") },
    .{ .name = "gemv", .text = @embedFile("prefill/gemv.metal") },
    .{ .name = "glue", .text = @embedFile("prefill/glue.metal") },
    .{ .name = "qmm_nax", .text = @embedFile("prefill/qmm_nax.metal") },
    .{ .name = "scan", .text = @embedFile("prefill/scan.metal") },
    .{ .name = "sort", .text = @embedFile("prefill/sort.metal") },
    .{ .name = "embed_norm", .text = embed_norm },
    .{ .name = "elementwise", .text = elementwise },
    .{ .name = "route", .text = @embedFile("ops/route.metal") },
    .{ .name = "qmv", .text = @embedFile("ops/qmv.metal") },
    .{ .name = "gemv_ops", .text = @embedFile("ops/gemv.metal") },
};

/// Flash Next decode: the DeltaNet window step with every row's independent work at once.
pub const flashnext_gdn = @embedFile("decode/fn_gdn.metal");
/// Flash Next decode products one input row a simdgroup, for GPUs without tensor units (0.6.6's rows.py).
pub const flashnext_rows = @embedFile("decode/fn_rows.metal");
pub const flashnext_rows_hc = core_stream_rinv ++ @embedFile("decode/fn_rows_hc.metal");
/// Flash Next experts grouped by expert for wide decode windows, the recorded expert kernels' bits (gx.zig).
pub const flashnext_gx = @embedFile("decode/fn_gx.metal");
/// The opt-in grouped gate/up decoding an expert's weights once for two pairs (gx_mb2.zig).
pub const flashnext_gx_mb2 = @embedFile("decode/fn_gx_mb2.metal");

/// GLM-5.3-Flash's decode kernels from our Python family (tools/zig/gen_glm_kernels.py).
pub const glm = @import("glm/kernels.zig");
/// GLM-5.3-Flash's glue: MLX's arithmetic where the Python family calls MLX ops; selection, argmax, small steps.
pub const glm_glue = core_copy_u32 ++ inlined(@embedFile("glm/glue.metal"), "rms_row.metal", rms_row);
/// Fused MTP embedding+enorm+hnorm prep and fused 4-bit/64 greedy LM head+top1 kernels.
pub const glm_mtp_opt = @embedFile("glm/mtp_opt.metal");
/// GLM-5.3-Flash opt-in float32 activation kernels: linear, hyper-connections, KDA, MLA and draw.
pub const glm32_linear = @embedFile("glm/glm32_linear.metal");
pub const glm32_hc = @embedFile("glm/glm32_hc.metal");
pub const glm32_kda = @embedFile("glm/glm32_kda.metal");
pub const glm32_mla = @embedFile("glm/glm32_mla.metal");
pub const glm32_draw = @embedFile("glm/glm32_draw.metal");
/// Its products at the widths the generated kernels do not read, after core_row_projection (glm/wide.zig).
pub const glm_rows = @embedFile("glm/rows.metal");
pub const glm_gather = @embedFile("glm/gather.metal");
/// GLM-5.3-Flash's latent attention for rows that read every key: 64 heads as one matrix on the tensor units.
pub const glm_attn = @embedFile("glm/attn.metal");
/// A window's rows' dense-attention softmaxes in one launch, appended to ops/softmax.metal (tf_softmax_row).
pub const glm_softmax_rows = @embedFile("glm/softmax_rows.metal");
/// GLM-5.3-Flash's image tower: prefill GEMM projections and attention products, then the tower's own steps.
pub const glm_vision = vision_head_glue ++ @embedFile("glm/vision.metal");
/// The Qwen-VL image tower (core/qwen_vl): the prefill GEMM template's products, then its own steps.
pub const core_qwen_vision = vision_head_glue ++ @embedFile("core/qwen_vision.metal");
/// Qwen-Image-2.1: prefill attention template, then its transformer steps (projections: core_qwen_vision).
pub const qwen_image = @embedFile("prefill/attention_nax.metal") ++ vision_helpers ++ @embedFile("qwen_image/qwen_image.metal");
/// Idol's denoiser: the prefill GEMM template, then its own steps and head-64 attention.
pub const idol = @embedFile("prefill/gemm_nax.metal") ++ vision_helpers ++ @embedFile("idol/idol.metal") ++ @embedFile("idol/attention.metal");
/// MOSS-Image: prefill attention template, then transformer and encoder steps (gemms: core_qwen_vision).
pub const moss_image = @embedFile("prefill/attention_nax.metal") ++ vision_helpers ++ @embedFile("moss_image/moss_image.metal") ++ @embedFile("moss_image/encoder.metal");
/// Unlimited-OCR-2: its image encoder's and decoder's own steps (projections: core_qwen_vision).
pub const uocr = vision_helpers ++ @embedFile("uocr/vision.metal");
pub const uocr_decoder = vision_helpers ++ @embedFile("uocr/decoder.metal");
/// Qwen3-ASR's own steps (the binding embeds them as a metallib; the contract compiles this text).
pub const qwen3_asr = @embedFile("qwen3_asr/qwen3_asr.metal");
/// MOSS-Image's image decoder: its own float32 steps, without a template.
const core_flux2_vae = @embedFile("core/flux2_vae.metal");
pub const moss_image_decoder = @embedFile("moss_image/decoder.metal") ++ "\n" ++ core_flux2_vae;
/// Idol decoders' steps and attention (families/idol/decoder_kernels.zig); denoiser projections and norms.
pub const idol_decoder = @embedFile("idol/decoder.metal");
/// Idol's image encoder (FLUX.2's VAE encoder) in fp32.
pub const idol_vae = @embedFile("idol/vae.metal") ++ "\n" ++ core_flux2_vae;
/// Idol's DINOv3 ViT-H+/16 image encoder: the prefill GEMM template, then its own bf16 steps and attention.
pub const idol_dino = @embedFile("prefill/gemm_nax.metal") ++ vision_helpers ++ @embedFile("idol/dino.metal");
/// Idol's background remover (BiRefNet: Swin-L and its ASPP-deformable decoder) in fp32.
pub const idol_birefnet = @embedFile("idol/birefnet.metal");
/// A prompt chunk's KDA layer in three passes, appended to the generated kda_rows source (its helpers).
pub const glm_kda_prompt = @embedFile("glm/kda_prompt.metal");
/// A decode window's fused KDA step: kda_rows' arithmetic over independent row parts, also appended there.
const glm_kda_common = @embedFile("glm/kda_common.metal");
pub const glm_kda_window = glm_kda_common ++ "\n" ++ @embedFile("glm/kda_window.metal");
/// Two groups a head over value columns, then each head's norm: kda_rows' values on Ultra-class GPUs.
pub const glm_kda_parts = @embedFile("glm/kda_parts.metal");
/// Prompt expert gathers in column groups, appended to core/affine_mm.metal at 4 bits with groups of 64.
pub const glm_mm_groups = @embedFile("glm/mm_groups.metal");
/// The router's logits for a one-row window, appended to core/moe_route.metal at GLM's two shapes.
pub const glm_route_one = @embedFile("glm/route_one.metal");
/// GLM-5.3-Flash speed-up mode's exchange kernels (families/glm/ep.zig).
pub const glm_ep = @embedFile("glm/ep.metal");
/// A prompt chunk's sparse MLA attention on the tensor units (nax.h inlined at load).
pub const glm_sparse_nax = @embedFile("glm/sparse_nax.metal");
/// A prompt chunk's index scores on the tensor units (nax.h inlined at load).
pub const glm_index_nax = @embedFile("glm/index_nax.metal");
/// Decode rows' key lists on many threadgroups: a sampled floor marks candidates, a merge selects among them.
pub const glm_select = @embedFile("glm/select.metal");
/// A prompt chunk's MLA absorb on the tensor units (nax.h inlined at load).
pub const glm_absorb_nax = @embedFile("glm/absorb_nax.metal");
/// GLM-5.3-Flash Living Weights shared-expert SwiGLU pocket kernels (#1567), named over core/pocket.metal.
pub const glm_pocket = "#define TF_POCKET_IN tf_glm_pocket_in\n#define TF_POCKET_OUT tf_glm_pocket_out\n" ++
    @embedFile("core/pocket.metal");
/// A MoE layer's route in two launches (core/moe_route.zig): router logits, then the top-k and the expert groups.
pub const core_moe_route = @embedFile("core/moe_route.metal");
pub const core_tree_round = @embedFile("core/tree_round.metal");
pub const core_affine_mm = @embedFile("core/affine_mm.metal") ++ @embedFile("core/affine_mm_glu.metal");
pub const core_affine_nonfinite = @embedFile("core/affine_mm_nonfinite.h");
/// A hyper-connection block boundary in two launches (core/hc.zig).
pub const core_hc_boundary = @embedFile("core/hc_boundary.metal");
/// MLX's precise row softmax and its embedding and RMS kernels, as the replicas in ops/ write them.
pub const ops_softmax = @embedFile("ops/softmax.metal");
pub const ops_embed_norm = embed_norm;
/// The Flash Next checked-in kernels' embedded texts (flashnext_checked.py).
pub const flashnext_gen = @import("flashnext/sources_gen.zig");
/// Flash Next TFQ3 (2D-AffineCoset/half4) routed MoE decode and prefill kernels.
pub const flashnext_tfq3 = @import("flashnext_tfq3/sources.zig");
/// Nemotron's packed kernels prebuilt as one metallib, for a macOS whose runtime compiler refuses uint4b_format.
pub const packed_metallib = @import("nemotron_packed_metallib").bytes;
/// The core lane projection (tensor units): every window row's sums in one weight read, and its row order.
pub const core_lane_projection = @embedFile("core/lane_projection.metal");
pub const core_lane_order = @embedFile("core/lane_order.metal");
/// qk: M5 4-bit g64 products on the loaded lane layout, tf_lane_reg words (core/qk_projection.zig).
pub const core_qk = @embedFile("core/qk.metal");
/// Lane rows attending a shared context through an explicit mask (core/shared_attention.zig).
pub const core_shared_attention = @embedFile("core/shared_attention.metal");
/// Products over 128-column blocks, block-FP8 or bf16 weights: dense rows and expert pairs (core/block_rows.zig).
pub const core_block_rows = @embedFile("core/block_rows.metal");
/// A sigmoid + bias MoE route at any expert count: picks, groups and the ordered combine (core/moe_sigmoid.zig).
pub const core_moe_sigmoid = @embedFile("core/moe_sigmoid.metal");
/// Embedding widen, RMS norms and the sandwich add, q/k norms with RoPE into a cache (core/row_glue.zig).
pub const core_row_glue = @embedFile("core/row_glue.metal");
/// NVFP4 round trip of bf16 rows in place, 16 a group: Kolibri 1.1's K and V (core/nvfp4_round_metal.zig).
pub const core_nvfp4_round = @embedFile("core/nvfp4_round.metal");
/// Kolibri 1.1's selection: index scores, an exact row top-k, lists and masks (core/sparse_rows_metal.zig).
pub const core_sparse_rows = @embedFile("core/sparse_rows.metal");
/// Row products on entropy-coded MXFP4 and FP8 weights, and the bytes back (core/entropy_weight_metal.zig).
pub const core_entropy_weight_decode = @embedFile("core/entropy_weight_decode.metal");
/// The core DeltaNet kernels (core/deltanet_kernels.zig).
pub const core_deltanet = @embedFile("core/deltanet.metal") ++ "\n" ++ @embedFile("core/deltanet_slots.metal") ++ "\n" ++ @embedFile("core/deltanet_sums.metal");
/// SenseNova-Loop two-stream mHC routing, stream enter/leave collapse, and norm kernels.
pub const core_sensenova_mhc = @embedFile("core/sensenova_mhc.metal");
/// SenseNova-Loop BF16 row matvec and nax.h prefill GEMM kernels.
pub const qwen27_bf16_linear = @embedFile("qwen27/bf16_linear.metal");
/// Qwen3.6-35B-A3B (qwen3_5_moe) Living Weights pocket input (#1802), then core/pocket.metal's output.
pub const qwen3_5_moe_pocket = @embedFile("qwen3_5/moe_pocket.metal") ++
    "\n#define TF_POCKET_OUT tf_q35_moe_pocket_out\n" ++ pocketBody(@embedFile("core/pocket.metal"));

/// A pocket source after its stdlib prelude, for appending to a translation unit that already opened with it.
fn pocketBody(comptime text: []const u8) []const u8 {
    const prelude = "#include <metal_stdlib>\nusing namespace metal;\n";
    if (!std.mem.startsWith(u8, text, prelude)) @compileError("pocket source lacks the metal_stdlib prelude");
    return text[prelude.len..];
}

/// SenseNova-Loop AWQ W4A16 g128 lossless FP32-metadata M5 and M3 kernels.
pub const qwen27_awq_w4a16 = @embedFile("qwen27/awq_w4a16.metal") ++ "\n" ++ @embedFile("qwen27/awq_m5_fast.metal");
/// 4-bit projections on simdgroup-matrix tiles before the M5, plus their fused-input variants (core/simd_qmm.zig).
pub const core_simd_qmm = @embedFile("core/simd_qmm.metal") ++ "\n" ++ @embedFile("core/simd_qmm_fused.metal");
/// 2- to 8-bit projections on the same tiles, rows written at a stride (core/simd_qmm_bits.zig).
pub const core_simd_qmm_bits = @embedFile("core/simd_qmm_bits.metal");
/// Affine embedding gather macro (core/affine_embed.metal), before the glue that instantiates it.
pub const core_affine_embed = @embedFile("core/affine_embed.metal");
/// Step-5's glue at StepFun's rounding points: embed, norms, q/k rotation, gate, SwiGLU, residual adds.
pub const step5_glue = core_affine_embed ++ @embedFile("step5/glue.metal");
/// Shared threadgroup RMS norm reduction and row scaling with explicit rounding modes (core/rms_norm.metal).
const core_rms_norm = @embedFile("core/rms_norm.metal");
/// MiniMax-M3 glue at transformers' roundings: norms, rotation, SwiGLU-OAI, router, indexer and attention.
pub const minimax_m3_glue = core_affine_embed ++ @embedFile("core/bf16_argmax.metal") ++ inlined(@embedFile("minimax_m3/glue.metal"), "../core/rms_norm.metal", core_rms_norm);
/// MiniMax-M3's prompt attention on the tensor units over each row's kept index blocks.
pub const minimax_m3_attention_nax = "#define TF_PROMPT_ATTENTION mm_prompt_attention\n#define TF_BLOCK_BITMAP 1\n" ++ prompt_attention_nax;
/// MiniMax-M3 DSpark drafter: norms, q/k into context rings, block attention, Markov chain and taps.
pub const minimax_m3_dspark = inlined(@embedFile("minimax_m3/dspark.metal"), "../core/rms_norm.metal", core_rms_norm);
/// MiniMax-M3 decode experts, after core_row_projection: sums expert by expert, each weight read once.
pub const minimax_m3_experts = @embedFile("minimax_m3/experts.metal");
/// The DFlash2 drafters' shared RMS norm rows (core/df_norm.metal: macros), ahead of each drafter's file.
const df_norm = @embedFile("core/df_norm.metal");
const df_core = @embedFile("core/dflash2.metal");
/// incoai's DFlash2 drafter for MiniMax-M3: Qwen3 norms, full RoPE, the block convolution, top-k and the selector.
pub const minimax_m3_dflash2 = df_norm ++ @embedFile("minimax_m3/dflash2.metal") ++ "\n" ++ df_core;
/// MiniMax-M3's indexer block scores on the tensor units (a prompt chunk's).
pub const minimax_m3_index_nax = @embedFile("minimax_m3/index_nax.metal");
/// Flint's glue at the reference's rounding points: embed, norms, q/k rotation, SwiGLU, residual and MoE adds.
pub const flint_glue = @embedFile("flint/glue.metal");
/// Flint's attention on the tensor units: prompt tiles, decode partials and their merge, with sinks.
pub const flint_attention_nax = "#define TF_PROMPT_ATTENTION fl_prompt_attention\n#define TF_SINKS 1\n" ++ prompt_attention_nax;
/// Step-5's sparse indexer (summaries, scores, top-k) and its sliding, sparse and dense attention.
pub const step5_sparse = @embedFile("step5/sparse.metal");
/// Step-5's prompt attention on the tensor units (a KV group's 16 heads one operand; nax.h inlined at load).
pub const step5_attend_nax = @embedFile("step5/attend_nax.metal");
/// Step-5's image tower (perception encoder, downsampler convs, projector) on gemm_nax's tensor-unit GEMMs.
pub const step5_vision = vision_head_glue ++ @embedFile("step5/vision.metal");
/// Spark2.5 glue at PyTorch roundings: embed, fp32 residuals and norms, rope, head gate and exact GELU.
pub const spark25_glue = core_affine_embed ++ @embedFile("core/bf16_matvec.metal") ++ @embedFile("core/bf16_argmax.metal") ++ inlined(@embedFile("spark25/glue.metal"), "../core/rms_norm.metal", core_rms_norm);
/// Spark2.5's and Llama's prompt attention on the tensor units (gemma4's prompt kernel; nax.h inlined at load).
const prompt_attention_nax = @embedFile("core/prompt_attention_nax.metal");
/// Spark2.5's prompt attention (core/prompt_attention_nax.metal as sp_prompt_attention).
pub const spark25_attention_nax = "#define TF_PROMPT_ATTENTION sp_prompt_attention\n" ++ prompt_attention_nax;
/// Spark2.5's bf16 prompt projections on gemm_nax's tensor-unit GEMM (nax.h inlined at load).
pub const spark25_gemm = gemm_nax ++ @embedFile("spark25/gemm.metal");
/// Llama's glue at HF's rounding points: embed, a bf16 residual and its norm, rope with bf16 cos and sin, SiLU.
pub const llama_glue = core_activations ++ @embedFile("core/bf16_matvec.metal") ++ @embedFile("core/bf16_argmax.metal") ++ @embedFile("llama/glue.metal");
/// Llama prompt attention: core/prompt_attention_nax.metal as ll_prompt_attention (WINDOW and RING 0).
pub const llama_attention_nax = "#define TF_PROMPT_ATTENTION ll_prompt_attention\n" ++ prompt_attention_nax;
/// Llama's bf16 prompt projections on gemm_nax's tensor-unit GEMM (nax.h inlined at load).
pub const llama_gemm = gemm_nax ++ @embedFile("llama/gemm.metal");
/// Ripple's glue at the release's rounding points: embedding, four norms a layer, q/k norm, RoPE, gate, clamp.
pub const ricursive_glue = inlined(@embedFile("ricursive/glue.metal"), "../core/rms_norm.metal", core_rms_norm);
const core_fp4_e8m0 = @embedFile("core/fp4_e8m0.h");
/// The NVFP4 release's MLP row kernels and dequantization; its tensor-unit GEMM after gemm_nax.metal.
pub const ricursive_fp4 = inlined(@embedFile("ricursive/fp4.metal"), "../core/fp4_e8m0.h", core_fp4_e8m0);
pub const ricursive_fp4_gemm = gemm_nax ++ @embedFile("ricursive/fp4_gemm.metal");
/// Ripple prompt attention on tensor units: llama's windowed kernel with ring keys; nax.h inlined at load.
pub const ricursive_attention_nax = "#define TF_PROMPT_ATTENTION rc_prompt_attention\n#define TF_RUNTIME_WINDOW 1\n" ++ prompt_attention_nax;
/// Ripple's DFlash2 drafter (norms, head prep, K-tap block convolution, block attention, selector) and its taps.
pub const ricursive_dflash2 = df_norm ++ @embedFile("ricursive/dflash2.metal") ++ "\n" ++ df_core;
/// The kernel contract's planted controls: one kernel breaking each gate (zig/tests/contract/).
pub const core_contract_controls = @embedFile("core/contract_controls.metal");

/// Gemma-only rounded weights and fused lane arithmetic; shared sources retain the released bytes.
pub const gemma4_affine_mm = @embedFile("gemma4/affine_mm.metal");

/// ZONOS3's kernels (zonos3.metallib is built ahead of time); the kernel contract compiles them from this text.
pub const zonos3 = struct {
    pub const common = @embedFile("zonos3/z3_common.h");
    pub const backbone = @embedFile("zonos3/backbone.metal");
    pub const codec = @embedFile("zonos3/codec.metal");
    pub const encoder = @embedFile("zonos3/encoder.metal");
    pub const teacher = @embedFile("zonos3/teacher.metal");
};

/// Drama 3's kernels (drama3.metallib is built ahead of time); the kernel contract compiles them from this text.
pub const drama3 = struct {
    pub const common = @embedFile("drama3/d3_common.h");
    pub const dense = @embedFile("drama3/dense.metal");
    pub const gdn = @embedFile("drama3/gdn.metal");
    pub const attn = @embedFile("drama3/attn.metal");
    pub const moe = @embedFile("drama3/moe.metal");
    pub const nvfp4 = inlined(@embedFile("drama3/nvfp4.metal"), "../core/fp4_e8m0.h", core_fp4_e8m0);
    pub const guidance = @embedFile("drama3/guidance.metal");
    pub const sample = @embedFile("drama3/sample.metal");
    /// codec.metal with its core/copy_u32.metal include inlined, as the offline compiler reads it.
    pub const codec = blk: {
        const text = @embedFile("drama3/codec.metal");
        const include = "#include \"../core/copy_u32.metal\"\n";
        const at = std.mem.indexOf(u8, text, include).?;
        break :blk text[0..at] ++ core_copy_u32 ++ text[at + include.len ..];
    };
};

pub const core_weight_only_body = @embedFile("core/weight_only.h");
pub const core_weight_only = (@embedFile("core/weight_only.metal") ++ @embedFile("core/weight_only_fast_math.metal") ++ @embedFile("core/weight_only_fast.metal") ++ @embedFile("core/weight_only_argmax.metal") ++ @embedFile("core/weight_only_mlx4.metal"));
pub const core_weight_only_split = @embedFile("core/weight_only_split.metal");
pub const core_weight_only_wide_body = @embedFile("core/weight_only_wide.h");
pub const core_weight_only_wide = @embedFile("core/weight_only_wide.metal");
pub const core_hc_activation_body = @embedFile("core/hc_activation.h");
pub const core_hc_activation = @embedFile("core/hc_activation.metal");
pub const core_hc_pointwise = @embedFile("core/hc_pointwise.metal");

pub const lfm2_prompt_masked = @import("lfm2/prompt_masked.zig");

/// Qwen3 embeddings' projected-head RMS norm (128-wide Q and K, V unchanged).
pub const qwen3_heads = @embedFile("qwen3/heads.metal");
/// GLM-5.3-Flash's DFlash2 drafter attention: Q/K rotary + normalized GQA partials and their merge.
pub const glm_draft_attention = @embedFile("glm/draft_attention.metal");
/// GLM-5.3-Flash's DFlash2 drafter top-k: row-wise top 16 over vocabulary logits into packed candidates.
pub const glm_draft_topk = @embedFile("glm/draft_topk.metal");
/// GLM-5.3-Flash's DFlash2 inline chain accept: compares verified picks against drafted tokens on the GPU.
pub const glm_draft_accept = @embedFile("glm/draft_accept.metal");
/// GLM-5.3-Flash's DFlash2 inline follow: copies accepted tap rows into the drafter ring ahead of its block.
pub const glm_draft_follow = @embedFile("glm/draft_follow.metal");
/// GLM-5.3-Flash's TFQ3 (2D-AffineCoset/half4) decode and prefill kernels.
pub const glm_tfq3 = @import("glm_tfq3/sources.zig");

/// The shared source owner; family modules expose these texts through a named import.
pub const inkling2 = @import("inkling2_sources.zig");

/// Inkling 2 Mini's glue and sampling helpers, compiled by its model and kernel contract.
pub const inkling2_glue = @import("threadgroup_source.zig").normalize(@embedFile("inkling2/glue.metal"));
pub const inkling2_sample = inkling2.sample;
/// Inkling 2 Mini's runtime helpers, the exact source compiled by its model and kernel contract.
pub const inkling2_runtime = inkling2.runtime;
/// Inkling 2 Mini's TFQ3 (3/4/5-bit 2D-AffineCoset/half4) routed MoE kernels.
pub const inkling2_tfq3 = @import("inkling2/tfq3_sources.zig").tfq3;

/// Fused DFlash2 decode kernels: K-norm+RoPE+append, QKV prep, and dynamic-conv2+residual+RMSNorm.
pub const glm_dflash_opt = @embedFile("glm/dflash_opt.metal");
/// Qwen27 flat activation shares the production specialization with its contract.
pub const q27_mlp_xs = @embedFile("qwen27/mlp_xs.metal");

pub const gemma4_exlr8 = core_exlr8_dense ++ @embedFile("gemma4/exlr8.metal");
/// Mistral-Contrastive elementwise, normalization, 1D/2D/3D RoPE, unfold and pool kernels.
pub const mistral_contrastive_ops = core_activations ++ @embedFile("mistral_contrastive/ops.metal");
/// Mistral-Contrastive BF16 NAX GEMM (including patch_conv).
pub const mistral_contrastive_gemm = gemm_nax ++ @embedFile("mistral_contrastive/gemm.metal");
/// Mistral-Contrastive causal (text) and bidirectional (vision/temporal) NAX self-attention.
pub const mistral_contrastive_attn = @embedFile("mistral_contrastive/attn_nax.metal");
const dory_src = @import("dory/sources.zig");
/// Dory 1.0 nGPT glue, decode SDPA, EXL3 embed, and bf16 matvecs (precise math).
pub const dory_glue = @embedFile("core/bf16_matvec.metal") ++ dory_src.glue;
/// Dory 1.0 prompt attention on tensor units (nax.h inlined at load).
pub const dory_attention_nax = "#define TF_PROMPT_ATTENTION dory_prompt_attention\n" ++ prompt_attention_nax;
/// Dory 1.0 GQA-packed PT=bfloat prompt attention on M5 tensor units (nax.h inlined at load).
pub const dory_attention_gqa_nax = "#define TF_PROMPT_ATTENTION dory_prompt_attention\n" ++ dory_src.prompt_attention_nax;
/// Dory 1.0 compact <= 8 KB TG-memory Metal 3 prompt attention for pre-M5 Apple GPUs.
pub const dory_prompt_attention_pre_m5 = dory_src.prompt_attention_pre_m5;
/// Dory 1.0 dense EXL3-K4 (mcg) Metal 4 NAX projections and fused qkvg/gu rotations (nax.h prepended at load).
pub const dory_exl3_nax = dory_src.exl3_nax;
/// Dory 1.0 fused Block-FP8 NAX LM head with logit_eff scaling and argmax (nax.h prepended at load).
pub const dory_fp8_head_nax = dory_src.fp8_head_nax;
/// Pipeline lookup metadata, not shader source.
pub const dory_fp8_head_nax41 = @import("dory/fp8_head_nax41_metadata.zig").pipelines;
/// Dory 1.0 dense EXL3 (K=3/4/5 + generic) Metal 3 simdgroup_matrix projections for pre-M5 Apple GPUs.
pub const dory_exl3_pre_m5 = dory_src.exl3_pre_m5;
/// Dory 1.0 128x128 OCP E4M3FN Block-FP8 LM head Metal 3 simdgroup_matrix kernels for pre-M5 Apple GPUs.
pub const dory_fp8_pre_m5 = dory_src.fp8_pre_m5;

pub const core_w4a8_nax = @embedFile("core/w4a8_nax.metal");
/// Opt-in readout_only weight-space probe (WSP) Metal kernels (core/wsp_metal.zig).
pub const core_wsp_readout = @embedFile("core/wsp_readout.metal");

pub const core_fitq_dequant = @embedFile("core/fitq_dequant.metal");
pub const core_fitq_rot_gemv = core_fitq_dequant ++ @embedFile("core/fitq_rot_gemv.metal");
pub const core_fitq2_kernels = @embedFile("core/fitq2_kernels.metal");
pub const core_fitq2_decode = @embedFile("core/fitq2_decode.h");
pub const core_fitq2_gemv = core_fitq2_decode ++ @embedFile("core/fitq2_gemv.metal");
pub const core_fitq2_moe_gemv = core_fitq2_decode ++ @embedFile("core/fitq2_moe_gemv.metal");
pub const core_fitq2_exact_math = @embedFile("core/fitq2_exact_math.h");
pub const core_fitq2_exact_nax = core_fitq2_decode ++ core_fitq2_exact_math ++ @embedFile("core/fitq2_exact_nax.metal");
pub const core_fitq2_exact_nax_moe = core_fitq2_decode ++ core_fitq2_exact_math ++ @embedFile("core/fitq2_exact_nax_moe.metal");
pub const core_utq_tile = @embedFile("utq/utq_tile.h");
pub const core_utq_proj = core_utq_tile ++ @embedFile("utq/utq_proj.metal");
pub const core_utq_moe = core_utq_tile ++ @embedFile("utq/utq_moe.metal");
pub const core_utq_aux = core_utq_tile ++ @embedFile("utq/utq_aux.metal");
pub const core_utq_fused = core_utq_tile ++ @embedFile("utq/utq_seam.h") ++ core_weight_only_body ++ core_hc_activation_body ++ @embedFile("utq/utq_fused.metal");

const mg_common_hdr = blk: {
    const raw = @embedFile("muse_glimmer/mg_common.h");
    const pragma = "#pragma once\n";
    break :blk if (std.mem.indexOf(u8, raw, pragma)) |at| raw[0..at] ++ raw[at + pragma.len ..] else raw;
};
pub const muse_glimmer_exl3_fuse = inlined(@embedFile("muse_glimmer/mg_exl3_fuse.metal"), "mg_common.h", mg_common_hdr);
pub const muse_glimmer_ops = inlined(@embedFile("muse_glimmer/mg_ops.metal"), "mg_common.h", mg_common_hdr);
pub const muse_glimmer_dflash2 = inlined(@embedFile("muse_glimmer/mg_dflash2.metal"), "mg_common.h", mg_common_hdr);
pub const muse_glimmer_dflash2_q8 = inlined(@embedFile("muse_glimmer/mg_dflash2_q8.metal"), "mg_common.h", mg_common_hdr);
pub const muse_glimmer_tree = inlined(@embedFile("muse_glimmer/mg_tree.metal"), "mg_common.h", mg_common_hdr);
pub const muse_glimmer_attn_gqa16 = inlined(@embedFile("muse_glimmer/mg_attn_gqa16.metal"), "mg_common.h", mg_common_hdr);
pub const muse_glimmer_tree_attn_nax = inlined(@embedFile("muse_glimmer/mg_tree_attn_nax.metal"), "mg_common.h", mg_common_hdr);
pub const muse_glimmer_tree_sample = inlined(@embedFile("muse_glimmer/mg_tree_sample.metal"), "mg_common.h", mg_common_hdr);
pub const muse_glimmer_attn = inlined(@embedFile("muse_glimmer/mg_attn.metal"), "mg_common.h", mg_common_hdr);
pub const core_sioq_hi6_lut64 = @embedFile("core/sioq_hi6_lut64.metal");
