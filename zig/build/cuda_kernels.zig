//! CUDA image names and qualification flags.
const std = @import("std");

/// Each .cu in zig/kernels/cuda (`src`, else `name`) with the flags its Python extension passes in `extra_cuda_cflags`.
pub const Kernel = struct {
    name: []const u8,
    flags: []const []const u8,
    src: ?[]const u8 = null,
    arch_specific: bool = false,
    /// Lowest SM number that automatically takes sm_<n>a when arch_specific is true.
    arch_specific_min_sm: u32 = 120,
    min_sm: u32 = 0,
    max_sm: u32 = 0,
    /// has a TF_NATIVE_FP_DECODE path (common/fp_pairs.cuh), built by -Dnative-fp-decode
    native_fp: bool = false,
};

/// One `-Dsm` entry: the SM number and any suffix given with it ("120", "121a").
pub const Target = struct {
    number: u32,
    suffix: []const u8,

    pub fn parse(raw: []const u8) Target {
        var digits: usize = 0;
        while (digits < raw.len and std.ascii.isDigit(raw[digits])) : (digits += 1) {}
        return .{
            .number = std.fmt.parseInt(u32, raw[0..digits], 10) catch @panic("Invalid CUDA SM target"),
            .suffix = raw[digits..],
        };
    }
};

/// One SASS profile: an SM number, plain or arch-specific (`sm_<n>a`).
pub const Profile = struct { number: u32, arch_specific: bool };

/// Profile `k`'s image holds for `sm` (`sm_<n>a` from `arch_specific_min_sm`), or null outside [min_sm, max_sm].
pub fn profile(k: Kernel, sm: Target) ?Profile {
    if (sm.number < k.min_sm or (k.max_sm != 0 and sm.number > k.max_sm)) return null;
    const added = k.arch_specific and sm.number >= k.arch_specific_min_sm and sm.suffix.len == 0;
    return .{ .number = sm.number, .arch_specific = added or std.mem.eql(u8, sm.suffix, "a") };
}

/// `k` as -Dnative-fp-decode builds it: a native_fp unit takes TF_NATIVE_FP_DECODE and sm_<n>a from sm_120 on.
pub fn nativeFp(gpa: std.mem.Allocator, k: Kernel, on: bool) Kernel {
    if (!on or !k.native_fp) return k;
    var out = k;
    out.arch_specific = true;
    out.flags = std.mem.concat(gpa, []const u8, &.{ k.flags, &.{"-DTF_NATIVE_FP_DECODE"} }) catch @panic("OOM");
    return out;
}

/// Whether `sms` leaves at least one of `ks` a real image: every target outside every kernel's SM range embeds nothing.
pub fn anyImage(ks: []const Kernel, sms: []const u8) bool {
    var it = std.mem.tokenizeScalar(u8, sms, ',');
    while (it.next()) |sm| {
        const target = Target.parse(sm);
        for (ks) |k| {
            if (profile(k, target) != null) return true;
        }
    }
    return false;
}

/// Comma-separated SASS profiles `k` emits for `sms` (e.g. `"80,86,110a,120a,121a"` or `"110a"`), or null if none.
pub fn requiredProfiles(a: std.mem.Allocator, k: Kernel, sms: []const u8) !?[]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var it = std.mem.tokenizeScalar(u8, sms, ',');
    while (it.next()) |sm| {
        const p = profile(k, Target.parse(sm)) orelse continue;
        if (out.items.len > 0) try out.append(a, ',');
        try out.print(a, "{d}{s}", .{ p.number, if (p.arch_specific) "a" else "" });
    }
    if (out.items.len == 0) return null;
    return try out.toOwnedSlice(a);
}

/// The torch-op replacements' qualification flags (runs/006): no contraction, no flush to zero.
const torch_ops = &[_][]const u8{ "-O3", "--fmad=false", "--ftz=false" };

/// IEEE division and square root, no contraction or flush: host glue references match bit for bit.
const glue = &[_][]const u8{ "-O3", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true" };

pub const kernels = [_]Kernel{
    .{ .name = "q4wide_fp8", .flags = &.{"-O3"}, .min_sm = 80 },
    .{ .name = "q4wide_dense", .flags = glue, .min_sm = 80 },
    .{ .name = "qwen4_prompt_state", .flags = glue, .min_sm = 80 },
    .{ .name = "qwen4_projection", .flags = glue },
    .{ .name = "qwen4_gdn", .flags = glue },
    .{ .name = "qwen4_hc", .flags = glue },
    .{ .name = "qwen4_ple", .flags = glue },
    .{ .name = "qwen4_dflash2", .flags = glue, .min_sm = 80 }, // ours: Qwen4's DFlash2 draft conv, RoPE and head-major gather
    .{ .name = "attn_train", .flags = &.{"-O3"} },
    .{ .name = "qwen27_train", .flags = &.{"-O3"}, .min_sm = 80 },
    .{ .name = "gdn_train", .flags = &.{ "-O3", "--fmad=false" } },
    .{ .name = "train_q4", .flags = &.{"-O3"}, .min_sm = 80 },
    .{ .name = "train_attn", .flags = &.{"-O3"} },
    .{ .name = "flashnext_train", .flags = &.{"-O3"} },
    .{ .name = "flashnext_gdn", .flags = &.{ "-O3", "--fmad=false" } }, // qwen4_exp/cuda/gdn.cu chain, one row
    .{ .name = "flashnext_gdn_qwen4", .flags = &.{ "-O3", "--fmad=false", "-DFLASHNEXT_NV=32" }, .src = "flashnext_gdn" }, // the same chain at Qwen4-35B-A3B's 32 value heads
    .{ .name = "flashnext_batch", .flags = &.{ "-O3", "--fmad=false" } }, // ours: Flash Next's batched prompt pass glue
    .{ .name = "flashnext_batch_qwen4", .flags = &.{ "-O3", "--fmad=false", "-DFLASHNEXT_NV=32" }, .src = "flashnext_batch" }, // the same pass at 32 value heads
    // Volta sm_70 TP=4 quarter-head DeltaNet batch fatbins (125B: NV=12, 35B: NV=8).
    .{ .name = "flashnext_batch_h4", .flags = &.{ "-O3", "--fmad=false", "-DFLASHNEXT_NK=4", "-DFLASHNEXT_NV=12" }, .src = "flashnext_batch", .min_sm = 70, .max_sm = 70 },
    .{ .name = "flashnext_batch_qwen4_h4", .flags = &.{ "-O3", "--fmad=false", "-DFLASHNEXT_NK=4", "-DFLASHNEXT_NV=8" }, .src = "flashnext_batch", .min_sm = 70, .max_sm = 70 },
    .{ .name = "flashnext_mtp", .flags = &.{"-O3"} }, // ours: Flash Next's MTP drafts, a row's best score and log-sum-exp
    .{ .name = "qmm", .flags = &.{"-O3"}, .min_sm = 80 }, // cuda/kernels/qmm.py lane matmul, groups of 32
    .{ .name = "experts_rows", .flags = &.{"-O3"}, .min_sm = 80 }, // experts.cu's decode sums over a window or prompt chunk's rows
    .{ .name = "route_rows", .flags = glue }, // ours: router logits and softmax top-k rows (cuda/route_rows.zig)
    .{ .name = "flashnext_hc", .flags = glue }, // ours: Flash Next's hyper-connection and n-gram glue
    .{ .name = "flashnext_hc_qwen4", .flags = &.{ "-O3", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true", "-DFLASHNEXT_DIMS=2048" }, .src = "flashnext_hc" }, // the same glue at 2048 columns (8 slices)
    .{ .name = "flashnext_attn", .flags = glue }, // ours: Flash Next's attention glue and its indexer's pooling and scores
    .{ .name = "qwen4_paged_attn", .flags = glue, .min_sm = 80 }, // ours: Qwen4's opt-in paged KV, fn_qsa_scores' exact paged twin
    .{ .name = "experts3", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: 3-bit experts on experts.cu's steps, nibble words from planes
    .{ .name = "experts3_prefill", .flags = &.{"-O3"}, .min_sm = 80 },
    .{ .name = "moe", .flags = &.{"-O3"}, .min_sm = 80 }, // cuda/moe.py: softmax top-k routing with a sigmoid-gated shared expert
    .{ .name = "qwen36_mtp", .flags = &.{"-O3"} }, // ours: the Qwen3.6 MTP drafter's attention at the target's head width
    .{ .name = "ggml", .flags = &.{ "-O3", "--fmad=false" }, .min_sm = 80 },
    .{ .name = "gdn", .flags = &.{ "-O3", "--fmad=false" } }, // cuda/kernels/gdn.py, tensorfold_gdn_v2
    .{ .name = "probe", .flags = &.{"-O3"} },
    .{ .name = "qmm_group", .flags = &.{"-O3"}, .min_sm = 80 }, // cuda/kernels/qmm.py, tensorfold_qmm_v5
    .{ .name = "qmm_prefill", .flags = &.{"-O3"}, .min_sm = 80 },
    .{ .name = "flashnext_fact", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: prompt rows on qmm.cu's factored arithmetic
    .{ .name = "flashnext_hcf", .flags = glue, .min_sm = 80 }, // ours: the hyper-connection read-out's prompt tiles, fn_hc's bits
    .{ .name = "flashnext_hcn", .flags = glue }, // ours: the BF16 read-out's prompt tiles, the normalize folded in
    .{ .name = "flashnext_hcn_qwen4", .flags = &.{ "-O3", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true", "-DFLASHNEXT_LOWG=4" }, .src = "flashnext_hcn" }, // the same tiles at the Qwen4-35B-A3B shape's 256-wide low rank
    .{ .name = "flashnext_loop", .flags = glue, .min_sm = 80 }, // ours: the looped overlay's entry, mixers and low-rank adds
    .{ .name = "flashnext_fexp", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: prompt pairs' experts on expert_rows' factored arithmetic
    .{ .name = "w4a8_prefill", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: prompt matmuls, int8 activations on MLX affine 4-bit weights
    .{ .name = "experts", .flags = &.{"-O3"} }, // cuda/experts.py, tensorfold_experts_v7
    .{ .name = "experts_prefill", .flags = &.{"-O3"}, .min_sm = 80 },
    .{ .name = "experts_pack", .flags = &.{"-O3"} },
    .{ .name = "prefill_attention", .flags = &.{ "-O3", "--fmad=false" }, .min_sm = 80 }, // tensorfold_prefill_attention_v1
    .{ .name = "prefill_attention_volta", .flags = &.{ "-O3", "--fmad=false" }, .min_sm = 70, .max_sm = 70 }, // Volta BF16 prefill attention
    .{ .name = "scan_rows", .flags = &.{ "-O3", "--fmad=false" } }, // nemotron_h/cuda/mamba.py
    .{ .name = "nemotron_ops", .flags = &.{"-O3"} }, // ours: Nemotron's serial feed, routed plan and rests
    .{ .name = "affine4_pack", .flags = &.{"-O3"} }, // ours: the MLX affine-4 repack into qlinear's tiles
    .{ .name = "qmm_volta", .flags = &.{"-O3"}, .min_sm = 70, .max_sm = 70 }, // ours: Volta sm_70 affine-4 projections
    .{ .name = "affine8", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: MLX affine 2 to 8 bits on lane_gemv tiles of their own width
    .{ .name = "affine_prefill", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: qmm_prefill's prompt GEMM over affine8's tiles
    .{ .name = "fp8_experts", .flags = &.{"-O3"}, .native_fp = true }, // fp8/experts.cu device code, fp8_experts_v6
    .{ .name = "exlr8", .flags = &.{ "-O3", "--fmad=false" } }, // ours: EXLR8 lane projections, the Metal kernels' order
    .{ .name = "exlr8_dense", .flags = &.{ "-O3", "--fmad=false" } }, // ours: EXLR8 dense matrices by row, the Metal order
    .{ .name = "nvfp4_experts_tile", .flags = &.{"-O3"}, .min_sm = 80 },
    .{ .name = "experts_bf16", .flags = &.{"-O3"} }, // ours: grouped bf16 experts on the plan, mma fragment blocks
    .{ .name = "experts_mxfp4", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: grouped MXFP4 experts as stored, experts_bf16's chain
    .{ .name = "nvfp4_experts", .flags = &.{"-O3"} }, // nvfp4/experts.cu's device code, the NVFP4 expert kernels
    .{ .name = "nvfp4_experts32", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: GLM's routed experts at block 32 with csf0 scales
    .{ .name = "rank_sum", .flags = &.{"-O3"} }, // ours: the rank-order sum of a reduce-scatter (rank_scatter.zig)
    .{ .name = "lane_gemv", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: qmm_group's arithmetic, a column tile's K slices in one CTA
    .{ .name = "sample", .flags = &.{ "-O3", "--fmad=false", "--ftz=false" } }, // ours: the Metal engine's keyed draws
    .{ .name = "train", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: Sliding Weights' learning step (train.metal's kernels)
    .{ .name = "qwen35_mhc", .flags = glue },
    .{ .name = "qwen35_loop", .flags = glue }, // ours: Looped Qwen3.8 adapter glue (entry, mixer, LoRA), loop_ref.zig's order
    .{ .name = "qwen35", .flags = &.{"-O3"} }, // ours: the Qwen3.5 hybrids' glue, the Metal kernels' rounding points
    .{ .name = "qwen35_draft", .flags = &.{"-O3"} }, // ours: the DFlash2 drafter's glue (draft_ops.metal's rounding)
    .{ .name = "qwen35_keep", .flags = &.{"-O3"} }, // ours: a verified window's kept path applied to its stream's state
    .{ .name = "qwen_vision", .flags = &.{ "-O3", "--fmad=false" } }, // ours: the Qwen3.5 vision tower's glue and attention
    .{ .name = "gdn_prefill", .flags = &.{ "-O3", "--fmad=false" } }, // ours: a prompt chunk's gated delta rule (v0.6.6's chain)
    .{ .name = "qwen35_kv8", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: --kv-cache fp8's e4m3 attention rows for the Qwen3.5 hybrids
    .{ .name = "qwen35_bf16_rows", .flags = &.{"-O3"} }, // ours: bf16 token rows and small bf16 dense projections (qwen3_5/cuda_bf16_rows.zig)
    .{ .name = "joint_schema", .flags = glue }, // HIP's joint_schema.hip ported: Clef's joint schema head (cuda/joint_schema/)
    .{ .name = "nemotron_route", .flags = glue, .min_sm = 80 }, // ours, each with a host reference (glue_ref.zig): Nemotron's glue
    .{ .name = "nemotron_mamba", .flags = glue },
    .{ .name = "nemotron_attention", .flags = glue },
    .{ .name = "nemotron_keyed", .flags = glue },
    .{ .name = "nemotron_latent", .flags = glue }, // ours: a latent MoE's wide picks, share sums and shared add
    .{ .name = "ck_lane", .flags = &.{"-O3"}, .arch_specific = true, .min_sm = 80 }, // lane4.cu A8, FP8 x FP8; sm_12xa fp8 mma
    .{ .name = "ck_experts", .flags = &.{"-O3"}, .arch_specific = true, .min_sm = 80 }, // ours: NVFP4 x NVFP4 experts (sm_121a)
    .{ .name = "norms", .flags = &.{"-O3"} }, // ours: RMS norm rows for every family (cuda/norms.zig)
    .{ .name = "nvfp4_round", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: bf16 rows rounded to NVFP4 in place (cuda/nvfp4_round.zig)
    .{ .name = "embed_rows", .flags = &.{"-O3"} }, // ours: MLX affine and bf16 token rows (cuda/embed_rows.zig)
    .{ .name = "lfm2", .flags = glue }, // ours: LFM2's short convolution, QK norm and rotary, gates and label rows
    .{ .name = "nemotron_decision", .flags = glue, .min_sm = 80 }, // ours: Nemotron Decision glue and attention
    .{ .name = "lfm2_moe", .flags = glue }, // ours: LFM2.5-24B-A2B's router, Liquid's 3-tap conv and commit (liquid_conv.cuh)
    .{ .name = "dots_mocr", .flags = glue }, // ours: dots.mocr's text q|k|v RoPE, vision 2-D rotary and patch bias
    .{ .name = "lfm3", .flags = glue }, // ours: LFM3's 7-tap Liquid conv and commit (liquid_conv.cuh)
    .{ .name = "vit", .flags = glue }, // ours: vision towers' LayerNorm, Linear epilogues, activations, unshuffle
    .{ .name = "moss_image", .flags = glue }, // ours: MOSS-Image's modulated norm, q/k rotary, situ, gated add
    .{ .name = "qwen_image", .flags = glue, .min_sm = 80 }, // ours: Qwen-Image-2.1 DiT/TE glue, prefill, BF16 FA2
    .{ .name = "qwen_image_vae", .flags = glue }, // ours: Wan2.2 64ch VAE im2col, RMSNorm, SiLU and resampling
    // ours: Qwen-Image NVFP4 activations, fused SwiGLU and pre-packed MXFP8 FA2
    .{ .name = "qwen_image_nvfp4", .flags = &.{"-O3"}, .arch_specific = true, .min_sm = 120 },
    .{ .name = "ideogram46", .flags = glue, .min_sm = 80 }, // ours: Ideogram 4.6 DiT/TE norms, MRoPE D=256, FA2
    .{ .name = "ideogram46_vae", .flags = glue }, // ours: Ideogram 4.6 Flux2 2D VAE GroupNorm32, im2col, softmax
    // ours: Ideogram 4.6 NVFP4 activation quantization and D=256 MXFP8 FA2
    .{ .name = "ideogram46_nvfp4", .flags = &.{"-O3"}, .arch_specific = true, .min_sm = 120 },
    .{ .name = "nemo_audio", .flags = glue }, // ours: Nemotron Transcribe's audio encoder glue and head-64 attention
    .{ .name = "moss_image_decoder", .flags = glue }, // ours: MOSS-Image's fp32 decoder (unpack, convolutions, norms)
    .{ .name = "moss_image_encoder", .flags = glue }, // ours: MOSS-Image's prompt encoder (Qwen3.5 norms, rotary, delta rule)
    .{ .name = "ricursive_tp2_draft", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: Ripple's DFlash2 drafter at two ranks (tap gathers, convolutions, attention, top-k)
    .{ .name = "ricursive_tp2", .flags = glue, .min_sm = 80 }, // ours: two-rank Ripple (embedding, lerp, gate, SwiGLU, norms, sums)
    .{ .name = "uocr", .flags = glue, .min_sm = 80 }, // ours: Unlimited-OCR-2's encoder and decoder steps, the Metal family's
    .{ .name = "tree_round", .flags = &.{"-O3"} }, // ours: verified tree rounds for every family (cuda/tree_round.zig)
    .{ .name = "act_rows", .flags = &.{"-O3"} }, // ours: SwiGLU, output gates, group sums (cuda/act_rows.zig)
    .{ .name = "gemma4_ple", .flags = &.{"-O3"} }, // ours: Gemma 4 E-series per-layer inputs (gemma4/cuda_ple.zig)
    .{ .name = "gemma4_moe", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: Gemma 4 26B-A4B MoE + fused V=262K head argmax
    .{ .name = "gdn_prep", .flags = &.{"-O3"} }, // ours: Gated DeltaNet conv, norms, g and beta (cuda/gdn_prep.zig)
    .{ .name = "qk_rows", .flags = &.{"-O3"} }, // ours: QK norm, RoPE and the cache write (cuda/qk_rows.zig)
    .{ .name = "qmmf", .flags = &.{"-O3"}, .native_fp = true }, // nvfp4/qmmf.cu (FP8G, FP4), tensorfold_nvfp4_v3
    .{ .name = "prompt16", .flags = &.{"-O3"}, .native_fp = true, .min_sm = 80 }, // nvfp4/prompt.cu FP4/FP8 tile 4, nvfp4_prompt_v1
    .{ .name = "tree_attention", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: committed keys and paths (cuda/tree_attention.zig)
    .{ .name = "topk_rows", .flags = &.{ "-O3", "--ftz=false" } }, // ours: every family's exact row top-k (cuda/topk_rows.zig)
    .{ .name = "sparse_index", .flags = &.{ "-O3", "--ftz=false" } }, // ours: every family's indexer scores and block summaries
    .{ .name = "sparse_index_r1", .flags = &.{ "-O3", "--ftz=false" } }, // ours: those scores, one query row a block
    // ours: every family's indexer over its streams' caches (cuda/sparse_rows.zig)
    .{ .name = "sparse_rows", .flags = &.{ "-O3", "--ftz=false" }, .min_sm = 80 },
    // ours: two-stage indexer pools (cuda/sparse_pool.zig)
    .{ .name = "sparse_pool", .flags = &.{ "-O3", "--ftz=false" }, .min_sm = 80 },
    .{ .name = "block_attention", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: a drafter's block over its context (cuda/block_attention.zig)
    .{ .name = "sparse_attention", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: rows over listed keys, top-k sparse (cuda/sparse_attention.zig)
    .{ .name = "window_attention", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: sliding-window attention (cuda/window_attention.zig)
    .{ .name = "window_rows", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: window attention at head dims 256 and 512 (cuda/window_attention.zig)
    .{ .name = "window_pages", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: window_rows.cuh over paged caches (Dory, Gemma 4, Spark)
    .{ .name = "window_vonly", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: Gemma 4 31B V-only global pages
    .{ .name = "moe_glue", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: sigmoid top-k and the weighted combine (cuda/moe_glue.zig)
    .{ .name = "mla", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: MLA, 64 roped columns and 128-wide heads, on GLM's chunk bodies
    .{ .name = "dense_rows", .flags = &.{"-O3"} }, // ours: bf16 rows times weight rows into fp32 (cuda/dense_rows.zig)
    .{ .name = "modelopt_pack", .flags = &.{"-O3"} }, // ours: ModelOpt tensors into the lane, prompt and expert layouts
    .{ .name = "glm_kda", .flags = &.{ "-O3", "--fmad=false" } }, // GLM: the Python family's glm5_next/cuda/kda.cu
    .{ .name = "glm_glue", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: the Python family's Triton glue by hand, its PTX op for op
    .{ .name = "ling_glue", .flags = glue }, // ours: Ling-3.1's bf16 glue at the HF model's rounding points
    .{ .name = "ling_act", .flags = &.{"-O3"} }, // ours: Ling-3.1's dense SwiGLU in its clamp order (glm_swiglu.cuh)
    .{ .name = "glm_ops", .flags = &.{"-O3"} }, // ours: GLM's integer work the Python family did in torch (the DSA token lists)
    .{ .name = "glm_index", .flags = &.{"-O3"}, .min_sm = 80 }, // a prompt chunk's DSA scores and top-512 pools
    .{ .name = "glm_loop_mla", .flags = glue, .min_sm = 80 }, // GLM-5.4 looped layers: dual-bank MLA, IEEE ops
    .{ .name = "hy4_indexpool", .src = "hy4_flash/indexpool", .flags = &.{ "-O3", "--fmad=false" } },
    .{ .name = "hy4_engram", .src = "hy4_flash/engram", .flags = &.{ "-O3", "--fmad=false" } },
    .{ .name = "hy4_engram_fp8", .src = "hy4_flash/engram_fp8", .flags = &.{ "-O3", "--fmad=false" } },
    .{ .name = "affine_experts", .flags = &.{ "-O3", "--fmad=false" } },
    .{ .name = "hy4_index_recall", .src = "hy4_flash/index_recall", .flags = &.{ "-O3", "--fmad=false" } },
    .{ .name = "hy4_index_paged", .src = "hy4_flash/index_paged", .flags = glue, .arch_specific = true, .min_sm = 80 },
    .{ .name = "hy4_attention_sink", .src = "hy4_flash/attention_sink", .flags = &.{ "-O3", "--fmad=false" } },
    .{ .name = "hy4_mla_project", .src = "hy4_flash/mla_project", .flags = &.{ "-O3", "--fmad=false" } },
    .{ .name = "hy4_mla_attention", .src = "hy4_flash/mla_attention", .flags = &.{ "-O3", "--fmad=false" }, .min_sm = 80 },
    .{ .name = "hy4_ihc", .src = "hy4_flash/ihc", .flags = &.{ "-O3", "--fmad=false" } },
    .{ .name = "hy4_hc", .src = "hy4_flash/hc", .flags = glue },
    .{ .name = "hy4_ihc_fused", .src = "hy4_flash/ihc_fused", .flags = glue, .min_sm = 80 },
    .{ .name = "ernie5_5_head", .src = "ernie5_5/head", .flags = &.{"-O3"} }, // ours: ERNIE 5.5's head (MultiMax)
    .{ .name = "hy4_route", .src = "hy4_flash/route", .flags = glue },
    .{ .name = "hy4_rows", .src = "hy4_flash/rows", .flags = &.{"-O3"} },
    .{ .name = "hy4_dfly2_glue", .src = "hy4_flash/dfly2_glue", .flags = glue },
    .{ .name = "ernie5_5_index", .src = "ernie5_5/index", .flags = &.{"-O3"} }, // ours: ERNIE 5.5's DSA key lists
    .{ .name = "ernie5_5_mhc", .src = "ernie5_5/mhc", .flags = &.{"-O3"} }, // ours: ERNIE 5.5's mHC pre side
    .{ .name = "hy4_mla_paged", .src = "hy4_flash/mla_paged", .flags = glue },
    .{ .name = "hy4_mla_attn_paged", .src = "hy4_flash/mla_attn_paged", .flags = glue, .min_sm = 80 },
    .{ .name = "hy4_mla_c2", .src = "hy4_flash/mla_c2", .flags = glue, .min_sm = 80 },
    .{ .name = "ernie5_5_hca", .src = "ernie5_5/hca", .flags = &.{"-O3"} }, // ours: ERNIE 5.5's HCA compressor
    .{ .name = "ernie5_5_hca_attn", .src = "ernie5_5/hca_attn", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: ERNIE 5.5's HCA attention
    .{ .name = "ernie5_5_moe", .src = "ernie5_5/moe", .flags = &.{"-O3"} }, // ours: ERNIE 5.5's router
    .{ .name = "gigachat4_norm", .src = "gigachat4/gated_norm", .flags = glue, .min_sm = 80 }, // ours: GigaChat 4's GatedNorm
    .{ .name = "ernie5_5_dspark", .src = "ernie5_5/dspark", .flags = &.{"-O3"} }, // ours: ERNIE 5.5's DSpark taps
    .{ .name = "minimax_m3", .flags = glue }, // ours: MiniMax-M3.1-Flash's glue (norms, RoPE prep, routing, DSpark, tower RoPE)
    .{ .name = "minimax_m3_attn", .flags = glue, .min_sm = 80 }, // ours: MiniMax-M3.1-Flash's indexer and block-sparse attention
    .{ .name = "idol", .flags = glue, .min_sm = 80 }, // ours: Idol's denoiser glue and its fp16 head-64 attention
    .{ .name = "idol_decoder", .flags = glue, .min_sm = 80 }, // ours: Idol's decoders' stem, to_kv, head norms and attention
    .{ .name = "inkling2_attn", .src = "inkling2/attention", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: Inkling 2's relative-bias attention
    .{ .name = "inkling2_pattn", .src = "inkling2/prompt_attention", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: Inkling 2's global-layer prompt attention
    .{ .name = "inkling2_ops", .src = "inkling2/ops", .flags = glue, .min_sm = 80 }, // ours: Inkling 2's residual mix, convs, router
    .{ .name = "inkling2_rows", .src = "inkling2/rows", .flags = glue }, // ours: Inkling 2's router row dots on prompt rows
    // ours: Inkling 2's DSpark drafter glue
    .{ .name = "inkling2_dspark", .src = "inkling2/dspark", .flags = glue },
    .{ .name = "inkling2_dflash2", .src = "inkling2/dflash2", .flags = glue }, // Mini's external DFlash2 block, attention and selector
    .{ .name = "flashnext_dflash2", .flags = glue }, // Flash Next (Qwen4-35B-A3B) external DFlash2 block, attention and selector
    .{ .name = "flashnext_gdn_vsplit", .flags = glue, .min_sm = 80 }, // parallel-V bit-exact GDN prefill chain (fn_gdn_chain_v8)
    .{ .name = "ricursive_dflash2_attn", .flags = glue, .min_sm = 80 }, // ours: Ripple's DFlash2 draft attention (split over keys, merged) and top-32
    .{ .name = "ricursive", .flags = glue }, // ours: Ripple's glue (embed, add-norms, output gate, FFN activation), glue.metal step for step
    .{ .name = "ricursive_prep", .flags = glue }, // ours: Ripple's attention prep (q/k head norms, RoPE, K and V into rings or pages)
    // ours: Inkling 2's grouped experts, plus Mini's tensor-path epilogue and ascending combine
    .{ .name = "inkling2_experts", .src = "inkling2/experts", .flags = &.{ "-O3", "--expt-relaxed-constexpr" }, .min_sm = 80 },
    .{ .name = "inkling2_modelopt", .src = "inkling2/modelopt", .flags = &.{ "-O3", "--expt-relaxed-constexpr" }, .min_sm = 80 }, // Mini packed experts on BF16 activations
    .{ .name = "inkling2_modelopt_check", .src = "inkling2/modelopt_check", .flags = &.{ "-O3", "--expt-relaxed-constexpr" }, .min_sm = 80 }, // exhaustive NVFP4 decode vs main; same FP flags as inkling2_modelopt
    .{ .name = "inkling2_loop_math", .src = "inkling2/loop_math", .flags = &.{"-O3"}, .min_sm = 80 }, // Mini residuals, cross-pass messages, gates and split QKV
    // ours: Inkling 2's vision tower glue
    .{ .name = "inkling2_vision", .src = "inkling2/vision", .flags = glue },
    .{ .name = "ricursive_dflash2", .flags = glue, .min_sm = 80 }, // ours: Ripple's DFlash2 drafter glue (norms, attention prep, block conv, SiLU), dflash2.metal step for step
    .{ .name = "glm_quant", .flags = torch_ops }, // ours: GLM's draft-only weight quantizers, torch at load in the Python family
    .{ .name = "exl3_linear", .flags = &.{ "-O3", "--expt-relaxed-constexpr" }, .min_sm = 80 }, // exl3/linear.cu's device code, tensorfold_exl3_linear_v5
    .{ .name = "exl3_experts", .flags = &.{ "-O3", "--expt-relaxed-constexpr" }, .min_sm = 80 }, // exl3/experts.cu's device code, tensorfold_exl3_experts
    .{ .name = "exl3_candidate", .flags = &.{ "-O3", "--fmad=false", "--ftz=false" }, .min_sm = 80 }, // #806's EXL3 tiles: Dense's candidate
    // TFQ3 dense 3/4/5-bit 2D-AffineCoset + FWHT-128.
    .{ .name = "tfq3", .flags = &.{ "-O3", "--use_fast_math" }, .min_sm = 80 },
    // TFQ3 routed MoE 3/4/5-bit HeatAlloc kernels.
    .{ .name = "tfq3_moe", .flags = &.{ "-O3", "--use_fast_math" }, .min_sm = 80 },
    // Opt-in TFQ3 grouped MoE, fused dense SwiGLU and PDL prefill copies (TF_GLM_TFQ3_GROUPED_MOE=1 loads it).
    .{ .name = "tfq3_grouped", .flags = &.{ "-O3", "--use_fast_math" }, .min_sm = 80 },
    // TFQ4 dense 2/2.25-bit 8D E8P and hybrid 2/2.25/3/4/5-bit TFPW MoE kernels.
    .{ .name = "tfq4", .flags = &.{ "-O3", "--use_fast_math" }, .min_sm = 80 },
    // TFQ5 1.5..5.0 bpw Weyl-Golden-Angle Gaussian Trellis Split-K decode and FP16/FP8 MMA prefill kernels.
    .{ .name = "tfq5", .flags = &.{ "-O3", "--use_fast_math" }, .min_sm = 80, .arch_specific = true }, // sm_12xa mma
    .{ .name = "tfq6", .flags = &.{ "-O3", "--use_fast_math" }, .min_sm = 80 },
    // Amazon-FMR/Ergo (ErgoForCausalLM) fused residual/norm, QK-norm+RoPE/NoPE, router, ReLU^2, and expert.
    .{ .name = "ergo", .flags = glue, .min_sm = 80 },
    .{ .name = "glm_vision", .flags = &.{"-O3"} }, // ours: GLM's image tower steps around cuBLASLt (norms, rotary, softmax, merger)
    .{ .name = "glm_mm", .flags = &.{"-O3"}, .min_sm = 80 }, // ours: GLM's bf16 linears on tensor cores, weights tiled at load, row-stable
    .{ .name = "glm_dflash", .flags = &.{"-O3"} }, // the DFlash2 block drafter
    .{ .name = "torch_argmax", .src = "torch_ops/argmax", .flags = torch_ops },
    .{ .name = "torch_topk", .src = "torch_ops/topk", .flags = torch_ops },
    .{ .name = "torch_pointwise", .src = "torch_ops/pointwise", .flags = torch_ops },
    .{ .name = "torch_indexing", .src = "torch_ops/indexing", .flags = torch_ops },
    .{ .name = "torch_movement", .src = "torch_ops/movement", .flags = torch_ops },
    .{ .name = "torch_nemotron_constants", .src = "torch_ops/nemotron_constants", .flags = torch_ops },
    .{ .name = "roce_gather", .src = "roce_gather", .flags = glue }, // b12x's one-shot RoCE all-gather, any world on a mesh
    .{ .name = "roce_bulk", .src = "roce_bulk", .flags = glue },
    // Volta sm_70 direct CUDA IPC P2P gather and rank-order FP32 sum.
    .{ .name = "p2p_collective", .src = "p2p_collective", .flags = glue, .min_sm = 70, .max_sm = 70 },
    // Volta sm_70 opt-in FP16 Tensor Core (mma.m8n8k4) fatbins behind TF_CUDA_VOLTA_FP16=1 (0 bytes on sm_80+).
    .{ .name = "qmmf_vtc", .src = "qmmf", .flags = &.{ "-O3", "-DTF_VOLTA_FP16_MMA" }, .min_sm = 70, .max_sm = 70 },
    .{ .name = "nvfp4_experts_vtc", .src = "nvfp4_experts", .flags = &.{ "-O3", "-DTF_VOLTA_FP16_MMA" }, .min_sm = 70, .max_sm = 70 },
    .{ .name = "flashnext_attn_vtc", .flags = &.{ "-O3", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true", "-DTF_VOLTA_FP16_MMA" }, .min_sm = 70, .max_sm = 70 },
    .{ .name = "flashnext_hcn_vtc", .src = "flashnext_hcn", .flags = &.{ "-O3", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true", "-DTF_VOLTA_FP16_MMA" }, .min_sm = 70, .max_sm = 70 },
    .{ .name = "flashnext_hcn_qwen4_vtc", .src = "flashnext_hcn", .flags = &.{ "-O3", "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true", "-DFLASHNEXT_LOWG=4", "-DTF_VOLTA_FP16_MMA" }, .min_sm = 70, .max_sm = 70 },
    .{ .name = "l2pf", .src = "deepseek_v41/l2pf", .flags = &.{"-O3"} }, // DeepSeek V4.1's L2 prefetch of a weight table, as GLM's too (records: glm_l2pf_pending.zig)
    .{ .name = "l2pace", .src = "deepseek_v41/l2pace", .flags = &.{"-O3"} }, // and its paced form
    .{ .name = "muse_dflash", .src = "muse_spark/dflash", .flags = glue }, // Muse Spark: DFlash2 drafter glue
    .{ .name = "muse_glue", .src = "muse_spark/glue", .flags = glue }, // Muse Spark: norms, gates, router, expert sums, head
    .{ .name = "muse_attention", .src = "muse_spark/attention", .flags = &.{"-O3"} }, // Muse Spark: head_dim 64 decode attention
    .{ .name = "muse_dflash2", .src = "muse_spark/dflash2", .flags = glue }, // Muse Spark: DFlash2 convs, top-k, selector walk
    .{ .name = "muse_experts2", .src = "muse_spark/experts2", .flags = &.{"-O3"}, .min_sm = 80 }, // Muse Spark: 32-member expert tiles
    .{ .name = "muse_glimmer_nvfp4", .flags = glue }, // Muse Glimmer 1.5: ModelOpt NVFP4 embedding rows
    .{ .name = "muse_linear", .src = "muse_spark/linear_multi", .flags = &.{ "-O3", "--expt-relaxed-constexpr" }, .min_sm = 80 }, // Muse Spark: q/k/v/gate in one launch
    .{ .name = "drama3_staged_gemv", .flags = glue, .min_sm = 80 },
    .{ .name = "drama3", .flags = &.{"-O3"} },
    .{ .name = "drama3_fp8", .flags = &.{"-O3"}, .min_sm = 80 },
    .{ .name = "drama3_codec", .flags = &.{"-O3"} },
    .{ .name = "zonos3", .flags = glue }, // ours: ZONOS3 Mini's fp32 row kernels over bf16 weights
    .{ .name = "zonos3_codec", .flags = glue }, // ours: ZONOS3's codec decoder in fp32
    .{ .name = "zonos3_encoder", .flags = glue }, // ours: ZONOS3's codec encoder front end in fp32
    .{ .name = "zonos3_teacher", .flags = glue }, // ours: ZONOS3's SSL teacher's attention and convolution in fp32
    .{ .name = "fn_int4", .flags = &.{"-O3"}, .min_sm = 80 }, // GPTQ int4 g128 routed experts and lm_head (fn_int4.cu)
    .{ .name = "utq", .flags = glue, .min_sm = 80 }, // UTQ trellis decode, fused MoE, TC prefill, and int8_gs64
    .{ .name = "fitq_load", .flags = &.{"-O3"}, .min_sm = 80 }, // FITQ load repack, int8row lookup, and q-plane checks
    .{ .name = "fitq_rot", .flags = &.{"-O3"}, .min_sm = 80 }, // FITQ Hadamard input rotation and int8 quant producer
    .{ .name = "fitq_dec", .flags = &.{"-O3"}, .min_sm = 80 }, // FITQ decode GEMV/GEMM kernels (t2..t6, plain8)
    .{ .name = "fitq_pre", .flags = &.{"-O3"}, .min_sm = 80 }, // FITQ prompt-path GEMM kernels (pre, pre1, pre2, pre4)
    .{ .name = "fitq_fuse", .flags = &.{"-O3"}, .min_sm = 80 }, // FITQ fused norm/SiLU activation producers
    .{ .name = "fitq_moe", .flags = &.{"-O3"}, .min_sm = 80 }, // FITQ uniform routed-expert kernels and plan split
    .{ .name = "fitq_mix", .flags = &.{"-O3"}, .min_sm = 80 }, // FITQ compact 1D mixed-code routed-expert kernels
    .{ .name = "nc_exl3_dense", .src = "nemochonk/nc_exl3_dense", .flags = &.{"-O3"}, .min_sm = 80 }, // NemoChonk EXL3 4/3 bpw dense rotations, MMA, dequant
    .{ .name = "nc_exl3_moe_dec", .src = "nemochonk/nc_exl3_moe_dec", .flags = &.{"-O3"}, .min_sm = 80 }, // NemoChonk EXL3 pruned MoE bucketing, decode MMA, combine
    .{ .name = "nc_exl3_moe_prefill", .src = "nemochonk/nc_exl3_moe_prefill", .flags = &.{"-O3"}, .min_sm = 80 }, // NemoChonk EXL3 pruned MoE grouped prefill MMA
    .{ .name = "sioq_hi6_decode", .flags = &.{"-O3"}, .min_sm = 80, .arch_specific = true }, // SiOQ v0.9.8 HI6 decode
    .{ .name = "sioq_hi6_prefill", .flags = &.{"-O3"}, .min_sm = 80, .arch_specific = true }, // SiOQ v0.9.8 HI6 prefill
    .{ .name = "sioq_hi6_quant", .flags = &.{ "-O3", "--fmad=false" }, .min_sm = 80 }, // SiOQ v0.9.8 FWHT-128 INT8 quantizers
    .{ .name = "sioq_hi6_reset", .flags = &.{"-O3"}, .min_sm = 80 }, // SiOQ v0.9.8 canonical ReSET nvfp4r decode
    .{ .name = "sioq_hsq4_decode", .flags = &.{"-O3"}, .min_sm = 70 }, // SiOQ v0.9.8 HSQ4_GAUSS_G16 decode
    .{ .name = "sioq_hsq4_prefill", .flags = &.{"-O3"}, .min_sm = 70 }, // SiOQ v0.9.8 HSQ4_GAUSS_G16 prefill
    .{ .name = "sioq_hsq4_quant", .flags = &.{"-O3"}, .min_sm = 70 }, // SiOQ v0.9.8 HSQ4 quant/cast/bcast
    .{ .name = "sioq_hsq4_moe", .flags = &.{"-O3"}, .min_sm = 70 }, // SiOQ v0.9.8 routed HSQ4 MoE
};

/// Production CUDA images constructed beside the main catalog by cuda.zig.
pub const standalone = [_]Kernel{
    .{ .name = "h3", .flags = &.{"-O3"}, .min_sm = 80 },
    .{ .name = "h3_image_decoder", .flags = &.{ "-O3", "--fmad=false" }, .min_sm = 80 },
    .{ .name = "h3_image_prompt", .flags = &.{"-O3"}, .min_sm = 80 },
    .{ .name = "exl3_quant_ops", .flags = &.{"-O3"}, .min_sm = 80 },
    .{ .name = "exl3_quant_viterbi", .flags = &.{"-O3"}, .min_sm = 80 },
    .{ .name = "exl3_quant_beam", .flags = &.{"-O3"}, .min_sm = 80 },
};

/// Exact legacy TFQ units built with `--use_fast_math`; every other CUDA unit stays off fast math.
pub const fast_math_allowlist = [_][]const u8{ "tfq3", "tfq3_moe", "tfq3_grouped", "tfq4", "tfq5", "tfq6" };

/// Whether `flags` enables nvcc fast-math or non-IEEE sub-flags (`ftz`, `prec-div`, `prec-sqrt`).
pub fn hasFastMathFlags(flags: []const []const u8) bool {
    for (flags) |f| {
        if (std.mem.eql(u8, f, "--use_fast_math") or std.mem.eql(u8, f, "-use_fast_math") or
            std.mem.eql(u8, f, "--ftz=true") or std.mem.eql(u8, f, "-ftz=true") or
            std.mem.eql(u8, f, "--prec-div=false") or std.mem.eql(u8, f, "-prec-div=false") or
            std.mem.eql(u8, f, "--prec-sqrt=false") or std.mem.eql(u8, f, "-prec-sqrt=false"))
        {
            return true;
        }
    }
    return false;
}

/// Checks `units` carries fast-math flags on exactly `allowlist` (no unexpected, missing or duplicate units).
pub fn checkFastMathAllowlist(
    units: []const Kernel,
    allowlist: []const []const u8,
) error{ UnexpectedFastMathUnit, MissingFastMathUnit, DuplicateFastMathUnit }!void {
    var matched: usize = 0;
    for (units, 0..) |k, i| {
        if (!hasFastMathFlags(k.flags)) continue;
        for (allowlist) |allowed| {
            if (std.mem.eql(u8, k.name, allowed)) break;
        } else return error.UnexpectedFastMathUnit;
        for (units[0..i]) |prev| {
            if (hasFastMathFlags(prev.flags) and std.mem.eql(u8, prev.name, k.name)) return error.DuplicateFastMathUnit;
        }
        matched += 1;
    }
    for (allowlist, 0..) |allowed, i| {
        for (allowlist[0..i]) |prev| {
            if (std.mem.eql(u8, prev, allowed)) return error.DuplicateFastMathUnit;
        }
    }
    if (matched != allowlist.len) return error.MissingFastMathUnit;
}

/// torch.utils.cpp_extension's own nvcc flags (torch 2.13): C++20 and which half/bf16 operators the headers define.
pub const torch_flags = [_][]const u8{
    "-D__CUDA_NO_HALF_OPERATORS__",
    "-D__CUDA_NO_HALF_CONVERSIONS__",
    "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-D__CUDA_NO_HALF2_OPERATORS__",
    "--expt-relaxed-constexpr",
    "-std=c++20",
};

test "anyImage: at least one kernel builds when a target reaches its min_sm, none below every floor" {
    const a: Kernel = .{ .name = "a", .flags = &.{}, .min_sm = 80 };
    const b_: Kernel = .{ .name = "b", .flags = &.{}, .min_sm = 120 };
    const ks = [_]Kernel{ a, b_ };
    try std.testing.expect(anyImage(&ks, "75,86"));
    try std.testing.expect(anyImage(&ks, "120"));
    try std.testing.expect(!anyImage(&ks, "60,70"));
}

test "nativeFp: off or a unit without the path keeps the kernel; on adds the define and sm_<n>a" {
    const p16: Kernel = .{ .name = "p16", .flags = &.{"-O3"}, .native_fp = true };
    const plain: Kernel = .{ .name = "p", .flags = &.{"-O3"} };
    try std.testing.expectEqual(p16, nativeFp(std.testing.allocator, p16, false));
    try std.testing.expectEqual(plain, nativeFp(std.testing.allocator, plain, true));
    const on = nativeFp(std.testing.allocator, p16, true);
    defer std.testing.allocator.free(on.flags);
    try std.testing.expectEqualDeep(@as([]const []const u8, &.{ "-O3", "-DTF_NATIVE_FP_DECODE" }), on.flags);
    try std.testing.expectEqual(Profile{ .number = 121, .arch_specific = true }, profile(on, Target.parse("121")).?);
    try std.testing.expectEqual(Profile{ .number = 86, .arch_specific = false }, profile(on, Target.parse("86")).?);
}

test "profile: arch-specific kernels take sm_<n>a from sm_120 on, others plain, none below min_sm" {
    const ck: Kernel = .{ .name = "ck", .flags = &.{}, .arch_specific = true };
    const plain: Kernel = .{ .name = "p", .flags = &.{}, .min_sm = 80 };
    const volta: Kernel = .{ .name = "v", .flags = &.{}, .min_sm = 70, .max_sm = 70 };
    try std.testing.expectEqual(Profile{ .number = 120, .arch_specific = true }, profile(ck, Target.parse("120")).?);
    try std.testing.expectEqual(Profile{ .number = 121, .arch_specific = true }, profile(ck, Target.parse("121")).?);
    try std.testing.expectEqual(Profile{ .number = 86, .arch_specific = false }, profile(ck, Target.parse("86")).?);
    try std.testing.expectEqual(Profile{ .number = 120, .arch_specific = false }, profile(plain, Target.parse("120")).?);
    try std.testing.expectEqual(@as(?Profile, null), profile(plain, Target.parse("75")));
    try std.testing.expectEqual(Profile{ .number = 70, .arch_specific = false }, profile(volta, Target.parse("70")).?);
    try std.testing.expectEqual(@as(?Profile, null), profile(volta, Target.parse("86")));
    try std.testing.expect(!anyImage(&.{volta}, "80,86,110,120,121"));
    try std.testing.expect(anyImage(&.{volta}, "70,86"));
}

test "native_fp units: exactly fp8_experts, qmmf and prompt16 (without the flag native-fp only skips)" {
    const want = [_][]const u8{ "fp8_experts", "qmmf", "prompt16" };
    var seen: usize = 0;
    for (kernels) |k| {
        if (!k.native_fp) continue;
        seen += 1;
        for (want) |w| {
            if (std.mem.eql(u8, k.name, w)) break;
        } else return error.UnexpectedNativeFpUnit;
    }
    try std.testing.expectEqual(want.len, seen);
}

test "use_fast_math allowlist: exact 6 TFQ units only; no FP8, BF16, FP16, EXL3, FITQ, Qwen4 or standalone unit" {
    const want = [_][]const u8{ "tfq3", "tfq3_moe", "tfq3_grouped", "tfq4", "tfq5", "tfq6" };
    try std.testing.expectEqual(want.len, fast_math_allowlist.len);
    for (want, fast_math_allowlist) |a, b| try std.testing.expectEqualStrings(a, b);
    try checkFastMathAllowlist(&kernels, &fast_math_allowlist);
    try checkFastMathAllowlist(&standalone, &.{});
    try std.testing.expect(!hasFastMathFlags(&torch_flags));
    const ieee_units = [_][]const u8{
        "fp8_experts",      "qmmf",         "prompt16", "experts_bf16",
        "qwen4_projection", "qwen4_gdn",    "qwen4_hc", "qwen4_ple",
        "exl3_linear",      "exl3_experts", "fitq_dec", "fitq_pre",
        "fitq_moe",         "fitq_mix",
    };
    for (ieee_units) |name| {
        const k = for (kernels) |k| {
            if (std.mem.eql(u8, k.name, name)) break k;
        } else return error.MissingKernel;
        try std.testing.expect(!hasFastMathFlags(k.flags));
    }
}

test "use_fast_math allowlist: planted controls reject unlisted fast-math, sub-flags, missing and duplicate units" {
    const ok_units = [_]Kernel{
        .{ .name = "tfq3", .flags = &.{ "-O3", "--use_fast_math" } },
        .{ .name = "fp8_experts", .flags = &.{"-O3"} },
    };
    try checkFastMathAllowlist(&ok_units, &.{"tfq3"});
    const bad_flags = [_][]const u8{
        "--use_fast_math",  "-use_fast_math",  "--ftz=true",        "-ftz=true",
        "--prec-div=false", "-prec-div=false", "--prec-sqrt=false", "-prec-sqrt=false",
    };
    for (bad_flags) |flag| {
        const planted = [_]Kernel{
            .{ .name = "tfq3", .flags = &.{ "-O3", "--use_fast_math" } },
            .{ .name = "qwen4_projection", .flags = &.{ "-O3", flag } },
        };
        try std.testing.expectError(error.UnexpectedFastMathUnit, checkFastMathAllowlist(&planted, &.{"tfq3"}));
    }
    const dropped = [_]Kernel{
        .{ .name = "tfq3", .flags = &.{"-O3"} },
        .{ .name = "fp8_experts", .flags = &.{"-O3"} },
    };
    try std.testing.expectError(error.MissingFastMathUnit, checkFastMathAllowlist(&dropped, &.{"tfq3"}));
    const dup_units = [_]Kernel{
        .{ .name = "tfq3", .flags = &.{ "-O3", "--use_fast_math" } },
        .{ .name = "tfq3", .flags = &.{ "-O3", "--use_fast_math" } },
    };
    try std.testing.expectError(error.DuplicateFastMathUnit, checkFastMathAllowlist(&dup_units, &.{"tfq3"}));
    try std.testing.expectError(error.DuplicateFastMathUnit, checkFastMathAllowlist(&ok_units, &.{ "tfq3", "tfq3" }));
    const on = nativeFp(std.testing.allocator, .{ .name = "fp8_experts", .flags = &.{"-O3"}, .native_fp = true }, true);
    defer std.testing.allocator.free(on.flags);
    try std.testing.expect(!hasFastMathFlags(on.flags));
}

test "catalog: each kernel name once; tfq5 and ck_lane take sm_<n>a on sm_120 and sm_121, plain sm_89" {
    for (kernels, 0..) |k, i| for (kernels[i + 1 ..]) |other| {
        if (std.mem.eql(u8, k.name, other.name)) return error.DuplicateKernelName;
    };
    for ([_][]const u8{ "tfq5", "ck_lane" }) |name| {
        const k = for (kernels) |k| {
            if (std.mem.eql(u8, k.name, name)) break k;
        } else return error.MissingKernel;
        try std.testing.expectEqual(Profile{ .number = 120, .arch_specific = true }, profile(k, Target.parse("120")).?);
        try std.testing.expectEqual(Profile{ .number = 121, .arch_specific = true }, profile(k, Target.parse("121")).?);
        try std.testing.expectEqual(Profile{ .number = 89, .arch_specific = false }, profile(k, Target.parse("89")).?);
    }
}

test "the Qwen4 shape recompiles keep their Flash Next source's flags and add one shape define" {
    var seen: usize = 0;
    for (kernels) |q| {
        if (!std.mem.endsWith(u8, q.name, "_qwen4") or !std.mem.startsWith(u8, q.name, "flashnext_")) continue;
        const base = for (kernels) |k| {
            if (std.mem.eql(u8, k.name, q.src.?)) break k;
        } else return error.MissingSource;
        try std.testing.expectEqual(base.flags.len + 1, q.flags.len);
        for (base.flags, q.flags[0..base.flags.len]) |a, b| try std.testing.expectEqualStrings(a, b);
        try std.testing.expect(std.mem.startsWith(u8, q.flags[base.flags.len], "-DFLASHNEXT_"));
        seen += 1;
    }
    try std.testing.expectEqual(@as(usize, 4), seen);
}

test "profile: arch_specific_min_sm opts Thor kernels into sm_110a without changing existing sm_120+ kernels" {
    const blackwell: Kernel = .{ .name = "bw", .flags = &.{}, .arch_specific = true };
    const thor_a: Kernel = .{ .name = "ta", .flags = &.{}, .arch_specific = true, .arch_specific_min_sm = 110 };
    try std.testing.expectEqual(Profile{ .number = 110, .arch_specific = false }, profile(blackwell, Target.parse("110")).?);
    try std.testing.expectEqual(Profile{ .number = 120, .arch_specific = true }, profile(blackwell, Target.parse("120")).?);
    try std.testing.expectEqual(Profile{ .number = 121, .arch_specific = true }, profile(blackwell, Target.parse("121")).?);
    try std.testing.expectEqual(Profile{ .number = 110, .arch_specific = true }, profile(thor_a, Target.parse("110")).?);
    try std.testing.expectEqual(Profile{ .number = 120, .arch_specific = true }, profile(thor_a, Target.parse("120")).?);
    try std.testing.expectEqual(Profile{ .number = 121, .arch_specific = true }, profile(thor_a, Target.parse("121")).?);
    for ([_][]const u8{ "80", "86", "89" }) |older| {
        const expected = Target.parse(older).number;
        try std.testing.expectEqual(Profile{ .number = expected, .arch_specific = false }, profile(thor_a, Target.parse(older)).?);
    }
    for ([_][]const u8{ "tfq5", "ck_lane" }) |name| {
        const k = for (kernels) |k| {
            if (std.mem.eql(u8, k.name, name)) break k;
        } else return error.MissingKernel;
        try std.testing.expectEqual(Profile{ .number = 110, .arch_specific = false }, profile(k, Target.parse("110")).?);
    }
}

test "requiredProfiles: formats per-kernel SM range and sm_<n>a profiles for release fatbins" {
    const a = std.testing.allocator;
    const release = "80,86,110,120,121";
    const plain: Kernel = .{ .name = "p", .flags = &.{}, .min_sm = 80 };
    const bw: Kernel = .{ .name = "bw", .flags = &.{}, .arch_specific = true, .min_sm = 80 };
    const thor_opt: Kernel = .{ .name = "ta", .flags = &.{}, .arch_specific = true, .arch_specific_min_sm = 110, .min_sm = 80 };
    const thor_only: Kernel = .{ .name = "to", .flags = &.{}, .arch_specific = true, .arch_specific_min_sm = 110, .min_sm = 110, .max_sm = 110 };
    const volta: Kernel = .{ .name = "v", .flags = &.{}, .min_sm = 70, .max_sm = 70 };
    const p_got = (try requiredProfiles(a, plain, release)).?;
    defer a.free(p_got);
    try std.testing.expectEqualStrings("80,86,110,120,121", p_got);
    const bw_got = (try requiredProfiles(a, bw, release)).?;
    defer a.free(bw_got);
    try std.testing.expectEqualStrings("80,86,110,120a,121a", bw_got);
    const ta_got = (try requiredProfiles(a, thor_opt, release)).?;
    defer a.free(ta_got);
    try std.testing.expectEqualStrings("80,86,110a,120a,121a", ta_got);
    const to_got = (try requiredProfiles(a, thor_only, release)).?;
    defer a.free(to_got);
    try std.testing.expectEqualStrings("110a", to_got);
    try std.testing.expectEqual(@as(?[]u8, null), try requiredProfiles(a, volta, release));
}
