//! Part 4 of 9 of inkling2.zig: validateMetadata to chooseSplitK.
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const gguf = @import("gguf.zig");
const kmath = @import("kernels_math.zig");
const kops = @import("kernels_ops.zig");
const kpack = @import("kernels_pack.zig");
const kink2 = @import("kernels_inkling2.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const km4 = @import("kernels_inkling2_m4.zig");
const Pipeline = gpu.Pipeline;
const FFN_INTERMEDIATE = @import("inkling2_01.zig").FFN_INTERMEDIATE;
const GATE_RANK = @import("inkling2_01.zig").GATE_RANK;
const HIDDEN_SIZE = @import("inkling2_01.zig").HIDDEN_SIZE;
const LOOP_COUNT = @import("inkling2_01.zig").LOOP_COUNT;
const LOOP_END = @import("inkling2_01.zig").LOOP_END;
const LOOP_START = @import("inkling2_01.zig").LOOP_START;
const NUM_EXPERTS = @import("inkling2_01.zig").NUM_EXPERTS;
const NUM_LAYERS = @import("inkling2_01.zig").NUM_LAYERS;
const PackSpec = @import("inkling2_02.zig").PackSpec;
const PipeFlags = @import("inkling2_01.zig").PipeFlags;
const TOP_K = @import("inkling2_01.zig").TOP_K;
const buildCopyRowsF32 = @import("inkling2_02.zig").buildCopyRowsF32;
const buildSituF32 = @import("inkling2_02.zig").buildSituF32;
const buildZeroU32 = @import("inkling2_02.zig").buildZeroU32;
const isGlobalLayer = @import("inkling2_01.zig").isGlobalLayer;
const std = @import("inkling2_01.zig").std;

pub fn validateMetadata(gf: *const gguf.GgufFile) !void {
    const arch = gf.getString("general.architecture") orelse return error.UnsupportedArchitecture;
    if (!std.mem.eql(u8, arch, "inkling2_loop")) return error.UnsupportedArchitecture;

    if ((gf.getU32("inkling2_loop.block_count") orelse 0) != NUM_LAYERS) return error.InvalidConfig;
    if ((gf.getU32("inkling2_loop.embedding_length") orelse 0) != HIDDEN_SIZE) return error.InvalidConfig;
    if ((gf.getU32("inkling2_loop.expert_count") orelse 0) != NUM_EXPERTS) return error.InvalidConfig;
    if ((gf.getU32("inkling2_loop.expert_used_count") orelse 0) != TOP_K) return error.InvalidConfig;
    if ((gf.getU32("inkling2_loop.expert_feed_forward_length") orelse 0) != FFN_INTERMEDIATE) return error.InvalidConfig;
    if ((gf.getU32("inkling2_loop.loop.start") orelse 0) != LOOP_START) return error.InvalidConfig;
    if ((gf.getU32("inkling2_loop.loop.end") orelse 0) != LOOP_END) return error.InvalidConfig;
    if ((gf.getU32("inkling2_loop.loop.count") orelse 0) != LOOP_COUNT) return error.InvalidConfig;
    if ((gf.getU32("inkling2_loop.loop.gate_rank") orelse 0) != GATE_RANK) return error.InvalidConfig;
    if (gf.getBool("inkling2_loop.loop.varying") orelse false) return error.UnsupportedArchitecture;

    if (gf.getBoolArray("inkling2_loop.attention.sliding_window_pattern")) |pat| {
        if (pat.len != NUM_LAYERS) return error.InvalidConfig;
        for (pat, 0..) |is_sliding, i| {
            if (is_sliding == isGlobalLayer(i)) return error.InvalidConfig;
        }
    }
}

pub fn requireTensor(gf: *const gguf.GgufFile, name: []const u8) !gguf.TensorInfo {
    return gf.getTensor(name) orelse error.MissingTensor;
}

pub fn packSpecFromGguf(a: std.mem.Allocator, gf: *gguf.GgufFile, sp: PackSpec, dst: []u8) !void {
    var b0: [128]u8 = undefined;
    var b1: [128]u8 = undefined;
    var b2: [128]u8 = undefined;
    var b3: [128]u8 = undefined;
    const is_qk3 = (sp.format == gguf.FORMAT_QK3_128);

    switch (sp.kind) {
        .token_embd => {
            const t = try requireTensor(gf, "token_embd.weight");
            try gf.packTensorToQk4_256(a, t, dst);
        },
        .output => {
            const t = try requireTensor(gf, "output.weight");
            if (is_qk3) try gf.packTensorToQk3_128(a, t, dst) else try gf.packTensorToQk4_256(a, t, dst);
        },
        .layer_qgrs => {
            const li = sp.layer;
            const t_q = try requireTensor(gf, std.fmt.bufPrint(&b0, "blk.{d}.attn_q.weight", .{li}) catch unreachable);
            const t_g = try requireTensor(gf, std.fmt.bufPrint(&b1, "blk.{d}.attn_gate.weight", .{li}) catch unreachable);
            const t_r = try requireTensor(gf, std.fmt.bufPrint(&b2, "blk.{d}.attn_rel.weight", .{li}) catch unreachable);
            const t_s = try requireTensor(gf, std.fmt.bufPrint(&b3, "blk.{d}.attn_sink_proj.weight", .{li}) catch unreachable);
            if (is_qk3) try gf.packFusedToQk3_128(a, &.{ t_q, t_g, t_r, t_s }, dst) else try gf.packFusedToQk4_256(a, &.{ t_q, t_g, t_r, t_s }, dst);
        },
        .layer_kv => {
            const li = sp.layer;
            const t_k = try requireTensor(gf, std.fmt.bufPrint(&b0, "blk.{d}.attn_k.weight", .{li}) catch unreachable);
            const t_v = try requireTensor(gf, std.fmt.bufPrint(&b1, "blk.{d}.attn_v.weight", .{li}) catch unreachable);
            if (is_qk3) try gf.packFusedToQk3_128(a, &.{ t_k, t_v }, dst) else try gf.packFusedToQk4_256(a, &.{ t_k, t_v }, dst);
        },
        .layer_o => {
            const t = try requireTensor(gf, std.fmt.bufPrint(&b0, "blk.{d}.attn_output.weight", .{sp.layer}) catch unreachable);
            if (is_qk3) try gf.packTensorToQk3_128(a, t, dst) else try gf.packTensorToQk4_256(a, t, dst);
        },
        .layer_gu_exps => {
            const t = try requireTensor(gf, std.fmt.bufPrint(&b0, "blk.{d}.ffn_gate_up_exps.weight", .{sp.layer}) catch unreachable);
            if (is_qk3) try gf.packTensorToQk3_128(a, t, dst) else try gf.packTensorToQk4_256(a, t, dst);
        },
        .layer_down_exps => {
            const t = try requireTensor(gf, std.fmt.bufPrint(&b0, "blk.{d}.ffn_down_exps.weight", .{sp.layer}) catch unreachable);
            if (is_qk3) try gf.packTensorToQk3_128(a, t, dst) else try gf.packTensorToQk4_128(a, t, dst);
        },
    }
}

pub const Pipelines = struct {
    ctx: *gpu.Context,
    embed_norm: Pipeline = .{},
    attn_res: Pipeline = .{},
    loop_messages: Pipeline = .{},
    loop_norm_pair: Pipeline = .{},
    loop_norm_pair_qkv_f32: ?Pipeline = null,
    loop_norm_pair_f16: ?Pipeline = null,
    loop_norm_pair_qkv_f16: ?Pipeline = null,
    loop_ctrl_down: Pipeline = .{},
    loop_ctrl_apply: Pipeline = .{},
    loop_blend_rms_norm: ?Pipeline = null,
    loop_ctrl_up_blend_wmma: ?Pipeline = null,
    loop_ctrl_up_blend_wmma_k64_v4: ?Pipeline = null,
    loop_ctrl_up_blend_qkv_k64_v4: ?Pipeline = null,
    short_conv: Pipeline = .{},
    short_conv_prefill: ?Pipeline = null,
    short_conv_attn_partial: Pipeline = .{},
    short_conv_attn_partial_prefill: ?Pipeline = null,
    short_conv_mlp_partial: Pipeline = .{},
    short_conv_mlp_partial_prefill: ?Pipeline = null,
    short_conv_hist_update: ?Pipeline = null,
    attn_prep: Pipeline = .{},
    attn_prep_prefill: ?Pipeline = null,
    attn: Pipeline = .{},
    attn_decode: Pipeline = .{},
    attn_decode_multi: ?Pipeline = null,
    attn_decode_reduce: Pipeline = .{},
    attn_prefill_wmma: ?Pipeline = null,
    attn_prefill_wmma_v4: ?Pipeline = null,
    attn_prefill_wmma_bn64: ?Pipeline = null,
    attn_prefill_wmma_bm64: ?Pipeline = null,
    router_logits: Pipeline = .{},
    router_topk: Pipeline = .{},
    moe_gu_situ: ?Pipeline = null,
    moe_down_combine: ?Pipeline = null,
    moe_bucket_build: ?Pipeline = null,
    moe_bucket_build_tiled: ?Pipeline = null,
    moe_bucket_par_hist: ?Pipeline = null,
    moe_bucket_par_prefix: ?Pipeline = null,
    moe_bucket_par_scatter: ?Pipeline = null,
    moe_bucket_par_scatter_meta: ?Pipeline = null,
    moe_bucket_gemv_gu_situ: ?Pipeline = null,
    moe_bucket_gemv_gu_situ_m4: ?Pipeline = null,
    moe_bucket_gemv_gu_situ_f16_m4: ?Pipeline = null,
    moe_bucket_gemv_down: ?Pipeline = null,
    moe_bucket_gemv_down_f16_m4: ?Pipeline = null,
    moe_bucket_gemv_down_f16_in_m4: ?Pipeline = null,
    moe_bucket_gemv_down_atomic: ?Pipeline = null,
    moe_wmma_gu: ?Pipeline = null,
    moe_wmma_32x64_gu: ?Pipeline = null,
    moe_wmma_64x64_gu: ?Pipeline = null,
    moe_wmma_64x64_gu_situ_f16: ?Pipeline = null,
    moe_wmma_64x64_gu_situ_f16_k64: ?Pipeline = null,
    moe_wmma_64x64_gu_situ_f16_k64_v4: ?Pipeline = null,
    moe_wmma_128x64_gu: ?Pipeline = null,
    moe_wmma_128x64_gu_situ_f16: ?Pipeline = null,
    moe_wmma_128x64_gu_situ_f16_k32_v4: ?Pipeline = null,
    moe_wmma_128x128_gu_situ_f16_k32_v4: ?Pipeline = null,
    situ_to_f16: ?Pipeline = null,
    situ_f32: ?Pipeline = null,
    moe_wmma_down: ?Pipeline = null,
    moe_wmma_32x64_down: ?Pipeline = null,
    moe_wmma_64x64_down: ?Pipeline = null,
    moe_wmma_64x128_down: ?Pipeline = null,
    moe_wmma_64x128_down_f16: ?Pipeline = null,
    moe_wmma_64x128_down_f16_k64: ?Pipeline = null,
    moe_wmma_64x128_down_f16_k64_v4: ?Pipeline = null,
    moe_wmma_64x128_down_atomic: ?Pipeline = null,
    moe_wmma_128x64_down: ?Pipeline = null,
    moe_wmma_128x128_down_f16_k32_v4: ?Pipeline = null,
    moe_wmma_128x256_down_f16_k32_v4: ?Pipeline = null,
    moe_unbucket_combine: ?Pipeline = null,
    moe_unbucket_combine_f16: ?Pipeline = null,
    softcap: Pipeline = .{},

    fwht128: ?Pipeline = null,
    gemv_qk3: ?Pipeline = null,
    gemm_wmma_qk3: ?Pipeline = null,
    moe_gu_situ_qk3: ?Pipeline = null,
    moe_down_combine_qk3: ?Pipeline = null,
    moe_wmma_gu_qk3: ?Pipeline = null,
    moe_wmma_down_qk3: ?Pipeline = null,

    gemv_qk4: ?Pipeline = null,
    gemv_qk4_row2: ?Pipeline = null,
    gemm_qk4_m8: ?Pipeline = null,
    gemm_qk4_m8_burst: ?Pipeline = null,
    gemm_wmma_qk4_m16: ?Pipeline = null,
    gemm_wmma_qk4_m16_v4: ?Pipeline = null,
    splitk_reduce: ?Pipeline = null,
    gemm_wmma_qk4: ?Pipeline = null,
    gemm_wmma_64x64_qk4_256: ?Pipeline = null,
    gemm_wmma_128x64_qk4_256: ?Pipeline = null,
    gemm_wmma_128x64_qk4_256_k64: ?Pipeline = null,
    gemm_wmma_128x64_qk4_256_k64_v4: ?Pipeline = null,
    gemm_wmma_128x128_qk4_256_k32_v4: ?Pipeline = null,
    gemm_wmma_64x64_qk4_128: ?Pipeline = null,
    gemv_f16: Pipeline = .{},
    gemm_simd_f16: Pipeline = .{},
    gemm_wmma_f16_nt: ?Pipeline = null,
    gemm_wmma_64x64_f16_nt: ?Pipeline = null,
    gemm_wmma_64x64_f16_nt_k64: ?Pipeline = null,
    gemm_wmma_64x64_f16_nt_k64_v4: ?Pipeline = null,
    rms_norm_f32: Pipeline = .{},
    rms_norm_wave: ?Pipeline = null,
    rms_norm_f16_inout: ?Pipeline = null,
    f32_to_f16: Pipeline = .{},
    argmax_stage0: Pipeline = .{},
    argmax_stage1: Pipeline = .{},
    copy_rows_f32: Pipeline = .{},
    zero_u32: Pipeline = .{},

    pub fn create(a: std.mem.Allocator, ctx: *gpu.Context, spv_words: []const u32, name: []const u8, wave32: bool) !Pipeline {
        defer a.free(spv_words);
        return try ctx.createPipeline(spv_words, name, wave32);
    }

    pub fn tryCreate(a: std.mem.Allocator, ctx: *gpu.Context, spv_words: []const u32, name: []const u8, wave32: bool) ?Pipeline {
        defer a.free(spv_words);
        return ctx.createPipeline(spv_words, name, wave32) catch null;
    }

    /// The butterfly argmax where the device runs full 32-lane subgroups, else the tree; both pick the same token.
    fn argmax(a: std.mem.Allocator, ctx: *gpu.Context, comptime butterfly: anytype, comptime tree: anytype, name: []const u8) !Pipeline {
        if (ctx.has_full_subgroups) {
            if (tryCreate(a, ctx, try butterfly(a), name, true)) |pipe| {
                if (pipe.wave32) return pipe;
                ctx.destroyPipeline(pipe);
            }
        }
        return create(a, ctx, try tree(a), name, false);
    }

    pub fn compile(a: std.mem.Allocator, ctx: *gpu.Context, want_wmma: bool, use_tfq3: bool) !Pipelines {
        var p = Pipelines{ .ctx = ctx };
        errdefer p.deinit();

        p.embed_norm = try create(a, ctx, try kink2.buildInk2EmbedNorm(a), "ink2_embed_norm", false);
        p.attn_res = try create(a, ctx, try kink2.buildInk2AttnRes(a), "ink2_attn_res", false);
        p.loop_messages = try create(a, ctx, try kink2.buildInk2LoopMessages(a), "ink2_loop_messages", false);
        p.loop_norm_pair = try create(a, ctx, try kink2.buildInk2LoopNormPair(a), "ink2_loop_norm_pair", false);
        p.loop_norm_pair_qkv_f32 = tryCreate(a, ctx, try kink2.buildInk2LoopNormPairQkvF32(a), "ink2_loop_norm_qkv_f32", false);
        p.loop_ctrl_down = try create(a, ctx, try kink2.buildInk2LoopCtrlDown(a), "ink2_loop_ctrl_down", true);
        p.loop_ctrl_apply = try create(a, ctx, try kink2.buildInk2LoopCtrlApply(a), "ink2_loop_ctrl_apply", true);
        p.short_conv = try create(a, ctx, try kink2.buildInk2ShortConv(a), "ink2_short_conv", false);
        p.short_conv_prefill = tryCreate(a, ctx, try kink2.buildInk2ShortConvPrefill(a), "ink2_short_conv_prefill", false);
        p.short_conv_attn_partial = try create(a, ctx, try kink2.buildInk2ShortConvAttnPartial(a), "ink2_conv_attn_part", false);
        p.short_conv_attn_partial_prefill = tryCreate(a, ctx, try kink2.buildInk2ShortConvAttnPartialPrefill(a), "ink2_conv_attn_part_prefill", false);
        p.short_conv_mlp_partial = try create(a, ctx, try kink2.buildInk2ShortConvMlpPartial(a), "ink2_conv_mlp_part", false);
        p.short_conv_mlp_partial_prefill = tryCreate(a, ctx, try kink2.buildInk2ShortConvMlpPartialPrefill(a), "ink2_conv_mlp_part_prefill", false);
        p.short_conv_hist_update = tryCreate(a, ctx, try kink2.buildInk2ShortConvHistUpdate(a), "ink2_conv_hist_update", false);
        p.attn_prep = try create(a, ctx, try kink2.buildInk2AttnPrep(a), "ink2_attn_prep", true);
        p.attn_prep_prefill = tryCreate(a, ctx, try kink2.buildInk2AttnPrepPrefill(a), "ink2_attn_prep_prefill", true);
        p.attn = try create(a, ctx, try kink2.buildInk2Attn(a), "ink2_attn", true);
        p.attn_decode = try create(a, ctx, try kink2.buildInk2AttnDecode(a), "ink2_attn_decode", true);
        p.attn_decode_multi = tryCreate(a, ctx, try kink2.buildInk2AttnDecodeMulti(a), "ink2_attn_decode_multi", true);
        p.attn_decode_reduce = try create(a, ctx, try kink2.buildInk2AttnDecodeReduce(a), "ink2_attn_decode_reduce", false);
        p.router_logits = try create(a, ctx, try kink2.buildInk2RouterLogits(a), "ink2_router_logits", true);
        p.router_topk = try create(a, ctx, try kink2.buildInk2RouterTopK(a), "ink2_router_topk", false);
        p.softcap = try create(a, ctx, try kink2.buildInk2Softcap(a), "ink2_softcap", false);

        p.gemv_f16 = try create(a, ctx, try kmath.buildGemvF16(a), "gemv_f16", true);
        p.gemm_simd_f16 = try create(a, ctx, try kmath.buildGemmSimdF16(a), "gemm_simd_f16", false);
        p.rms_norm_f32 = try create(a, ctx, try kops.buildRmsNorm(a, .f32), "rms_norm_f32", false);
        p.rms_norm_wave = tryCreate(a, ctx, try kops.buildRmsNormWave(a, .f32), "ink2_rms_norm_wave", false);
        p.rms_norm_f16_inout = tryCreate(a, ctx, try kink2.buildInk2RmsNormF16InOut(a), "ink2_rms_norm_f16_inout", true);
        p.f32_to_f16 = try create(a, ctx, try kops.buildF32ToF16(a), "f32_to_f16", false);
        p.argmax_stage0 = try argmax(a, ctx, kink2.buildInk2ArgmaxStage0Wave32, kink2.buildInk2ArgmaxStage0, "ink2_argmax_stage0");
        p.argmax_stage1 = try argmax(a, ctx, kink2.buildInk2ArgmaxStage1Wave32, kink2.buildInk2ArgmaxStage1, "ink2_argmax_stage1");
        p.copy_rows_f32 = try create(a, ctx, try buildCopyRowsF32(a), "ink2_copy_rows", false);
        p.zero_u32 = try create(a, ctx, try buildZeroU32(a), "ink2_zero_u32", false);

        if (use_tfq3) {
            p.fwht128 = try create(a, ctx, try kink2.buildInk2Fwht128(a), "ink2_fwht128", true);
            p.gemv_qk3 = try create(a, ctx, try kink2.buildInk2GemvQk3_128(a), "ink2_gemv_qk3", true);
            p.moe_gu_situ_qk3 = try create(a, ctx, try kink2.buildInk2MoeGuSituQk3_128(a), "ink2_moe_gu_qk3", true);
            p.moe_down_combine_qk3 = try create(a, ctx, try kink2.buildInk2MoeDownCombineQk3_128(a), "ink2_moe_dn_qk3", true);
        } else {
            const mall_stream = if (os.getEnv("VULKAN_TF_MALL_STREAM")) |ev|
                std.mem.eql(u8, ev, "1") or std.ascii.eqlIgnoreCase(ev, "true")
            else
                false;
            p.moe_gu_situ = try create(
                a,
                ctx,
                if (mall_stream) try kink2.buildInk2MoeGuSituQk4Nt(a) else try kink2.buildInk2MoeGuSituQk4(a),
                if (mall_stream) "ink2_moe_gu_situ_nt" else "ink2_moe_gu_situ",
                true,
            );
            p.moe_down_combine = try create(
                a,
                ctx,
                if (mall_stream) try kink2.buildInk2MoeDownCombineQk4_128Nt(a) else try kink2.buildInk2MoeDownCombineQk4_128(a),
                if (mall_stream) "ink2_moe_down_comb_nt" else "ink2_moe_down_comb",
                true,
            );
            p.gemv_qk4 = try create(
                a,
                ctx,
                if (mall_stream) try kpack.buildGemvQk4Nt(a) else try kpack.buildGemvQk4(a),
                if (mall_stream) "gemv_qk4_nt" else "gemv_qk4",
                true,
            );
            p.gemv_qk4_row2 = tryCreate(
                a,
                ctx,
                if (mall_stream) try kpack.buildGemvQk4Row2Nt(a) else try kpack.buildGemvQk4Row2(a),
                if (mall_stream) "ink2_gemv_qk4_row2_nt" else "ink2_gemv_qk4_row2",
                true,
            );
            p.gemm_qk4_m8 = try create(a, ctx, try kpack.buildGemmQk4M8(a), "gemm_qk4_m8", true);
            p.gemm_qk4_m8_burst = tryCreate(a, ctx, try kprefill.buildInk2GemmQk4M8Burst(a), "ink2_gemm_qk4_m8_burst", true);
            p.moe_bucket_build_tiled = tryCreate(a, ctx, try kprefill.buildInk2MoeBucketBuildTiled(a), "ink2_moe_bucket_tiled", false);
            p.moe_bucket_par_hist = tryCreate(a, ctx, try kprefill.buildInk2MoeBucketParHist(a), "ink2_moe_bucket_par_hist", false);
            p.moe_bucket_par_prefix = tryCreate(a, ctx, try kprefill.buildInk2MoeBucketParPrefix(a), "ink2_moe_bucket_par_prefix", false);
            p.moe_bucket_par_scatter = tryCreate(a, ctx, try kprefill.buildInk2MoeBucketParScatter(a), "ink2_moe_bucket_par_scatter", false);
            p.moe_bucket_par_scatter_meta = tryCreate(a, ctx, try kprefill.buildInk2MoeBucketParScatterMeta(a), "ink2_moe_bucket_par_scatter_meta", false);
            p.moe_bucket_gemv_gu_situ = tryCreate(a, ctx, try kprefill.buildInk2MoeBucketGemvGuSitu(a), "ink2_moe_bucket_gemv_gu", true);
            p.moe_bucket_gemv_gu_situ_m4 = tryCreate(a, ctx, try kprefill.buildInk2MoeBucketGemvGuSituM4(a), "ink2_moe_bgemv_gu_m4", true);
            p.moe_bucket_gemv_gu_situ_f16_m4 = tryCreate(
                a,
                ctx,
                if (mall_stream) try km4.buildInk2MoeBucketGemvGuSituF16M4Nt(a) else try km4.buildInk2MoeBucketGemvGuSituF16M4(a),
                if (mall_stream) "ink2_moe_bgemv_gu_f16_m4_nt" else "ink2_moe_bgemv_gu_f16_m4",
                true,
            );
            p.moe_bucket_gemv_down = tryCreate(a, ctx, try kprefill.buildInk2MoeBucketGemvDown(a), "ink2_moe_bucket_gemv_dn", true);
            p.moe_bucket_gemv_down_f16_m4 = tryCreate(a, ctx, try kprefill.buildInk2MoeBucketGemvDownF16M4(a), "ink2_moe_bgemv_dn_f16_m4", true);
            p.moe_bucket_gemv_down_f16_in_m4 = tryCreate(
                a,
                ctx,
                if (mall_stream) try km4.buildInk2MoeBucketGemvDownF16InM4Nt(a) else try km4.buildInk2MoeBucketGemvDownF16InM4(a),
                if (mall_stream) "ink2_moe_bgemv_dn_f16_in_m4_nt" else "ink2_moe_bgemv_dn_f16_in_m4",
                true,
            );
            if (ctx.caps.has_atomic_float32_add) {
                p.moe_bucket_gemv_down_atomic = tryCreate(a, ctx, try kprefill.buildInk2MoeBucketGemvDownAtomic(a), "ink2_moe_bgemv_dn_at", true);
            }
            p.moe_unbucket_combine = try create(a, ctx, try kink2.buildInk2MoeUnbucketCombine(a), "ink2_moe_unbucket", false);
            p.moe_unbucket_combine_f16 = tryCreate(a, ctx, try kink2.buildInk2MoeUnbucketCombineF16(a), "ink2_moe_unbucket_f16", false);
        }

        if (want_wmma and ctx.caps.has_wmma_fp16_f32) {
            p.attn_prefill_wmma = tryCreate(a, ctx, try kink2.buildInk2AttnPrefillWmma(a), "ink2_attn_prefill_wmma", true);
            p.attn_prefill_wmma_v4 = tryCreate(a, ctx, try kink2.buildInk2AttnPrefillWmmaV4(a), "ink2_attn_prefill_v4", true);
            p.attn_prefill_wmma_bn64 = tryCreate(a, ctx, try kink2.buildInk2AttnPrefillWmmaBn64(a), "ink2_attn_prefill_bn64", true);
            p.attn_prefill_wmma_bm64 = tryCreate(a, ctx, try kink2.buildInk2AttnPrefillWmmaBm64(a), "ink2_attn_prefill_bm64", true);
            p.gemm_wmma_f16_nt = tryCreate(a, ctx, try kpack.buildGemmWmmaF16DoubleBuf(a), "gemm_wmma_f16_db", true) orelse
                tryCreate(a, ctx, try kmath.buildGemmWmmaF16NT(a), "gemm_wmma_f16_nt", true);
            if (p.gemm_wmma_f16_nt != null) {
                p.loop_norm_pair_f16 = try create(a, ctx, try kink2.buildInk2LoopNormPairF16(a), "ink2_loop_norm_pair_f16", false);
                p.loop_norm_pair_qkv_f16 = tryCreate(a, ctx, try kink2.buildInk2LoopNormPairQkvF16(a), "ink2_loop_norm_qkv_f16", false);
                p.loop_blend_rms_norm = try create(a, ctx, try kink2.buildInk2LoopBlendRmsNorm(a), "ink2_loop_blend_rms", false);
                p.loop_ctrl_up_blend_wmma = tryCreate(a, ctx, try kprefill.buildInk2LoopCtrlUpBlendWmma(a), "ink2_loop_ctrl_up_wmma", true);
                p.loop_ctrl_up_blend_wmma_k64_v4 = tryCreate(a, ctx, try kprefill.buildInk2LoopCtrlUpBlendWmmaK64V4(a), "ink2_loop_ctrl_up_k64_v4", true);
                p.loop_ctrl_up_blend_qkv_k64_v4 = tryCreate(a, ctx, try kprefill.buildInk2LoopCtrlUpBlendQkvWmmaK64V4(a), "ink2_loop_ctrl_up_qkv_k64_v4", true);
            }

            if (use_tfq3) {
                p.gemm_wmma_qk3 = tryCreate(a, ctx, try kink2.buildInk2GemmWmmaQk3_128(a), "ink2_wmma_qk3", true);
                if (p.gemm_wmma_qk3 != null) {
                    p.splitk_reduce = try create(a, ctx, try kpack.buildSplitKReduce(a), "splitk_reduce", false);
                }
                p.moe_wmma_gu_qk3 = tryCreate(a, ctx, try kink2.buildInk2MoeWmmaGuQk3_128(a), "ink2_moe_wmma_gu_qk3", true);
                p.moe_wmma_down_qk3 = tryCreate(a, ctx, try kink2.buildInk2MoeWmmaDownQk3_128(a), "ink2_moe_wmma_dn_qk3", true);
                if (p.moe_wmma_gu_qk3 != null and p.moe_wmma_down_qk3 != null) {
                    p.moe_bucket_build = try create(a, ctx, try kink2.buildInk2MoeBucketBuild(a), "ink2_moe_bucket", false);
                    p.situ_f32 = try create(a, ctx, try buildSituF32(a), "ink2_situ_f32", false);
                    p.moe_unbucket_combine = try create(a, ctx, try kink2.buildInk2MoeUnbucketCombine(a), "ink2_moe_unbucket", false);
                }
            } else {
                p.gemm_wmma_qk4_m16 = tryCreate(a, ctx, try kpack.buildGemmWmmaQk4M16(a), "gemm_wmma_qk4_m16", true);
                p.gemm_wmma_qk4_m16_v4 = tryCreate(a, ctx, try kpack.buildGemmWmmaQk4M16V4(a), "gemm_wmma_qk4_m16_v4", true);
                if (p.gemm_wmma_qk4_m16 != null or p.gemm_wmma_qk4_m16_v4 != null) {
                    p.splitk_reduce = try create(a, ctx, try kpack.buildSplitKReduce(a), "splitk_reduce", false);
                }
                p.gemm_wmma_qk4 = tryCreate(a, ctx, try kpack.buildGemmWmmaQk4(a), "gemm_wmma_qk4", true);
                p.gemm_wmma_64x64_qk4_256 = tryCreate(a, ctx, try kprefill.buildInk2GemmWmma64x64Qk4_256(a), "ink2_wmma_64x64_qk4_256", true);
                p.gemm_wmma_128x64_qk4_256 = tryCreate(a, ctx, try kprefill.buildInk2GemmWmma128x64Qk4_256(a), "ink2_wmma_128x64_qk4_256", true);
                p.gemm_wmma_128x64_qk4_256_k64 = tryCreate(a, ctx, try kprefill.buildInk2GemmWmma128x64Qk4_256K64(a), "ink2_wmma_128x64_k64", true);
                p.gemm_wmma_128x64_qk4_256_k64_v4 = tryCreate(a, ctx, try kprefill.buildInk2GemmWmma128x64Qk4_256K64V4(a), "ink2_wmma_128x64_k64_v4", true);
                p.gemm_wmma_128x128_qk4_256_k32_v4 = tryCreate(a, ctx, try kprefill.buildInk2GemmWmma128x128Qk4_256K32V4(a), "ink2_wmma_128x128_k32_v4", true);
                p.gemm_wmma_64x64_qk4_128 = tryCreate(a, ctx, try kprefill.buildInk2GemmWmma64x64Qk4_128(a), "ink2_wmma_64x64_qk4_128", true);
                p.gemm_wmma_64x64_f16_nt = tryCreate(a, ctx, try kprefill.buildInk2GemmWmma64x64F16Nt(a), "ink2_wmma_64x64_f16_nt", true);
                p.gemm_wmma_64x64_f16_nt_k64 = tryCreate(a, ctx, try kprefill.buildInk2GemmWmma64x64F16NtK64(a), "ink2_wmma_64x64_f16_k64", true);
                p.gemm_wmma_64x64_f16_nt_k64_v4 = tryCreate(a, ctx, try kprefill.buildInk2GemmWmma64x64F16NtK64V4(a), "ink2_wmma_64x64_f16_k64_v4", true);
                if (p.splitk_reduce == null and (p.gemm_wmma_64x64_f16_nt != null or p.gemm_wmma_64x64_f16_nt_k64 != null or p.gemm_wmma_64x64_f16_nt_k64_v4 != null)) {
                    p.splitk_reduce = try create(a, ctx, try kpack.buildSplitKReduce(a), "splitk_reduce", false);
                }
                p.moe_wmma_gu = tryCreate(a, ctx, try kink2.buildInk2MoeWmmaGuQk4(a), "ink2_moe_wmma_gu", true);
                p.moe_wmma_down = tryCreate(a, ctx, try kink2.buildInk2MoeWmmaDownQk4_128(a), "ink2_moe_wmma_down", true);
                p.moe_wmma_32x64_gu = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma32x64GuQk4(a), "ink2_moe_32x64_gu", true);
                p.moe_wmma_64x64_gu = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma64x64GuQk4(a), "ink2_moe_64x64_gu", true);
                p.moe_wmma_64x64_gu_situ_f16 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma64x64GuSituF16(a), "ink2_moe_64x64_gu_situ_f16", true);
                p.moe_wmma_64x64_gu_situ_f16_k64 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma64x64GuSituF16K64(a), "ink2_moe_64x64_gu_k64", true);
                p.moe_wmma_64x64_gu_situ_f16_k64_v4 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma64x64GuSituF16K64V4(a), "ink2_moe_64x64_gu_k64_v4", true);
                p.moe_wmma_128x64_gu = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma128x64GuQk4(a), "ink2_moe_128x64_gu", true);
                p.moe_wmma_128x64_gu_situ_f16 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma128x64GuSituF16(a), "ink2_moe_128x64_gu_situ_f16", true);
                p.moe_wmma_128x64_gu_situ_f16_k32_v4 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma128x64GuSituF16K32V4(a), "ink2_moe_128x64_gu_k32_v4", true);
                p.moe_wmma_128x128_gu_situ_f16_k32_v4 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma128x128GuSituF16K32V4(a), "ink2_moe_128x128_gu_k32_v4", true);
                p.moe_wmma_32x64_down = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma32x64DownQk4(a), "ink2_moe_32x64_down", true);
                p.moe_wmma_64x64_down = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma64x64DownQk4(a), "ink2_moe_64x64_down", true);
                p.moe_wmma_64x128_down = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma64x128DownQk4(a), "ink2_moe_64x128_down", true);
                p.moe_wmma_64x128_down_f16 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma64x128DownQk4F16(a), "ink2_moe_64x128_dn_f16", true);
                p.moe_wmma_64x128_down_f16_k64 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma64x128DownQk4F16K64(a), "ink2_moe_64x128_dn_k64", true);
                p.moe_wmma_64x128_down_f16_k64_v4 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma64x128DownQk4F16K64V4(a), "ink2_moe_64x128_dn_k64_v4", true);
                if (ctx.caps.has_atomic_float32_add) {
                    p.moe_wmma_64x128_down_atomic = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma64x128DownQk4Atomic(a), "ink2_moe_64x128_dn_at", true);
                }
                p.moe_wmma_128x64_down = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma128x64DownQk4(a), "ink2_moe_128x64_down", true);
                p.moe_wmma_128x128_down_f16_k32_v4 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma128x128DownQk4F16K32V4(a), "ink2_moe_128x128_dn_k32_v4", true);
                p.moe_wmma_128x256_down_f16_k32_v4 = tryCreate(a, ctx, try kprefill.buildInk2MoeWmma128x256DownQk4F16K32V4(a), "ink2_moe_128x256_dn_k32_v4", true);
                if (p.moe_wmma_gu != null and p.moe_wmma_down != null) {
                    p.moe_bucket_build = try create(a, ctx, try kink2.buildInk2MoeBucketBuild(a), "ink2_moe_bucket", false);
                    p.situ_to_f16 = try create(a, ctx, try kink2.buildInk2SituToF16(a), "ink2_situ_f16", false);
                }
            }
        }

        return p;
    }

    pub fn deinit(self: *Pipelines) void {
        self.ctx.destroyPipeline(self.embed_norm);
        self.ctx.destroyPipeline(self.attn_res);
        self.ctx.destroyPipeline(self.loop_messages);
        self.ctx.destroyPipeline(self.loop_norm_pair);
        if (self.loop_norm_pair_qkv_f32) |x| self.ctx.destroyPipeline(x);
        if (self.loop_norm_pair_f16) |x| self.ctx.destroyPipeline(x);
        if (self.loop_norm_pair_qkv_f16) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.loop_ctrl_down);
        self.ctx.destroyPipeline(self.loop_ctrl_apply);
        if (self.loop_blend_rms_norm) |x| self.ctx.destroyPipeline(x);
        if (self.loop_ctrl_up_blend_wmma) |x| self.ctx.destroyPipeline(x);
        if (self.loop_ctrl_up_blend_wmma_k64_v4) |x| self.ctx.destroyPipeline(x);
        if (self.loop_ctrl_up_blend_qkv_k64_v4) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.short_conv);
        if (self.short_conv_prefill) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.short_conv_attn_partial);
        if (self.short_conv_attn_partial_prefill) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.short_conv_mlp_partial);
        if (self.short_conv_mlp_partial_prefill) |x| self.ctx.destroyPipeline(x);
        if (self.short_conv_hist_update) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.attn_prep);
        if (self.attn_prep_prefill) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.attn);
        self.ctx.destroyPipeline(self.attn_decode);
        if (self.attn_decode_multi) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.attn_decode_reduce);
        if (self.attn_prefill_wmma) |x| self.ctx.destroyPipeline(x);
        if (self.attn_prefill_wmma_v4) |x| self.ctx.destroyPipeline(x);
        if (self.attn_prefill_wmma_bn64) |x| self.ctx.destroyPipeline(x);
        if (self.attn_prefill_wmma_bm64) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.router_logits);
        self.ctx.destroyPipeline(self.router_topk);
        if (self.moe_gu_situ) |x| self.ctx.destroyPipeline(x);
        if (self.moe_down_combine) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_build) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_build_tiled) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_par_hist) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_par_prefix) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_par_scatter) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_par_scatter_meta) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_gemv_gu_situ) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_gemv_gu_situ_m4) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_gemv_gu_situ_f16_m4) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_gemv_down) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_gemv_down_f16_m4) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_gemv_down_f16_in_m4) |x| self.ctx.destroyPipeline(x);
        if (self.moe_bucket_gemv_down_atomic) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_gu) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_32x64_gu) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_64x64_gu) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_64x64_gu_situ_f16) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_64x64_gu_situ_f16_k64) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_64x64_gu_situ_f16_k64_v4) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_128x64_gu) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_128x64_gu_situ_f16) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_128x64_gu_situ_f16_k32_v4) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_128x128_gu_situ_f16_k32_v4) |x| self.ctx.destroyPipeline(x);
        if (self.situ_to_f16) |x| self.ctx.destroyPipeline(x);
        if (self.situ_f32) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_down) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_32x64_down) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_64x64_down) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_64x128_down) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_64x128_down_f16) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_64x128_down_f16_k64) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_64x128_down_f16_k64_v4) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_64x128_down_atomic) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_128x64_down) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_128x128_down_f16_k32_v4) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_128x256_down_f16_k32_v4) |x| self.ctx.destroyPipeline(x);
        if (self.moe_unbucket_combine) |x| self.ctx.destroyPipeline(x);
        if (self.moe_unbucket_combine_f16) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.softcap);

        if (self.fwht128) |x| self.ctx.destroyPipeline(x);
        if (self.gemv_qk3) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_qk3) |x| self.ctx.destroyPipeline(x);
        if (self.moe_gu_situ_qk3) |x| self.ctx.destroyPipeline(x);
        if (self.moe_down_combine_qk3) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_gu_qk3) |x| self.ctx.destroyPipeline(x);
        if (self.moe_wmma_down_qk3) |x| self.ctx.destroyPipeline(x);

        if (self.gemv_qk4) |x| self.ctx.destroyPipeline(x);
        if (self.gemv_qk4_row2) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_qk4_m8) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_qk4_m8_burst) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_qk4_m16) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_qk4_m16_v4) |x| self.ctx.destroyPipeline(x);
        if (self.splitk_reduce) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_qk4) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_64x64_qk4_256) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_128x64_qk4_256) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_128x64_qk4_256_k64) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_128x64_qk4_256_k64_v4) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_128x128_qk4_256_k32_v4) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_64x64_qk4_128) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.gemv_f16);
        self.ctx.destroyPipeline(self.gemm_simd_f16);
        if (self.gemm_wmma_f16_nt) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_64x64_f16_nt) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_64x64_f16_nt_k64) |x| self.ctx.destroyPipeline(x);
        if (self.gemm_wmma_64x64_f16_nt_k64_v4) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.rms_norm_f32);
        if (self.rms_norm_wave) |x| self.ctx.destroyPipeline(x);
        if (self.rms_norm_f16_inout) |x| self.ctx.destroyPipeline(x);
        self.ctx.destroyPipeline(self.f32_to_f16);
        self.ctx.destroyPipeline(self.argmax_stage0);
        self.ctx.destroyPipeline(self.argmax_stage1);
        self.ctx.destroyPipeline(self.copy_rows_f32);
        self.ctx.destroyPipeline(self.zero_u32);
    }

    pub fn flags(self: *const Pipelines) PipeFlags {
        return .{
            .has_rms_norm_wave = self.rms_norm_wave != null,
            .has_rms_norm_f16_inout = self.rms_norm_f16_inout != null,
            .has_gemv_qk4_row2 = self.gemv_qk4_row2 != null,
            .has_gemm_qk4_m8_burst = self.gemm_qk4_m8_burst != null,
            .has_m16_v4 = self.gemm_wmma_qk4_m16_v4 != null,
            .has_loop_ctrl_qkv_k64_v4 = self.loop_ctrl_up_blend_qkv_k64_v4 != null,
            .has_attn_prep_prefill = self.attn_prep_prefill != null,
            .has_attn_bn64 = self.attn_prefill_wmma_bn64 != null,
            .has_attn_bm64 = self.attn_prefill_wmma_bm64 != null,
            .has_splitk_reduce = self.splitk_reduce != null,
            .has_moe_bucket_build_tiled = self.moe_bucket_build_tiled != null,
            .has_par_bucket = (self.moe_bucket_par_hist != null) and (self.moe_bucket_par_prefix != null) and (self.moe_bucket_par_scatter != null),
            .has_bgemv_m4 = (self.moe_bucket_gemv_gu_situ_m4 != null) and (self.moe_bucket_gemv_down_f16_m4 != null) and (self.moe_unbucket_combine_f16 != null),
            .has_bgemv_gu_f16_m4 = self.moe_bucket_gemv_gu_situ_f16_m4 != null,
            .has_bgemv_dn_f16_in_m4 = self.moe_bucket_gemv_down_f16_in_m4 != null,
            .has_bgemv_down_atomic = self.moe_bucket_gemv_down_atomic != null,
            .has_wmma_64x64_gu_k64 = self.moe_wmma_64x64_gu_situ_f16_k64 != null,
            .has_wmma_64x64_gu_k64_v4 = self.moe_wmma_64x64_gu_situ_f16_k64_v4 != null,
            .has_wmma_64x128_dn_k64 = self.moe_wmma_64x128_down_f16_k64 != null,
            .has_wmma_64x128_dn_k64_v4 = self.moe_wmma_64x128_down_f16_k64_v4 != null,
            .has_wmma_64x128_dn_f16 = self.moe_wmma_64x128_down_f16 != null,
            .has_wmma_64x128_dn = self.moe_wmma_64x128_down != null,
            .has_wmma_64x128_dn_atomic = self.moe_wmma_64x128_down_atomic != null,
            .has_unbucket_f16 = self.moe_unbucket_combine_f16 != null,
            .has_wmma_64x64_dn = self.moe_wmma_64x64_down != null,
            .has_wmma_32x64_gu = self.moe_wmma_32x64_gu != null,
            .has_wmma_32x64_dn = self.moe_wmma_32x64_down != null,
            .has_wmma_64x64_gu = self.moe_wmma_64x64_gu != null,
            .has_wmma_64x64_gu_situ_f16 = self.moe_wmma_64x64_gu_situ_f16 != null,
            .has_wmma_128x64_gu = self.moe_wmma_128x64_gu != null,
            .has_wmma_128x64_gu_situ_f16 = self.moe_wmma_128x64_gu_situ_f16 != null,
            .has_wmma_128x64_gu_k32_v4 = self.moe_wmma_128x64_gu_situ_f16_k32_v4 != null,
            .has_wmma_128x128_gu_k32_v4 = self.moe_wmma_128x128_gu_situ_f16_k32_v4 != null,
            .has_wmma_128x64_dn = self.moe_wmma_128x64_down != null,
            .has_wmma_128x128_dn_f16_k32_v4 = self.moe_wmma_128x128_down_f16_k32_v4 != null,
            .has_wmma_128x256_dn_f16_k32_v4 = self.moe_wmma_128x256_down_f16_k32_v4 != null,
            .has_dense_128x128_k32_v4 = self.gemm_wmma_128x128_qk4_256_k32_v4 != null,
        };
    }
};

pub fn chooseSplitK(k: u32, n: u32, rows: u32, buf_len: usize) u32 {
    const out_bytes: usize = @as(usize, rows) * @as(usize, n) * 4;
    if (k >= 2048 and n <= 18432 and out_bytes * 4 <= buf_len) return 4;
    if (k >= 2048 and n <= 36864 and out_bytes * 2 <= buf_len) return 2;
    return 1;
}
