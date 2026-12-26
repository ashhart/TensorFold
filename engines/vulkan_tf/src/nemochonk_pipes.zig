//! NemoChonk Vulkan compute pipeline bundle (100% exact BF16 + native MXFP4 + chunkwise WY GDP + WMMA DSA).
const std = @import("std");
const gpu = @import("gpu.zig");
const kwide = @import("nemochonk_kernels_wide.zig");
const knorm = @import("nemochonk_kernels_norm.zig");
const kroute = @import("nemochonk_kernels_route.zig");
const kdense = @import("nemochonk_kernels_dense.zig");
const kdense_gemv = @import("nemochonk_kernels_dense_gemv.zig");
const kdense_multi = @import("nemochonk_kernels_dense_multi.zig");
const kdense_t16 = @import("nemochonk_kernels_dense_t16.zig");
const khead = @import("nemochonk_kernels_head.zig");
const ktop3 = @import("nemochonk_kernels_head_top3.zig");
const kmxfp4 = @import("nemochonk_kernels_mxfp4.zig");
const kmxfp4_batch = @import("nemochonk_kernels_mxfp4_batch.zig");
const kmxfp4_wmma = @import("nemochonk_kernels_mxfp4_wmma.zig");
const kgdp = @import("nemochonk_kernels_gdp.zig");
const kgdp_qkv = @import("nemochonk_kernels_gdp_qkv.zig");
const kgdp_wy = @import("nemochonk_kernels_gdp_wy.zig");
const kgdp_rec = @import("nemochonk_kernels_gdp_recur.zig");
const kdsa = @import("nemochonk_kernels_dsa.zig");
const kdsa_mqa = @import("nemochonk_kernels_dsa_mqa.zig");
const kdsa_wmma = @import("nemochonk_kernels_dsa_wmma.zig");

const Pipeline = gpu.Pipeline;

pub const Pipelines = struct {
    // Wide / Norms / Router / Argmax
    embed_wide: Pipeline,
    wide_read_norm: Pipeline,
    wide_write_read: Pipeline,
    wide_write: Pipeline,
    add_rms_norm: Pipeline,
    layer_norm: Pipeline,
    mtp_prep: Pipeline,
    dual_rms_norm: Pipeline,
    router_topk: Pipeline,
    argmax_part: Pipeline,
    argmax_join: Pipeline,
    // Exact BF16 Dense (R1 GEMV, M=2..8 GEMV, Thin-N, 16x64 WMMA, 64x64/128x128 WMMA, Fused gate_down)
    gemv_r1: [2]Pipeline,
    gemv_multi: [MULTI_MS.len][2]Pipeline,
    gemm_thin_n: [2]Pipeline,
    gemm_wmma64: [2]Pipeline,
    gemm_wmma128: [2]Pipeline,
    gemm_gate_down128: Pipeline,
    // Fused LMHead + Argmax / Top-3 / Tree Helpers
    head_argmax_r1: Pipeline,
    head_argmax_multi: [MULTI_MS.len]Pipeline,
    head_top3: [4]Pipeline,
    top3_join: Pipeline,
    dsa_kv_compact: Pipeline,
    copy_rows_bf16: Pipeline,
    // MXFP4 Routed Experts (R1, 4-bucket plan, gather_x, batched<=4, 16x64/32x128/64x128 WMMA, combine)
    xp_w1_r1: Pipeline,
    xp_w2_r1: Pipeline,
    xp_combine_r1: Pipeline,
    xp_route_plan: Pipeline,
    xp_gather_x: Pipeline,
    xp_w1_batched: Pipeline,
    xp_w2_batched: Pipeline,
    xp_w1_wmma16: Pipeline,
    xp_w2_wmma16: Pipeline,
    xp_w1_wmma32: Pipeline,
    xp_w2_wmma32: Pipeline,
    xp_w1_wmma64: Pipeline,
    xp_w2_wmma64: Pipeline,
    xp_combine: Pipeline,
    // GDP (fused decode + 4-stage chunkwise WY WMMA prefill) & DSA (exact BF16 + WMMA prefill)
    gdp_dec: Pipeline,
    gdp_chunk_qkv: Pipeline,
    gdp_chunk_wy: Pipeline,
    gdp_chunk_recur: Pipeline,
    gdp_o_norm: Pipeline,
    dsa_kv_ix_write: Pipeline,
    dsa_ix_scores: Pipeline,
    dsa_ix_scores_wmma: Pipeline,
    dsa_ix_topk: Pipeline,
    dsa_mqa_direct: Pipeline,
    dsa_mqa_wmma: Pipeline,
    dsa_mqa_attend: Pipeline,
    dsa_mqa_merge: Pipeline,

    pub const MULTI_MS = [_]u32{ 2, 3, 4, 5, 6, 7, 8 };
    pub fn multiIdx(rows: u32) ?usize {
        return if (rows >= 2 and rows <= 8) @as(usize, rows - 2) else null;
    }

    fn buildPipe(ctx: *gpu.Context, a: std.mem.Allocator, spv_words: []u32, name: []const u8) !Pipeline {
        defer a.free(spv_words);
        return ctx.createPipeline(spv_words, name, true);
    }

    pub fn init(a: std.mem.Allocator, ctx: *gpu.Context) !Pipelines {
        if (!ctx.caps.has_wmma_fp16_f32 and !ctx.caps.has_wmma_bf16_f32) return error.Unsupported;
        var p: Pipelines = std.mem.zeroes(Pipelines);
        errdefer p.deinit(ctx);
        p.embed_wide = try buildPipe(ctx, a, try kwide.buildEmbedWide(a), "nc_embed_wide");
        p.wide_read_norm = try buildPipe(ctx, a, try kwide.buildWideReadNorm(a), "nc_wide_read");
        p.wide_write_read = try buildPipe(ctx, a, try kwide.buildWideWriteRead(a), "nc_wide_wr");
        p.wide_write = try buildPipe(ctx, a, try kwide.buildWideWrite(a), "nc_wide_w");
        p.add_rms_norm = try buildPipe(ctx, a, try knorm.buildAddRmsNorm(a), "nc_add_rms");
        p.layer_norm = try buildPipe(ctx, a, try knorm.buildLayerNorm(a), "nc_ln");
        p.mtp_prep = try buildPipe(ctx, a, try knorm.buildMtpPrep(a), "nc_mtp_prep");
        p.dual_rms_norm = try buildPipe(ctx, a, try knorm.buildDualRmsNorm(a), "nc_dual_rms");
        p.router_topk = try buildPipe(ctx, a, try kroute.buildRouterTopk(a), "nc_router");
        p.argmax_part = try buildPipe(ctx, a, try kroute.buildArgmaxF32Part(a), "nc_argm_p");
        p.argmax_join = try buildPipe(ctx, a, try kroute.buildArgmaxF32Join(a), "nc_argm_j");

        const use_bf16 = ctx.caps.has_wmma_bf16_f32;
        inline for (.{ false, true }, 0..) |f32o, oi| {
            p.gemv_r1[oi] = try buildPipe(ctx, a, try kdense_gemv.buildDenseGemvR1(a, f32o), "nc_gemv1");
            p.gemm_thin_n[oi] = try buildPipe(ctx, a, try kdense_t16.buildDenseThinN(a, f32o), "nc_thin_n");
            p.gemm_wmma64[oi] = if (use_bf16)
                try buildPipe(ctx, a, try kdense.buildDenseWmma64(a, true, f32o), "nc_wmma64_bf16")
            else
                try buildPipe(ctx, a, try kdense.buildDenseWmma64(a, false, f32o), "nc_wmma64_f16");
            p.gemm_wmma128[oi] = if (use_bf16)
                try buildPipe(ctx, a, try kdense.buildDenseWmma128(a, true, f32o), "nc_wmma128_bf16")
            else
                try buildPipe(ctx, a, try kdense.buildDenseWmma128(a, false, f32o), "nc_wmma128_f16");
            inline for (MULTI_MS, 0..) |m_val, mi| {
                p.gemv_multi[mi][oi] = try buildPipe(ctx, a, try kdense_multi.buildDenseGemvMulti(a, m_val, f32o), "nc_gemvm");
            }
        }
        p.gemm_gate_down128 = if (use_bf16)
            try buildPipe(ctx, a, try kdense.buildDenseGateDownWmma128(a, true), "nc_gd128_bf")
        else
            try buildPipe(ctx, a, try kdense.buildDenseGateDownWmma128(a, false), "nc_gd128_f16");

        p.head_argmax_r1 = try buildPipe(ctx, a, try khead.buildLmHeadArgmax(a, 1), "nc_harg1");
        inline for (MULTI_MS, 0..) |m_val, mi| {
            p.head_argmax_multi[mi] = try buildPipe(ctx, a, try khead.buildLmHeadArgmax(a, m_val), "nc_hargm");
        }
        inline for (1..5) |m_val| {
            p.head_top3[m_val - 1] = try buildPipe(ctx, a, try ktop3.buildLmHeadTop3(a, m_val), "nc_htop3");
        }
        p.top3_join = try buildPipe(ctx, a, try ktop3.buildTop3Join(a), "nc_top3j");
        p.dsa_kv_compact = try buildPipe(ctx, a, try kdsa.buildDsaKvCompact(a), "nc_dsa_cmp");
        p.copy_rows_bf16 = try buildPipe(ctx, a, try knorm.buildCopyRowsBf16(a), "nc_cpy_bf16");

        p.xp_w1_r1 = try buildPipe(ctx, a, try kmxfp4.buildXpW1R1(a), "nc_xpw1_r1");
        p.xp_w2_r1 = try buildPipe(ctx, a, try kmxfp4.buildXpW2R1(a), "nc_xpw2_r1");
        p.xp_combine_r1 = try buildPipe(ctx, a, try kmxfp4.buildXpCombineNormR1(a), "nc_xpc_r1");
        p.xp_route_plan = try buildPipe(ctx, a, try kmxfp4.buildRoutePlan(a), "nc_xp_plan");
        p.xp_gather_x = try buildPipe(ctx, a, try kmxfp4_wmma.buildXpGatherX(a), "nc_xp_gath");
        p.xp_w1_batched = try buildPipe(ctx, a, try kmxfp4_batch.buildXpW1Batched(a), "nc_xpw1_b");
        p.xp_w2_batched = try buildPipe(ctx, a, try kmxfp4_batch.buildXpW2Batched(a), "nc_xpw2_b");
        p.xp_w1_wmma16 = try buildPipe(ctx, a, try kmxfp4_wmma.buildXpWmmaEx(a, true, 16, 64), "nc_xpw1_w16");
        p.xp_w2_wmma16 = try buildPipe(ctx, a, try kmxfp4_wmma.buildXpWmmaEx(a, false, 16, 64), "nc_xpw2_w16");
        p.xp_w1_wmma32 = try buildPipe(ctx, a, try kmxfp4_wmma.buildXpWmmaEx(a, true, 32, 128), "nc_xpw1_w32");
        p.xp_w2_wmma32 = try buildPipe(ctx, a, try kmxfp4_wmma.buildXpWmmaEx(a, false, 32, 128), "nc_xpw2_w32");
        p.xp_w1_wmma64 = try buildPipe(ctx, a, try kmxfp4_wmma.buildXpWmmaEx(a, true, 64, 128), "nc_xpw1_w64");
        p.xp_w2_wmma64 = try buildPipe(ctx, a, try kmxfp4_wmma.buildXpWmmaEx(a, false, 64, 128), "nc_xpw2_w64");
        p.xp_combine = try buildPipe(ctx, a, try kmxfp4_wmma.buildXpCombineNorm(a), "nc_xpc");

        p.gdp_dec = try buildPipe(ctx, a, try kgdp.buildGdpDec(a), "nc_gdp");
        p.gdp_chunk_qkv = try buildPipe(ctx, a, try kgdp_qkv.buildGdpChunkQkv(a), "nc_gdp_qkv");
        p.gdp_chunk_wy = if (use_bf16)
            try buildPipe(ctx, a, try kgdp_wy.buildGdpChunkWy(a, true), "nc_gdp_wy_bf")
        else
            try buildPipe(ctx, a, try kgdp_wy.buildGdpChunkWy(a, false), "nc_gdp_wy_f16");
        p.gdp_chunk_recur = if (use_bf16)
            try buildPipe(ctx, a, try kgdp_rec.buildGdpChunkRecur(a, true), "nc_gdp_rc_bf")
        else
            try buildPipe(ctx, a, try kgdp_rec.buildGdpChunkRecur(a, false), "nc_gdp_rc_f16");
        p.gdp_o_norm = try buildPipe(ctx, a, try kgdp_rec.buildGdpONorm(a), "nc_gdp_onorm");

        p.dsa_kv_ix_write = try buildPipe(ctx, a, try kdsa.buildDsaKvIxWrite(a), "nc_dsa_kv");
        p.dsa_ix_scores = try buildPipe(ctx, a, try kdsa.buildDsaIxScores(a), "nc_dsa_ixs");
        p.dsa_ix_scores_wmma = if (use_bf16)
            try buildPipe(ctx, a, try kdsa_wmma.buildDsaIxScoresWmma(a, true), "nc_dsa_ixw_bf")
        else
            try buildPipe(ctx, a, try kdsa_wmma.buildDsaIxScoresWmma(a, false), "nc_dsa_ixw_f16");
        p.dsa_ix_topk = try buildPipe(ctx, a, try kdsa.buildDsaIxTopk(a), "nc_dsa_topk");
        p.dsa_mqa_direct = try buildPipe(ctx, a, try kdsa_mqa.buildDsaMqaDirect(a), "nc_dsa_dir");
        p.dsa_mqa_wmma = if (use_bf16)
            try buildPipe(ctx, a, try kdsa_wmma.buildDsaMqaWmma(a, true), "nc_dsa_mw_bf")
        else
            try buildPipe(ctx, a, try kdsa_wmma.buildDsaMqaWmma(a, false), "nc_dsa_mw_f16");
        p.dsa_mqa_attend = try buildPipe(ctx, a, try kdsa_mqa.buildDsaMqaAttend(a), "nc_dsa_att");
        p.dsa_mqa_merge = try buildPipe(ctx, a, try kdsa_mqa.buildDsaMqaMerge(a), "nc_dsa_mrg");
        return p;
    }

    pub fn deinit(self: *Pipelines, ctx: *gpu.Context) void {
        inline for (@typeInfo(Pipelines).@"struct".field_names, @typeInfo(Pipelines).@"struct".field_types) |fname, FT| {
            if (FT == Pipeline) {
                ctx.destroyPipeline(@field(self, fname));
            } else if (FT == [2]Pipeline) {
                for (@field(self, fname)) |pl| ctx.destroyPipeline(pl);
            } else if (FT == [4]Pipeline) {
                for (@field(self, fname)) |pl| ctx.destroyPipeline(pl);
            } else if (FT == [MULTI_MS.len]Pipeline) {
                for (@field(self, fname)) |pl| ctx.destroyPipeline(pl);
            } else if (FT == [MULTI_MS.len][2]Pipeline) {
                for (@field(self, fname)) |arr| for (arr) |pl| ctx.destroyPipeline(pl);
            }
        }
    }
};
