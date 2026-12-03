//! kernels inkling2 implementation.
const std = @import("std");
const spv = @import("spv.zig");
const module_owner = @import("kernels_inkling2.zig");
const ATTN_DECODE_OUT_F16_BIT = module_owner.ATTN_DECODE_OUT_F16_BIT;
const ATTN_PREFILL_OUT_F16_BIT = module_owner.ATTN_PREFILL_OUT_F16_BIT;
const ATTN_PREFILL_TILE_M = module_owner.ATTN_PREFILL_TILE_M;
const ATTN_PREP_PREFILL_UNITS_PER_WG = module_owner.ATTN_PREP_PREFILL_UNITS_PER_WG;
const ATTN_RES_NORM_F16 = module_owner.ATTN_RES_NORM_F16;
const MOE_DOWN_GEMV_ROWS_PER_WG = module_owner.MOE_DOWN_GEMV_ROWS_PER_WG;
const MOE_GEMV_ROWS_PER_WG = module_owner.MOE_GEMV_ROWS_PER_WG;
const MOE_GU_GEMV_ROWS_PER_WG = module_owner.MOE_GU_GEMV_ROWS_PER_WG;
const SHORT_CONV_PREFILL_TILE_C = module_owner.SHORT_CONV_PREFILL_TILE_C;
const SHORT_CONV_PREFILL_TILE_R = module_owner.SHORT_CONV_PREFILL_TILE_R;
const buildInk2ArgmaxStage0 = module_owner.buildInk2ArgmaxStage0;
const buildInk2ArgmaxStage1 = module_owner.buildInk2ArgmaxStage1;
const buildInk2Attn = module_owner.buildInk2Attn;
const buildInk2AttnDecode = module_owner.buildInk2AttnDecode;
const buildInk2AttnDecodeMulti = module_owner.buildInk2AttnDecodeMulti;
const buildInk2AttnDecodeReduce = module_owner.buildInk2AttnDecodeReduce;
const buildInk2AttnPartial = module_owner.buildInk2AttnPartial;
const buildInk2AttnPrefillWmma = module_owner.buildInk2AttnPrefillWmma;
const buildInk2AttnPrefillWmmaBm64 = module_owner.buildInk2AttnPrefillWmmaBm64;
const buildInk2AttnPrefillWmmaBn64 = module_owner.buildInk2AttnPrefillWmmaBn64;
const buildInk2AttnPrefillWmmaV4 = module_owner.buildInk2AttnPrefillWmmaV4;
const buildInk2AttnPrep = module_owner.buildInk2AttnPrep;
const buildInk2AttnPrepPrefill = module_owner.buildInk2AttnPrepPrefill;
const buildInk2AttnRes = module_owner.buildInk2AttnRes;
const buildInk2EmbedNorm = module_owner.buildInk2EmbedNorm;
const buildInk2Fwht128 = module_owner.buildInk2Fwht128;
const buildInk2GemmWmmaQk3_128 = module_owner.buildInk2GemmWmmaQk3_128;
const buildInk2GemvQk3_128 = module_owner.buildInk2GemvQk3_128;
const buildInk2LoopBlend = module_owner.buildInk2LoopBlend;
const buildInk2LoopBlendRmsNorm = module_owner.buildInk2LoopBlendRmsNorm;
const buildInk2LoopControl = module_owner.buildInk2LoopControl;
const buildInk2LoopCtrlApply = module_owner.buildInk2LoopCtrlApply;
const buildInk2LoopCtrlDown = module_owner.buildInk2LoopCtrlDown;
const buildInk2LoopMessages = module_owner.buildInk2LoopMessages;
const buildInk2LoopNormPair = module_owner.buildInk2LoopNormPair;
const buildInk2LoopNormPairF16 = module_owner.buildInk2LoopNormPairF16;
const buildInk2LoopNormPairQkvF16 = module_owner.buildInk2LoopNormPairQkvF16;
const buildInk2LoopNormPairQkvF32 = module_owner.buildInk2LoopNormPairQkvF32;
const buildInk2MlpPartial = module_owner.buildInk2MlpPartial;
const buildInk2MoeBucketBuild = module_owner.buildInk2MoeBucketBuild;
const buildInk2MoeDownCombineQk3_128 = module_owner.buildInk2MoeDownCombineQk3_128;
const buildInk2MoeDownCombineQk4_128 = module_owner.buildInk2MoeDownCombineQk4_128;
const buildInk2MoeGuSituQk3_128 = module_owner.buildInk2MoeGuSituQk3_128;
const buildInk2MoeGuSituQk4 = module_owner.buildInk2MoeGuSituQk4;
const buildInk2MoeUnbucketCombine = module_owner.buildInk2MoeUnbucketCombine;
const buildInk2MoeUnbucketCombineF16 = module_owner.buildInk2MoeUnbucketCombineF16;
const buildInk2MoeWmmaDownQk3_128 = module_owner.buildInk2MoeWmmaDownQk3_128;
const buildInk2MoeWmmaDownQk4_128 = module_owner.buildInk2MoeWmmaDownQk4_128;
const buildInk2MoeWmmaGuQk3_128 = module_owner.buildInk2MoeWmmaGuQk3_128;
const buildInk2MoeWmmaGuQk4 = module_owner.buildInk2MoeWmmaGuQk4;
const buildInk2RmsNormF16InOut = module_owner.buildInk2RmsNormF16InOut;
const buildInk2Router = module_owner.buildInk2Router;
const buildInk2RouterLogits = module_owner.buildInk2RouterLogits;
const buildInk2RouterTopK = module_owner.buildInk2RouterTopK;
const buildInk2ShortConv = module_owner.buildInk2ShortConv;
const buildInk2ShortConvAttnPartial = module_owner.buildInk2ShortConvAttnPartial;
const buildInk2ShortConvAttnPartialPrefill = module_owner.buildInk2ShortConvAttnPartialPrefill;
const buildInk2ShortConvHistUpdate = module_owner.buildInk2ShortConvHistUpdate;
const buildInk2ShortConvMlpPartial = module_owner.buildInk2ShortConvMlpPartial;
const buildInk2ShortConvMlpPartialPrefill = module_owner.buildInk2ShortConvMlpPartialPrefill;
const buildInk2ShortConvPrefill = module_owner.buildInk2ShortConvPrefill;
const buildInk2SituToF16 = module_owner.buildInk2SituToF16;
const buildInk2Softcap = module_owner.buildInk2Softcap;
const findSpirvValPath = module_owner.findSpirvValPath;
const maxBucketTiles = module_owner.maxBucketTiles;
const spirvValSupportsCoopMatKhr = module_owner.spirvValSupportsCoopMatKhr;
const validateDeepModule = module_owner.validateDeepModule;
const validateWithKhronosSpirvVal = module_owner.validateWithKhronosSpirvVal;
test "validate all 51 inkling2 spirv modules" {
    const a = std.testing.allocator;
    const non_coop_builders = .{
        buildInk2EmbedNorm,
        buildInk2AttnRes,
        buildInk2LoopMessages,
        buildInk2LoopControl,
        buildInk2ShortConv,
        buildInk2AttnPrep,
        buildInk2AttnPrepPrefill,
        buildInk2Attn,
        buildInk2AttnDecode,
        buildInk2AttnDecodeReduce,
        buildInk2AttnDecodeMulti,
        buildInk2Router,
        buildInk2MoeGuSituQk4,
        buildInk2MoeDownCombineQk4_128,
        buildInk2MoeBucketBuild,
        buildInk2SituToF16,
        buildInk2MoeUnbucketCombine,
        buildInk2MoeUnbucketCombineF16,
        buildInk2AttnPartial,
        buildInk2MlpPartial,
        buildInk2Softcap,
        buildInk2RouterLogits,
        buildInk2RouterTopK,
        buildInk2LoopNormPair,
        buildInk2LoopNormPairF16,
        buildInk2LoopNormPairQkvF16,
        buildInk2LoopNormPairQkvF32,
        buildInk2LoopCtrlDown,
        buildInk2LoopCtrlApply,
        buildInk2ShortConvAttnPartial,
        buildInk2ShortConvMlpPartial,
        buildInk2ShortConvPrefill,
        buildInk2ShortConvAttnPartialPrefill,
        buildInk2ShortConvMlpPartialPrefill,
        buildInk2ShortConvHistUpdate,
        buildInk2LoopBlend,
        buildInk2LoopBlendRmsNorm,
        buildInk2Fwht128,
        buildInk2GemvQk3_128,
        buildInk2MoeGuSituQk3_128,
        buildInk2MoeDownCombineQk3_128,
        buildInk2ArgmaxStage0,
        buildInk2ArgmaxStage1,
        buildInk2RmsNormF16InOut,
    };
    inline for (non_coop_builders) |build_fn| {
        const words = try build_fn(a);
        defer a.free(words);
        _ = try validateDeepModule(a, words, false);
    }
    const coop_builders = .{
        buildInk2AttnPrefillWmma,
        buildInk2AttnPrefillWmmaV4,
        buildInk2AttnPrefillWmmaBn64,
        buildInk2AttnPrefillWmmaBm64,
        buildInk2MoeWmmaGuQk4,
        buildInk2MoeWmmaDownQk4_128,
        buildInk2GemmWmmaQk3_128,
        buildInk2MoeWmmaGuQk3_128,
        buildInk2MoeWmmaDownQk3_128,
    };
    inline for (coop_builders) |build_fn| {
        const words = try build_fn(a);
        defer a.free(words);
        _ = try validateDeepModule(a, words, true);
    }
    // Verify exact local size, LDS budget, barriers, and loop annotations for Wave 10/12/13/14/15/17/18/19/20/21 kernels.
    {
        try std.testing.expectEqual(@as(u32, 8), ATTN_PREP_PREFILL_UNITS_PER_WG);
        try std.testing.expectEqual(@as(u32, 32), ATTN_PREFILL_TILE_M);
        try std.testing.expectEqual(@as(u32, 0x8000_0000), ATTN_PREFILL_OUT_F16_BIT);
        try std.testing.expectEqual(@as(u32, 0x8000_0000), ATTN_DECODE_OUT_F16_BIT);
        try std.testing.expectEqual(@as(u32, 2), ATTN_RES_NORM_F16);
        try std.testing.expectEqual(@as(u32, 4), MOE_GEMV_ROWS_PER_WG);
        try std.testing.expectEqual(@as(u32, 4), MOE_GU_GEMV_ROWS_PER_WG);
        try std.testing.expectEqual(@as(u32, 8), MOE_DOWN_GEMV_ROWS_PER_WG);
        const w_prep1 = try buildInk2AttnPrep(a);
        defer a.free(w_prep1);
        const st_prep1 = try validateDeepModule(a, w_prep1, false);
        try std.testing.expectEqual(@as(u32, 32), st_prep1.local_x);
        try std.testing.expectEqual(@as(u32, 1), st_prep1.local_y);
        try std.testing.expectEqual(@as(u32, 1), st_prep1.local_z);
        try std.testing.expectEqual(@as(u64, 0), st_prep1.lds_bytes);
        try std.testing.expectEqual(@as(u32, 0), st_prep1.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st_prep1.sg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st_prep1.total_loops);
        try std.testing.expectEqual(@as(u32, 1), st_prep1.umod_count);
        try std.testing.expectEqual(@as(u32, 0), st_prep1.umod_in_loops);
        const w_prep8 = try buildInk2AttnPrepPrefill(a);
        defer a.free(w_prep8);
        const st_prep8 = try validateDeepModule(a, w_prep8, false);
        try std.testing.expectEqual(@as(u32, 32), st_prep8.local_x);
        try std.testing.expectEqual(@as(u32, 8), st_prep8.local_y);
        try std.testing.expectEqual(@as(u32, 1), st_prep8.local_z);
        try std.testing.expectEqual(@as(u64, 0), st_prep8.lds_bytes);
        try std.testing.expectEqual(@as(u32, 0), st_prep8.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st_prep8.sg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st_prep8.total_loops);
        try std.testing.expectEqual(@as(u32, 1), st_prep8.umod_count);
        try std.testing.expectEqual(@as(u32, 0), st_prep8.umod_in_loops);
        if (try findSpirvValPath(a)) |tool| {
            defer a.free(tool);
            try validateWithKhronosSpirvVal(a, tool, "attn_prep", w_prep1);
            try validateWithKhronosSpirvVal(a, tool, "attn_prep_prefill", w_prep8);
        }
        const w = try buildInk2AttnPrefillWmma(a);
        defer a.free(w);
        const st = try validateDeepModule(a, w, true);
        try std.testing.expectEqual(@as(u32, 32), st.local_x);
        try std.testing.expectEqual(@as(u32, 8), st.local_y);
        try std.testing.expectEqual(@as(u32, 1), st.local_z);
        try std.testing.expectEqual(@as(u64, 30080), st.lds_bytes);
        try std.testing.expect(st.lds_bytes <= 32768);
        try std.testing.expectEqual(st.total_loops, st.dont_unroll_loops);
        try std.testing.expect(st.dont_unroll_loops >= 11);
        try std.testing.expectEqual(@as(u32, 9), st.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 8), st.sg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st.sg_any_count);
        try std.testing.expectEqual(@as(u32, 9), st.coop_load_count);
        try std.testing.expectEqual(@as(u32, 6), st.coop_store_count);
        try std.testing.expectEqual(@as(u32, 4), st.coop_mul_count);
        try std.testing.expectEqual(@as(u32, 0), st.umod_in_loops);
        try std.testing.expectEqual(@as(u32, 0), st.wg_v4u32_arrays);
        try std.testing.expectEqual(@as(u32, 0), st.wg_v4u32_stores);
        try std.testing.expectEqual(@as(u32, 0), st.coop_load_v4u32_count);
        const w_v4 = try buildInk2AttnPrefillWmmaV4(a);
        defer a.free(w_v4);
        const st_v4 = try validateDeepModule(a, w_v4, true);
        try std.testing.expectEqual(@as(u32, 32), st_v4.local_x);
        try std.testing.expectEqual(@as(u32, 8), st_v4.local_y);
        try std.testing.expectEqual(@as(u32, 1), st_v4.local_z);
        try std.testing.expectEqual(st.lds_bytes, st_v4.lds_bytes);
        try std.testing.expectEqual(@as(u64, 30080), st_v4.lds_bytes);
        try std.testing.expectEqual(st_v4.total_loops, st_v4.dont_unroll_loops);
        try std.testing.expect(st_v4.dont_unroll_loops >= 11);
        try std.testing.expectEqual(@as(u32, 9), st_v4.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 8), st_v4.sg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st_v4.sg_any_count);
        try std.testing.expectEqual(@as(u32, 9), st_v4.coop_load_count);
        try std.testing.expectEqual(@as(u32, 6), st_v4.coop_store_count);
        try std.testing.expectEqual(@as(u32, 4), st_v4.coop_mul_count);
        try std.testing.expectEqual(@as(u32, 0), st_v4.umod_in_loops);
        try std.testing.expectEqual(@as(u32, 2), st_v4.wg_v4u32_arrays);
        try std.testing.expectEqual(@as(u32, 4), st_v4.wg_v4u32_stores);
        try std.testing.expectEqual(@as(u32, 5), st_v4.coop_load_v4u32_count);
        try std.testing.expect(w_v4.len < w.len);
        const w_bn64 = try buildInk2AttnPrefillWmmaBn64(a);
        defer a.free(w_bn64);
        const st_bn64 = try validateDeepModule(a, w_bn64, true);
        try std.testing.expectEqual(@as(u32, 32), st_bn64.local_x);
        try std.testing.expectEqual(@as(u32, 8), st_bn64.local_y);
        try std.testing.expectEqual(@as(u32, 1), st_bn64.local_z);
        try std.testing.expectEqual(@as(u64, 32640), st_bn64.lds_bytes);
        try std.testing.expect(st_bn64.lds_bytes <= 32768);
        try std.testing.expectEqual(st_bn64.total_loops, st_bn64.dont_unroll_loops);
        try std.testing.expectEqual(@as(u32, 9), st_bn64.dont_unroll_loops);
        try std.testing.expectEqual(@as(u32, 11), st_bn64.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 8), st_bn64.sg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st_bn64.sg_any_count);
        try std.testing.expectEqual(@as(u32, 15), st_bn64.sg_shuffle_xor_count);
        try std.testing.expectEqual(@as(u32, 0), st_bn64.vec_extract_dyn_count);
        try std.testing.expectEqual(@as(u32, 10), st_bn64.coop_load_count);
        try std.testing.expectEqual(@as(u32, 7), st_bn64.coop_store_count);
        try std.testing.expectEqual(@as(u32, 5), st_bn64.coop_mul_count);
        try std.testing.expectEqual(@as(u32, 0), st_bn64.umod_in_loops);
        try std.testing.expectEqual(@as(u32, 4), st_bn64.umod_count);
        try std.testing.expectEqual(@as(u32, 2), st_bn64.wg_v4u32_arrays);
        try std.testing.expectEqual(@as(u32, 8), st_bn64.wg_v4u32_stores);
        try std.testing.expectEqual(@as(u32, 6), st_bn64.wg_v4u32_loads);
        try std.testing.expectEqual(@as(u32, 6), st_bn64.vec_times_scalar_count);
        try std.testing.expectEqual(@as(u32, 8), st_bn64.coop_load_v4u32_count);
        try std.testing.expectEqual(@as(u32, 7), st_bn64.coop_store_v4u32_count);
        try std.testing.expectEqual(@as(u32, 0), st_bn64.coop_load_u32_count);
        try std.testing.expectEqual(@as(u32, 0), st_bn64.coop_store_u32_count);
        const w_bm64 = try buildInk2AttnPrefillWmmaBm64(a);
        defer a.free(w_bm64);
        const st_bm64 = try validateDeepModule(a, w_bm64, true);
        try std.testing.expectEqual(@as(u32, 32), st_bm64.local_x);
        try std.testing.expectEqual(@as(u32, 4), st_bm64.local_y);
        try std.testing.expectEqual(@as(u32, 1), st_bm64.local_z);
        try std.testing.expect(st_bm64.lds_bytes <= 16384);
        try std.testing.expectEqual(@as(u32, 8), st_bm64.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st_bm64.umod_in_loops);
        if (try findSpirvValPath(a)) |tool| {
            defer a.free(tool);
            if (try spirvValSupportsCoopMatKhr(a, tool)) {
                try validateWithKhronosSpirvVal(a, tool, "attn_prefill_wmma", w);
                try validateWithKhronosSpirvVal(a, tool, "attn_prefill_wmma_v4", w_v4);
                try validateWithKhronosSpirvVal(a, tool, "attn_prefill_wmma_bn64", w_bn64);
                try validateWithKhronosSpirvVal(a, tool, "attn_prefill_wmma_bm64", w_bm64);
            }
        }
    }
    {
        const w = try buildInk2AttnDecode(a);
        defer a.free(w);
        const st = try validateDeepModule(a, w, false);
        try std.testing.expectEqual(@as(u32, 32), st.local_x);
        try std.testing.expectEqual(@as(u32, 4), st.local_y);
        try std.testing.expectEqual(@as(u32, 1), st.local_z);
        try std.testing.expectEqual(@as(u64, 6432), st.lds_bytes);
        try std.testing.expectEqual(@as(u32, 2), st.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st.sg_barrier_count);
        try std.testing.expectEqual(@as(u32, 2), st.total_loops);
        try std.testing.expectEqual(@as(u32, 0), st.umod_in_loops);
        try std.testing.expectEqual(@as(u32, 2), st.umod_count);
        if (try findSpirvValPath(a)) |tool| {
            defer a.free(tool);
            try validateWithKhronosSpirvVal(a, tool, "attn_decode", w);
        }
    }
    {
        const w = try buildInk2AttnRes(a);
        defer a.free(w);
        const st = try validateDeepModule(a, w, false);
        try std.testing.expectEqual(@as(u32, 256), st.local_x);
        try std.testing.expectEqual(@as(u32, 1), st.local_y);
        try std.testing.expectEqual(@as(u32, 1), st.local_z);
        try std.testing.expectEqual(@as(u64, 608), st.lds_bytes);
        try std.testing.expect(st.lds_bytes <= 10240);
        try std.testing.expectEqual(@as(u32, 15), st.psb_v4f32_loads);
        try std.testing.expectEqual(@as(u32, 6), st.psb_v4f32_stores);
        try std.testing.expectEqual(@as(u32, 3), st.psb_v2u32_stores);
        try std.testing.expectEqual(@as(u32, 9), st.dot_count);
        if (try findSpirvValPath(a)) |tool| {
            defer a.free(tool);
            try validateWithKhronosSpirvVal(a, tool, "attn_res", w);
        }
    }
    {
        const w = try buildInk2MoeGuSituQk4(a);
        defer a.free(w);
        const st = try validateDeepModule(a, w, false);
        try std.testing.expectEqual(@as(u32, 32), st.local_x);
        try std.testing.expectEqual(@as(u32, 4), st.local_y);
        try std.testing.expectEqual(@as(u32, 1), st.local_z);
        try std.testing.expectEqual(@as(u64, 0), st.lds_bytes);
        try std.testing.expectEqual(@as(u32, 0), st.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st.sg_barrier_count);
        try std.testing.expectEqual(st.total_loops, st.dont_unroll_loops);
        try std.testing.expect(st.dont_unroll_loops >= 2);
    }
    {
        const spv_tool = try findSpirvValPath(a);
        defer if (spv_tool) |t| a.free(t);
        const qkv_specs = .{
            .{ buildInk2LoopNormPairQkvF16, "loop_norm_pair_qkv_f16", @as(u32, 0), @as(u32, 36) },
            .{ buildInk2LoopNormPairQkvF32, "loop_norm_pair_qkv_f32", @as(u32, 36), @as(u32, 0) },
        };
        inline for (qkv_specs) |spec| {
            const w = try spec[0](a);
            defer a.free(w);
            const st = try validateDeepModule(a, w, false);
            try std.testing.expectEqual(@as(u32, 256), st.local_x);
            try std.testing.expectEqual(@as(u32, 1), st.local_y);
            try std.testing.expectEqual(@as(u32, 1), st.local_z);
            try std.testing.expectEqual(@as(u64, 512), st.lds_bytes);
            try std.testing.expectEqual(@as(u32, 0), st.sg_barrier_count);
            try std.testing.expect(st.wg_barrier_count >= 12);
            try std.testing.expectEqual(@as(u32, 34), st.psb_v4f32_loads);
            try std.testing.expectEqual(spec[2], st.psb_v4f32_stores);
            try std.testing.expectEqual(spec[3], st.psb_v2u32_stores);
            try std.testing.expectEqual(@as(u32, 24), st.dot_count);
            if (spv_tool) |tool| {
                try validateWithKhronosSpirvVal(a, tool, spec[1], w);
            }
        }
    }
    {
        const w = try buildInk2LoopMessages(a);
        defer a.free(w);
        const st = try validateDeepModule(a, w, false);
        try std.testing.expectEqual(@as(u32, 256), st.local_x);
        try std.testing.expectEqual(@as(u32, 1), st.local_y);
        try std.testing.expectEqual(@as(u32, 1), st.local_z);
        try std.testing.expectEqual(@as(u64, 20488), st.lds_bytes);
        try std.testing.expect(st.dont_unroll_loops >= 2);
        try std.testing.expect(st.wg_barrier_count >= 5);
    }
    {
        const spv_tool = try findSpirvValPath(a);
        defer if (spv_tool) |t| a.free(t);
        const pair_specs = .{
            .{ buildInk2LoopNormPair, "loop_norm_pair", @as(u32, 5), @as(u32, 0) },
            .{ buildInk2LoopNormPairF16, "loop_norm_pair_f16", @as(u32, 0), @as(u32, 5) },
        };
        inline for (pair_specs) |spec| {
            const w = try spec[0](a);
            defer a.free(w);
            const st = try validateDeepModule(a, w, false);
            try std.testing.expectEqual(@as(u32, 256), st.local_x);
            try std.testing.expectEqual(@as(u32, 1), st.local_y);
            try std.testing.expectEqual(@as(u32, 1), st.local_z);
            try std.testing.expectEqual(@as(u64, 256), st.lds_bytes);
            try std.testing.expectEqual(@as(u32, 15), st.psb_v4f32_loads);
            try std.testing.expectEqual(spec[2], st.psb_v4f32_stores);
            try std.testing.expectEqual(spec[3], st.psb_v2u32_stores);
            try std.testing.expectEqual(@as(u32, 8), st.dot_count);
            if (spv_tool) |tool| {
                try validateWithKhronosSpirvVal(a, tool, spec[1], w);
            }
        }
    }
    {
        const w = try buildInk2MoeDownCombineQk4_128(a);
        defer a.free(w);
        const st = try validateDeepModule(a, w, false);
        try std.testing.expectEqual(@as(u32, 32), st.local_x);
        try std.testing.expectEqual(@as(u32, 4), st.local_y);
        try std.testing.expectEqual(@as(u32, 1), st.local_z);
        try std.testing.expectEqual(@as(u64, 0), st.lds_bytes);
        try std.testing.expectEqual(@as(u32, 0), st.wg_barrier_count);
    }
    {
        const w = try buildInk2ArgmaxStage0(a);
        defer a.free(w);
        const st = try validateDeepModule(a, w, false);
        try std.testing.expectEqual(@as(u32, 256), st.local_x);
        try std.testing.expectEqual(@as(u32, 1), st.local_y);
        try std.testing.expectEqual(@as(u32, 1), st.local_z);
        try std.testing.expectEqual(@as(u64, 2048), st.lds_bytes);
        try std.testing.expectEqual(@as(u32, 9), st.wg_barrier_count);
    }
    {
        const w = try buildInk2ArgmaxStage1(a);
        defer a.free(w);
        const st = try validateDeepModule(a, w, false);
        try std.testing.expectEqual(@as(u32, 64), st.local_x);
        try std.testing.expectEqual(@as(u32, 1), st.local_y);
        try std.testing.expectEqual(@as(u32, 1), st.local_z);
        try std.testing.expectEqual(@as(u64, 512), st.lds_bytes);
        try std.testing.expectEqual(@as(u32, 7), st.wg_barrier_count);
    }
    {
        try std.testing.expectEqual(@as(u32, 128), SHORT_CONV_PREFILL_TILE_C);
        try std.testing.expectEqual(@as(u32, 32), SHORT_CONV_PREFILL_TILE_R);
        const conv_specs = .{
            .{ buildInk2ShortConvPrefill, "short_conv_prefill", @as(u32, 1) },
            .{ buildInk2ShortConvAttnPartialPrefill, "short_conv_attn_partial_prefill", @as(u32, 3) },
            .{ buildInk2ShortConvMlpPartialPrefill, "short_conv_mlp_partial_prefill", @as(u32, 1) },
        };
        const spv_tool = try findSpirvValPath(a);
        defer if (spv_tool) |t| a.free(t);
        inline for (conv_specs) |spec| {
            const w = try spec[0](a);
            defer a.free(w);
            const st = try validateDeepModule(a, w, false);
            try std.testing.expectEqual(@as(u32, 32), st.local_x);
            try std.testing.expectEqual(@as(u32, 4), st.local_y);
            try std.testing.expectEqual(@as(u32, 1), st.local_z);
            try std.testing.expectEqual(@as(u64, 0), st.lds_bytes);
            try std.testing.expectEqual(@as(u32, 0), st.wg_barrier_count);
            try std.testing.expectEqual(@as(u32, 0), st.sg_barrier_count);
            try std.testing.expect(st.psb_v4f32_loads >= 12);
            try std.testing.expectEqual(spec[2], st.psb_v4f32_stores);
            if (spv_tool) |tool| {
                try validateWithKhronosSpirvVal(a, tool, spec[1], w);
            }
        }
    }
    {
        const w = try buildInk2ShortConvHistUpdate(a);
        defer a.free(w);
        const st = try validateDeepModule(a, w, false);
        try std.testing.expectEqual(@as(u32, 256), st.local_x);
        try std.testing.expectEqual(@as(u32, 1), st.local_y);
        try std.testing.expectEqual(@as(u32, 1), st.local_z);
        try std.testing.expectEqual(@as(u64, 0), st.lds_bytes);
        try std.testing.expectEqual(@as(u32, 0), st.wg_barrier_count);
    }
    {
        const w_f32 = try buildInk2MoeUnbucketCombine(a);
        defer a.free(w_f32);
        const st_f32 = try validateDeepModule(a, w_f32, false);
        try std.testing.expectEqual(@as(u32, 64), st_f32.local_x);
        try std.testing.expectEqual(@as(u32, 1), st_f32.local_y);
        try std.testing.expectEqual(@as(u32, 1), st_f32.local_z);
        try std.testing.expectEqual(@as(u64, 0), st_f32.lds_bytes);
        try std.testing.expectEqual(@as(u32, 0), st_f32.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st_f32.sg_barrier_count);
        const w_f16 = try buildInk2MoeUnbucketCombineF16(a);
        defer a.free(w_f16);
        const st_f16 = try validateDeepModule(a, w_f16, false);
        try std.testing.expectEqual(@as(u32, 32), st_f16.local_x);
        try std.testing.expectEqual(@as(u32, 1), st_f16.local_y);
        try std.testing.expectEqual(@as(u32, 1), st_f16.local_z);
        try std.testing.expectEqual(@as(u64, 0), st_f16.lds_bytes);
        try std.testing.expectEqual(@as(u32, 0), st_f16.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st_f16.sg_barrier_count);
        try std.testing.expectEqual(@as(u32, 10), st_f16.psb_v4u32_loads);
        try std.testing.expectEqual(@as(u32, 2), st_f16.psb_v4f32_loads);
        try std.testing.expectEqual(@as(u32, 2), st_f16.psb_v4f32_stores);
        // Verify all 10 v4u32 loads (2x inv_pos + 8x down gathers) are issued before the first unpack_half_2x16.
        var v4u32_ty: u32 = 0;
        var u32_ty: u32 = 0;
        var v4_loads_before_unpack: u32 = 0;
        var seen_unpack = false;
        var p_idx: usize = 5;
        while (p_idx < w_f16.len) {
            const hdr = w_f16[p_idx];
            const wc: usize = hdr >> 16;
            const op: u16 = @truncate(hdr);
            if (op == spv.Op.type_int and wc >= 4 and w_f16[p_idx + 2] == 32 and w_f16[p_idx + 3] == 0) {
                u32_ty = w_f16[p_idx + 1];
            } else if (op == spv.Op.type_vector and wc >= 4 and w_f16[p_idx + 2] == u32_ty and w_f16[p_idx + 3] == 4) {
                v4u32_ty = w_f16[p_idx + 1];
            } else if (op == spv.Op.load and wc >= 4 and w_f16[p_idx + 1] == v4u32_ty and !seen_unpack) {
                v4_loads_before_unpack += 1;
            } else if (op == spv.Op.ext_inst and wc >= 5 and w_f16[p_idx + 4] == spv.Glsl.unpack_half_2x16) {
                seen_unpack = true;
            }
            p_idx += wc;
        }
        try std.testing.expect(seen_unpack);
        try std.testing.expectEqual(@as(u32, 10), v4_loads_before_unpack);
        const w_rms = try buildInk2RmsNormF16InOut(a);
        defer a.free(w_rms);
        const st_rms = try validateDeepModule(a, w_rms, false);
        try std.testing.expectEqual(@as(u32, 256), st_rms.local_x);
        try std.testing.expectEqual(@as(u32, 1), st_rms.local_y);
        try std.testing.expectEqual(@as(u32, 1), st_rms.local_z);
        try std.testing.expectEqual(@as(u64, 32), st_rms.lds_bytes);
        try std.testing.expectEqual(@as(u32, 1), st_rms.wg_barrier_count);
        try std.testing.expectEqual(@as(u32, 0), st_rms.sg_barrier_count);
        try std.testing.expectEqual(@as(u32, 5), st_rms.sg_shuffle_xor_count);
        try std.testing.expectEqual(@as(u32, 2), st_rms.psb_v4u32_loads);
        try std.testing.expectEqual(@as(u32, 1), st_rms.psb_v4u32_stores);
        try std.testing.expectEqual(@as(u32, 2), st_rms.psb_v4f32_loads);
        if (try findSpirvValPath(a)) |tool| {
            defer a.free(tool);
            try validateWithKhronosSpirvVal(a, tool, "moe_unbucket_f32", w_f32);
            try validateWithKhronosSpirvVal(a, tool, "moe_unbucket_f16", w_f16);
            try validateWithKhronosSpirvVal(a, tool, "rms_norm_f16_in_out", w_rms);
        }
    }
    try std.testing.expectEqual(@as(u32, 0), maxBucketTiles(0, 8));
    try std.testing.expectEqual(@as(u32, 128), maxBucketTiles(16, 8));
    try std.testing.expectEqual(@as(u32, 192), maxBucketTiles(128, 8));
    try std.testing.expectEqual(@as(u32, 256), maxBucketTiles(256, 8));
}

test "qk3_128 v2 packed-3-bit chunk roundtrip all 32 indices and v4u32 offsets" {
    // Pack a full 56-byte tile (14 u32 words) and verify v4u32 extraction at offsets {0, 12, 28, 40}.
    var q_all: [128]u32 = undefined;
    for (0..128) |i| {
        q_all[i] = @intCast((i * 5 + 3) & 7);
    }
    const hdr0: u32 = 0x3C00_3800;
    const hdr1: u32 = 0xBC00_4000;
    var tile: [14]u32 = @splat(0);
    tile[0] = hdr0;
    tile[7] = hdr1;
    const chunk_word_starts = [4]usize{ 1, 4, 8, 11 };
    for (0..4) |c| {
        const qs = q_all[c * 32 .. (c + 1) * 32];
        var w0: u32 = 0;
        var w1: u32 = 0;
        var w2: u32 = 0;
        for (0..10) |i| {
            w0 |= (qs[i] & 7) << @intCast(3 * i);
            w1 |= (qs[10 + i] & 7) << @intCast(3 * i);
            w2 |= (qs[20 + i] & 7) << @intCast(3 * i);
        }
        w0 |= (qs[30] & 3) << 30;
        w1 |= (qs[31] & 3) << 30;
        w2 |= ((qs[30] >> 2) & 1) << 30;
        w2 |= ((qs[31] >> 2) & 1) << 31;
        tile[chunk_word_starts[c] + 0] = w0;
        tile[chunk_word_starts[c] + 1] = w1;
        tile[chunk_word_starts[c] + 2] = w2;
    }
    const byte_offs = [4]u32{ 0, 12, 28, 40 };
    var v4_x: [4]u32 = undefined;
    for (0..4) |c| {
        const expected_off: u32 = @intCast((c >> 1) * 28 + (c & 1) * 12);
        try std.testing.expectEqual(byte_offs[c], expected_off);
        const w0_idx = expected_off / 4;
        v4_x[c] = tile[w0_idx];
        const w0 = tile[w0_idx + 1];
        const w1 = tile[w0_idx + 2];
        const w2 = tile[w0_idx + 3];
        for (0..32) |idx| {
            const got: u32 = if (idx < 10)
                (w0 >> @intCast(idx * 3)) & 7
            else if (idx < 20)
                (w1 >> @intCast((idx - 10) * 3)) & 7
            else if (idx < 30)
                (w2 >> @intCast((idx - 20) * 3)) & 7
            else if (idx == 30)
                (w0 >> 30) | (((w2 >> 28) & 4))
            else
                (w1 >> 30) | (((w2 >> 29) & 4));
            try std.testing.expectEqual(q_all[c * 32 + idx], got);
        }
    }
    try std.testing.expectEqual(hdr0, v4_x[0]);
    try std.testing.expectEqual(hdr1, v4_x[2]);
    // Exhaustively check all 64 (q[30], q[31]) pairs across 0..7.
    for (0..8) |q30| {
        for (0..8) |q31| {
            const w0: u32 = (@as(u32, @intCast(q30)) & 3) << 30;
            const w1: u32 = (@as(u32, @intCast(q31)) & 3) << 30;
            const w2: u32 = (((@as(u32, @intCast(q30)) >> 2) & 1) << 30) | (((@as(u32, @intCast(q31)) >> 2) & 1) << 31);
            const got30: u32 = (w0 >> 30) | ((w2 >> 28) & 4);
            const got31: u32 = (w1 >> 30) | ((w2 >> 29) & 4);
            try std.testing.expectEqual(@as(u32, @intCast(q30)), got30);
            try std.testing.expectEqual(@as(u32, @intCast(q31)), got31);
        }
    }
}
