//! Part 7 of 9 of inkling2.zig: tests.
const gpu = @import("gpu.zig");
const kink2 = @import("kernels_inkling2.zig");
const kprefill = @import("kernels_inkling2_prefill.zig");
const km4 = @import("kernels_inkling2_m4.zig");
const kdsp = @import("kernels_dspark.zig");
const dspark = @import("dspark.zig");
const BufferRef = gpu.BufferRef;
const Pipeline = gpu.Pipeline;
const ceilDiv = kink2.ceilDiv;
const DEFAULT_DSPARK_GAMMA = @import("inkling2_01.zig").DEFAULT_DSPARK_GAMMA;
const DispatchConfig = @import("inkling2_02.zig").DispatchConfig;
const DispatchEnv = @import("inkling2_01.zig").DispatchEnv;
const FFN_INTERMEDIATE = @import("inkling2_01.zig").FFN_INTERMEDIATE;
const GATE_RANK = @import("inkling2_01.zig").GATE_RANK;
const HIDDEN_SIZE = @import("inkling2_01.zig").HIDDEN_SIZE;
const Inkling2Model = @import("inkling2_05.zig").Inkling2Model;
const MAX_PREFILL_CHUNK = @import("inkling2_01.zig").MAX_PREFILL_CHUNK;
const PipeFlags = @import("inkling2_01.zig").PipeFlags;
const Pipelines = @import("inkling2_04.zig").Pipelines;
const TOP_K = @import("inkling2_01.zig").TOP_K;
const align256 = @import("inkling2_02.zig").align256;
const computeOptimalDraftCountGamma = @import("inkling2_01.zig").computeOptimalDraftCountGamma;
const computeSafeReachEarlyExitThresh = @import("inkling2_01.zig").computeSafeReachEarlyExitThresh;
const std = @import("inkling2_01.zig").std;
const useAttnBn64 = @import("inkling2_01.zig").useAttnBn64;
const useAttnPrepPrefill = @import("inkling2_01.zig").useAttnPrepPrefill;
const useBgemvF16Act = @import("inkling2_01.zig").useBgemvF16Act;
const useDsparkOverlap = @import("inkling2_01.zig").useDsparkOverlap;
const useLoopCtrlQkvBlend = @import("inkling2_01.zig").useLoopCtrlQkvBlend;

test "inkling2 wave 20 m16_v4, attn_bn64, dispatch config, and dspark targetRefs invariants" {
    try std.testing.expect(useAttnBn64(null, true));
    try std.testing.expect(useAttnBn64("1", true));
    try std.testing.expect(useAttnBn64("", true));
    try std.testing.expect(useAttnBn64("invalid", true));
    try std.testing.expect(!useAttnBn64("0", true));
    try std.testing.expect(!useAttnBn64(" 0\r\n", true));
    try std.testing.expect(!useAttnBn64(null, false));
    try std.testing.expect(!useAttnBn64("1", false));

    try std.testing.expect(@hasField(Pipelines, "gemm_wmma_qk4_m16_v4"));
    try std.testing.expect(@hasField(Pipelines, "attn_prefill_wmma_bn64"));
    try std.testing.expect(@hasField(PipeFlags, "has_m16_v4"));
    try std.testing.expect(@hasField(PipeFlags, "has_attn_bn64"));
    try std.testing.expect(@hasField(DispatchEnv, "attn_bn64_env"));
    try std.testing.expect(@hasField(DispatchConfig, "use_attn_bn64"));
    try std.testing.expect(@hasField(DispatchConfig, "use_m16_v4"));

    const pf_all = PipeFlags{
        .has_m16_v4 = true,
        .has_attn_bn64 = true,
    };
    const cfg_def = DispatchConfig.resolve(.{}, pf_all, 512, 0);
    try std.testing.expect(cfg_def.use_lds_v4);
    try std.testing.expect(cfg_def.use_m16_v4);
    try std.testing.expect(cfg_def.use_attn_bn64);

    const cfg_no_bn64 = DispatchConfig.resolve(.{ .attn_bn64_env = "0" }, pf_all, 512, 0);
    try std.testing.expect(cfg_no_bn64.use_lds_v4);
    try std.testing.expect(cfg_no_bn64.use_m16_v4);
    try std.testing.expect(!cfg_no_bn64.use_attn_bn64);

    const cfg_no_v4 = DispatchConfig.resolve(.{ .lds_v4 = "0" }, pf_all, 8, 28);
    try std.testing.expect(!cfg_no_v4.use_lds_v4);
    try std.testing.expect(!cfg_no_v4.use_m16_v4);
    try std.testing.expect(cfg_no_v4.use_attn_bn64);

    const cfg_missing = DispatchConfig.resolve(.{}, .{}, 512, 0);
    try std.testing.expect(cfg_missing.use_lds_v4);
    try std.testing.expect(!cfg_missing.use_m16_v4);
    try std.testing.expect(!cfg_missing.use_attn_bn64);

    var dummy_ctx: gpu.Context = undefined;
    const p_m16 = Pipeline{ .handle = 101 };
    const p_m16_v4 = Pipeline{ .handle = 102 };
    const p_attn = Pipeline{ .handle = 201 };
    const p_attn_v4 = Pipeline{ .handle = 202 };
    const p_attn_bn64 = Pipeline{ .handle = 203 };
    const p_gemv = Pipeline{ .handle = 301 };

    var pipes = Pipelines{
        .ctx = &dummy_ctx,
        .gemv_qk4 = p_gemv,
        .gemm_wmma_qk4_m16 = p_m16,
        .gemm_wmma_qk4_m16_v4 = p_m16_v4,
        .attn_prefill_wmma = p_attn,
        .attn_prefill_wmma_v4 = p_attn_v4,
        .attn_prefill_wmma_bn64 = p_attn_bn64,
    };
    const flags = pipes.flags();
    try std.testing.expect(flags.has_m16_v4);
    try std.testing.expect(flags.has_attn_bn64);

    var model = Inkling2Model{
        .a = std.testing.allocator,
        .ctx = &dummy_ctx,
        .w = .{ .a = std.testing.allocator, .ctx = &dummy_ctx },
        .p = pipes,
        .max_context = 4096,
        .local_ring = 512,
        .global_ring = 4096,
        .use_wmma = true,
        .use_tfq3 = false,
        .cur_cfg = DispatchConfig.resolve(.{}, flags, 8, 0),
    };

    try std.testing.expectEqual(@as(?u64, 102), if (model.selectM16Pipe()) |x| x.handle else null);
    try std.testing.expectEqual(@as(?u64, 102), if (model.targetRefs().gemm_wmma_qk4_m16) |x| x.handle else null);
    try std.testing.expectEqual(@as(?u64, 203), if (model.selectAttnPrefillPipe()) |x| x.handle else null);

    model.cur_cfg = DispatchConfig.resolve(.{ .lds_v4 = "0" }, flags, 8, 0);
    try std.testing.expectEqual(@as(?u64, 101), if (model.selectM16Pipe()) |x| x.handle else null);
    try std.testing.expectEqual(@as(?u64, 101), if (model.targetRefs().gemm_wmma_qk4_m16) |x| x.handle else null);
    try std.testing.expectEqual(@as(?u64, 203), if (model.selectAttnPrefillPipe()) |x| x.handle else null);

    model.cur_cfg = DispatchConfig.resolve(.{ .attn_bn64_env = "0" }, flags, 512, 0);
    try std.testing.expectEqual(@as(?u64, 202), if (model.selectAttnPrefillPipe()) |x| x.handle else null);

    model.cur_cfg = DispatchConfig.resolve(.{ .attn_bn64_env = "0", .lds_v4 = "0" }, flags, 512, 0);
    try std.testing.expectEqual(@as(?u64, 201), if (model.selectAttnPrefillPipe()) |x| x.handle else null);

    model.p.gemm_wmma_qk4_m16_v4 = null;
    model.cur_cfg = DispatchConfig.resolve(.{}, model.p.flags(), 8, 0);
    try std.testing.expect(!model.cur_cfg.use_m16_v4);
    try std.testing.expectEqual(@as(?u64, 101), if (model.selectM16Pipe()) |x| x.handle else null);
    try std.testing.expectEqual(@as(?u64, 101), if (model.targetRefs().gemm_wmma_qk4_m16) |x| x.handle else null);

    model.p.attn_prefill_wmma = null;
    model.p.attn_prefill_wmma_v4 = null;
    model.p.attn_prefill_wmma_bn64 = p_attn_bn64;
    model.cur_cfg = DispatchConfig.resolve(.{}, model.p.flags(), 512, 0);
    try std.testing.expect(model.cur_cfg.use_attn_bn64);
    try std.testing.expectEqual(@as(?u64, 203), if (model.selectAttnPrefillPipe()) |x| x.handle else null);
    model.cur_cfg = DispatchConfig.resolve(.{ .attn_bn64_env = "0" }, model.p.flags(), 512, 0);
    try std.testing.expectEqual(@as(?Pipeline, null), model.selectAttnPrefillPipe());

    pipes.gemm_wmma_qk4_m16_v4 = null;
    pipes.attn_prefill_wmma_bn64 = null;
    try std.testing.expect(!pipes.flags().has_m16_v4);
    try std.testing.expect(!pipes.flags().has_attn_bn64);
}

test "wave20b computeSafeReachEarlyExitThresh and lossless optimal draft count proof" {
    // 1. Custom threshold env always preserves 0.05 GPU floor; blank/whitespace falls through to gamma mode.
    try std.testing.expectEqual(kdsp.REACH_EARLY_EXIT_THRESH_F32, computeSafeReachEarlyExitThresh("0.55", null));
    try std.testing.expectEqual(kdsp.REACH_EARLY_EXIT_THRESH_F32, computeSafeReachEarlyExitThresh("0.0", "1.7"));
    try std.testing.expectEqual(kdsp.REACH_EARLY_EXIT_THRESH_F32, computeSafeReachEarlyExitThresh(" 0.10\n", "2.0"));

    // 2. Gamma < 1.0 preserves 0.05 floor; gamma >= 1.0 computes safe clamped threshold in [0.05, 0.38].
    try std.testing.expectEqual(kdsp.REACH_EARLY_EXIT_THRESH_F32, computeSafeReachEarlyExitThresh(null, "0.5"));
    try std.testing.expectEqual(kdsp.REACH_EARLY_EXIT_THRESH_F32, computeSafeReachEarlyExitThresh(null, "0.99"));
    const t_def = computeSafeReachEarlyExitThresh(null, null);
    try std.testing.expectEqual(t_def, computeSafeReachEarlyExitThresh("", ""));
    try std.testing.expectEqual(t_def, computeSafeReachEarlyExitThresh(" \t\r\n", "nan"));
    try std.testing.expect(t_def >= 0.37 and t_def <= 0.38);
    try std.testing.expect(std.math.pow(f32, t_def, DEFAULT_DSPARK_GAMMA) < @as(f32, 4.1 / 19.5));

    const t_g1 = computeSafeReachEarlyExitThresh(null, "1.0");
    try std.testing.expectApproxEqAbs(@as(f32, 4.1 / 19.5 - 0.02), t_g1, 1e-6);
    try std.testing.expectEqual(@as(f32, 0.38), computeSafeReachEarlyExitThresh(null, "2.0"));
    try std.testing.expectEqual(@as(f32, 0.38), computeSafeReachEarlyExitThresh(null, "2.5"));
    try std.testing.expectEqual(@as(f32, 0.38), computeSafeReachEarlyExitThresh(null, "4.0"));

    // 3. Exhaustive lossless proof across 2,000+ random and adversarial edge sequences for gamma = 1.0, 1.4, 1.7, 2.0, 2.5.
    const GammaCase = struct { g: f32, env: []const u8 };
    const gamma_cases = [_]GammaCase{
        .{ .g = 1.0, .env = "1.0" },
        .{ .g = 1.4, .env = "1.4" },
        .{ .g = 1.7, .env = "1.7" },
        .{ .g = 2.0, .env = "2.0" },
        .{ .g = 2.5, .env = "2.5" },
    };

    var rng: u32 = 0x20B7_4D91;
    const nextU32 = struct {
        pub fn f(s: *u32) u32 {
            s.* = s.* *% 1664525 +% 1013904223;
            return s.*;
        }
    }.f;
    const nextUnit = struct {
        pub fn f(s: *u32) f32 {
            return @as(f32, @floatFromInt(nextU32(s) >> 8)) / 16777216.0;
        }
    }.f;
    const applyGpuEarlyExit = struct {
        pub fn f(probs: [kdsp.MAX_DRAFT_DEPTH]f32, thresh: f32) [kdsp.MAX_DRAFT_DEPTH]f32 {
            var out: [kdsp.MAX_DRAFT_DEPTH]f32 = probs;
            var reach: f32 = 1.0;
            for (0..kdsp.MAX_DRAFT_DEPTH) |s| {
                if (s > 0 and reach < thresh) {
                    out[s] = 0.0;
                    continue;
                }
                const prev_reach: f32 = if (s == 0) 1.0 else reach;
                reach = prev_reach * probs[s];
            }
            return out;
        }
    }.f;

    var total_checked: usize = 0;
    var total_early_exited: usize = 0;
    for (gamma_cases) |gc| {
        const thresh = computeSafeReachEarlyExitThresh(null, gc.env);
        try std.testing.expect(thresh >= kdsp.REACH_EARLY_EXIT_THRESH_F32 and thresh <= 0.38);
        try std.testing.expect(std.math.pow(f32, thresh, gc.g) < @as(f32, 4.1 / 19.5));

        const edge_seqs = [_][kdsp.MAX_DRAFT_DEPTH]f32{
            .{ 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 },
            .{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 },
            .{ thresh - 1e-6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 },
            .{ thresh, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 },
            .{ thresh + 1e-6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 },
            .{ 0.99, thresh - 1e-5, 1.0, 1.0, 1.0, 1.0, 1.0 },
            .{ 0.99, 0.99, 0.99, thresh - 1e-5, 1.0, 1.0, 1.0 },
            .{ 0.5, 0.5, 1.0, 1.0, 1.0, 1.0, 1.0 },
            .{ 0.95, 0.95, 0.25, 1.0, 1.0, 1.0, 1.0 },
            .{ 0.20, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99 },
        };
        for (edge_seqs) |seq| {
            const trunc = applyGpuEarlyExit(seq, thresh);
            const k_full = computeOptimalDraftCountGamma(&seq, gc.g);
            const k_trunc = computeOptimalDraftCountGamma(&trunc, gc.g);
            try std.testing.expectEqual(k_full, k_trunc);
            total_checked += 1;
        }

        for (0..400) |iter| {
            var seq: [kdsp.MAX_DRAFT_DEPTH]f32 = undefined;
            const mode = iter % 4;
            for (0..kdsp.MAX_DRAFT_DEPTH) |s| {
                seq[s] = switch (mode) {
                    0 => nextUnit(&rng),
                    1 => if (s < 3) 0.5 + 0.5 * nextUnit(&rng) else if (s == 3) nextUnit(&rng) * thresh else 1.0,
                    2 => std.math.clamp(thresh + (nextUnit(&rng) - 0.5) * 0.2, 0.0, 1.0),
                    else => if (s == 0) nextUnit(&rng) * 0.6 else 0.95 + 0.05 * nextUnit(&rng),
                };
            }
            const trunc = applyGpuEarlyExit(seq, thresh);
            if (!std.mem.eql(f32, &seq, &trunc)) total_early_exited += 1;
            const k_full = computeOptimalDraftCountGamma(&seq, gc.g);
            const k_trunc = computeOptimalDraftCountGamma(&trunc, gc.g);
            try std.testing.expectEqual(k_full, k_trunc);
            total_checked += 1;
        }
    }
    try std.testing.expect(total_checked >= 2050);
    try std.testing.expect(total_early_exited > 500);
}

test "inkling2 wave 21 toggles, dispatch config, pipelines, and scratch invariants" {
    try std.testing.expect(useLoopCtrlQkvBlend(null, true, true));
    try std.testing.expect(useLoopCtrlQkvBlend("1", true, true));
    try std.testing.expect(useLoopCtrlQkvBlend("", true, true));
    try std.testing.expect(useLoopCtrlQkvBlend("invalid", true, true));
    try std.testing.expect(!useLoopCtrlQkvBlend("0", true, true));
    try std.testing.expect(!useLoopCtrlQkvBlend(" 0\r\n", true, true));
    try std.testing.expect(!useLoopCtrlQkvBlend(null, false, true));
    try std.testing.expect(!useLoopCtrlQkvBlend("1", false, true));
    try std.testing.expect(!useLoopCtrlQkvBlend(null, true, false));
    try std.testing.expect(!useLoopCtrlQkvBlend("1", true, false));

    try std.testing.expect(!useAttnPrepPrefill(null, 0, true));
    try std.testing.expect(!useAttnPrepPrefill(null, 1, true));
    try std.testing.expect(!useAttnPrepPrefill(null, 16, true));
    try std.testing.expect(!useAttnPrepPrefill("1", 31, true));
    try std.testing.expect(useAttnPrepPrefill(null, 32, true));
    try std.testing.expect(useAttnPrepPrefill(null, 512, true));
    try std.testing.expect(useAttnPrepPrefill("1", 2048, true));
    try std.testing.expect(useAttnPrepPrefill("", 32, true));
    try std.testing.expect(useAttnPrepPrefill("invalid", 64, true));
    try std.testing.expect(!useAttnPrepPrefill("0", 32, true));
    try std.testing.expect(!useAttnPrepPrefill(" 0\r\n", 512, true));
    try std.testing.expect(!useAttnPrepPrefill(null, 512, false));
    try std.testing.expect(!useAttnPrepPrefill("1", 512, false));

    try std.testing.expect(useBgemvF16Act(null, true, true, true));
    try std.testing.expect(useBgemvF16Act("1", true, true, true));
    try std.testing.expect(useBgemvF16Act("", true, true, true));
    try std.testing.expect(useBgemvF16Act("invalid", true, true, true));
    try std.testing.expect(!useBgemvF16Act("0", true, true, true));
    try std.testing.expect(!useBgemvF16Act(" 0\r\n", true, true, true));
    try std.testing.expect(!useBgemvF16Act("1", false, true, true));
    try std.testing.expect(!useBgemvF16Act("1", true, false, true));
    try std.testing.expect(!useBgemvF16Act("1", true, true, false));

    try std.testing.expect(useDsparkOverlap(null));
    try std.testing.expect(useDsparkOverlap("1"));
    try std.testing.expect(useDsparkOverlap(""));
    try std.testing.expect(useDsparkOverlap("invalid"));
    try std.testing.expect(!useDsparkOverlap("0"));
    try std.testing.expect(!useDsparkOverlap(" 0\r\n"));

    try std.testing.expect(@hasField(Pipelines, "loop_ctrl_up_blend_qkv_k64_v4"));
    try std.testing.expect(@hasField(Pipelines, "attn_prep_prefill"));
    try std.testing.expect(@hasField(Pipelines, "moe_bucket_gemv_gu_situ_f16_m4"));
    try std.testing.expect(@hasField(Pipelines, "moe_bucket_gemv_down_f16_in_m4"));
    try std.testing.expect(@hasField(PipeFlags, "has_loop_ctrl_qkv_k64_v4"));
    try std.testing.expect(@hasField(PipeFlags, "has_attn_prep_prefill"));
    try std.testing.expect(@hasField(PipeFlags, "has_bgemv_gu_f16_m4"));
    try std.testing.expect(@hasField(PipeFlags, "has_bgemv_dn_f16_in_m4"));
    try std.testing.expect(@hasField(DispatchEnv, "qkv_blend"));
    try std.testing.expect(@hasField(DispatchEnv, "attn_prep_prefill"));
    try std.testing.expect(@hasField(DispatchEnv, "bgemv_f16_act"));
    try std.testing.expect(@hasField(DispatchConfig, "use_qkv_blend"));
    try std.testing.expect(@hasField(DispatchConfig, "use_attn_prep_prefill"));
    try std.testing.expect(@hasField(DispatchConfig, "use_bgemv_f16_act"));

    var dummy_ctx: gpu.Context = undefined;
    var pipes = Pipelines{
        .ctx = &dummy_ctx,
        .loop_ctrl_up_blend_qkv_k64_v4 = .{ .handle = 401 },
        .attn_prep_prefill = .{ .handle = 402 },
        .moe_bucket_gemv_gu_situ_m4 = .{ .handle = 403 },
        .moe_bucket_gemv_down_f16_m4 = .{ .handle = 404 },
        .moe_bucket_gemv_gu_situ_f16_m4 = .{ .handle = 405 },
        .moe_bucket_gemv_down_f16_in_m4 = .{ .handle = 406 },
        .moe_bucket_gemv_down_atomic = .{ .handle = 407 },
        .moe_unbucket_combine_f16 = .{ .handle = 408 },
    };
    const pf = pipes.flags();
    try std.testing.expect(pf.has_loop_ctrl_qkv_k64_v4);
    try std.testing.expect(pf.has_attn_prep_prefill);
    try std.testing.expect(pf.has_bgemv_m4);
    try std.testing.expect(pf.has_bgemv_gu_f16_m4);
    try std.testing.expect(pf.has_bgemv_dn_f16_in_m4);
    try std.testing.expect(pf.has_unbucket_f16);

    const cfg_pref = DispatchConfig.resolve(.{}, pf, 512, 0);
    try std.testing.expect(cfg_pref.use_qkv_blend);
    try std.testing.expect(cfg_pref.use_attn_prep_prefill);
    try std.testing.expect(cfg_pref.use_bgemv_m4);
    try std.testing.expect(cfg_pref.use_bgemv_f16_act);

    const cfg_r31 = DispatchConfig.resolve(.{}, pf, 31, 0);
    try std.testing.expect(cfg_r31.use_qkv_blend);
    try std.testing.expect(!cfg_r31.use_attn_prep_prefill);
    try std.testing.expect(cfg_r31.use_bgemv_f16_act);

    const cfg_r32 = DispatchConfig.resolve(.{}, pf, 32, 0);
    try std.testing.expect(cfg_r32.use_attn_prep_prefill);

    const cfg_no_v4 = DispatchConfig.resolve(.{ .lds_v4 = "0" }, pf, 512, 0);
    try std.testing.expect(!cfg_no_v4.use_qkv_blend);
    try std.testing.expect(cfg_no_v4.use_attn_prep_prefill);
    try std.testing.expect(cfg_no_v4.use_bgemv_f16_act);

    const cfg_no_qkv = DispatchConfig.resolve(.{ .qkv_blend = "0" }, pf, 512, 0);
    try std.testing.expect(!cfg_no_qkv.use_qkv_blend);
    try std.testing.expect(cfg_no_qkv.use_lds_v4);

    const cfg_no_prep = DispatchConfig.resolve(.{ .attn_prep_prefill = "0" }, pf, 512, 0);
    try std.testing.expect(!cfg_no_prep.use_attn_prep_prefill);

    const cfg_no_f16_act = DispatchConfig.resolve(.{ .bgemv_f16_act = "0" }, pf, 8, 28);
    try std.testing.expect(cfg_no_f16_act.use_bgemv_m4);
    try std.testing.expect(!cfg_no_f16_act.use_bgemv_f16_act);

    const cfg_no_m4 = DispatchConfig.resolve(.{ .bgemv_m4 = "0" }, pf, 8, 28);
    try std.testing.expect(!cfg_no_m4.use_bgemv_m4);
    try std.testing.expect(!cfg_no_m4.use_bgemv_f16_act);

    const cfg_atomic = DispatchConfig.resolve(.{ .atomic_down = "1" }, pf, 8, 28);
    try std.testing.expect(cfg_atomic.use_atomic_bgemv);
    try std.testing.expect(!cfg_atomic.use_bgemv_m4);
    try std.testing.expect(!cfg_atomic.use_bgemv_f16_act);

    pipes.moe_bucket_gemv_down_f16_in_m4 = null;
    const pf_no_dn = pipes.flags();
    try std.testing.expect(!pf_no_dn.has_bgemv_dn_f16_in_m4);
    try std.testing.expect(!DispatchConfig.resolve(.{}, pf_no_dn, 8, 28).use_bgemv_f16_act);

    pipes.loop_ctrl_up_blend_qkv_k64_v4 = null;
    pipes.attn_prep_prefill = null;
    pipes.moe_bucket_gemv_gu_situ_f16_m4 = null;
    const pf_none = pipes.flags();
    try std.testing.expect(!pf_none.has_loop_ctrl_qkv_k64_v4);
    try std.testing.expect(!pf_none.has_attn_prep_prefill);
    try std.testing.expect(!pf_none.has_bgemv_gu_f16_m4);
    const cfg_none = DispatchConfig.resolve(.{}, pf_none, 512, 0);
    try std.testing.expect(!cfg_none.use_qkv_blend);
    try std.testing.expect(!cfg_none.use_attn_prep_prefill);
    try std.testing.expect(!cfg_none.use_bgemv_f16_act);

    try std.testing.expectEqual(@as(u32, 8), kink2.ATTN_PREP_PREFILL_UNITS_PER_WG);
    try std.testing.expectEqual(@as(u32, 5), ceilDiv(40, kink2.ATTN_PREP_PREFILL_UNITS_PER_WG));
    try std.testing.expectEqual(@as(u32, 0), 40 % kink2.ATTN_PREP_PREFILL_UNITS_PER_WG);
    try std.testing.expectEqual(@as(usize, 128), @as(usize, GATE_RANK) * 2);
    try std.testing.expectEqual(kprefill.MOE_BUCKET_GEMV_TILE_M4, km4.TILE_M4);
    try std.testing.expectEqual(kprefill.MOE_GU_GEMV_ROWS_PER_WG, km4.GU_ROWS_PER_WG);
    try std.testing.expectEqual(kprefill.MOE_DOWN_GEMV_ROWS_PER_WG, km4.DOWN_ROWS_PER_WG);

    const x_f16_buf_bytes: usize = 3 * align256(@as(usize, MAX_PREFILL_CHUNK) * (2 * @as(usize, HIDDEN_SIZE)) * 2);
    const act_bucket_f16_bytes: usize = @as(usize, MAX_PREFILL_CHUNK) * @as(usize, TOP_K) * @as(usize, FFN_INTERMEDIATE) * 2;
    const gu_bucket_bytes: usize = @as(usize, MAX_PREFILL_CHUNK) * @as(usize, TOP_K) * (2 * @as(usize, FFN_INTERMEDIATE)) * 4;
    try std.testing.expect(x_f16_buf_bytes >= 8 * @as(usize, HIDDEN_SIZE) * 2);
    try std.testing.expect(act_bucket_f16_bytes >= 8 * @as(usize, TOP_K) * @as(usize, FFN_INTERMEDIATE) * 2);
    try std.testing.expect(gu_bucket_bytes >= 8 * @as(usize, TOP_K) * @as(usize, HIDDEN_SIZE) * 2);

    const ovl_sig: *const fn (*dspark.DSparkDrafter, *gpu.Encoder, BufferRef, u32, u32, u32, u32, u32, dspark.TargetRefs, f32) void = &dspark.DSparkDrafter.encodeAbsorbAndDraftWithThresh;
    try std.testing.expect(@intFromPtr(ovl_sig) != 0);
}
