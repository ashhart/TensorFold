//! Host contract tests for shared CUDA UTQ fused-dense descriptor planning and SMEM launch guards.
const std = @import("std");
const C = @import("cuda");
const utq = @import("core").utq;

const uc = C.utq.Backend(utq);
const Fast = @TypeOf(@as(uc.Kernels, undefined).fast);
const t = std.testing;

const Recorder = struct {
    var launches: u32 = 0;
    var last_gx: u32 = 0;
    var last_gy: u32 = 0;
    var last_gz: u32 = 0;
    var last_bx: u32 = 0;
    var next_handle: usize = 0x100;

    fn reset() void {
        launches = 0;
        last_gx = 0;
        last_gy = 0;
        last_gz = 0;
        last_bx = 0;
    }

    fn symbol(out: *C.abi.Function, _: C.abi.Module, _: [*:0]const u8) callconv(.c) C.abi.Result {
        next_handle += 8;
        out.* = @ptrFromInt(next_handle);
        return 0;
    }

    fn launch(
        _: C.abi.Function,
        gx: c_uint,
        gy: c_uint,
        gz: c_uint,
        bx: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: C.abi.Stream,
        _: ?[*]?*anyopaque,
        _: ?[*]?*anyopaque,
    ) callconv(.c) C.abi.Result {
        launches += 1;
        last_gx = gx;
        last_gy = gy;
        last_gz = gz;
        last_bx = bx;
        return 0;
    }
};

fn mockKernels(d: *C.Driver) !uc.Kernels {
    d.* = undefined;
    d.api.cuModuleGetFunction = Recorder.symbol;
    d.api.cuLaunchKernel = Recorder.launch;
    const mod: C.Module = .{ .d = d, .handle = null };
    return uc.Kernels.fromModule(d, mod);
}

fn denseWeight(n: u32, k: u32) uc.DenseWeight {
    return .{
        .words = 0x1000,
        .scales = 0x2000,
        .signs = 0x3000,
        .lut_i8 = 0x4000,
        .n = n,
        .k = k,
        .eff_n = n,
        .eff_k = k,
        .bpw_x2 = 4,
        .codebook = .gauss128_i8,
        .num_experts = 1,
        .signs_shared = true,
    };
}

test "CUDA UTQ fast: pickDenseM1SplitK guards zero width and respects SMEM slice capacity" {
    try t.expectEqual(@as(u32, 1), Fast.pickDenseM1SplitK(0, 2048));
    try t.expectEqual(@as(u32, 1), Fast.pickDenseM1SplitK(0, 0));
    try t.expectEqual(@as(u32, 1), Fast.pickDenseM1SplitK(64, 0));
    try t.expectEqual(@as(u32, 1), Fast.pickDenseM1SplitK(64, 64));

    for ([_]u32{ 32, 64, 128, 256, 512, 1024 }) |n_rt| {
        for ([_]u32{ 128, 256, 512, 1024, 2048, 4096, 8192 }) |k| {
            const sk = Fast.pickDenseM1SplitK(n_rt, k);
            try t.expect(sk >= 1);
            try t.expect(Fast.kSlicesFitSmem(k, sk, Fast.dense_rot_smem_elems));
        }
    }
    try t.expect(Fast.kSlicesFitSmem(2048, 2, Fast.moe_gu_smem_elems));
    try t.expect(!Fast.kSlicesFitSmem(2048, 1, Fast.moe_gu_smem_elems));
    try t.expect(!Fast.kSlicesFitSmem(4096, 2, Fast.moe_gu_smem_elems));
    try t.expect(Fast.kSlicesFitSmem(4096, 4, Fast.moe_gu_smem_elems));
    try t.expect(!Fast.kSlicesFitSmem(192, 1, Fast.dense_rot_smem_elems));
    try t.expect(!Fast.kSlicesFitSmem(2048, 0, Fast.dense_rot_smem_elems));
}

test "CUDA UTQ fused dense plan: shared validation catches homogeneity, stride, and overflow mismatches" {
    const w0 = denseWeight(1024, 2048);
    var w1 = denseWeight(512, 2048);
    w1.words = 0x1800;
    w1.scales = 0x2800;

    const plan = try uc.buildFusedDensePlan(&.{ w0, w1 }, &.{ 0, 1024 }, 1536, true);
    try t.expectEqual(@as(u32, 2), plan.desc.num_projs);
    try t.expectEqual(@as(u32, 48), plan.desc.total_n_rt);
    try t.expectEqual(@as(u32, 32), plan.desc.rt_end[0]);
    try t.expectEqual(@as(u32, 48), plan.desc.rt_end[1]);
    try t.expectEqual(@as(u32, 1536), plan.total_n);

    // Non-rotated fused dense allows distinct signs pointers when require_same_signs is false.
    var w_diff_signs = w1;
    w_diff_signs.signs = 0x3999;
    _ = try uc.buildFusedDensePlan(&.{ w0, w_diff_signs }, &.{ 0, 1024 }, 1536, false);
    try t.expectError(error.InvalidUtqShape, uc.buildFusedDensePlan(&.{ w0, w_diff_signs }, &.{ 0, 1024 }, 1536, true));

    // Rate / codebook mismatch must fail with InvalidRateCodebook instead of silently launching w0's kernel.
    var w_diff_rate = w1;
    w_diff_rate.bpw_x2 = 6;
    try t.expectError(error.InvalidRateCodebook, uc.buildFusedDensePlan(&.{ w0, w_diff_rate }, &.{ 0, 1024 }, 1536, true));

    var w_diff_cb = w1;
    w_diff_cb.codebook = .gauss512_i8;
    w_diff_cb.bpw_x2 = 8;
    try t.expectError(error.InvalidRateCodebook, uc.buildFusedDensePlan(&.{ w0, w_diff_cb }, &.{ 0, 1024 }, 1536, false));

    // LUT, K, alignment, stride, and u32 overflow must all fail closed.
    var w_diff_lut = w1;
    w_diff_lut.lut_i8 = 0x4999;
    try t.expectError(error.InvalidUtqShape, uc.buildFusedDensePlan(&.{ w0, w_diff_lut }, &.{ 0, 1024 }, 1536, false));

    var w_diff_k = w1;
    w_diff_k.k = 1024;
    try t.expectError(error.InvalidUtqShape, uc.buildFusedDensePlan(&.{ w0, w_diff_k }, &.{ 0, 1024 }, 1536, false));

    const w_bad_n = denseWeight(48, 2048);
    try t.expectError(error.InvalidUtqShape, uc.buildFusedDensePlan(&.{w_bad_n}, &.{0}, 48, true));

    const w_bad_k = denseWeight(128, 192);
    try t.expectError(error.InvalidUtqShape, uc.buildFusedDensePlan(&.{w_bad_k}, &.{0}, 128, true));

    try t.expectError(error.InvalidUtqShape, uc.buildFusedDensePlan(&.{ w0, w1 }, &.{ 0, 1024 }, 1535, true));
    try t.expectError(error.InvalidUtqShape, uc.buildFusedDensePlan(&.{w0}, &.{std.math.maxInt(u32) - 32}, std.math.maxInt(u32), true));
}

test "CUDA UTQ launch wrappers fail closed before cuLaunchKernel on invalid shapes and SMEM overflow" {
    var d: C.Driver = undefined;
    const kernels = try mockKernels(&d);
    const stream = C.Stream.borrowed(&d, null);

    const w0 = denseWeight(1024, 2048);
    var w_bad_rate = denseWeight(1024, 2048);
    w_bad_rate.bpw_x2 = 6;
    var w_bad_signs = denseWeight(1024, 2048);
    w_bad_signs.signs = 0x3800;

    // 1. launchFusedDense and launchFusedDenseRotM1 reject mismatched projections with zero launches.
    Recorder.reset();
    try t.expectError(error.InvalidRateCodebook, kernels.launchFusedDense(stream, &.{ w0, w_bad_rate }, &.{ 0, 1024 }, 2048, 0x5000, 0x6000, 0x7000, 4));
    try t.expectEqual(@as(u32, 0), Recorder.launches);

    try t.expectError(error.InvalidUtqShape, kernels.fast.launchFusedDenseRotM1(kernels.dense_splitk_reduce, stream, &.{ w0, w_bad_signs }, &.{ 0, 1024 }, 2048, 0x5000, 0x6000, 0x7000, 4));
    try t.expectEqual(@as(u32, 0), Recorder.launches);

    // 2. launchSharedGateUpSwigluM1 rejects mismatched width/signs/rate with zero launches.
    const w_other_n = denseWeight(512, 2048);
    try t.expectError(error.InvalidUtqShape, kernels.fast.launchSharedGateUpSwigluM1(stream, w0, w_other_n, 0x5000, 0x6000, 0x7000, 2));
    try t.expectError(error.InvalidUtqShape, kernels.fast.launchSharedGateUpSwigluM1(stream, w0, w_bad_signs, 0x5000, 0x6000, 0x7000, 2));
    try t.expectError(error.InvalidRateCodebook, kernels.fast.launchSharedGateUpSwigluM1(stream, w0, w_bad_rate, 0x5000, 0x6000, 0x7000, 2));
    try t.expectEqual(@as(u32, 0), Recorder.launches);

    // 3. launchMoeGuSwigluM1 enforces s_x[1024] SMEM slice limit and gate/up parity.
    var mw = denseWeight(512, 2048);
    mw.num_experts = 256;
    try t.expectError(error.InvalidUtqShape, kernels.fast.launchMoeGuSwigluM1(kernels.splitk_reduce_swiglu, stream, mw, mw, 0x5000, 0x6000, 0x7000, 0x8000, 0x9000, 8, 8, 1));
    try t.expectEqual(@as(u32, 0), Recorder.launches);

    var mw_diff_shared = mw;
    mw_diff_shared.signs_shared = false;
    try t.expectError(error.InvalidUtqShape, kernels.fast.launchMoeGuSwigluM1(kernels.splitk_reduce_swiglu, stream, mw, mw_diff_shared, 0x5000, 0x6000, 0x7000, 0x8000, 0x9000, 8, 8, 4));
    try t.expectEqual(@as(u32, 0), Recorder.launches);

    // Exact boundary (K=2048, split_k=2 => 1024 elems in s_x) succeeds and launches main + reduce.
    try kernels.fast.launchMoeGuSwigluM1(kernels.splitk_reduce_swiglu, stream, mw, mw, 0x5000, 0x6000, 0x7000, 0x8000, 0x9000, 8, 8, 2);
    try t.expectEqual(@as(u32, 2), Recorder.launches);

    // 4. launchMoeDownRotM1 enforces s_x[512] SMEM cap (K <= 512) before launching.
    Recorder.reset();
    var md_over = denseWeight(2048, 640);
    md_over.num_experts = 256;
    try t.expectError(error.InvalidUtqShape, kernels.fast.launchMoeDownRotM1(stream, md_over, 0x9000, 0x6000, 0xa000, 8));
    try t.expectEqual(@as(u32, 0), Recorder.launches);

    var md_ok = denseWeight(2048, 512);
    md_ok.num_experts = 256;
    try kernels.fast.launchMoeDownRotM1(stream, md_ok, 0x9000, 0x6000, 0xa000, 8);
    try t.expectEqual(@as(u32, 1), Recorder.launches);
    try t.expectEqual(@as(u32, 64), Recorder.last_gx);
    try t.expectEqual(@as(u32, 8), Recorder.last_gy);
    try t.expectEqual(@as(u32, 128), Recorder.last_bx);
}
