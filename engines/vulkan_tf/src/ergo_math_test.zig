//! Ergo mathematical helpers and synthetic expected outputs.
const std = @import("std");
const ergo_math = @import("ergo.zig");
const ModelConfig = @import("config.zig").ModelConfig;
const DEFAULT_HIDDEN_SIZE = ergo_math.DEFAULT_HIDDEN_SIZE;
const DEFAULT_NUM_LAYERS = ergo_math.DEFAULT_NUM_LAYERS;
const DEFAULT_VOCAB_SIZE = ergo_math.DEFAULT_VOCAB_SIZE;
const DEFAULT_MAX_POSITION = ergo_math.DEFAULT_MAX_POSITION;
const DEFAULT_NUM_HEADS = ergo_math.DEFAULT_NUM_HEADS;
const DEFAULT_NUM_KV_HEADS = ergo_math.DEFAULT_NUM_KV_HEADS;
const DEFAULT_HEAD_DIM = ergo_math.DEFAULT_HEAD_DIM;
const DEFAULT_RMS_EPS = ergo_math.DEFAULT_RMS_EPS;
const DEFAULT_SLIDING_WINDOW = ergo_math.DEFAULT_SLIDING_WINDOW;
const DEFAULT_ROPE_THETA = ergo_math.DEFAULT_ROPE_THETA;
const DEFAULT_L0_INTERMEDIATE = ergo_math.DEFAULT_L0_INTERMEDIATE;
const DEFAULT_NUM_EXPERTS = ergo_math.DEFAULT_NUM_EXPERTS;
const DEFAULT_TOP_K = ergo_math.DEFAULT_TOP_K;
const DEFAULT_MOE_INTERMEDIATE = ergo_math.DEFAULT_MOE_INTERMEDIATE;
const DEFAULT_SHARED_INTERMEDIATE = ergo_math.DEFAULT_SHARED_INTERMEDIATE;
const DEFAULT_ROUTED_SCALING_FACTOR = ergo_math.DEFAULT_ROUTED_SCALING_FACTOR;
const DEFAULT_BOS_ID = ergo_math.DEFAULT_BOS_ID;
const DEFAULT_EOS_IDS = ergo_math.DEFAULT_EOS_IDS;
const DSPARK_TARGET_LAYERS = ergo_math.DSPARK_TARGET_LAYERS;
const isLocalLayer = ergo_math.isLocalLayer;
const isGlobalLayer = ergo_math.isGlobalLayer;
const isMoeLayer = ergo_math.isMoeLayer;
const countLocalLayers = ergo_math.countLocalLayers;
const countGlobalLayers = ergo_math.countGlobalLayers;
const attentionScale = ergo_math.attentionScale;
const AlphaBeta = ergo_math.AlphaBeta;
const computeResidualAlphaBeta = ergo_math.computeResidualAlphaBeta;
const ResidualAlphaBetaHost = ergo_math.ResidualAlphaBetaHost;
const precomputeResidualAlphaBeta = ergo_math.precomputeResidualAlphaBeta;
const ErgoResidualCoeffs = ergo_math.ErgoResidualCoeffs;
const transposeBf16Matrix = ergo_math.transposeBf16Matrix;
const transposeStacked3dBf16 = ergo_math.transposeStacked3dBf16;
const ErgoKvLayout = ergo_math.ErgoKvLayout;
const ErgoPipelines = ergo_math.ErgoPipelines;
const bf16RoundF32 = ergo_math.bf16RoundF32;
const rmsNormF32Ref = ergo_math.rmsNormF32Ref;
const residualNormRef = ergo_math.residualNormRef;
const sigmoidTopkRouterRef = ergo_math.sigmoidTopkRouterRef;
const interleavedRopeRef = ergo_math.interleavedRopeRef;
const expertRmsNormCombineRef = ergo_math.expertRmsNormCombineRef;

test "ergo ErgoResidual alpha/beta numerical stability across s < 1 and s >= 1" {
    const test_vals = [_]f32{ -50.0, -20.0, -5.0, -1.0, 0.0, 0.5, 0.99999, 1.0, 1.00001, 2.0, 10.0, 20.0, 50.0, 80.0 };
    for (test_vals) |s| {
        const ab = computeResidualAlphaBeta(s);
        try std.testing.expect(!std.math.isNan(ab.alpha) and !std.math.isInf(ab.alpha));
        try std.testing.expect(!std.math.isNan(ab.beta) and !std.math.isInf(ab.beta));
        try std.testing.expect(ab.alpha >= 0.0 and ab.alpha <= 1.0);
        try std.testing.expect(ab.beta >= 0.0 and ab.beta <= 1.0);
        // Unit sphere invariant: alpha^2 + beta^2 == 1
        const r2 = @as(f64, ab.alpha) * @as(f64, ab.alpha) + @as(f64, ab.beta) * @as(f64, ab.beta);
        try std.testing.expectApproxEqAbs(@as(f64, 1.0), r2, 1e-5);
    }

    // Continuity across branch boundary s = 1.0
    const lo = computeResidualAlphaBeta(0.999999);
    const at = computeResidualAlphaBeta(1.0);
    const hi = computeResidualAlphaBeta(1.000001);
    try std.testing.expectApproxEqAbs(lo.alpha, at.alpha, 1e-5);
    try std.testing.expectApproxEqAbs(lo.beta, at.beta, 1e-5);
    try std.testing.expectApproxEqAbs(hi.alpha, at.alpha, 1e-5);
    try std.testing.expectApproxEqAbs(hi.beta, at.beta, 1e-5);

    // At s = 20, naive f32 sqrt(1 - alpha^2) collapses to 0, whereas s >= 1 branch preserves ~sqrt(2)*e^(-10) ~ 6.42e-5!
    const s20 = computeResidualAlphaBeta(20.0);
    const expected_beta20: f32 = @floatCast(@sqrt(2.0 * @exp(-20.0)));
    try std.testing.expectApproxEqRel(expected_beta20, s20.beta, 1e-4);
    try std.testing.expect(s20.beta > 5.0e-5);
}

test "ergo 3:1 local/global schedule, MoE layers, and hybrid KV cache footprint" {
    try std.testing.expectEqual(@as(usize, 48), countLocalLayers(64));
    try std.testing.expectEqual(@as(usize, 16), countGlobalLayers(64));

    // Verify exact global layers: 3, 7, 11, ..., 63
    for (0..64) |li| {
        const expected_global = ((li + 1) % 4 == 0);
        try std.testing.expectEqual(expected_global, isGlobalLayer(li));
        try std.testing.expectEqual(!expected_global, isLocalLayer(li));
        try std.testing.expectEqual(li > 0, isMoeLayer(li));
    }

    // Verify Ergo-1.1T hybrid KV footprint (64 KiB/tok global + 48 MiB local K/V -> 16 GiB @ 256K, 64 GiB @ 1M)
    var cfg = std.mem.zeroes(ModelConfig);
    cfg.num_layers = 64;
    cfg.num_kv_heads = 8;
    cfg.head_dim = 128;
    cfg.sliding_window = 512;
    for (0..64) |li| cfg.layer_is_sliding[li] = isLocalLayer(li);

    const kv_256k = ErgoKvLayout.compute(cfg, 262144);
    try std.testing.expectEqual(@as(usize, 48), kv_256k.num_local_layers);
    try std.testing.expectEqual(@as(usize, 16), kv_256k.num_global_layers);
    try std.testing.expectEqual(@as(usize, 65536), kv_256k.bytes_per_global_token); // 64 KiB/tok
    const expected_global_256k: usize = 16 * 1024 * 1024 * 1024; // 16 GiB
    const expected_local_total: usize = 48 * 2 * 512 * 8 * 128 * 2; // 96 MiB K+V
    try std.testing.expectEqual(expected_global_256k + expected_local_total, kv_256k.total_kv_bytes);
}

test "ergo sigmoid+router_bias top-8 router math, transposes, RoPE, and residual_norm" {
    const a = std.testing.allocator;

    // 1. Sigmoid + router_bias top-8 router
    var logits: [256]f32 = @splat(-2.0);
    var bias: [256]f32 = @splat(0.0);
    // Make experts 5, 17, 42, 99, 100, 150, 200, 255 win via bias even with varying logits!
    const winners = [_]usize{ 5, 17, 42, 99, 100, 150, 200, 255 };
    for (winners, 0..) |e, idx| {
        logits[e] = -0.5 + 0.25 * @as(f32, @floatFromInt(idx));
        bias[e] = 1.5;
    }
    // Give expert 3 a high logit but large negative bias so it must NOT be selected!
    logits[3] = 5.0;
    bias[3] = -2.0;

    var top_ids: [8]u32 = undefined;
    var top_w: [8]f32 = undefined;
    sigmoidTopkRouterRef(&logits, &bias, DEFAULT_ROUTED_SCALING_FACTOR, &top_ids, &top_w);

    var w_sum: f32 = 0.0;
    for (top_ids, top_w) |id, w| {
        try std.testing.expect(id != 3);
        try std.testing.expect(w > 0.0);
        w_sum += w;
    }
    try std.testing.expectEqualSlices(f32, &.{ 0.46875, 0.44140625, 0.41015625, 0.375, 0.33984375, 0.30078125, 0.263671875, 0.2275390625 }, &top_w);
    try std.testing.expectEqual(@as(f32, 2.8271484375), w_sum);
    // Highest sel_score should be expert 255 (highest logit among +1.5 biased winners)
    try std.testing.expectEqual(@as(u32, 255), top_ids[0]);

    // 2. Verify checkpoint matrix transpose ([in, out] -> [out, in])
    const mat_in = [_]u16{ 1, 2, 3, 4, 5, 6 }; // [2, 3]
    const mat_t = try transposeBf16Matrix(a, &mat_in, 2, 3);
    defer a.free(mat_t);
    try std.testing.expectEqualSlices(u16, &.{ 1, 4, 2, 5, 3, 6 }, mat_t);

    // 3. Verify interleaved-pair (2i, 2i+1) RoPE preserves L2 norm
    var qh: [128]f32 = undefined;
    var norm_before: f64 = 0.0;
    for (0..128) |i| {
        qh[i] = @sin(@as(f32, @floatFromInt(i)) * 0.21 + 0.3);
        norm_before += @as(f64, qh[i]) * @as(f64, qh[i]);
    }
    interleavedRopeRef(&qh, 42, DEFAULT_ROPE_THETA, false);
    var norm_after: f64 = 0.0;
    for (qh) |v| norm_after += @as(f64, v) * @as(f64, v);
    try std.testing.expectApproxEqRel(norm_before, norm_after, 1e-5);

    // 4. Verify per-expert output RMSNorm + BF16 round BEFORE weighted sum + residual_norm
    const H: usize = 16;
    var ey: [2 * H]f32 = undefined;
    var esc: [4 * H]f32 = @splat(1.0);
    for (0..H) |d| {
        ey[d] = 2.0; // expert 0 raw output -> RMSNorm gives 1.0
        ey[H + d] = -4.0; // expert 1 raw output -> RMSNorm gives -1.0
    }
    var routed: [H]f32 = undefined;
    try expertRmsNormCombineRef(a, &ey, &esc, &.{ 0, 1 }, &.{ 1.5, 0.5 }, H, DEFAULT_RMS_EPS, &routed);
    for (routed) |v| try std.testing.expectApproxEqAbs(@as(f32, 1.0), v, 1e-2);

    // residual_norm with shared expert
    var res: [H]f32 = @splat(1.0);
    var post_w: [H]f32 = @splat(1.0);
    var scale_s: [H]f32 = @splat(0.0); // alpha = 0.5, beta = sqrt(0.75)
    var next_w: [H]f32 = @splat(1.0);
    var sh_vec: [H]f32 = @splat(3.0);
    var sh_sc: [H]f32 = @splat(1.0);
    var next_in: [H]f32 = undefined;
    try residualNormRef(a, &routed, &res, &post_w, &scale_s, &next_w, &next_in, DEFAULT_RMS_EPS, &sh_vec, &sh_sc);
    const ab0 = computeResidualAlphaBeta(0.0);
    const expected_res = ab0.alpha * 1.0 + ab0.beta * 1.0;
    for (res) |v| try std.testing.expectApproxEqAbs(expected_res, v, 1e-4);
    for (next_in) |v| try std.testing.expectApproxEqAbs(@as(f32, 1.0), v, 1e-2);
}
