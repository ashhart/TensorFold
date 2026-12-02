//! Ergo configuration, tensor layout and host arithmetic checks.
const std = @import("std");
const ergo = @import("ergo.zig");
const default_rms_norm_eps = ergo.default_rms_norm_eps;
const default_rope_theta = ergo.default_rope_theta;
const default_routed_scaling_factor = ergo.default_routed_scaling_factor;
const default_routed_scaling_factor_f32 = ergo.default_routed_scaling_factor_f32;
const ErgoConfig = ergo.ErgoConfig;
const WeightDtype = ergo.WeightDtype;
const WeightRole = ergo.WeightRole;
const WeightSpec = ergo.WeightSpec;
const weightLoadSpec = ergo.weightLoadSpec;
const transposeBf16Matrix = ergo.transposeBf16Matrix;
const ErgoResidual = ergo.ErgoResidual;
const ErgoRouter = ergo.ErgoRouter;

test "CUDA Ergo: ErgoResidual exact spherical coeffs across s < 1, s = 1, and large s = 20 cancellation check" {
    const samples = [_]f32{ -20.0, -5.0, -1.0, 0.0, 0.5, 0.9999, 1.0, 1.0001, 2.0, 5.0, 10.0, 20.0, 35.0 };
    for (samples) |s| {
        const c = ErgoResidual.sphericalCoeffs(s);
        try std.testing.expect(std.math.isFinite(c.alpha) and std.math.isFinite(c.beta));
        try std.testing.expect(c.alpha >= 0.0 and c.alpha <= 1.0);
        try std.testing.expect(c.beta > 0.0 and c.beta <= 1.0);

        const s64: f64 = s;
        const a64: f64 = 1.0 / (1.0 + @exp(-s64));
        const ems64: f64 = @exp(-s64);
        const b64: f64 = if (s64 < 1.0) @sqrt(1.0 - a64 * a64) else a64 * @sqrt(2.0 * ems64 + ems64 * ems64);
        try std.testing.expectApproxEqRel(@as(f32, @floatCast(a64)), c.alpha, 1e-5);
        try std.testing.expectApproxEqRel(@as(f32, @floatCast(b64)), c.beta, 1e-5);

        const norm2: f64 = @as(f64, c.alpha) * @as(f64, c.alpha) + @as(f64, c.beta) * @as(f64, c.beta);
        try std.testing.expectApproxEqAbs(1.0, norm2, 1e-5);
    }

    // Explicit large-s cancellation regression check: s = 20.0
    const c20 = ErgoResidual.sphericalCoeffs(20.0);
    const naive_a20: f32 = 1.0 / (1.0 + @exp(@as(f32, -20.0)));
    const naive_b20: f32 = @sqrt(@max(0.0, 1.0 - naive_a20 * naive_a20));
    try std.testing.expectEqual(@as(f32, 0.0), naive_b20);
    try std.testing.expect(c20.beta > 6.4e-5 and c20.beta < 6.5e-5);

    // Continuity at the s = 1.0 branch boundary
    const c_below = ErgoResidual.sphericalCoeffs(0.999999);
    const c_at = ErgoResidual.sphericalCoeffs(1.0);
    try std.testing.expectApproxEqAbs(c_below.beta, c_at.beta, 1e-5);
}

test "CUDA Ergo: 3:1 local/global schedule, MoE layers, config JSON parsing, and KV budget" {
    const cfg: ErgoConfig = .{};
    try cfg.validate();
    try std.testing.expectEqual(@as(u32, 48), cfg.localLayerCount());
    try std.testing.expectEqual(@as(u32, 16), cfg.globalLayerCount());
    try std.testing.expectEqual(@as(u32, 10240), cfg.qkvDim());
    try std.testing.expect(!cfg.isMoeLayer(0));
    try std.testing.expect(cfg.isMoeLayer(1));
    try std.testing.expect(cfg.isMoeLayer(63));

    for (0..64) |l_usize| {
        const l: u32 = @intCast(l_usize);
        const expect_local = ((l + 1) % 4) != 0;
        try std.testing.expectEqual(expect_local, cfg.isLocalLayer(l));
        try std.testing.expectEqual(!expect_local, cfg.isGlobalLayer(l));
    }
    try std.testing.expect(cfg.isGlobalLayer(3));
    try std.testing.expect(cfg.isGlobalLayer(7));
    try std.testing.expect(cfg.isGlobalLayer(63));
    try std.testing.expect(cfg.isLocalLayer(0));
    try std.testing.expect(cfg.isLocalLayer(62));

    const kv_1m = cfg.kvCacheBytes(1048576);
    const expected_global: u64 = 16 * 1048576 * 4096;
    const expected_local: u64 = 48 * 512 * 4096;
    try std.testing.expectEqual(expected_global + expected_local, kv_1m);

    const sample_json =
        \\{
        \\  "model_type": "ergo",
        \\  "architectures": ["ErgoForCausalLM"],
        \\  "num_hidden_layers": 64,
        \\  "hidden_size": 8192,
        \\  "vocab_size": 262144,
        \\  "max_position_embeddings": 1048576,
        \\  "num_attention_heads": 64,
        \\  "num_key_value_heads": 8,
        \\  "head_dim": 128,
        \\  "sliding_window": 512,
        \\  "rope_theta": 1000000.0,
        \\  "rms_norm_eps": 1e-12,
        \\  "num_experts": 256,
        \\  "num_experts_per_tok": 8,
        \\  "moe_intermediate_size": 4096,
        \\  "shared_intermediate_size": 8192,
        \\  "routed_scaling_factor": 2.8284271247461903
        \\}
    ;
    try std.testing.expect(ErgoConfig.isErgoJson(std.testing.allocator, sample_json));
    const parsed = try ErgoConfig.parseJson(std.testing.allocator, sample_json);
    try std.testing.expectEqual(@as(u32, 64), parsed.num_hidden_layers);
    try std.testing.expectEqual(@as(f32, 1e-12), parsed.rms_norm_eps);
    try std.testing.expectApproxEqAbs(@as(f32, 2.8284271247461903), parsed.routed_scaling_factor, 1e-6);

    try std.testing.expect(!ErgoConfig.isErgoJson(std.testing.allocator, "{\"model_type\":\"llama\",\"architectures\":[\"LlamaForCausalLM\"]}"));
    try std.testing.expectError(error.NotErgoArchitecture, ErgoConfig.parseJson(std.testing.allocator, "{\"model_type\":\"ergo\",\"architectures\":[\"OtherArch\"]}"));
}

test "CUDA Ergo: sigmoid + bias top-8 routing with 2*sqrt(2) scale and unbiased probability renorm" {
    var logits: [256]f32 = @splat(-4.0);
    var bias: [256]f32 = @splat(0.0);

    for (0..8) |i| logits[i] = 1.0 + 0.1 * @as(f32, @floatFromInt(i));
    logits[42] = -0.5;
    bias[42] = 5.0;

    var ids: [8]i32 = undefined;
    var weights: [8]f32 = undefined;
    try ErgoRouter.routeTokenRef(&logits, &bias, 8, default_routed_scaling_factor_f32, &ids, &weights);

    try std.testing.expectEqual(@as(i32, 42), ids[0]);
    try std.testing.expectEqual(@as(i32, 7), ids[1]);
    try std.testing.expectEqual(@as(i32, 1), ids[7]);

    var sum_w: f64 = 0.0;
    for (weights) |w| sum_w += w;
    try std.testing.expectApproxEqAbs(default_routed_scaling_factor, sum_w, 1e-5);
    try std.testing.expect(weights[0] < weights[1]);
}

test "CUDA Ergo: transpose-aware weight loading specification and BF16 matrix transpose" {
    const gk = weightLoadSpec("layers.1.feed_forward.gate_kernel");
    try std.testing.expect(gk.transpose_on_load and gk.dtype == .bf16 and gk.role == .router_gate);

    const su = weightLoadSpec("layers.15.feed_forward.shared_up_proj");
    try std.testing.expect(su.transpose_on_load and su.dtype == .bf16 and su.role == .shared_expert_linear);

    const sd = weightLoadSpec("layers.63.feed_forward.shared_down_proj");
    try std.testing.expect(sd.transpose_on_load and sd.dtype == .bf16 and sd.role == .shared_expert_linear);

    const emb = weightLoadSpec("tok_embeddings.weight");
    try std.testing.expect(!emb.transpose_on_load and emb.dtype == .f32 and emb.role == .embedding);

    const wqkv = weightLoadSpec("layers.0.attention.wqkv.weight");
    try std.testing.expect(!wqkv.transpose_on_load and wqkv.dtype == .bf16 and wqkv.role == .attention_linear);

    const tfq_up = weightLoadSpec("e000.up");
    try std.testing.expect(!tfq_up.transpose_on_load and tfq_up.dtype == .tfq5 and tfq_up.role == .tfq5_routed_expert);

    const src = [_]u16{ 1, 2, 3, 4, 5, 6 };
    var dst: [6]u16 = undefined;
    try transposeBf16Matrix(&src, &dst, 2, 3);
    try std.testing.expectEqualSlices(u16, &[_]u16{ 1, 4, 2, 5, 3, 6 }, &dst);
}

test "CUDA Ergo: fused residualNormRefF32 with and without shared expert" {
    const branch = [_]f32{ 1.0, -2.0, 0.5, 1.5 };
    const shared = [_]f32{ -0.5, 1.0, 2.0, -1.0 };
    const res_in = [_]f32{ 0.25, 0.5, -0.75, 1.0 };
    const post_w = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    const next_w = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    const sh_sc = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    const r_sc = [_]f32{ -1.0, 0.0, 1.0, 20.0 };
    var res_out: [4]f32 = undefined;
    var nxt_out: [4]f32 = undefined;
    var scratch: [4]f32 = undefined;

    try ErgoResidual.residualNormRefF32(&branch, &res_in, &post_w, &r_sc, &next_w, null, null, default_rms_norm_eps, &res_out, &nxt_out, &scratch);
    for (res_out) |v| try std.testing.expect(std.math.isFinite(v));
    for (nxt_out) |v| try std.testing.expect(std.math.isFinite(v));

    var res_sh: [4]f32 = undefined;
    var nxt_sh: [4]f32 = undefined;
    try ErgoResidual.residualNormRefF32(&branch, &res_in, &post_w, &r_sc, &next_w, &shared, &sh_sc, default_rms_norm_eps, &res_sh, &nxt_sh, &scratch);
    try std.testing.expect(res_sh[0] != res_out[0]);
}

test "CUDA Ergo: host BF16 rounding preserves nonfinite classes and finite RNE bits" {
    const round = @import("bf16_round");
    const cases = [_]u32{ 0x7fffffff, 0xffffffff, 0x7f800001, 0xff800001, 0x7f800000, 0xff800000, 0, 0x80000000, 1, 0x00008000, 0x3f808000, 0x3f818000, 0x7f7fffff };
    for (cases) |bits| {
        const value: f32 = @bitCast(bits);
        const got = ErgoResidual.roundBf16(value);
        const expected: f32 = @bitCast(@as(u32, round.bits(value)) << 16);
        if (std.math.isNan(expected)) try std.testing.expect(std.math.isNan(got)) else try std.testing.expectEqual(@as(u32, @bitCast(expected)), @as(u32, @bitCast(got)));
    }
}
