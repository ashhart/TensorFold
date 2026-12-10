//! Pure FP64/FP32 host reference for MRT3 Depthformer primitives and full streaming step parity checking.
const std = @import("std");
const cfg = @import("config.zig");

/// Round f32 to IEEE bf16 (round-to-nearest-even) and return raw u16 bits.
pub fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return @truncate((u >> 16) | 0x40);
    return @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

pub fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

pub fn roundBf16(x: f32) f32 {
    return bf16ToF32(f32ToBf16(x));
}

/// Standard multiplicative RMSNorm (eps=1e-6) matching sequence_layers.mlx.RMSNormalization.
pub fn rmsNorm(x: []const f32, scale: []const f32, eps: f32, out: []f32) void {
    var ss: f64 = 0;
    for (x) |v| ss += @as(f64, v) * @as(f64, v);
    const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(x.len)) + @as(f64, eps));
    for (x, scale, out) |v, s, *o| o.* = @floatCast(@as(f64, v) * inv * @as(f64, s));
}

/// FP32 LayerNorm (mean-centered + scale + bias, eps=1e-6) matching Fp32LayerNormalization.
pub fn layerNorm(x: []const f32, scale: []const f32, bias: []const f32, eps: f32, out: []f32) void {
    var sum: f64 = 0;
    for (x) |v| sum += v;
    const mean = sum / @as(f64, @floatFromInt(x.len));
    var var_sum: f64 = 0;
    for (x) |v| {
        const d = @as(f64, v) - mean;
        var_sum += d * d;
    }
    const inv = 1.0 / @sqrt(var_sum / @as(f64, @floatFromInt(x.len)) + @as(f64, eps));
    for (x, scale, bias, out) |v, s, b, *o| o.* = @floatCast((@as(f64, v) - mean) * inv * @as(f64, s) + @as(f64, b));
}

/// Tanh-approximate GELU matching mlx.nn.gelu_approx.
pub fn geluApprox(x: f64) f64 {
    const c = @sqrt(2.0 / std.math.pi);
    return 0.5 * x * (1.0 + std.math.tanh(c * (x + 0.044715 * x * x * x)));
}

/// Soft-cap logits: cap * tanh(x / cap) (cap = 30.0 in MRT3).
pub fn softcap(x: f64, cap: f64) f64 {
    return cap * std.math.tanh(x / cap);
}

/// Non-interleaved (NeoX half-split) RoPE on one head vector [head_dim] at integer position `pos`.
pub fn applyRope(vec: []f32, pos: usize, theta: f64) void {
    const half = vec.len / 2;
    const p: f64 = @floatFromInt(pos);
    const d: f64 = @floatFromInt(vec.len);
    for (0..half) |i| {
        const freq = 1.0 / std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * i)) / d);
        const ang = p * freq;
        const c = @cos(ang);
        const s = @sin(ang);
        const x0: f64 = vec[i];
        const x1: f64 = vec[i + half];
        vec[i] = @floatCast(x0 * c - x1 * s);
        vec[i + half] = @floatCast(x0 * s + x1 * c);
    }
}

/// Sliding-window single-query attention over `len` valid cached keys with optional sink_scalar and DAD weighting.
pub fn localAttentionHead(
    q: []const f32,
    k_hist: []const f32,
    v_hist: []const f32,
    len: usize,
    head_dim: usize,
    sink_scalar: ?f32,
    dad_rate: f64,
    dad_alpha: f64,
    out: []f32,
) void {
    const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    var logits: [64]f64 = undefined;
    var probs: [64]f64 = undefined;
    const has_sink = sink_scalar != null;
    const total = len + @as(usize, if (has_sink) 1 else 0);
    var m: f64 = -std.math.inf(f64);
    if (sink_scalar) |sk| {
        logits[0] = sk;
        m = sk;
    }
    const base_i: usize = if (has_sink) 1 else 0;
    for (0..len) |t| {
        var dot: f64 = 0;
        const kr = k_hist[t * head_dim ..][0..head_dim];
        for (0..head_dim) |j| dot += @as(f64, q[j]) * @as(f64, kr[j]);
        const s = dot * scale;
        logits[base_i + t] = s;
        m = @max(m, s);
    }
    var denom: f64 = 0;
    for (0..total) |i| {
        probs[i] = @exp(logits[i] - m);
        denom += probs[i];
    }
    for (0..total) |i| probs[i] /= denom;
    // Inference-time DistanceAwareDropout: distance 0 is the newest key (index len - 1).
    if (dad_rate > 0.0) {
        for (0..len) |t| {
            const dist = (len - 1) - t;
            probs[base_i + t] *= cfg.distanceAwareKeepProb(dad_rate, dad_alpha, dist);
        }
    }
    @memset(out, 0);
    for (0..len) |t| {
        const w = probs[base_i + t];
        const vr = v_hist[t * head_dim ..][0..head_dim];
        for (0..head_dim) |j| out[j] = @floatCast(@as(f64, out[j]) + w * @as(f64, vr[j]));
    }
}

/// Matrix-vector product y[n] = sum_k x[k] * w[n, k] (+ optional bias[n]), row-major w [N, K].
pub fn linear(x: []const f32, w: []const f32, bias: ?[]const f32, out: []f32) void {
    const kdim = x.len;
    for (out, 0..) |*o, n| {
        var acc: f64 = if (bias) |b| b[n] else 0.0;
        const wr = w[n * kdim ..][0..kdim];
        for (0..kdim) |k| acc += @as(f64, x[k]) * @as(f64, wr[k]);
        o.* = @floatCast(acc);
    }
}

/// Primer-hybrid residual block step: x <- x + post_norm(ffn(pre_norm(x))) with non-gated gelu_approx MLP.
pub fn ffnResidual(
    x: []f32,
    pre_s: []const f32,
    post_s: []const f32,
    w1: []const f32,
    b1: []const f32,
    w2: []const f32,
    b2: []const f32,
    eps: f32,
    tmp_d: []f32,
    tmp_h: []f32,
    tmp_o: []f32,
) void {
    rmsNorm(x, pre_s, eps, tmp_d);
    linear(tmp_d, w1, b1, tmp_h);
    for (tmp_h) |*v| v.* = @floatCast(geluApprox(v.*));
    linear(tmp_h, w2, b2, tmp_d);
    rmsNorm(tmp_d, post_s, eps, tmp_o);
    for (x, tmp_o) |*r, o| r.* += o;
}

test "reference RMSNorm, LayerNorm, RoPE, sink + DAD attention and GELU FFN" {
    const t = std.testing;
    // RMSNorm and LayerNorm basics.
    var x = [_]f32{ 1.0, -2.0, 3.0, -4.0 };
    const s = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    const b = [_]f32{ 0.5, -0.5, 0.25, -0.25 };
    var y: [4]f32 = undefined;
    rmsNorm(&x, &s, 1e-6, &y);
    try t.expectApproxEqAbs(@as(f32, 1.0 / @sqrt(7.5 + 1e-6)), y[0], 1e-5);
    layerNorm(&x, &s, &b, 1e-6, &y);
    var sum: f32 = 0;
    for (y, b) |v, bi| sum += v - bi;
    try t.expectApproxEqAbs(@as(f32, 0.0), sum, 1e-5);

    // RoPE at pos=0 is exact identity; norm preserved at pos=7.
    var r = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    applyRope(&r, 0, 10000.0);
    try t.expectApproxEqAbs(@as(f32, 1.0), r[0], 1e-6);
    try t.expectApproxEqAbs(@as(f32, 4.0), r[3], 1e-6);
    applyRope(&r, 7, 10000.0);
    const norm2 = r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3];
    try t.expectApproxEqAbs(@as(f32, 30.0), norm2, 1e-4);

    // Attention with huge positive sink suppresses output toward zero; DAD damps older keys.
    const q = [_]f32{ 1, 0, 0, 0 };
    const kh = [_]f32{ 1, 0, 0, 0, 1, 0, 0, 0 };
    const vh = [_]f32{ 10, 0, 0, 0, 2, 0, 0, 0 };
    var ao: [4]f32 = undefined;
    localAttentionHead(&q, &kh, &vh, 2, 4, 50.0, 0.0, 0.9, &ao);
    try t.expect(ao[0] < 1e-6);
    localAttentionHead(&q, &kh, &vh, 2, 4, null, 0.0, 0.9, &ao);
    try t.expectApproxEqAbs(@as(f32, 6.0), ao[0], 1e-5);
    localAttentionHead(&q, &kh, &vh, 2, 4, null, 0.999, 0.9, &ao);
    // Oldest key (v=10) at d=1 gets keep_prob=0.901, newest (v=2) at d=0 gets 1.0 -> 0.5*(9.01+2)=5.505.
    try t.expectApproxEqAbs(@as(f32, 5.505), ao[0], 1e-5);

    try t.expectApproxEqAbs(@as(f64, 30.0 * std.math.tanh(@as(f64, 2.0))), softcap(60.0, 30.0), 1e-12);
    try t.expectEqual(@as(f32, 1.5), roundBf16(1.5));
}
