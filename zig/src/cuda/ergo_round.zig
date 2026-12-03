//! Ergo's reference rounding points (docs/models/ergo.md, "Rounding points"), as the CUDA kernels apply them.
const std = @import("std");
const bf16_round = @import("bf16_round");

pub fn bf16(x: f32) f32 {
    return bf16_round.value(bf16_round.bits(x));
}

/// Rotary row 1: pair `i`'s inverse frequency in fp32, 1 / fp32(theta^(2i/d)) with an fp32 exponent.
pub fn invFreq(i: usize, dim: usize, theta: f32) f32 {
    const e: f32 = @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(dim));
    const p: f32 = @floatCast(std.math.pow(f64, theta, e));
    return 1.0 / p;
}

/// Rotary row 2: cos and sin of an fp64 phase at that fp32 frequency, in fp64 and kept in fp32.
pub fn ropeCosSin(pos: u32, inv_freq: f32) [2]f32 {
    const angle = @as(f64, @floatFromInt(pos)) * @as(f64, inv_freq);
    return .{ @floatCast(@cos(angle)), @floatCast(@sin(angle)) };
}

/// Rotary row 3: the rotated pair, each product its own fp32 value before the sum, stored as bf16.
pub fn ropePair(x0: f32, x1: f32, cs: [2]f32) [2]f32 {
    return .{ bf16(x0 * cs[0] - x1 * cs[1]), bf16(x0 * cs[1] + x1 * cs[0]) };
}

/// Global attention row: qk_scale = sqrt(global_attention_scale) in fp64, an fp32 value, then bf16.
pub fn qkScale(global_attention_scale: f64) error{InvalidErgoConfig}!f32 {
    if (!(global_attention_scale >= 0) or !std.math.isFinite(global_attention_scale)) return error.InvalidErgoConfig;
    return bf16(@floatCast(@sqrt(global_attention_scale)));
}

/// Global attention row: a bf16 normed Q or K value times the bf16 qk_scale, the product rounded to bf16.
pub fn qkScaled(normed_bf16: f32, qk_scale: f32) f32 {
    return bf16(normed_bf16 * qk_scale);
}

/// Router row: w / (sum + 1e-20) * routed_scaling_factor in fp32, in that order, then the weight to bf16.
pub fn routerWeight(w: f32, sum: f32, routed_scaling_factor: f32) f32 {
    return bf16(w / (sum + 1e-20) * routed_scaling_factor);
}

const t = std.testing;
const source = @import("ergo_kernels.zig").cuda_source;

fn has(text: []const u8) bool {
    return std.mem.indexOf(u8, source, text) != null;
}

test "CUDA Ergo: rotary frequency is the fp32 reciprocal of an fp32 power, not an fp64 exponential" {
    // the kernels' former fp64 inv_freq: exp(-log(theta) * 2i / d)
    var differs: usize = 0;
    for (0..64) |i| {
        const old: f64 = @exp(-@log(@as(f64, 1e6)) * @as(f64, @floatFromInt(2 * i)) / 128.0);
        const new = invFreq(i, 128, 1e6);
        const at = ropeCosSin(1048575, new)[0];
        const was: f32 = @floatCast(@cos(1048575.0 * old));
        if (at != was) differs += 1;
    }
    try t.expect(differs > 0); // the two frequencies give different fp32 cos at Ergo's theta and a late position
    try t.expect(has("const float inv_freq = __fdiv_rn(1.0f, static_cast<float>(pow(static_cast<double>(rope_theta), static_cast<double>(expo))));"));
    try t.expect(!has("exp(-log_theta"));
}

test "CUDA Ergo: rotary cos and sin are fp64 trig kept in fp32, not rounded to bf16, and the rotated pair is bf16" {
    const cs = ropeCosSin(7, invFreq(3, 128, 1e6));
    try t.expect(cs[0] != bf16(cs[0]) or cs[1] != bf16(cs[1])); // fp32 coefficients, not bf16 ones
    const r = ropePair(1.5, -0.75, cs);
    try t.expectEqual(bf16(r[0]), r[0]);
    try t.expectEqual(bf16(r[1]), r[1]);
    try t.expect(has("float c = static_cast<float>(cos(angle));"));
    try t.expect(has("vec[i0] = ergo_f32_to_bf16_u16(r0);"));
}

test "CUDA Ergo: a global layer's qk_scale is bf16 of sqrt(scale), and Q and K times it round to bf16" {
    const qs = try qkScale(2.0);
    try t.expect(qs != @as(f32, @floatCast(@sqrt(@as(f64, 2.0))))); // bf16, not the fp32 sqrt
    try t.expectEqual(bf16(qs), qs);
    const x = bf16(1.2345);
    try t.expect(qkScaled(x, qs) != x * @as(f32, @floatCast(@sqrt(@as(f64, 2.0))))); // rounded, as the reference does
    try t.expectError(error.InvalidErgoConfig, qkScale(-0.5));
    try t.expect(has("float qk_scale,"));
    try t.expect(has("if (qk_scale != 0.0f) y = __fmul_rn(y, qk_scale);"));
}

test "CUDA Ergo: router weights are w / (sum + 1e-20) * scale in fp32, then bf16" {
    const scale: f32 = 2.8284271;
    // weights where scale / sum then w differs from w / sum then scale, and the bf16 rounding changes the value
    var differs = false;
    var w: f32 = 0.1;
    while (w < 0.9) : (w += 0.0371) {
        const sum: f32 = 3.0 * w + 0.4;
        const old = w * (scale / sum);
        const new = routerWeight(w, sum, scale);
        try t.expectEqual(bf16(new), new);
        if (new != old) differs = true;
    }
    try t.expect(differs);
    try t.expect(has("const float denom = __fadd_rn(prob_sum, 1e-20f);"));
    try t.expect(has("ergo_round_bf16_f32(__fmul_rn(__fdiv_rn(p_lane, denom), routed_scaling_factor))"));
    try t.expect(!has("__fdiv_rn(routed_scaling_factor, prob_sum)"));
}
