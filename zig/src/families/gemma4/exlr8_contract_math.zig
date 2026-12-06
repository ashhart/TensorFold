//! Gemma's existing host rounding and reduction steps as a backend-neutral device-contract oracle.
const std = @import("std");
const bf16_round = @import("bf16_round");
pub const rn = bf16_round.round32;
/// A weak-typed scalar as MLX multiplies by it: rounded to bf16 first.
pub fn scalar(v: f64) f32 {
    return rn(@floatCast(v));
}

/// simd_sum on Apple GPUs (checked bit for bit on an M4 Max): the butterfly over lane ^ 1, 2, 4, 8, 16.
fn simdSum(v: *[32]f32) f32 {
    inline for (.{ 1, 2, 4, 8, 16 }) |s| {
        var next: [32]f32 = undefined;
        for (&next, 0..) |*n, l| n.* = v[l] + v[l ^ s];
        v.* = next;
    }
    return v[0];
}

/// mx.fast.rms_norm, one row of at most 4,096: 4-value chains, two simd_sums, correct rsqrt (rms_norm.metal:36-61).
pub fn rms(x: []const f32, w: []const f32, out: []f32) void {
    std.debug.assert(x.len <= 4096);
    const threads = (x.len + 3) / 4;
    const groups = (threads + 31) / 32;
    var sums: [32]f32 = @splat(0);
    for (0..groups) |g| {
        var lane: [32]f32 = undefined;
        for (&lane, 0..) |*acc, l| {
            acc.* = 0;
            for (0..4) |i| {
                const k = (g * 32 + l) * 4 + i;
                if (k < x.len) acc.* += x[k] * x[k];
            }
        }
        sums[g] = simdSum(&lane);
    }
    const total = simdSum(&sums);
    const mean = total / @as(f32, @floatFromInt(x.len)) + @as(f32, 1e-6);
    const inv: f32 = @floatCast(1.0 / @sqrt(@as(f64, mean))); // metal::precise::rsqrt rounds correctly
    for (x, w, out) |v, wi, *o| o.* = rn(wi * rn(v * inv));
}

/// A subnormal flushed to zero, as the GPU's elementwise kernels read and write them.
fn ftz(v: f32) f32 {
    return if (@abs(v) < std.math.floatMin(f32)) std.math.copysign(@as(f32, 0), v) else v;
}

/// rn of an fp32 result the GPU flushes first: below 2^-126 it is zero, not the smallest normal.
fn rnf(v: f32) f32 {
    return rn(ftz(v));
}

/// mlx_lm's gelu_approx as MLX's bf16 ops, equal for every finite bf16 x; the GPU flushes subnormal fp32 results first.
pub fn gelu(x_in: f32) f32 {
    const x = ftz(x_in);
    const cube = rnf(x * x * x);
    const inner = rnf(x + rnf(scalar(0.044715) * cube));
    const th = rnf(std.math.tanh(rnf(scalar(0.7978845608028654) * inner)));
    return rnf(rnf(0.5 * x) * rnf(1.0 + th));
}
