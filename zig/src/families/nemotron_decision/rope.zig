//! YaRN inverse frequencies as transformers computes them, and the factor the tables' cos and sin are scaled by.
const std = @import("std");
const Rope = @import("config.zig").Rope;

/// transformers' `yarn_get_mscale`.
fn mscale(scale: f64, m: f64) f64 {
    return if (scale <= 1) 1.0 else 0.1 * m * @log(scale) + 1.0;
}

/// The attention factor `_compute_yarn_parameters` multiplies cos and sin by.
pub fn attentionFactor(r: Rope) f64 {
    if (r.mscale != 0 and r.mscale_all_dim != 0) return mscale(r.factor, r.mscale) / mscale(r.factor, r.mscale_all_dim);
    return mscale(r.factor, 1);
}

fn correctionDim(rotations: f64, dim: f64, base: f64, max: f64) f64 {
    return (dim * @log(max / (rotations * 2 * std.math.pi))) / (2 * @log(base));
}

/// The release's own inv_freq words: transformers' float32 pow is not correctly rounded (index 19 is 1 ulp off).
const release_words = @import("core").rope_words.referenceWords(64, @embedFile("rope_inv_freq.txt"));

fn isRelease(r: Rope, dim: usize) bool {
    return dim == 128 and r.theta == 5e6 and r.factor == 16 and r.original_max == 16384 and r.beta_fast == 32 and
        r.beta_slow == 1 and r.truncate;
}

/// inv_freq [dim / 2]: the release's frozen words for its own settings, else transformers' float32 steps.
pub fn invFreq(r: Rope, dim: usize, out: []f32) void {
    if (isRelease(r, dim)) return @memcpy(out, &release_words);
    computed(r, dim, out);
}

/// inv_freq [dim / 2] as transformers computes it in float32 (its pow correctly rounded here).
pub fn computed(r: Rope, dim: usize, out: []f32) void {
    const d: f64 = @floatFromInt(dim);
    var low = correctionDim(r.beta_fast, d, r.theta, @floatFromInt(r.original_max));
    var high = correctionDim(r.beta_slow, d, r.theta, @floatFromInt(r.original_max));
    if (r.truncate) {
        low = @floor(low);
        high = @ceil(high);
    }
    low = @max(low, 0);
    high = @min(high, d - 1);
    if (low == high) high += 0.001;
    const factor: f32 = @floatCast(r.factor);
    for (out, 0..) |*o, i| {
        const e: f32 = @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(dim));
        const pos_freq: f32 = @floatCast(std.math.pow(f64, r.theta, @as(f64, e)));
        const extrap: f32 = 1.0 / pos_freq;
        const interp: f32 = 1.0 / (factor * pos_freq);
        const lin: f32 = (@as(f32, @floatFromInt(i)) - @as(f32, @floatCast(low))) / @as(f32, @floatCast(high - low));
        const ramp: f32 = std.math.clamp(lin, 0, 1);
        const keep: f32 = 1 - ramp; // inv_freq_extrapolation_factor
        o.* = interp * (1 - keep) + extrap * keep;
    }
}

test "rope: the release frequencies fall from 1 and match float32 steps but for one word" {
    const r: Rope = .{ .theta = 5e6, .factor = 16, .original_max = 16384, .beta_fast = 32, .beta_slow = 1, .mscale = 1, .mscale_all_dim = 1, .llama4_beta = 0.1, .truncate = true };
    var inv: [64]f32 = undefined;
    var own: [64]f32 = undefined;
    invFreq(r, 128, &inv);
    computed(r, 128, &own);
    try std.testing.expectEqual(@as(f32, 1), inv[0]);
    for (1..64) |i| try std.testing.expect(inv[i] < inv[i - 1]);
    // the frozen words differ from correctly rounded float32 steps at index 19 alone, by one ulp
    for (inv, own, 0..) |x, y, i| if (i == 19)
        try std.testing.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(y)) + 1)
    else
        try std.testing.expectEqual(x, y);
    try std.testing.expectEqual(@as(f64, 1), attentionFactor(r));
}
