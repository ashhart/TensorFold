//! GEGLU through the exact GELU, x / 2 (1 + erf(x / sqrt 2)) times up: fp32 steps and an fp32 erf rounded once.
const std = @import("std");

/// A feed-forward's gated GELU as a config names it: the exact erf form or the tanh form, never one for the other.
pub const Activation = enum {
    gelu_erf,
    gelu_tanh,

    /// A config's hidden_act; null refuses a name whose arithmetic is neither form bit for bit.
    pub fn fromHiddenAct(name: []const u8) ?Activation {
        if (std.mem.eql(u8, name, "gelu")) return .gelu_erf;
        if (std.mem.eql(u8, name, "gelu_pytorch_tanh")) return .gelu_tanh;
        return null;
    }

    /// The op's gelu(gate) * up in fp32 steps.
    pub fn glu(a: Activation, gate: f32, up: f32) f32 {
        return switch (a) {
            .gelu_erf => gegluErf32(gate, up),
            .gelu_tanh => gegluTanh32(gate, up),
        };
    }
};

/// 1 / sqrt 2 rounded to fp32, the multiplier of the erf argument.
pub const sqrt1_2: f32 = std.math.sqrt1_2;

/// From here up erf rounds to 1 in fp32: erfc(4) = 1.5e-8 is under half an fp32 ulp below 1 (2^-25).
pub const saturate: f32 = 4;

/// The float64 series' error bound, relative; the fast path is kept only when no fp32 tie lies within 2^-40.
pub const fast_error: f64 = 0x1p-44;
const tie_room: f64 = 0x1p-40;

/// erf(a) for 0 < a < 4: 2 / sqrt(pi) e^-a^2 sum of (2 a^2)^n a / (2n + 1)!!, terms all positive, nothing cancels.
fn series(comptime T: type, a: T) T {
    const a2 = 2 * a * a; // exact for an fp32 a, in f64 and f128 alike
    var term = a;
    var sum = a;
    var n: T = 1;
    const stop = std.math.floatEps(T) / 128;
    while (n < 512) : (n += 1) {
        term = term * a2 / (2 * n + 1);
        sum += term;
        if (2 * a2 <= 2 * n + 3 and term <= sum * stop) break; // ratio under 1/2: the tail is below 2 terms
    }
    return @as(T, std.math.two_sqrtpi) * @exp(-a * a) * sum;
}

/// Whether `w`'s nearest fp32 is `r` with room for the fast path's error: both neighbouring ties beyond 2^-40 |w|.
fn clearOfTies(w: f64, r: f32) bool {
    const mid: f64 = r;
    const below = (mid + @as(f64, std.math.nextAfter(f32, r, -std.math.inf(f32)))) / 2;
    const above = (mid + @as(f64, std.math.nextAfter(f32, r, std.math.inf(f32)))) / 2;
    const room = @abs(w) * tie_room;
    return w - below > room and above - w > room;
}

/// erf rounded once to fp32 (0 ulp): float64 unless a tie is near, then f128; odd, -0 kept, NaN passes.
pub fn erf32(x: f32) f32 {
    if (std.math.isNan(x) or x == 0) return x;
    const a = @abs(x);
    if (a >= saturate) return std.math.copysign(@as(f32, 1), x);
    const w = series(f64, @as(f64, a));
    const fast: f32 = @floatCast(w);
    const v: f32 = if (clearOfTies(w, fast)) fast else @floatCast(series(f128, @as(f128, a)));
    return std.math.copysign(v, x);
}

/// erf32 through f128 alone, the reference the fast path is checked against.
pub fn erf32Wide(x: f32) f32 {
    if (std.math.isNan(x) or x == 0) return x;
    const a = @abs(x);
    if (a >= saturate) return std.math.copysign(@as(f32, 1), x);
    return std.math.copysign(@as(f32, @floatCast(series(f128, @as(f128, a)))), x);
}

/// The exact GELU in fp32 steps, each rounded: (x * 0.5) * (1 + erf32(x * sqrt1_2)).
pub fn geluErf32(x: f32) f32 {
    return x * 0.5 * (1 + erf32(x * sqrt1_2));
}

/// The GEGLU op: geluErf32(gate) * up, one more fp32 rounding.
pub fn gegluErf32(gate: f32, up: f32) f32 {
    return geluErf32(gate) * up;
}

/// sqrt(2 / pi) and 0.044715 in fp32: the tanh form's constants.
pub const tanh_c0: f32 = 0.7978845608028654;
pub const tanh_c1: f32 = 0.044715;

/// The tanh approximation in fp32 steps, (x * 0.5) (1 + tanh(c0 (x + c1 x^3))): a different op, never a stand-in.
pub fn geluTanh32(x: f32) f32 {
    return x * 0.5 * (1 + std.math.tanh(tanh_c0 * (x + tanh_c1 * x * x * x)));
}

pub fn gegluTanh32(gate: f32, up: f32) f32 {
    return geluTanh32(gate) * up;
}

/// v to the nearest bf16, ties to even; NaN stays NaN.
pub fn bf16(v: f32) f32 {
    if (std.math.isNan(v)) return v;
    const u: u32 = @bitCast(v);
    const r = u +% (0x7fff + ((u >> 16) & 1));
    return @bitCast(r & 0xffff0000);
}

/// The BF16 row contract of a CUDA kernel like tf_gelu_erf_rows with an exact erf: bf16(bf16(gelu(g)) * up).
pub fn gegluErfBf16(gate: f32, up: f32) f32 {
    return bf16(bf16(geluErf32(gate)) * up);
}

/// The host CPU row of the op: out[i] = gegluErf32(gate[i], up[i]).
pub fn gegluErfRows(gate: []const f32, up: []const f32, out: []f32) void {
    std.debug.assert(gate.len == up.len and up.len == out.len);
    for (gate, up, out) |g, u, *o| o.* = gegluErf32(g, u);
}

/// Whether `out` is gegluErfRows' row bit for bit; the gate a tanh row, or any other erf, fails.
pub fn isGegluErfRow(gate: []const f32, up: []const f32, out: []const f32) bool {
    if (gate.len != up.len or up.len != out.len) return false;
    for (gate, up, out) |g, u, o| {
        if (@as(u32, @bitCast(gegluErf32(g, u))) != @as(u32, @bitCast(o))) return false;
    }
    return true;
}

test "erf32: hand values, odd with -0 kept, NaN, saturation from 4" {
    try std.testing.expectEqual(@as(f32, 0.8427007929497148693), erf32(1));
    try std.testing.expectEqual(@as(f32, 0.5204998778130465377), erf32(0.5));
    try std.testing.expectEqual(@as(f32, 0.9953222650189527342), erf32(2));
    try std.testing.expectEqual(@as(f32, -0.9999779095030014146), erf32(-3));
    try std.testing.expectEqual(@as(u32, 0x80000000), @as(u32, @bitCast(erf32(-0.0))));
    try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(erf32(0.0))));
    try std.testing.expect(std.math.isNan(erf32(std.math.nan(f32))));
    try std.testing.expectEqual(@as(f32, 1), erf32(std.math.inf(f32)));
    try std.testing.expectEqual(@as(f32, -1), erf32(-saturate));
    try std.testing.expectEqual(@as(f32, 1), erf32Wide(std.math.nextAfter(f32, saturate, 0)));
    try std.testing.expectEqual(@as(f32, 0x1p-149), erf32(0x1p-149)); // 1.128 of the smallest subnormal
}

test "erf32: the float64 series within its bound of f128's, and the fast path equal to f128's rounding" {
    var worst: f64 = 0;
    var bits: u32 = @bitCast(@as(f32, 0x1p-30));
    while (bits < @as(u32, @bitCast(saturate))) : (bits += 40_009) {
        const a: f32 = @bitCast(bits);
        const wide = series(f128, @as(f128, a));
        const rel: f64 = @floatCast(@abs((@as(f128, series(f64, @as(f64, a))) - wide) / wide));
        worst = @max(worst, rel);
        try std.testing.expectEqual(erf32Wide(a), erf32(a));
        try std.testing.expectEqual(-erf32(a), erf32(-a));
    }
    try std.testing.expect(worst < fast_error);
}

test "GEGLU erf: hand values against the once-rounded exact GELU, zero and the signs of up" {
    const g1: f32 = 0.8413447460685429486; // gelu(1) = (1 + erf(1 / sqrt 2)) / 2 rounded once: 0x3f57625f
    try std.testing.expectEqual(@as(u32, 0x3f57625e), @as(u32, @bitCast(geluErf32(1)))); // the fp32 steps' value
    try std.testing.expectEqual(std.math.nextAfter(f32, g1, 0), geluErf32(1));
    try std.testing.expectEqual(@as(f32, 0), gegluErf32(0, 3));
    try std.testing.expectEqual(-gegluErf32(1.5, 2), gegluErf32(1.5, -2));
    try std.testing.expectEqual(geluErf32(2.25), gegluErf32(2.25, 1));
    try std.testing.expectEqual(Activation.gelu_erf, Activation.fromHiddenAct("gelu").?);
    try std.testing.expectEqual(gegluErf32(-0.75, 1.25), Activation.gelu_erf.glu(-0.75, 1.25));
}
