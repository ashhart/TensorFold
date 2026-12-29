//! Muse Glimmer's HIP contract pieces in float64: e2m1 and E4M3 from their bits, bf16 rounding, the served geometry.
const std = @import("std");
const core = @import("core");
const Profile = @import("contract_entry.zig").Profile;

const c = core.contract.spec;

pub const hidden: usize = 6656;
pub const ffn: usize = 19968;
pub const vocab: usize = 202048;
pub const head: usize = 128;
pub const q_heads: usize = 32;
pub const kv_heads: usize = 2;
pub const window: usize = 2048;
/// A sliding layer's ring: the window and one 2048-row prompt chunk.
pub const ring: usize = window + 2048;
pub const rms_eps: f32 = 1e-5;
pub const post_eps: f32 = 1e-8;
pub const qk_scale: f32 = 3.87;
pub const output_multiplier: f32 = 0.19611613513818404;
pub const softcap: f32 = 20;
pub const rope_theta: f64 = 500000;
pub const u32_: f64 = 0x1p-24;

pub fn pick(profile: Profile, comptime smoke: []const c.Shape, comptime full: []const c.Shape) []const c.Shape {
    return if (profile == .smoke) smoke else full;
}

/// An e2m1 nibble: 1 sign, 2 exponent and 1 mantissa bits (0, 0.5, 1, 1.5, 2, 3, 4, 6).
pub fn e2m1(nib: u8) f64 {
    const e: i32 = (nib >> 1) & 3;
    const m: f64 = @floatFromInt(nib & 1);
    const v = if (e == 0) m * 0.5 else std.math.ldexp(1 + m * 0.5, e - 1);
    return if (nib & 8 != 0) -v else v;
}

/// An E4M3 byte (bias 7, no infinities, S.1111.111 NaN).
pub fn e4m3(b: u8) f64 {
    const e: i32 = (b >> 3) & 15;
    const m: f64 = @floatFromInt(b & 7);
    if (e == 15 and b & 7 == 7) return std.math.nan(f64);
    const v = if (e == 0) std.math.ldexp(m / 8, -6) else std.math.ldexp(1 + m / 8, e - 7);
    return if (b & 0x80 != 0) -v else v;
}

/// Code `j` of a packed row: two a byte, the low nibble first.
pub fn nibble(row: []const u8, j: usize) u8 {
    return (row[j / 2] >> @intCast(4 * (j & 1))) & 0xf;
}

pub fn bf(v: f64) f64 {
    return core.bf16_round.bf16(v);
}

pub fn val(word: u16) f64 {
    return c.fromBf16(word);
}

pub fn bits(v: f64) u16 {
    return c.toBf16(@floatCast(v));
}

pub fn sigmoid(g: f64) f64 {
    return 1 / (1 + @exp(-g));
}

/// gamma(d) at fp32's unit roundoff.
pub fn gamma(d: usize) f64 {
    return c.gamma(@floatFromInt(d), u32_);
}

/// bf16 values in [-scale, scale): random bits, rounded once.
pub fn randomBf16(rng: std.Random, out: []u16, scale: f32) void {
    for (out) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * scale);
}

pub fn randomF32(rng: std.Random, out: []f32, lo: f32, hi: f32) void {
    for (out) |*v| v.* = lo + rng.float(f32) * (hi - lo);
}

/// NaN, +Inf, -Inf, and both infinities in one row, at the starts of rows 0 to 3 of `width` values.
pub fn plant(x: []u16, width: usize) void {
    const at = [_][2]usize{ .{ 0, width / 3 }, .{ 1, width / 2 }, .{ 2, width - 1 }, .{ 3, 0 }, .{ 3, width - 1 } };
    const put = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), std.math.inf(f32), -std.math.inf(f32) };
    for (at, put) |p, v| if ((p[0] + 1) * width <= x.len) {
        x[p[0] * width + p[1]] = c.toBf16(v);
    };
}

/// NaN, +Inf, -Inf, and both infinities in one FP32 row, at the starts of rows 0 to 3 of `width` values.
pub fn plantF32(x: []f32, width: usize) void {
    const at = [_][2]usize{ .{ 0, width / 3 }, .{ 1, width / 2 }, .{ 2, width - 1 }, .{ 3, 0 }, .{ 3, width - 1 } };
    const put = [_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32), std.math.inf(f32), -std.math.inf(f32) };
    for (at, put) |p, v| if ((p[0] + 1) * width <= x.len) {
        x[p[0] * width + p[1]] = v;
    };
}

/// The RoPE inverse frequencies in f32, 1 / theta^(2i / 128), as transformers' default rope rounds them.
pub fn inverse() [64]f32 {
    var out: [64]f32 = undefined;
    for (&out, 0..) |*v, i| v.* = @floatCast(1 / std.math.pow(f64, rope_theta, @as(f64, @floatFromInt(2 * i)) / 128));
    return out;
}

/// Allowance of a bf16 output: its half ulp and the bf16 floor on top of a derived working error.
pub fn store(want: f64, work: f64) f64 {
    return work + 0x1p-8 * (@abs(want) + work) + 0x1p-133;
}

test "e2m1 and E4M3 decode their tables" {
    const want = [_]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    for (want, 0..) |w, i| {
        try std.testing.expectEqual(w, e2m1(@intCast(i)));
        try std.testing.expectEqual(-w, e2m1(@intCast(i | 8)));
    }
    try std.testing.expectEqual(@as(f64, 1), e4m3(0x38));
    try std.testing.expectEqual(@as(f64, 448), e4m3(0x7e));
    try std.testing.expectEqual(@as(f64, 0x1p-9), e4m3(0x01));
    try std.testing.expect(std.math.isNan(e4m3(0x7f)) and std.math.isNan(e4m3(0xff)));
    try std.testing.expectEqual(@as(u8, 0xc), nibble(&.{0xc3}, 1));
}
