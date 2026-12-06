//! Host mirror of the Metal packed E4M3 expansion (tf_e4m3x4_scaled, tf_fp8x4), checked against main's tf_e8_value.
const std = @import("std");

/// fp16 bits of four E4M3 codes' values times 2^-8 in lane order; 0x7f and 0xff become signed quiet NaN.
pub fn scaledBits(q: u32) [4]u16 {
    const lo = q & 0x007F007F;
    const hi = (q >> 8) & 0x007F007F;
    const a = ((lo << 7) | ((q & 0x00800080) << 8)) ^ (((lo + 0x00010001) & 0x00800080) * 0x83);
    const b = ((hi << 7) | (((q >> 8) & 0x00800080) << 8)) ^ (((hi + 0x00010001) & 0x00800080) * 0x83);
    return .{ @truncate(a), @truncate(b), @truncate(a >> 16), @truncate(b >> 16) };
}

/// tf_fp8x4: each code's value, decoded before any scale multiplies it.
pub fn values(q: u32) [4]f32 {
    var out: [4]f32 = undefined;
    for (scaledBits(q), &out) |h, *v| v.* = @as(f32, @floatCast(@as(f16, @bitCast(h)))) * 256.0;
    return out;
}

/// Main's tf_e8_value from exlr8_codebooks.h, the decoder tf_e4m3 returns.
pub fn mainValue(code: u8) f32 {
    if (code & 127 == 127) return @bitCast((@as(u32, code & 128) << 24) | 0x7FC00000);
    const v = mainHalf((@as(u32, code) & 127) << 7) * 256.0;
    return if (code & 128 != 0) -v else v;
}

/// Main's tf_e8_half: fp16 bits to fp32 by integer steps.
fn mainHalf(h: u32) f32 {
    const sign = (h & 0x8000) << 16;
    const e = (h >> 10) & 31;
    var m = h & 1023;
    if (e == 31) return @bitCast(sign | 0x7F800000 | (m << 13));
    if (e != 0) return @bitCast(sign | ((e + 112) << 23) | (m << 13));
    if (m == 0) return @bitCast(sign);
    var exponent: u32 = 113;
    while (m < 1024) : (exponent -= 1) m <<= 1;
    return @bitCast(sign | (exponent << 23) | ((m & 1023) << 13));
}

/// The expansion before this fix: no NaN codes, the 2^-8 factor folded into the scale.
fn oldScaled(code: u8) f32 {
    const h: u16 = (@as(u16, code & 0x7F) << 7) | (@as(u16, code & 0x80) << 8);
    return @floatCast(@as(f16, @bitCast(h)));
}

fn same(want: f32, got: f32) bool {
    if (std.math.isNan(want)) return std.math.isNan(got) and std.math.signbit(want) == std.math.signbit(got);
    return @as(u32, @bitCast(want)) == @as(u32, @bitCast(got));
}

test "E4M3 packed expansion: all 256 codes in every byte lane equal main's decoder, NaN sign included" {
    for (0..256) |c| {
        const code: u8 = @intCast(c);
        for (0..4) |lane| {
            const q = @as(u32, code) << @intCast(8 * lane) | (@as(u32, 0x38) << @intCast(8 * ((lane + 1) % 4)));
            const got = values(q)[lane];
            try std.testing.expect(same(mainValue(code), got));
        }
    }
    try std.testing.expectEqual(@as(u16, 0x7E00), scaledBits(0x7F)[0]);
    try std.testing.expectEqual(@as(u16, 0xFE00), scaledBits(0xFF)[0]);
    try std.testing.expectEqual(@as(f32, 480), oldScaled(0x7F) * 256);
}

test "E4M3 decode then scale: zero, NaN, infinite and huge scales match main's value times scale" {
    const inf = std.math.inf(f32);
    const top = std.math.floatMax(f32);
    const scales = [_]f32{ 0, -0.0, 1, 0x1p-149, 0x1p-126, 0x1p120, 0x1p127, top, inf, -inf, std.math.nan(f32) };
    for (scales) |s| for (0..256) |c| {
        const code: u8 = @intCast(c);
        const main = mainValue(code) * s;
        const got = values(code)[0] * s;
        try std.testing.expect(if (std.math.isNan(main)) std.math.isNan(got) else same(main, got));
    };
    // the old order overflowed the scale first: code 0 at scale 2^120 gave 0 * inf
    var big: f32 = 0x1p120;
    _ = &big;
    try std.testing.expect(std.math.isNan(oldScaled(0) * (big * 256)));
    try std.testing.expectEqual(@as(f32, 0), values(0)[0] * big);
}

test "E4M3 projection rows: zero codes at a huge scale stay zero and a NaN code stays NaN, as in main" {
    const x = [_]f32{ 1, -2, 0.5, 3 };
    var big: f32 = 0x1p120;
    _ = &big;
    for ([_]u32{ 0, 0x7F, 0xFF00, 0x38_00_7F_00 }) |q| {
        const v = values(q);
        var fixed: f32 = 0;
        var main: f32 = 0;
        var old: f32 = 0;
        for (0..4) |i| {
            const code: u8 = @truncate(q >> @intCast(8 * i));
            fixed += v[i] * x[i];
            main += mainValue(code) * big * x[i];
            old += oldScaled(code) * x[i];
        }
        fixed *= big;
        old *= big * 256;
        try std.testing.expectEqual(std.math.isNan(main), std.math.isNan(fixed));
        if (!std.math.isNan(main)) try std.testing.expectEqual(main, fixed);
        if (q == 0) try std.testing.expect(std.math.isNan(old));
        if (q == 0x7F) try std.testing.expect(!std.math.isNan(old));
    }
}
