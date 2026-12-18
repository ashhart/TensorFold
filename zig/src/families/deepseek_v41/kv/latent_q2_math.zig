//! TFQ latent Q2 arithmetic: the orthonormal FWHT-256, Gaussian Lloyd-Max levels, and LSB-first code packing.

const std = @import("std");

/// The transform block: every latent row is coded in whole 256-value FWHT blocks.
pub const block = 256;

/// Max's Lloyd-Max output levels for a unit Gaussian, positive half, at 2, 3 and 4 bits.
const half2 = [_]f32{ 0.4528, 1.5104 };
const half3 = [_]f32{ 0.2451, 0.7560, 1.3440, 2.1520 };
const half4 = [_]f32{ 0.1284, 0.3881, 0.6568, 0.9424, 1.2562, 1.6181, 2.0690, 2.7326 };

fn mirror(comptime half: []const f32) [2 * half.len]f32 {
    var out: [2 * half.len]f32 = undefined;
    for (half, 0..) |v, i| {
        out[half.len - 1 - i] = -v;
        out[half.len + i] = v;
    }
    return out;
}

fn midpoints(comptime lv: []const f32) [lv.len - 1]f32 {
    var out: [lv.len - 1]f32 = undefined;
    for (0..lv.len - 1) |i| out[i] = (lv[i] + lv[i + 1]) * 0.5;
    return out;
}

const levels2 = mirror(&half2);
const levels3 = mirror(&half3);
const levels4 = mirror(&half4);
const cuts2 = midpoints(&levels2);
const cuts3 = midpoints(&levels3);
const cuts4 = midpoints(&levels4);

/// The ascending reconstruction levels of a bit width (2, 3 or 4); code k decodes to levels(bits)[k] x scale.
pub fn levels(bits: u8) []const f32 {
    return switch (bits) {
        2 => &levels2,
        3 => &levels3,
        4 => &levels4,
        else => unreachable,
    };
}

/// The ascending decision thresholds: the midpoints of adjacent levels, so coding picks the nearest level.
pub fn cuts(bits: u8) []const f32 {
    return switch (bits) {
        2 => &cuts2,
        3 => &cuts3,
        4 => &cuts4,
        else => unreachable,
    };
}

/// The code of a scaled value: the count of thresholds at or below it (a tie goes to the upper level).
pub fn nearest(bits: u8, v: f32) u8 {
    var code: u8 = 0;
    for (cuts(bits)) |c| {
        if (v >= c) code += 1;
    }
    return code;
}

/// In-place orthonormal FWHT-256 in f32, butterflies in a fixed order then x 1/16 (exact); it is its own inverse.
pub fn fwht(v: *[block]f32) void {
    var h: usize = 1;
    while (h < block) : (h *= 2) {
        var i: usize = 0;
        while (i < block) : (i += 2 * h) {
            for (i..i + h) |j| {
                const a = v[j];
                const b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
    }
    for (v) |*x| x.* *= 0.0625;
}

/// The fixed sign diagonal applied before the FWHT: bit i of a splitmix64 stream from a constant seed, 1 = negate.
pub const sign_words: [block / 64]u64 = blk: {
    var state: u64 = 0x5446_5132_4c41_5451;
    var out: [block / 64]u64 = undefined;
    for (&out) |*w| {
        state +%= 0x9e37_79b9_7f4a_7c15;
        var z = state;
        z = (z ^ (z >> 30)) *% 0xbf58_476d_1ce4_e5b9;
        z = (z ^ (z >> 27)) *% 0x94d0_49bb_1331_11eb;
        w.* = z ^ (z >> 31);
    }
    break :blk out;
};

fn flip(v: *[block]f32) void {
    for (v, 0..) |*x, i| {
        if ((sign_words[i / 64] >> @intCast(i % 64)) & 1 == 1) x.* = -x.*;
    }
}

/// The forward transform of one block: signs, then the FWHT.
pub fn rotate(v: *[block]f32) void {
    flip(v);
    fwht(v);
}

/// The inverse transform of one block: the FWHT, then signs.
pub fn unrotate(v: *[block]f32) void {
    fwht(v);
    flip(v);
}

/// ORs code into a zeroed LSB-first bitstream at value index; a 3-bit code may straddle two bytes.
pub fn put(buf: []u8, index: usize, bits: u8, code: u8) void {
    const bit = index * bits;
    const shift: u4 = @intCast(bit % 8);
    const w = @as(u16, code) << shift;
    buf[bit / 8] |= @truncate(w);
    if (@as(u8, shift) + bits > 8) buf[bit / 8 + 1] |= @truncate(w >> 8);
}

/// Reads the code at value index from an LSB-first bitstream.
pub fn get(buf: []const u8, index: usize, bits: u8) u8 {
    const bit = index * bits;
    const shift: u4 = @intCast(bit % 8);
    var w: u16 = buf[bit / 8];
    if (@as(u8, shift) + bits > 8) w |= @as(u16, buf[bit / 8 + 1]) << 8;
    const mask = (@as(u16, 1) << @intCast(bits)) - 1;
    return @intCast((w >> shift) & mask);
}

/// The scale of a transformed group: its RMS (f64 sum in index order), rounded once to FP16.
pub fn groupScale(xs: []const f32) f16 {
    var sum: f64 = 0;
    for (xs) |x| sum += @as(f64, x) * @as(f64, x);
    return @floatCast(@sqrt(sum / @as(f64, @floatFromInt(xs.len))));
}

test "latent q2 math: codes round-trip through the bitstream at every width" {
    var prng = std.Random.DefaultPrng.init(0x7f2);
    const r = prng.random();
    for ([_]u8{ 2, 3, 4 }) |bits| {
        var buf: [160]u8 = @splat(0);
        var want: [256]u8 = undefined;
        for (&want, 0..) |*c, i| {
            c.* = r.uintLessThan(u8, @as(u8, 1) << @intCast(bits));
            put(&buf, i, bits, c.*);
        }
        for (want, 0..) |c, i| try std.testing.expectEqual(c, get(&buf, i, bits));
        for (buf[@as(usize, 256) * bits / 8 ..]) |b| try std.testing.expectEqual(@as(u8, 0), b);
    }
}
