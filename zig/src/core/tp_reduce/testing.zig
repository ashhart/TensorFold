//! Shared test inputs: rank vectors with the values fp32 addition orders differently, and the canonical sum.
const std = @import("std");
const Elem = @import("schedule.zig").Elem;

/// The canonical fp32 sum, written apart from the module: r0, then each next rank, by refAdd's NaN rules.
pub fn canonical(vals: []const f32) f32 {
    var acc = vals[0];
    for (vals[1..]) |v| acc = refAdd(acc, v);
    return acc;
}

fn isNan(bits: u32) bool {
    return bits & 0x7f80_0000 == 0x7f80_0000 and bits & 0x007f_ffff != 0;
}

/// One rank-order step of the canonical sum, from the bits.
pub fn refAdd(acc: f32, v: f32) f32 {
    const a: u32 = @bitCast(acc);
    const b: u32 = @bitCast(v);
    if (isNan(a)) return @bitCast(a | 0x0040_0000);
    if (isNan(b)) return @bitCast(b | 0x0040_0000);
    const s = acc + v;
    return if (isNan(@bitCast(s))) @bitCast(@as(u32, 0x7fc0_0000)) else s;
}

/// Values whose sums depend on order, signed zeros, Inf, NaN payloads and subnormals.
pub const nasty = [_]u32{
    0x4b80_0000, 0x3f80_0000, 0xcb80_0000, 0x3f80_0000, // 2^24, 1, -2^24, 1: the order decides the 1s
    0x7f7f_ffff, 0x7f7f_ffff, 0xff7f_ffff, 0x3f80_0000, // overflow to Inf, or not
    0x8000_0000, 0x0000_0000, 0x8000_0000, 0x8000_0000, // signed zeros
    0x7f80_0000, 0xff80_0000, 0x3f80_0000, 0x7f80_0000, // Inf - Inf
    0x7fc0_0001, 0x7fa0_0002, 0xffc0_0003, 0x3f80_0000, // three NaN payloads, one signalling
    0x0000_0001, 0x807f_ffff, 0x0080_0000, 0x0000_0003, // subnormals and the smallest normal
    0x3380_0000, 0x3f80_0000, 0x3380_0000, 0xbf80_0000, // 2^-24 + 1 + 2^-24 - 1
};

/// Fills rank r's elements: element i takes nasty values in a pattern every rank shares, else wide random values.
pub fn fillRanks(elem: Elem, rand: std.Random, ranks: [][]u8, elems: usize) void {
    for (ranks, 0..) |buf, r| for (0..elems) |i| {
        const pick = (i * 4 + r) % (2 * nasty.len);
        var bits: u32 = if (pick < nasty.len) nasty[pick] else blk: {
            const mag = std.math.pow(f32, 2, @floatFromInt(rand.intRangeAtMost(i32, -30, 30)));
            break :blk @bitCast((rand.float(f32) * 2 - 1) * mag);
        };
        if (elem == .bf16) bits >>= 16;
        switch (elem) {
            .f32 => std.mem.writeInt(u32, buf[4 * i ..][0..4], bits, .little),
            .bf16 => std.mem.writeInt(u16, buf[2 * i ..][0..2], @truncate(bits), .little),
        }
    };
}
