//! TF_QWEN4_EXPERT_Q2 (fast mode, default off).
const std = @import("std");
const builtin = @import("builtin");

/// A 2-bit code's value before its scales (the Metal kernels' TF_Q2_LUT).
pub const lut = [4]f32{ 1.0772, 3.9342, -1.0772, -3.9342 };

/// The FP4 E2M1 codes' values (the Metal kernels' TF_FP4_LUT).
pub const fp4 = [16]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0 };

/// An FP4 byte (two weights) to a nibble of two 2-bit codes: the reference table.
pub const fp4_byte_to_q2_nib: [256]u8 = blk: {
    @setEvalBranchQuota(4000);
    var t: [256]u8 = undefined;
    for (0..256) |b| {
        const lo: u8 = @intCast(b & 0xF);
        const hi: u8 = @intCast((b >> 4) & 0xF);
        const q_lo: u8 = if (lo < 8) (if (lo < 5) 0 else 1) else (if (lo < 13) 2 else 3);
        const q_hi: u8 = if (hi < 8) (if (hi < 5) 0 else 1) else (if (hi < 13) 2 else 3);
        t[b] = q_lo | (q_hi << 2);
    }
    break :blk t;
};

/// The reference transcode, one byte at a time through the table.
pub fn transcodeTable(dst: []u8, src: []const u8) void {
    std.debug.assert(src.len == 2 * dst.len);
    for (dst, 0..) |*d, i| d.* = fp4_byte_to_q2_nib[src[2 * i]] | (fp4_byte_to_q2_nib[src[2 * i + 1]] << 4);
}

/// Four nibbles of a little-endian u16 (two FP4 bytes) to their four codes, one bit-parallel pass.
inline fn codes(comptime T: type, v: T) T {
    const sign = (v >> @splat(3)) & @as(T, @splat(0x1111));
    const big = (((v & @as(T, @splat(0x7777))) + @as(T, @splat(0x3333))) >> @splat(3)) & @as(T, @splat(0x1111));
    const q = (sign << @splat(1)) | big;
    return (q & @as(T, @splat(3))) | ((q >> @splat(2)) & @as(T, @splat(0xc))) | ((q >> @splat(4)) & @as(T, @splat(0x30))) | ((q >> @splat(6)) & @as(T, @splat(0xc0)));
}

/// The table's bytes, 16 at a time (`src` is twice `dst`'s length; the reader threads run this on each read).
pub fn transcode(dst: []u8, src: []const u8) void {
    comptime std.debug.assert(builtin.cpu.arch.endian() == .little);
    std.debug.assert(src.len == 2 * dst.len);
    const W = 16;
    const V = @Vector(W, u16);
    var i: usize = 0;
    while (i + W <= dst.len) : (i += W) {
        const v: V = @bitCast(src[2 * i ..][0 .. 2 * W].*);
        const out: @Vector(W, u8) = @truncate(codes(V, v));
        dst[i..][0..W].* = out;
    }
    while (i < dst.len) : (i += 1) {
        const v: u16 = @as(u16, src[2 * i]) | (@as(u16, src[2 * i + 1]) << 8);
        dst[i] = @truncate(codes(@Vector(1, u16), @splat(v))[0]);
    }
}

test "expert Q2: the bit-parallel transcode is the reference table for every pair of FP4 bytes" {
    var src: [2 * 65536 + 6]u8 = undefined;
    for (0..65536) |v| {
        src[2 * v] = @truncate(v);
        src[2 * v + 1] = @truncate(v >> 8);
    }
    // an odd tail past the vector width
    @memcpy(src[2 * 65536 ..], &[_]u8{ 0x0f, 0xf0, 0x5d, 0x87, 0x34, 0xc9 });
    var want: [src.len / 2]u8 = undefined;
    var got: [src.len / 2]u8 = undefined;
    transcodeTable(&want, &src);
    transcode(&got, &src);
    try std.testing.expectEqualSlices(u8, &want, &got);
}

test "expert Q2: each code is the nearest of the two levels to its FP4 weight's magnitude, sign kept" {
    for (0..16) |n| {
        const q = fp4_byte_to_q2_nib[n] & 3;
        const v = fp4[n];
        const level = lut[q];
        try std.testing.expect(std.math.signbit(v) == (level < 0));
        // 0 .. 2 below the midpoint of the two levels, 3 .. 6 above it
        const mid = (lut[0] + lut[1]) / 2;
        try std.testing.expectEqual(@abs(v) > mid, @abs(level) > mid);
        // the high nibble lands two bits up
        try std.testing.expectEqual(q, fp4_byte_to_q2_nib[n << 4] >> 2);
    }
}
