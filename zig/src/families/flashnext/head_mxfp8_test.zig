//! TF_FLASHNEXT_HEAD_MXFP8's re-code through the drafter's MXFP8 encoder, on head-shaped BF16 rows without a device.
const std = @import("std");
const testing = std.testing;
const mx = @import("cuda_mtp_mxfp8.zig");

fn bf16Bits(v: f32) u16 {
    return @intCast(@as(u32, @bitCast(v)) >> 16);
}

fn fromBits(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

/// A head-shaped BF16 fixture [n, k]: rows of very different scale, both signs, zeros and a last row near 2^-110.
fn fixture(bytes: []u8, n: usize, k: usize) void {
    for (0..n * k) |i| {
        const row = i / k;
        const col = i % k;
        const exp: i32 = @as(i32, @intCast(row * 7 + col / 32)) - 20 - @as(i32, if (row == n - 1) 120 else 0);
        const mag: f32 = if (col % 11 == 0) 0 else std.math.ldexp(@as(f32, 1.0) + @as(f32, @floatFromInt(col % 17)) / 17.0, exp);
        std.mem.writeInt(u16, bytes[i * 2 ..][0..2], bf16Bits(if (col % 3 == 0) -mag else mag), .little);
    }
}

test "head mxfp8: each 32-input group along K takes the least power of two bringing its top to 448, codes within E4M3's step" {
    const n = 5;
    const k = 256;
    var bytes: [n * k * 2]u8 = undefined;
    fixture(&bytes, n, k);
    var codes: [n * k]u8 = undefined;
    var scales: [n * k / 32]u8 = undefined;
    mx.encode(&bytes, n, k, &codes, &scales);
    const codec = @import("core").exlr8.codec;
    for (0..n) |row| for (0..k / 32) |g| {
        // a group is 32 consecutive inputs of one row: it never straddles rows, and its scale byte is row * k/32 + g
        const at = row * (k / 32) + g;
        const e = @as(i32, scales[at]) - 127;
        var top: f32 = 0;
        for (0..32) |i| top = @max(top, @abs(fromBits(std.mem.readInt(u16, bytes[(row * k + g * 32 + i) * 2 ..][0..2], .little))));
        if (top > 0 and e > -126) {
            try testing.expect(std.math.ldexp(top, -e) <= 448.0);
            try testing.expect(std.math.ldexp(top, -(e - 1)) > 448.0);
        }
        for (0..32) |i| {
            const j = row * k + g * 32 + i;
            const w = fromBits(std.mem.readInt(u16, bytes[j * 2 ..][0..2], .little));
            const got = std.math.ldexp(codec.e4m3Value(codes[j]), e);
            try testing.expect(std.math.sign(got) == std.math.sign(w) or got == 0);
            try testing.expect(@abs(got - w) <= @abs(w) / 16.0 + std.math.ldexp(@as(f32, 1), e - 10));
        }
    };
}

test "head mxfp8: a row cut of the head (TF_FLASHNEXT_SHARD_HEAD) encodes to the same rows of the whole head's codes" {
    const n = 4;
    const k = 128;
    var bytes: [n * k * 2]u8 = undefined;
    fixture(&bytes, n, k);
    var codes: [n * k]u8 = undefined;
    var scales: [n * k / 32]u8 = undefined;
    mx.encode(&bytes, n, k, &codes, &scales);
    var half_codes: [n * k / 2]u8 = undefined;
    var half_scales: [n * k / 64]u8 = undefined;
    mx.encode(bytes[bytes.len / 2 ..], n / 2, k, &half_codes, &half_scales);
    try testing.expectEqualSlices(u8, codes[codes.len / 2 ..], &half_codes);
    try testing.expectEqualSlices(u8, scales[scales.len / 2 ..], &half_scales);
}
