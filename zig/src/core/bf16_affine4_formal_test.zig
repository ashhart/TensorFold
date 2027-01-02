//! Exhaustive boundary and differential tests aligning bf16_round and affine4_host to formal/rattle/bf16_affine4.
const std = @import("std");
const bf16_round = @import("bf16_round");
const affine4 = @import("affine4_host.zig");
const t = std.testing;

fn specBf16Bits(u: u32) u16 {
    if ((u & 0x7fff_ffff) > 0x7f80_0000) return @truncate((u >> 16) | 0x40);
    const lsb: u32 = (u >> 16) & 1;
    const sum: u64 = @as(u64, u) + 0x7fff + lsb;
    std.debug.assert(sum < (@as(u64, 1) << 32));
    return @truncate(sum >> 16);
}

fn specPack8(q: [8]u4) u32 {
    var w: u32 = 0;
    for (q, 0..) |nibble, i| w |= @as(u32, nibble) << @intCast(4 * i);
    return w;
}

fn specUnpackLane(w: u32, lane: u3) u4 {
    return @truncate((w >> (@as(u5, lane) * 4)) & 0xf);
}

test "bf16 formal: bits matches proved RNE and quiet-NaN spec on all boundary patterns and idempotence" {
    for (0..1 << 16) |h_usize| {
        const h: u16 = @intCast(h_usize);
        const wide: u32 = @as(u32, h) << 16;
        if ((wide & 0x7fff_ffff) <= 0x7f80_0000) {
            try t.expectEqual(h, bf16_round.bits(@bitCast(wide)));
        }
        for ([_]u32{ 0, 1, 0x7fff, 0x8000, 0x8001, 0xffff }) |lo| {
            const u = wide | lo;
            const got = bf16_round.bits(@bitCast(u));
            const want = specBf16Bits(u);
            try t.expectEqual(want, got);
            try t.expectEqual(u >> 31, got >> 15);
            if ((u & 0x7fff_ffff) > 0x7f80_0000) {
                try t.expect((got & 0x0040) != 0);
                try t.expect((got & 0x7fff) > 0x7f80);
            }
        }
    }
}

test "bf16 formal: planted negative control confirms unguarded wrapping addition corrupts NaNs" {
    const snan: u32 = 0x7f80_0001;
    const neg_nan: u32 = 0xffff_ffff;
    const broken_snan: u16 = @truncate((snan +% 0x7fff +% ((snan >> 16) & 1)) >> 16);
    const broken_neg: u16 = @truncate((neg_nan +% 0x7fff +% ((neg_nan >> 16) & 1)) >> 16);
    try t.expectEqual(@as(u16, 0x7f80), broken_snan);
    try t.expectEqual(@as(u16, 0x0000), broken_neg);
    try t.expectEqual(@as(u16, 0x7fc0), bf16_round.bits(@bitCast(snan)));
    try t.expectEqual(@as(u16, 0xffff), bf16_round.bits(@bitCast(neg_nan)));
}

test "affine4 formal: 8-lane low-bit-first packing is bijective and matches affine4_host dequantize" {
    var prng = std.Random.DefaultPrng.init(0xa4f1_6400);
    for (0..4096) |iter| {
        var q: [8]u4 = undefined;
        for (&q, 0..) |*slot, lane| {
            slot.* = if (iter == 0)
                @intCast(lane)
            else if (iter == 1)
                @intCast(15 - lane)
            else
                prng.random().int(u4);
        }
        const word = specPack8(q);
        for (0..8) |lane| try t.expectEqual(q[lane], specUnpackLane(word, @intCast(lane)));
    }

    var words: [8]u32 = undefined;
    var expected: [64]f32 = undefined;
    for (0..8) |wi| {
        var q: [8]u4 = undefined;
        for (0..8) |lane| {
            const code: u4 = @intCast((wi * 3 + lane) & 0xf);
            q[lane] = code;
            expected[wi * 8 + lane] = 2.0 * @as(f32, @floatFromInt(code)) - 4.0;
        }
        words[wi] = specPack8(q);
    }
    const scales = [_]u16{bf16_round.bits(2.0)};
    const biases = [_]u16{bf16_round.bits(-4.0)};
    var out: [64]f32 = undefined;
    affine4.dequantize(&words, &scales, &biases, &out);
    for (expected, out) |want, got| try t.expectEqual(want, got);
}
