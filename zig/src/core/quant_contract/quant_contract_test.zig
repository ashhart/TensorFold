//! The contract against digests a separate program computed, the CPU's own conversions, and each format's edges.
const std = @import("std");
const quant = @import("root.zig");
const Exact = quant.Exact;
const T = std.testing;

/// Zero, the least subnormal, the subnormals' end, the least normal, 1, the greatest, infinity, NaN; negatives.
const fp16_words = [_]u16{ 0x0000, 0x0001, 0x03ff, 0x0400, 0x3c00, 0x3c01, 0x7bff, 0x7c00, 0x7e00, 0x8000, 0x8001, 0x83ff, 0x8400, 0xbc00, 0xbc01, 0xfbff, 0xfc00 };

const Table = enum {
    mxfp8,
    mxfp8_bf16,
    mxfp4,
    nvfp4,
    inst3,
    mcg,
    mul1,
    mul24,
    tfq3_picks3,
    tfq3_picks4,
    tfq3_picks5,
    tfq3_weight,

    /// The digest of every word, from tools/quant_contract_goldens.py, which shares no code with this folder.
    fn golden(t: Table) u64 {
        return switch (t) {
            .mxfp8 => 0xc1e1b16f6fd07005,
            .mxfp8_bf16 => 0xd7d9b4c5d3d8f635,
            .mxfp4 => 0xba26e2ac48a56da5,
            .nvfp4 => 0x79cea9285d2cf0e5,
            .inst3 => 0xc657d063734892b0,
            .mcg => 0xda00104256842edf,
            .mul1 => 0x17b9f41c07a5126f,
            .mul24 => 0xead1fae29570ba59,
            .tfq3_picks3 => 0xecaa5fe931f5aeb1,
            .tfq3_picks4 => 0xbf38f44d1bad1bf1,
            .tfq3_picks5 => 0xd1fcad5406009bb7,
            .tfq3_weight => 0x8bf3675cb356949b,
        };
    }

    fn hash(t: Table, h: *std.hash.Fnv1a_64) void {
        switch (t) {
            .mxfp8 => for (0..65536) |i| put(h, quant.mxfp8(low(i), high(i, 8)).round(quant.fp32)),
            .mxfp8_bf16 => for (0..65536) |i| put(h, quant.mxfp8(low(i), high(i, 8)).round(quant.bf16)),
            .mxfp4 => for (0..4096) |i| put(h, quant.mxfp4(low(i), high(i, 4)).round(quant.fp32)),
            .nvfp4 => for (0..4096) |i| put(h, quant.nvfp4(low(i), high(i, 4)).round(quant.fp32)),
            .inst3 => for (0..65536) |s| put(h, quant.exl3.word(.inst3, @intCast(s))),
            .mcg => for (0..65536) |s| put(h, quant.exl3.word(.mcg, @intCast(s))),
            .mul1 => for (0..65536) |s| put(h, quant.exl3.word(.mul1, @intCast(s))),
            .mul24 => for (0..65536) |s| put(h, quant.exl3.word(.mul24, @intCast(s))),
            .tfq3_picks3 => picks(h, 3),
            .tfq3_picks4 => picks(h, 4),
            .tfq3_picks5 => picks(h, 5),
            .tfq3_weight => for (fp16_words) |level| for (fp16_words) |step| for (fp16_words) |offset| {
                put(h, quant.tfq3.weight(level, step, offset));
            },
        }
    }
};

fn low(i: usize) u8 {
    return @truncate(i);
}

fn high(i: usize, code_bits: u6) u8 {
    return @intCast(i >> code_bits);
}

fn put(h: *std.hash.Fnv1a_64, word: u64) void {
    var bytes: [4]u8 = undefined;
    std.mem.writeInt(u32, &bytes, @intCast(word), .little);
    h.update(&bytes);
}

/// 64 symbols on each of a strip's 32 lanes, from one linear congruence.
fn picks(h: *std.hash.Fnv1a_64, bits: u32) void {
    var symbol: u32 = 1;
    for (0..32) |lane| {
        var walk: quant.tfq3.Walk = .init(bits, @intCast(lane));
        for (0..64) |_| {
            symbol = symbol *% 1664525 +% 1013904223;
            const pick = walk.next(symbol >> @intCast(32 - 2 * bits));
            put(h, pick.coset << 16 | pick.level);
        }
    }
}

test "quant contract: every format's words have the pinned digests" {
    for (std.enums.values(Table)) |t| {
        var h: std.hash.Fnv1a_64 = .init();
        t.hash(&h);
        T.expectEqual(t.golden(), h.final()) catch |err| {
            std.debug.print("quant contract table {t}\n", .{t});
            return err;
        };
    }
}

test "quant contract: every bf16 and fp16 word survives a round trip, and fp32 holds it too" {
    for ([_]quant.Format{ quant.bf16, quant.fp16 }) |f| for (0..65536) |w| {
        const v = Exact.from(f, w);
        try T.expect(f.same(v.round(f), w));
        try T.expect(f.same(Exact.fromF32(v.toF32()).round(f), w));
        try T.expectEqual(f.isNan(w), v.class == .nan);
    };
}

test "quant contract: one rounding agrees with the CPU's conversions, at every fp16 tie and both ends of fp32" {
    for (0..0x7bff) |w| {
        const below: f32 = @as(f16, @bitCast(@as(u16, @intCast(w))));
        const above: f32 = @as(f16, @bitCast(@as(u16, @intCast(w + 1))));
        const tie: u32 = @bitCast((below + above) / 2);
        const sign = @as(u32, @intCast(w & 1)) << 31;
        for ([_]u32{ tie - 1, tie, tie + 1 }) |near| {
            const v: f32 = @bitCast(near | sign);
            const half: u16 = @bitCast(@as(f16, @floatCast(v)));
            try T.expectEqual(half, Exact.fromF32(v).round(quant.fp16));
        }
    }
    const wide = [_]u64{
        0x0000000000000001, // fp64's least subnormal
        0x3690000000000000, // 2^-150, a tie with zero
        0x3690000000000001,
        0x36a8000000000000, // 1.5 * 2^-149, a tie between subnormals
        0x380fffffe0000000, // the tie between fp32's greatest subnormal and least normal
        0x380fffffdfffffff,
        0x47efffffefffffff, // under and on the tie with infinity
        0x47effffff0000000,
        0x4800000000000000,
    };
    for (wide) |word| {
        const v = Exact.from(quant.fp64, word);
        const single: f32 = @floatCast(@as(f64, @bitCast(word)));
        try T.expectEqual(@as(u32, @bitCast(single)), v.round(quant.fp32));
        try T.expectEqual(word, v.round(quant.fp64));
    }
}

test "quant contract: products and sums of infinities, zeros and NaN" {
    const inf: Exact = .{ .class = .inf };
    const minus: Exact = .{ .class = .inf, .negative = true };
    const zero: Exact = .{};
    const minus_zero: Exact = .{ .negative = true };
    const one = Exact.power(0);
    const minus_one: Exact = .{ .negative = true, .mant = 1 };
    try T.expectEqual(.nan, inf.mul(zero).class);
    try T.expectEqual(.nan, zero.mul(minus).class);
    try T.expectEqual(.nan, inf.add(minus).class);
    try T.expectEqual(.nan, Exact.not_a_number.add(one).class);
    try T.expectEqual(minus, inf.mul(minus_one));
    try T.expectEqual(minus, minus.add(one));
    try T.expectEqual(0x8000, minus_zero.mul(one).round(quant.bf16));
    try T.expectEqual(0x8000, minus_zero.add(minus_zero).round(quant.bf16));
    try T.expectEqual(0, zero.add(minus_zero).round(quant.bf16));
    try T.expectEqual(0, one.add(minus_one).round(quant.bf16));
    try T.expectEqual(0xbf80, minus_one.add(zero).round(quant.bf16));
}

test "quant contract: E4M3, E2M1 and UE8M0 at their edges" {
    const eights = [_]u8{ 0x00, 0x80, 0x01, 0x07, 0x08, 0x38, 0x78, 0x7e, 0xfe, 0x7f, 0xff };
    const singles = [_]u32{ 0, 0x80000000, 0x3b000000, 0x3c600000, 0x3c800000, 0x3f800000, 0x43800000, 0x43e00000, 0xc3e00000, 0x7fc00000, 0x7fc00000 };
    for (eights, singles) |code, single| try T.expectEqual(single, quant.e4m3(code).round(quant.fp32));
    const fours = [_]f32{ 0, 0.5, 1, 1.5, 2, 3, 4, 6 };
    for (fours, 0..) |v, i| {
        const code: u8 = @intCast(i);
        try T.expectEqual(v, quant.e2m1(code).toF32());
        try T.expectEqual(-v, quant.e2m1(code | 8).toF32());
        try T.expectEqual(if (i == 0) 5 else -v, quant.e2m1Nz5(code | 8).toF32());
        try T.expectEqual(v, quant.e2m1Nz5(code | 0xf0).toF32());
    }
    try T.expectEqual(0x00400000, quant.ue8m0(0).round(quant.fp32));
    try T.expectEqual(0x0040, quant.ue8m0(0).round(quant.bf16));
    for (1..255) |byte| try T.expectEqual(byte << 23, quant.ue8m0(@intCast(byte)).round(quant.fp32));
    try T.expect(quant.fp32.isNan(quant.ue8m0(255).round(quant.fp32)));
}

test "quant contract: the tables hold every code's value, in fp32 and in fp64" {
    const decoders = [_]*const fn (u8) Exact{ quant.e4m3, quant.e2m1, quant.ue8m0 };
    const singles = [_]*const [256]f32{ &quant.singles.e4m3, &quant.singles.e2m1, &quant.singles.ue8m0 };
    const doubles = [_]*const [256]f64{ &quant.doubles.e4m3, &quant.doubles.e2m1, &quant.doubles.ue8m0 };
    for (decoders, singles, doubles) |decode, single, double| for (single, double, 0..) |s, d, i| {
        const v = decode(@intCast(i));
        try T.expect(quant.fp32.same(v.round(quant.fp32), @as(u32, @bitCast(s))));
        try T.expect(quant.fp64.same(v.round(quant.fp64), @as(u64, @bitCast(d))));
        try T.expectEqual(v.class == .nan, s != d); // fp32 loses nothing, so only a NaN differs from itself
    };
}

test "quant contract: fp32 holds every MXFP8 and MXFP4 weight, or it is past the range from 247 and 253" {
    for (0..256) |s| for (0..256) |c| {
        const scale: u8 = @intCast(s);
        const code: u8 = @intCast(c);
        const eight = quant.mxfp8(code, scale);
        const four = quant.mxfp4(code, scale);
        const block = quant.blockFp8(code, quant.singles.ue8m0[scale]); // the same scale as a stored fp32
        try T.expectEqual(eight.round(quant.fp64), block.round(quant.fp64));
        for ([_]Exact{ eight, four }, [_]u8{ 247, 253 }) |v, first| {
            const single = v.round(quant.fp32);
            if (v.class == .nan) continue;
            if (single & 0x7fffffff == quant.fp32.inf()) {
                try T.expect(scale >= first);
            } else try T.expectEqual(v.toF64(), @as(f32, @bitCast(@as(u32, @intCast(single)))));
        }
    };
    try T.expectEqual(0x7f600000, quant.mxfp8(0x7e, 246).round(quant.fp32));
    try T.expectEqual(0x7f800000, quant.mxfp8(0x78, 247).round(quant.fp32));
}

test "quant contract: the shortcut decodes FP8 up to scale byte 246 and FP4 up to 240, and never one further" {
    try T.expectEqual(246, quant.rescale.lastScale(quant.rescale.fp8_shift));
    try T.expectEqual(240, quant.rescale.lastScale(quant.rescale.fp4_shift));
    for (0..255) |s| {
        const scale: u8 = @intCast(s);
        for (0..256) |c| {
            const code = quant.e4m3(@intCast(c));
            const right = quant.fp32.same(quant.rescale.shortcut(code, scale, 8), code.mul(quant.ue8m0(scale)).round(quant.fp32));
            // past the limit only a NaN, and a product that is infinite anyway, still come out right
            const saved = code.class == .nan or quant.mxfp8(@intCast(c), scale).round(quant.fp32) & 0x7fffffff == 0x7f800000;
            try T.expectEqual(scale <= 246 or saved, right);
        }
        for (0..16) |c| {
            const code = quant.e2m1(@intCast(c));
            const right = quant.fp32.same(quant.rescale.shortcut(code, scale, 14), code.mul(quant.ue8m0(scale)).round(quant.fp32));
            const saved = quant.mxfp4(@intCast(c), scale).round(quant.fp32) & 0x7fffffff == 0x7f800000;
            try T.expectEqual(scale <= 240 or saved, right);
        }
    }
    try T.expectEqual(0x7f000000, quant.rescale.addedFactor(246, 8));
    try T.expectEqual(0x7f800000, quant.rescale.addedFactor(247, 8));
    try T.expectEqual(0x80000000, quant.rescale.addedFactor(248, 8));
}

test "quant contract: NVFP4 is exact in bf16, and its global scale rounds to fp32 before bf16" {
    for (0..256) |s| for (0..16) |c| {
        const v = quant.nvfp4(@intCast(c), @intCast(s));
        try T.expect(quant.fp32.same(v.round(quant.bf16) << 16, v.round(quant.fp32)));
        try T.expect(quant.bf16.same(quant.nvfp4Bf16(@intCast(c), @intCast(s), 1), v.round(quant.bf16)));
    };
    // 3 * global is just under a bf16 tie: fp32 rounds it onto the tie, and that goes up to the even neighbor
    const global: f32 = @bitCast(@as(u32, 0x3f825555));
    try T.expectEqual(0x4043, quant.nvfp4(5, 0x38).mul(.fromF32(global)).round(quant.bf16));
    try T.expectEqual(0x4044, quant.nvfp4Bf16(5, 0x38, global));
}
