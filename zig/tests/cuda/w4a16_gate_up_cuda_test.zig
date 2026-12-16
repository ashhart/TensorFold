//! The W4A16 gate/up contract against what CUDA serves: the loader's packers, admission and core's NVFP4 decoders.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");

const w4 = core.w4a16_gate_up;
const nvfp4 = cuda.nvfp4;
const t = std.testing;

test "W4A16 gate/up: pack is byte for byte cuda.nvfp4.packWords and packScales" {
    const a = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x7431);
    const r = prng.random();
    for ([_][2]usize{ .{ 1, 64 }, .{ 63, 128 }, .{ 64, 64 }, .{ 65, 192 }, .{ 130, 320 }, .{ 256, 128 }, .{ 17408 / 64, 5120 } }) |nk| {
        const s: w4.Shape = .{ .rows = 1, .n = nk[0], .k = nk[1] };
        try t.expectEqual(nvfp4.padded(s.n), w4.padded(s.n));
        const codes = try a.alloc(u8, s.codeBytes());
        defer a.free(codes);
        const scales = try a.alloc(u8, s.scaleBytes());
        defer a.free(scales);
        r.bytes(codes);
        r.bytes(scales);
        const words = try a.alloc(u32, s.words());
        defer a.free(words);
        const tiles = try a.alloc(u8, s.tileBytes());
        defer a.free(tiles);
        const want_words = try a.alloc(u32, nvfp4.padded(s.n) / 64 * (s.k / nvfp4.group) * 512);
        defer a.free(want_words);
        const want_tiles = try a.alloc(u8, nvfp4.padded(s.n) * (s.k / 16));
        defer a.free(want_tiles);
        try w4.pack(s, codes, scales, words, tiles);
        nvfp4.packWords(want_words, codes, s.n, s.k);
        nvfp4.packScales(want_tiles, scales, s.n, s.k);
        try t.expectEqualSlices(u32, want_words, words);
        try t.expectEqualSlices(u8, want_tiles, tiles);
    }
    try t.expectEqual(@as(usize, nvfp4.group), w4.k_tile);
}

test "W4A16 gate/up: decodes agree with core's E2M1 and E4M3 readers and bf16 rounding" {
    for (0..16) |n| try t.expectEqual(core.quant.nvfp4.e2m1(@intCast(n)), @as(f32, @bitCast(@as(u32, w4.codeBits(@intCast(n))) << 16)));
    for (0..256) |i| {
        const b: u8 = @intCast(i);
        const want = core.quant.fp8.e4m3(b);
        if (std.math.isNan(want)) {
            try t.expectError(error.W4a16ScaleNan, w4.scaleBits(b));
        } else try t.expectEqual(want, @as(f32, @bitCast(@as(u32, try w4.scaleBits(b)) << 16)));
    }
    var prng = std.Random.DefaultPrng.init(3);
    for (0..100_000) |_| {
        const v: f32 = @bitCast(prng.random().int(u32));
        if (std.math.isNan(v)) continue;
        try t.expectEqual(core.bf16_round.bits(v), w4.bf16Bits(v));
        try t.expectEqual(core.bf16_round.bits(v * 0.0123), w4.finishBf16(v, 0.0123));
    }
}

test "W4A16 gate/up: admission agrees with the prompt pair's and the prefill tiles' own checks" {
    const shapes = [_][2]usize{ .{ 17408, 5120 }, .{ 128, 64 }, .{ 256, 192 }, .{ 192, 64 }, .{ 130, 128 }, .{ 128, 48 }, .{ 256, 5136 } };
    for (shapes) |nk| {
        const s: w4.Shape = .{ .rows = 2048, .n = nk[0], .k = nk[1] };
        const w = nvfp4.weight(1, 1, 0.5, s.n, s.k);
        const ours = if (w4.checkPair(s, s)) |_| true else |_| false;
        try t.expectEqual(nvfp4.Prompt.pairs(w, w) and s.k % 64 == 0, ours);
        const single = if (s.check()) |_| true else |_| false;
        try t.expectEqual(cuda.nvfp4_prefill.eligible(s.rows, w, s.k), single);
    }
    const a = nvfp4.weight(1, 1, 0.5, 256, 128);
    const b = nvfp4.weight(1, 1, 0.5, 256, 192);
    try t.expect(!nvfp4.Prompt.pairs(a, b));
    try t.expectError(error.W4a16Pair, w4.checkPair(.{ .rows = 1, .n = 256, .k = 128 }, .{ .rows = 1, .n = 256, .k = 192 }));
}
