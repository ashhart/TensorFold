//! W4A16 gate/up tile addresses, packing, buffer refusals, the 27B's MLP shape and the gate/up pair's products.
const std = @import("std");
const w4 = @import("w4a16_gate_up.zig");

const t = std.testing;
const Shape = w4.Shape;

test "W4A16 gate/up: every padded row's inputs fill each word nibble once, and each scale byte once" {
    const a = t.allocator;
    for ([_][2]usize{ .{ 130, 192 }, .{ 1, 64 }, .{ 128, 128 }, .{ 257, 320 } }) |nk| {
        const s: Shape = .{ .rows = 1, .n = nk[0], .k = nk[1] };
        const np = w4.padded(s.n);
        const seen = try a.alloc(u32, s.words());
        defer a.free(seen);
        @memset(seen, 0);
        for (0..np) |r| for (0..s.k) |i| {
            const p = w4.wordAt(s.k, r, i);
            const bit = @as(u32, 0xF) << p.shift;
            try t.expect(seen[p.word] & bit == 0);
            seen[p.word] |= bit;
        };
        for (seen) |v| try t.expectEqual(@as(u32, 0xFFFF_FFFF), v);
        const scales = try a.alloc(bool, s.tileBytes());
        defer a.free(scales);
        @memset(scales, false);
        for (0..np) |r| for (0..s.k / w4.group) |b| {
            const at = w4.scaleAt(s.k, r, b);
            try t.expect(!scales[at]);
            scales[at] = true;
        };
        for (scales) |v| try t.expect(v);
    }
}

test "W4A16 gate/up: addresses read by hand from the packed order" {
    // word v 1, lane 6, j 2, group 1, tile 0 is row 17; its nibble 4 is input 64 + 32 + 2 * 2 + 1 = 101
    const idx = (((0 * 2 + 1) * 8 + 2) * 32 + 6) * 2 + 1;
    try t.expectEqual(w4.Place{ .word = idx, .shift = 16 }, w4.wordAt(128, 17, 101));
    try t.expectEqual(w4.Place{ .word = 0, .shift = 0 }, w4.wordAt(128, 0, 0));
    try t.expectEqual(w4.Place{ .word = 0, .shift = 4 * 4 }, w4.wordAt(128, 0, 1)); // odd inputs take nibbles 4..7
    try t.expectEqual(w4.Place{ .word = 0, .shift = 4 * 1 }, w4.wordAt(128, 0, 8));
    try t.expectEqual(w4.Place{ .word = 2, .shift = 0 }, w4.wordAt(128, 0, 2)); // the next input pair: next lane
    try t.expectEqual(w4.Place{ .word = 1, .shift = 0 }, w4.wordAt(128, 0, 32));
    // row 1, block 6: group 1, quarter 2
    try t.expectEqual(@as(usize, ((0 * 2 + 1) * 64 + 1) * 4 + 2), w4.scaleAt(128, 1, 6));
    try t.expectEqual(@as(usize, ((1 * 2 + 0) * 64 + 5) * 4 + 3), w4.scaleAt(128, 69, 3)); // row tile 1
}

test "W4A16 gate/up: pack writes codes where wordAt says, zero padding rows, and refuses wrong buffers" {
    const a = t.allocator;
    const s: Shape = .{ .rows = 1, .n = 70, .k = 128 };
    const codes = try a.alloc(u8, s.codeBytes());
    defer a.free(codes);
    const scales = try a.alloc(u8, s.scaleBytes());
    defer a.free(scales);
    for (codes, 0..) |*c, i| c.* = @truncate(i * 13 + 5);
    for (scales, 0..) |*c, i| c.* = @truncate(i % 0x7E + 1);
    const words = try a.alloc(u32, s.words());
    defer a.free(words);
    const tiles = try a.alloc(u8, s.tileBytes());
    defer a.free(tiles);
    @memset(words, 0xAAAA_AAAA);
    @memset(tiles, 0xAA);
    try w4.pack(s, codes, scales, words, tiles);
    for (0..w4.padded(s.n)) |r| for (0..s.k) |i| {
        const p = w4.wordAt(s.k, r, i);
        const nib: u4 = @truncate(words[p.word] >> p.shift);
        const byte = if (r < s.n) codes[r * s.k / 2 + i / 2] else 0;
        try t.expectEqual(@as(u4, @truncate(if (i & 1 == 0) byte else byte >> 4)), nib);
    };
    for (0..w4.padded(s.n)) |r| for (0..s.k / 16) |b| {
        try t.expectEqual(if (r < s.n) scales[r * (s.k / 16) + b] else 0, tiles[w4.scaleAt(s.k, r, b)]);
    };
    try t.expectError(error.W4a16Buffer, w4.pack(s, codes[1..], scales, words, tiles));
    try t.expectError(error.W4a16Buffer, w4.pack(s, codes, scales[1..], words, tiles));
    try t.expectError(error.W4a16Buffer, w4.pack(s, codes, scales, words[1..], tiles));
    try t.expectError(error.W4a16Buffer, w4.pack(s, codes, scales, words, tiles[1..]));
    try t.expectError(error.W4a16NonMultipleK, w4.pack(.{ .rows = 1, .n = 70, .k = 96 }, codes[0 .. 70 * 48], scales[0 .. 70 * 6], words, tiles));
}

const Case = struct {
    s: Shape,
    x: []u16,
    codes: [2][]u8,
    scales: [2][]u8,
    words: [2][]u32,
    tiles: [2][]u8,

    fn init(a: std.mem.Allocator, s: Shape, seed: u64) !Case {
        var prng = std.Random.DefaultPrng.init(seed);
        const r = prng.random();
        var c: Case = .{ .s = s, .x = try a.alloc(u16, s.rows * s.k), .codes = undefined, .scales = undefined, .words = undefined, .tiles = undefined };
        for (c.x) |*h| h.* = (r.int(u16) & 0x807F) | (@as(u16, 0x78 + r.uintLessThan(u8, 0x10)) << 7);
        for (0..2) |p| {
            c.codes[p] = try a.alloc(u8, s.codeBytes());
            c.scales[p] = try a.alloc(u8, s.scaleBytes());
            c.words[p] = try a.alloc(u32, s.words());
            c.tiles[p] = try a.alloc(u8, s.tileBytes());
            r.bytes(c.codes[p]);
            for (c.scales[p]) |*b| b.* = 0x28 + r.uintLessThan(u8, 0x18);
            try w4.pack(s, c.codes[p], c.scales[p], c.words[p], c.tiles[p]);
        }
        return c;
    }

    fn deinit(c: Case, a: std.mem.Allocator) void {
        a.free(c.x);
        for (0..2) |p| {
            a.free(c.codes[p]);
            a.free(c.scales[p]);
            a.free(c.words[p]);
            a.free(c.tiles[p]);
        }
    }

    fn weight(c: Case, p: usize, global: f32) w4.Packed {
        return .{ .words = c.words[p], .tiles = c.tiles[p], .global = global };
    }

    /// Scalar sums of projection `p`, then the bf16 epilogue.
    fn scalar(c: Case, a: std.mem.Allocator, p: usize, global: f32, out: []u16) !void {
        const sums = try a.alloc(f32, c.s.rows * c.s.n);
        defer a.free(sums);
        try w4.sumsScalar(c.s, c.x, c.s.k, c.codes[p], c.scales[p], sums);
        try w4.finishRows(sums, global, out);
    }
};

test "W4A16 gate/up: the pair's gate and up equal two scalar products; swapped weights do not" {
    const a = t.allocator;
    const s: Shape = .{ .rows = 5, .n = 256, .k = 192 };
    const c = try Case.init(a, s, 17);
    defer c.deinit(a);
    const gate_scale: f32 = 0.0123;
    const up_scale: f32 = 0.0071;
    var out: [4][5 * 256]u16 = undefined;
    try w4.gateUp(a, s, c.x, s.k, c.weight(0, gate_scale), c.weight(1, up_scale), &out[0], &out[1]);
    try c.scalar(a, 0, gate_scale, &out[2]);
    try c.scalar(a, 1, up_scale, &out[3]);
    try t.expectEqualSlices(u16, &out[2], &out[0]);
    try t.expectEqualSlices(u16, &out[3], &out[1]);
    try w4.gateUp(a, s, c.x, s.k, c.weight(1, gate_scale), c.weight(0, up_scale), &out[2], &out[3]);
    try t.expect(!std.mem.eql(u16, &out[0], &out[2]));
    try t.expectError(error.W4a16Global, w4.gateUp(a, s, c.x, s.k, c.weight(0, 0), c.weight(1, up_scale), &out[0], &out[1]));
    try t.expectError(error.W4a16Buffer, w4.gateUp(a, s, c.x, s.k, c.weight(0, 1), c.weight(1, 1), out[0][1..], &out[1]));
    const odd: Shape = .{ .rows = 5, .n = 192, .k = 192 };
    try t.expectError(error.W4a16Pair, w4.gateUp(a, odd, c.x, s.k, c.weight(0, 1), c.weight(1, 1), out[0][0 .. 5 * 192], out[1][0 .. 5 * 192]));
}

test "W4A16 gate/up: the global scale stays in the fp32 epilogue; folding it into the block scale changes bits" {
    const a = t.allocator;
    const s: Shape = .{ .rows = 8, .n = 128, .k = 128 };
    const c = try Case.init(a, s, 23);
    defer c.deinit(a);
    const global: f32 = 0.0123;
    const sums = try a.alloc(f32, s.rows * s.n);
    defer a.free(sums);
    try w4.sumsScalar(s, c.x, s.k, c.codes[0], c.scales[0], sums);
    var differ: usize = 0;
    for (0..s.rows) |m| for (0..s.n) |r| {
        var acc: f32 = 0;
        for (0..s.k) |i| { // weights pre-multiplied by the global scale and rounded to bf16, summed in fp32
            const byte = c.codes[0][r * s.k / 2 + i / 2];
            const wb = try w4.weightBits(@truncate(if (i & 1 == 0) byte else byte >> 4), c.scales[0][r * (s.k / 16) + i / 16]);
            const folded = w4.bf16Bits(@as(f32, @bitCast(@as(u32, wb) << 16)) * global);
            acc += @as(f32, @bitCast(@as(u32, c.x[m * s.k + i]) << 16)) * @as(f32, @bitCast(@as(u32, folded) << 16));
        }
        if (w4.bf16Bits(acc) != w4.finishBf16(sums[m * s.n + r], global)) differ += 1;
    };
    try t.expect(differ > 0);
    try t.expectEqual(w4.bf16Bits(sums[0] * global), w4.finishBf16(sums[0], global));
    try t.expectEqual(@as(u32, @bitCast(sums[3] * global)), @as(u32, @bitCast(w4.finishF32(sums[3], global))));
}

test "W4A16 gate/up: refusals write nothing: NaN scales, nonfinite activations, short rows and outputs" {
    const a = t.allocator;
    const s: Shape = .{ .rows = 3, .n = 128, .k = 64 };
    var c = try Case.init(a, s, 31);
    defer c.deinit(a);
    var out: [3 * 128]f32 = undefined;
    const canary: f32 = -1234.5;
    @memset(&out, canary);
    c.scales[0][77] = 0x7F;
    try t.expectError(error.W4a16ScaleNan, w4.sumsScalar(s, c.x, s.k, c.codes[0], c.scales[0], &out));
    c.tiles[0][w4.scaleAt(s.k, 77 / 4, 77 % 4)] = 0xFF;
    try t.expectError(error.W4a16ScaleNan, w4.sumsTiled(s, c.x, s.k, c.words[0], c.tiles[0], &out));
    for ([_]u16{ 0x7F80, 0xFF80, 0x7FC1 }) |bad| {
        const keep = c.x[2 * s.k + 63];
        c.x[2 * s.k + 63] = bad;
        try t.expectError(error.W4a16Activation, w4.sumsTiled(s, c.x, s.k, c.words[1], c.tiles[1], &out));
        try t.expectError(error.W4a16Activation, w4.sumsScalar(s, c.x, s.k, c.codes[1], c.scales[1], &out));
        c.x[2 * s.k + 63] = keep;
    }
    try t.expectError(error.W4a16Buffer, w4.sumsTiled(s, c.x[1..], s.k, c.words[1], c.tiles[1], &out));
    try t.expectError(error.W4a16Buffer, w4.sumsTiled(s, c.x, s.k - 1, c.words[1], c.tiles[1], &out));
    try t.expectError(error.W4a16Buffer, w4.sumsTiled(s, c.x, s.k, c.words[1], c.tiles[1], out[1..]));
    try t.expectError(error.W4a16Buffer, w4.sumsScalar(s, c.x, s.k, c.codes[1], c.scales[1][1..], &out));
    try t.expectError(error.W4a16Buffer, w4.sumsScalar(s, c.x, s.k, c.codes[1], c.scales[1], out[1..]));
    for (out) |v| try t.expectEqual(canary, v);
    var long: [3 * 128 + 1]f32 = undefined;
    try t.expectError(error.W4a16Buffer, w4.sumsTiled(s, c.x, s.k, c.words[1], c.tiles[1], &long));
    var bf: [3]u16 = undefined;
    try t.expectError(error.W4a16Buffer, w4.finishRows(out[0..4], 1, &bf));
}

test "W4A16 gate/up: a pair refused by either projection's buffers or scales writes neither output" {
    const a = t.allocator;
    const s: Shape = .{ .rows = 1, .n = 128, .k = 64 };
    const c = try Case.init(a, s, 37);
    defer c.deinit(a);
    var gate_out: [128]u16 = undefined;
    var up_out: [128]u16 = undefined;
    const canary: u16 = 0xAAAA;
    const Bad = struct { p: usize, words: usize = 0, tiles: usize = 0, nan: ?u8 = null, at: usize = 0 };
    const last = s.tileBytes() - 1;
    const cases = [_]Bad{
        .{ .p = 1, .words = 1 },  .{ .p = 1, .tiles = 1 },  .{ .p = 1, .nan = 0x7F, .at = last }, .{ .p = 1, .nan = 0xFF, .at = last },
        .{ .p = 1, .nan = 0x7F }, .{ .p = 1, .nan = 0xFF }, .{ .p = 0, .words = 1 },              .{ .p = 0, .nan = 0x7F, .at = last },
    };
    for (cases) |bad| {
        const keep = c.tiles[bad.p][bad.at];
        if (bad.nan) |b| c.tiles[bad.p][bad.at] = b;
        defer c.tiles[bad.p][bad.at] = keep;
        var w = [2]w4.Packed{ c.weight(0, 1), c.weight(1, 1) };
        w[bad.p].words = w[bad.p].words[0 .. w[bad.p].words.len - bad.words];
        w[bad.p].tiles = w[bad.p].tiles[0 .. w[bad.p].tiles.len - bad.tiles];
        @memset(&gate_out, canary);
        @memset(&up_out, canary);
        const want: anyerror = if (bad.nan != null) error.W4a16ScaleNan else error.W4a16Buffer;
        try t.expectError(want, w4.gateUp(a, s, c.x, s.k, w[0], w[1], &gate_out, &up_out));
        for (gate_out, up_out) |g, u| try t.expect(g == canary and u == canary);
    }
    // the same pair, every scale restored, is admitted and writes both outputs
    @memset(&gate_out, canary);
    @memset(&up_out, canary);
    try w4.gateUp(a, s, c.x, s.k, c.weight(0, 1), c.weight(1, 1), &gate_out, &up_out);
    var want: [2][128]u16 = undefined;
    try c.scalar(a, 0, 1, &want[0]);
    try c.scalar(a, 1, 1, &want[1]);
    try t.expectEqualSlices(u16, &want[0], &gate_out);
    try t.expectEqualSlices(u16, &want[1], &up_out);
}

test "W4A16 gate/up: Qwen3.8-27B's 5120 to 17408 gate/up shape, bytes, and tiled = scalar at full K" {
    const mlp: Shape = .{ .rows = 2048, .n = w4.intermediate, .k = w4.hidden };
    try w4.checkPair(mlp, mlp);
    try t.expectEqual(@as(usize, 17408 * 2560), mlp.codeBytes());
    try t.expectEqual(@as(usize, 17408 * 320), mlp.scaleBytes());
    try t.expectEqual(mlp.codeBytes(), mlp.words() * 4); // 17408 is whole 128-row blocks: no padding
    try t.expectEqual(mlp.scaleBytes(), mlp.tileBytes());
    const down: Shape = .{ .rows = 2048, .n = w4.hidden, .k = w4.intermediate };
    try down.check(); // 17408 = 272 x 64: the down projection's K is whole tiles too
    const a = t.allocator;
    const s: Shape = .{ .rows = 2, .n = 128, .k = w4.hidden };
    const c = try Case.init(a, s, 0x27b);
    defer c.deinit(a);
    var want: [2 * 128]f32 = undefined;
    var got: [2 * 128]f32 = undefined;
    try w4.sumsScalar(s, c.x, s.k, c.codes[0], c.scales[0], &want);
    try w4.sumsTiled(s, c.x, s.k, c.words[0], c.tiles[0], &got);
    for (want, got) |p, q| try t.expectEqual(@as(u32, @bitCast(p)), @as(u32, @bitCast(q)));
}
