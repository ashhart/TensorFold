//! Host root for Muse Glimmer Q4_K: dequant parity, kernel-order oracle, bounds, admission, upload, dispatch.
const std = @import("std");
const gguf = @import("core_bridge").gguf;
const q4k = @import("q4k.zig");
const fixture = @import("q4k_fixture.zig");

const t = std.testing;

test {
    _ = @import("q4k_admit_test.zig");
    _ = @import("q4k_upload_test.zig");
    _ = @import("q4k_dispatch_test.zig");
    _ = @import("q4k_v2_test.zig");
}

test "q4k dequant: every element of seeded blocks matches core's independent Q4_K decoder bit for bit" {
    var prng = std.Random.DefaultPrng.init(0x4b);
    var blk: [q4k.block_bytes]u8 = undefined;
    var want: [q4k.block_values]f32 = undefined;
    for (0..256) |_| {
        fixture.fillBlocks(prng.random(), &blk);
        try gguf.affine.decodeBlock(.q4_k, &blk, &want);
        for (want, 0..) |w, i| try t.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(q4k.dequant(&blk, i))));
    }
}

test "q4k dequant: the GGUF Q4_K specification six-bit scale table and nibble order, written out by hand" {
    var blk: [q4k.block_bytes]u8 = @splat(0);
    std.mem.writeInt(u16, blk[0..2], 0x3C00, .little);
    std.mem.writeInt(u16, blk[2..4], 0x3800, .little);
    blk[4 + 1] = 0b11_000101;
    blk[4 + 5] = 0b10_000011;
    blk[4 + 9] = 0b0111_1001;
    blk[16 + 32 * 2 + 7] = 0xA3;
    const s1 = q4k.scale(&blk, 1);
    try t.expectEqual(@as(u8, 5), s1.sc);
    try t.expectEqual(@as(u8, 3), s1.m);
    const s5 = q4k.scale(&blk, 5);
    try t.expectEqual(@as(u8, 0b11_1001), s5.sc);
    try t.expectEqual(@as(u8, 0b10_0111), s5.m);
    try t.expectEqual(@as(u8, 3), q4k.code(&blk, 4 * 32 + 7));
    try t.expectEqual(@as(u8, 0xA), q4k.code(&blk, 5 * 32 + 7));
    try t.expectEqual(@as(f32, 57 * 10 - 0.5 * 39), q4k.dequant(&blk, 5 * 32 + 7));
}

/// The kernel's order spelled differently: lanes by element index, butterfly by recursion over stages.
fn fold(lanes: *const [32]f32, lane: usize, stage: usize) f32 {
    @setFloatMode(.strict);
    if (stage == 0) return lanes[lane];
    const off = q4k.butterfly[stage - 1];
    return fold(lanes, lane, stage - 1) + fold(lanes, lane ^ off, stage - 1);
}

fn spelled(w: []const u8, x: []const u16, k: usize) f32 {
    @setFloatMode(.strict);
    var lanes: [32]f32 = @splat(0);
    for (0..k) |i| {
        const blk = w[i / 256 * 144 ..][0..144];
        lanes[i % 32] = lanes[i % 32] + q4k.dequant(blk, i % 256) * q4k.bf16ToF32(x[i]);
    }
    return fold(&lanes, 0, q4k.butterfly.len);
}

test "q4k oracle: the canonical dot equals an independent spelling of the kernel order, unlike a plain sum" {
    var prng = std.Random.DefaultPrng.init(0x5eed);
    var w: [6 * q4k.block_bytes]u8 = undefined;
    var x: [6 * 256]u16 = undefined;
    var differs: usize = 0;
    for (0..200) |_| {
        fixture.fillBlocks(prng.random(), &w);
        fixture.fillActs(prng.random(), &x);
        const got = q4k.dot(&w, &x, x.len);
        try t.expectEqual(@as(u32, @bitCast(spelled(&w, &x, x.len))), @as(u32, @bitCast(got)));
        var exact: f64 = 0;
        var plain: f32 = 0;
        for (0..x.len) |i| {
            const v = q4k.dequant(w[i / 256 * 144 ..][0..144], i % 256) * q4k.bf16ToF32(x[i]);
            exact += @as(f64, v);
            plain += v;
        }
        try t.expect(@abs(@as(f64, got) - exact) <= 1e-4 * (1 + @abs(exact)));
        differs += @intFromBool(@as(u32, @bitCast(plain)) != @as(u32, @bitCast(got)));
    }
    try t.expect(differs > 0);
}

test "q4k oracle: M=1 decode equals every row of a strided multi-row projection bit for bit" {
    var prng = std.Random.DefaultPrng.init(0xd0c);
    const K = 512;
    const N = 37;
    const rows = 13;
    const xs = K + 64;
    const ys = N + 3;
    const w = try t.allocator.alloc(u8, N * K / 256 * 144);
    defer t.allocator.free(w);
    fixture.fillBlocks(prng.random(), w);
    var x: [rows * xs]u16 = undefined;
    fixture.fillActs(prng.random(), &x);
    var y: [rows * ys]u16 = @splat(0xFFFF);
    try q4k.project(w, &x, &y, .{ .K = K, .N = N, .rows = rows, .x_stride = xs, .y_stride = ys });
    for (0..rows) |r| {
        var one: [N]u16 = undefined;
        try q4k.project(w, x[r * xs ..][0..K], &one, .{ .K = K, .N = N, .rows = 1, .x_stride = K, .y_stride = N });
        try t.expectEqualSlices(u16, &one, y[r * ys ..][0..N]);
        try t.expectEqualSlices(u16, &.{ 0xFFFF, 0xFFFF, 0xFFFF }, y[r * ys + N ..][0..3]);
    }
}

test "q4k launch: shapes and buffer extents the kernel cannot honour are refused before any dispatch" {
    const ok: q4k.Args = .{ .K = 512, .N = 9, .rows = 3, .x_stride = 520, .y_stride = 9 };
    const w = 9 * 2 * 144;
    const x = 2 * 520 + 512;
    const y = 2 * 9 + 9;
    try q4k.check(ok, w, x, y);
    var bad = ok;
    bad.K = 384;
    try t.expectError(error.Q4kShape, q4k.check(bad, w, x, y));
    bad = ok;
    bad.rows = 0;
    try t.expectError(error.Q4kShape, q4k.check(bad, w, x, y));
    bad = ok;
    bad.x_stride = 511;
    try t.expectError(error.Q4kShape, q4k.check(bad, w, x, y));
    bad = ok;
    bad.y_stride = 8;
    try t.expectError(error.Q4kShape, q4k.check(bad, w, x, y));
    try t.expectError(error.Q4kExtent, q4k.check(ok, w - 1, x, y));
    try t.expectError(error.Q4kExtent, q4k.check(ok, w, x - 1, y));
    try t.expectError(error.Q4kExtent, q4k.check(ok, w, x, y - 1));
    const huge: q4k.Args = .{ .K = 1 << 31, .N = 1 << 31, .rows = 1 << 31, .x_stride = 1 << 31, .y_stride = 1 << 31 };
    try t.expectError(error.Q4kExtent, q4k.check(huge, std.math.maxInt(u64) / 2, 1 << 40, 1 << 40));
}

test "q4k launch: one simdgroup per output, four per 128-thread group, variant by rows only" {
    for ([_]struct { rows: u32, variant: usize }{ .{ .rows = 1, .variant = 0 }, .{ .rows = 2, .variant = 1 }, .{ .rows = 4, .variant = 1 }, .{ .rows = 5, .variant = 2 }, .{ .rows = 4096, .variant = 2 } }) |c| {
        const l = q4k.launch(.{ .K = 256, .N = 6656, .rows = c.rows, .x_stride = 256, .y_stride = 6656 });
        try t.expectEqual(c.variant, l.variant);
        try t.expectEqual(@as(u32, 1664), l.groups);
        try t.expectEqual(@as(u32, 128), l.threads);
    }
    try t.expectEqual(@as(u32, 3), q4k.launch(.{ .K = 256, .N = 9, .rows = 1, .x_stride = 256, .y_stride = 9 }).groups);
}

test "q4k bf16: output rounding is nearest-even and NaN stays quiet" {
    try t.expectEqual(@as(u16, 0x3F80), q4k.f32ToBf16(1.0));
    try t.expectEqual(@as(u16, 0x3F80), q4k.f32ToBf16(@bitCast(@as(u32, 0x3F808000))));
    try t.expectEqual(@as(u16, 0x3F82), q4k.f32ToBf16(@bitCast(@as(u32, 0x3F818000))));
    try t.expectEqual(@as(u16, 0x3F81), q4k.f32ToBf16(@bitCast(@as(u32, 0x3F808001))));
    try t.expectEqual(@as(u16, 0x7FC0), q4k.f32ToBf16(@bitCast(@as(u32, 0x7F800001))));
    try t.expectEqual(@as(u16, 0x7F80), q4k.f32ToBf16(std.math.inf(f32)));
}
