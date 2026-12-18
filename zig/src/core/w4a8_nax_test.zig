// Host pack, shape, ownership and real-encode controls for the additive quantized prefill operators.
const std = @import("std");
const t = std.testing;
const q = @import("w4a8_nax.zig");
const c = q.contract;
const mtl = @import("metal");

test "W4A8 host: malformed and extreme layouts fail without arithmetic traps" {
    for ([_][4]u32{ .{ 0, 32, 64, 1 }, .{ 1, 0, 64, 1 }, .{ 1, 33, 64, 1 }, .{ 1, 32, 63, 1 }, .{ 2, 32, 64, 1 }, .{ 0xffffffff, 32, 64, 0xffffffff } }) |s| {
        try t.expectError(error.BadW4A8Shape, c.Layout.init(s[0], s[1], s[2], s[3]));
    }
    const l = try c.Layout.init(129, 96, 192, 144);
    try t.expectEqual(@as(u32, 2), l.row_tiles);
    try t.expectEqual(@as(usize, 3 * 3 * 1152), l.w4_bytes);
    try t.expectError(error.Overflow, c.packShape(std.math.maxInt(usize) - 31, 64, 1152));
    try t.expectError(error.ProjectionSpan, c.span(8, 16, 9, 4));
    try t.expectError(error.BadProjectionAlignment, c.span(1, 16, 1, 16));
}

test "W4A8 host: pack checks complete inputs, nonfinite metadata and exact signed bias before writing" {
    const codes: [1024]u8 = @splat(0x21);
    var scales: [32]u16 = @splat(0x3f80);
    var biases: [32]u16 = @splat(0);
    var dst: [1152]u8 = @splat(0xa5);
    try t.expectError(error.ProjectionSpan, q.packQ4Tiles(&dst, codes[0..1023], &scales, &biases, 32, 64, false));
    scales[31] = 0x7f80;
    try t.expectError(error.NonfiniteProjectionWeight, q.packQ4Tiles(&dst, &codes, &scales, &biases, 32, 64, false));
    scales[31] = 0x3f80;
    scales[31] = 0x3a01;
    biases[31] = 0x3f80;
    try t.expectError(error.InexactSignedBias, q.packQ4Tiles(&dst, &codes, &scales, &biases, 32, 64, true));
    for (dst) |v| try t.expectEqual(@as(u8, 0xa5), v);
    scales[31] = 0x3f80;
    biases[31] = 0;
    try q.packQ4Tiles(&dst, &codes, &scales, &biases, 32, 64, false);
    try t.expectEqualSlices(u8, &codes, dst[0..1024]);
    for (0..32) |i| try t.expectEqual(@as(u32, 0x3f80), std.mem.readInt(u32, dst[1024 + i * 4 ..][0..4], .little));
    try t.expectError(error.ProjectionAlias, q.packQ4Tiles(&dst, dst[0..1024], &scales, &biases, 32, 64, false));
}

test "W4A8 host: signed i8 pack covers every byte with odd groups and output guards" {
    var codes: [32 * 192]i8 = undefined;
    for (&codes, 0..) |*v, i| v.* = @bitCast(@as(u8, @truncate(i)));
    const scales: [32 * 3]u16 = @splat(0x3f80);
    const biases: [32 * 3]u16 = @splat(0);
    var storage: [3 * 2176 + 2]u8 = @splat(0xa5);
    const dst = storage[1..][0 .. 3 * 2176];
    try q.packI8Tiles(dst, &codes, &scales, &biases, 32, 192);
    for (0..3) |g| for (0..32) |row| {
        for (0..64) |k| try t.expectEqual(@as(u8, @bitCast(codes[row * 192 + g * 64 + k])), dst[g * 2176 + row * 64 + k]);
    };
    try t.expectEqual(@as(u8, 0xa5), storage[0]);
    try t.expectEqual(@as(u8, 0xa5), storage[storage.len - 1]);
}

test "W4A8 host: each planted pipeline acquisition failure releases exactly its prefix" {
    if (comptime !@hasDecl(mtl, "reset")) return error.SkipZigTest;
    for (1..5) |fail| {
        mtl.reset();
        mtl.fail_at = fail;
        try t.expectError(error.PlantedPipelineFailure, q.initPipes(.{}, t.allocator));
        try t.expectEqual(fail - 1, mtl.releases);
        try t.expectEqual(@as(usize, 1), mtl.library_releases);
    }
}

test "W4A8 host: real encode refuses bad span and alias before commands, tails dispatch by safe ceil" {
    if (comptime !@hasDecl(mtl, "reset")) return error.SkipZigTest;
    const Ref = struct { buf: mtl.Buffer, off: usize = 0 };
    const pipes: q.Pipes = @splat(.{});
    const l = try c.Layout.init(129, 32, 64, 144);
    const x = Ref{ .buf = .{ .id = 1, .bytes = l.xq_bytes } };
    const w = Ref{ .buf = .{ .id = 2, .bytes = l.w4_bytes } };
    const xs = Ref{ .buf = .{ .id = 3, .bytes = l.stats_bytes } };
    const sums = Ref{ .buf = .{ .id = 4, .bytes = l.stats_bytes } };
    const y = Ref{ .buf = .{ .id = 5, .bytes = l.y_bytes } };
    var bad = y;
    bad.buf.bytes -= 1;
    mtl.reset();
    try t.expectError(error.ProjectionSpan, q.denseSignedI4(.{}, pipes, x, w, xs, sums, bad, 129, 32, 64, 144));
    try t.expectEqual(@as(usize, 0), mtl.commands);
    bad = y;
    bad.buf.id = x.buf.id;
    try t.expectError(error.ProjectionAlias, q.denseSignedI4(.{}, pipes, x, w, xs, sums, bad, 129, 32, 64, 144));
    try t.expectEqual(@as(usize, 0), mtl.commands);
    try q.denseSignedI4(.{}, pipes, x, w, xs, sums, y, 129, 32, 64, 144);
    try t.expectEqual(@as(usize, 2), mtl.last_grid.x);
    try t.expectEqual(@as(usize, 1), mtl.last_grid.y);
}
