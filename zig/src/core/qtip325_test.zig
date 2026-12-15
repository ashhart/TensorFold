//! Independent packed-stream oracles, boundary checks and allocation ownership for the inert host reference.
const std = @import("std");
const q = @import("qtip325.zig");
const t = std.testing;

fn objective(cfg: q.Config, target: []const f32, got: []const f32, n: usize) f64 {
    var total: f64 = 0;
    for (0..n) |block| {
        var part: f64 = 0;
        for (0..cfg.v) |d| {
            const at = block * cfg.v + d;
            const delta = @as(f64, target[at]) - got[at];
            part += delta * delta;
        }
        total += part;
    }
    return total;
}

test "qtip oracle: enumerate every packed tiny walk at unit and nonunit scales" {
    for ([_]q.Config{ .{ .l = 2, .kv = 1, .v = 2 }, .{ .l = 3, .kv = 2, .v = 1 }, .{ .l = 4, .kv = 4, .v = 1 } }) |base| {
        for ([_]f32{ 0.5, 1, 2, 4 }) |scale| {
            var cfg = base;
            cfg.scale = scale;
            const n: usize = if (cfg.kv == cfg.l) 2 else 3;
            const values = n * cfg.v;
            const target = [_]f32{ 0.15, -0.9, 1.1, -0.2, 0.7, 0.3 };
            var out: [6]f32 = undefined;
            var best = std.math.inf(f64);
            const bits = try q.bitsFor(cfg, n);
            for (0..(@as(usize, 1) << @intCast(bits))) |word| {
                const stream = [_]u8{@intCast(word)};
                try q.decode(cfg, &stream, n, out[0..values]);
                best = @min(best, objective(cfg, target[0..values], out[0..values], n));
            }
            var stream: [1]u8 = undefined;
            try q.encode(cfg, target[0..values], n, &stream, t.allocator);
            try q.decode(cfg, &stream, n, out[0..values]);
            try t.expectEqual(best, objective(cfg, target[0..values], out[0..values], n));
        }
    }
}

test "qtip ties: lowest predecessor and terminal state win equal f64 objectives" {
    const cfg: q.Config = .{ .l = 4, .kv = 4, .v = 1 };
    var values: [16]f32 = undefined;
    var order: [16]usize = undefined;
    for (0..16) |j| {
        const stream = [_]u8{@intCast(j)};
        try q.decode(cfg, &stream, 1, values[j..][0..1]);
        order[j] = j;
    }
    for (1..16) |j| {
        var at = j;
        while (at > 0 and values[order[at]] < values[order[at - 1]]) : (at -= 1)
            std.mem.swap(usize, &order[at], &order[at - 1]);
    }
    for (1..16) |j| {
        const middle = (@as(f64, values[order[j - 1]]) + values[order[j]]) / 2;
        const value: f32 = @floatCast(middle);
        if (@as(f64, value) != middle or values[order[j - 1]] == values[order[j]]) continue;
        var best = std.math.inf(f64);
        var first: u32 = 0;
        var ties: usize = 0;
        for (values, 0..) |v, index| {
            const d = middle - v;
            const cost = d * d;
            if (cost < best) {
                best = cost;
                first = @intCast(index);
                ties = 1;
            } else if (cost == best) ties += 1;
        }
        try t.expect(ties >= 2);
        const target = [_]f32{ value, value };
        var stream: [1]u8 = undefined;
        try q.encode(cfg, &target, 2, &stream, t.allocator);
        try t.expectEqual(first, try q.node(cfg, &stream, 0));
        try t.expectEqual(first, try q.node(cfg, &stream, 1));
        return;
    }
    return error.NoRepresentableTieFixture;
}

test "qtip boundaries: cross-byte windows, last bit, ignored padding and unchanged tails" {
    const cfg: q.Config = .{ .l = 5, .kv = 3, .v = 1 };
    var stream = [_]u8{ 0xac, 0x6b, 0xff };
    const word: u32 = 0xff6bac;
    var out: [7]f32 = @splat(55);
    try q.decode(cfg, &stream, 5, &out);
    for (0..5) |i| try t.expectEqual(@as(u32, word >> @intCast(i * 3) & 31), try q.node(cfg, &stream, i));
    try t.expectEqual(@as(f32, 55), out[5]);
    try t.expectEqual(@as(f32, 55), out[6]);
    const before = out;
    stream[2] &= 1;
    try q.decode(cfg, &stream, 5, &out);
    try t.expectEqualSlices(f32, &before, &out);
    const target = [_]f32{ 0.1, 0.2, -0.3, 0.4, -0.5 };
    var encoded: [5]u8 = @splat(0xa5);
    try q.encode(cfg, &target, 5, &encoded, t.allocator);
    try t.expectEqual(@as(u8, 0), encoded[2] & 0xfe);
    try t.expectEqualSlices(u8, &.{ 0xa5, 0xa5 }, encoded[3..]);
    try t.expectError(error.BadStreamLength, q.node(cfg, &stream, 8));
}

test "qtip preset: multiple real windows and a bounded exhaustive one-block encode" {
    const stream = [_]u8{ 0x13, 0x57, 0x9b, 0xdf, 0x42, 0x86, 0x0a };
    var word: u64 = 0;
    for (stream, 0..) |byte, at| word |= @as(u64, byte) << @intCast(at * 8);
    var decoded: [16]f32 = undefined;
    try q.decode(q.q325, &stream, 4, &decoded);
    for (0..4) |at| {
        const expected: u32 = @intCast(word >> @intCast(at * 13) & 0xffff);
        try t.expectEqual(expected, try q.node(q.q325, &stream, at));
        const single = [_]u8{ @truncate(expected), @truncate(expected >> 8) };
        var out: [4]f32 = undefined;
        try q.decode(q.q325, &single, 1, &out);
        try t.expectEqualSlices(f32, &out, decoded[at * 4 ..][0..4]);
    }
    const target = [_]f32{ 0.3, -0.4, 0.8, 0.1 };
    var encoded: [3]u8 = @splat(0xa5);
    try q.encode(q.q325, &target, 1, &encoded, t.allocator);
    var out: [4]f32 = undefined;
    try q.decode(q.q325, &encoded, 1, &out);
    const actual = objective(q.q325, &target, &out, 1);
    for (0..65536) |j| {
        const candidate = [_]u8{ @truncate(j), @truncate(j >> 8) };
        try q.decode(q.q325, &candidate, 1, &out);
        try t.expect(actual <= objective(q.q325, &target, &out, 1));
    }
    try t.expectEqual(@as(u8, 0xa5), encoded[2]);
    var larger: [4]u8 = undefined;
    try t.expectError(error.ReferenceBudget, q.encode(q.q325, &@as([8]f32, @splat(0)), 2, &larger, t.failing_allocator));
}

test "qtip validation: zero blocks, malformed configs, short slices and checked sizes" {
    try t.expectEqual(@as(usize, 0), try q.bitsFor(q.q325, 0));
    try t.expectEqual(@as(usize, 0), try q.bytesFor(q.q325, 0));
    try t.expectError(error.SizeOverflow, q.bitsFor(q.q325, std.math.maxInt(usize)));
    const single: q.Config = .{ .l = 1, .kv = 1, .v = 1 };
    try t.expectEqual(std.math.maxInt(usize) / 8 + 1, try q.bytesFor(single, std.math.maxInt(usize)));
    const configs = [_]q.Config{ .{ .l = 0 }, .{ .l = 17 }, .{ .kv = 0 }, .{ .kv = 17 }, .{ .v = 0 }, .{ .v = 17 }, .{ .scale = 0 }, .{ .scale = -1 }, .{ .scale = std.math.nan(f32) }, .{ .scale = std.math.inf(f32) }, .{ .scale = std.math.floatMax(f32) } };
    for (configs) |cfg| try t.expectError(error.InvalidConfig, q.bitsFor(cfg, 0));
    var output: [8]f32 = @splat(99);
    var bytes: [4]u8 = @splat(0xa5);
    try q.decode(q.q325, &.{}, 0, &output);
    try q.encode(q.q325, &.{}, 0, &bytes, t.failing_allocator);
    try t.expectEqualSlices(u8, &.{ 0xa5, 0xa5, 0xa5, 0xa5 }, &bytes);
    try t.expectError(error.BadStreamLength, q.decode(q.q325, bytes[0..1], 1, &output));
    try t.expectError(error.BadOutputLength, q.decode(q.q325, &bytes, 1, output[0..3]));
    try t.expectError(error.BadTargetLength, q.encode(q.q325, &.{0}, 1, &bytes, t.failing_allocator));
    try t.expectError(error.NonFiniteTarget, q.encode(single, &.{std.math.nan(f32)}, 1, &bytes, t.failing_allocator));
    try t.expectError(error.NonFiniteTarget, q.encode(single, &.{std.math.inf(f32)}, 1, &bytes, t.failing_allocator));
    try t.expectError(error.SizeOverflow, q.node(q.q325, &bytes, std.math.maxInt(usize)));
    try t.expectEqual(@as(f32, 99), output[0]);
    try t.expectEqualSlices(u8, &.{ 0xa5, 0xa5, 0xa5, 0xa5 }, &bytes);
}

fn allocationTrial(alloc: std.mem.Allocator) !void {
    const cfg: q.Config = .{ .l = 3, .kv = 2, .v = 2 };
    var stream: [4]u8 = @splat(0xa5);
    q.encode(cfg, &.{ 0.1, 0.2, -0.3, 0.4, 0.5, -0.6 }, 3, &stream, alloc) catch |err| {
        try t.expectEqualSlices(u8, &.{ 0xa5, 0xa5, 0xa5, 0xa5 }, &stream);
        return err;
    };
}
test "qtip allocation: every scratch failure releases prior owners without writing output" {
    try t.checkAllAllocationFailures(t.allocator, allocationTrial, .{});
}
test "qtip budgets: reject scratch or work excess before allocation or output mutation" {
    for ([_]q.Limits{ .{ .scratch_bytes = 1 }, .{ .work = 1 } }) |limits| {
        const cfg: q.Config = .{ .l = 3, .kv = 2, .v = 2, .limits = limits };
        var stream: [4]u8 = @splat(0xa5);
        try t.expectError(error.ReferenceBudget, q.encode(cfg, &.{ 0.1, 0.2, -0.3, 0.4, 0.5, -0.6 }, 3, &stream, t.failing_allocator));
        try t.expectEqualSlices(u8, &.{ 0xa5, 0xa5, 0xa5, 0xa5 }, &stream);
    }
}
