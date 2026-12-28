const std = @import("std");
const kv = @import("shared_kv.zig");
const read = @import("kv_reads.zig");
const t = std.testing;

fn from(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

fn scalar(cache: *const kv.Cache, q: []const f32, slots: []const u32, output: []f32) void {
    @setFloatMode(.strict);
    @memset(output, 0);
    var peak: f32 = -std.math.inf(f32);
    var mass: f32 = 0;
    for (slots) |slot| {
        const off = slot * cache.shape.rowElements() + q.len;
        var dot: f32 = 0;
        for (q, 0..) |x, j| dot += x * from(cache.k[off + j]);
        const score = dot * 0.5;
        const max = @max(peak, score);
        const a = @exp(peak - max);
        const b = @exp(score - max);
        mass = mass * a + b;
        for (output, 0..) |*y, j| y.* = y.* * a + from(cache.v[off + j]) * b;
        peak = max;
    }
    for (output) |*y| y.* /= mass;
}

test "shared BF16 reads preserve every bit of independent sparse attention with partial overlap" {
    try checkShared(16);
    try checkShared(67);
}

fn checkShared(comptime dim: usize) !void {
    const a = t.allocator;
    var c = try kv.Cache.init(a, .{ .lanes = 8, .prompt_capacity = 64, .round_capacity = 1, .kv_heads = 2, .head_dim = dim });
    defer c.deinit();
    var keys: [64 * 2 * dim]u16 = undefined;
    var vals: [64 * 2 * dim]u16 = undefined;
    var rand = std.Random.DefaultPrng.init(470);
    const g = rand.random();
    for (&keys, &vals) |*k, *v| {
        k.* = g.intRangeAtMost(u16, 0x3c00, 0x40ff);
        v.* = g.intRangeAtMost(u16, 0x3c00, 0x40ff);
    }
    try c.appendPrompt(&@as([64]u32, @splat(1)), &keys, &vals);
    const round = try kv.beginBits(&c, 255);
    for (0..8) |i| try c.put(round, i, @intCast(i), keys[i..][0 .. 2 * dim], vals[i..][0 .. 2 * dim]);
    const view = try c.current(round);
    var q: [8 * dim]f32 = undefined;
    var expected: [8 * dim]f32 = undefined;
    var sets: [8][65]u32 = undefined;
    var entries: [8]read.Selection = undefined;
    for (0..48) |trial| {
        for (&q) |*x| x.* = g.float(f32) * 2 - 1;
        for (&entries, 0..) |*entry, i| {
            var n: usize = 0;
            for (0..64) |j| {
                if (trial != 0 and g.boolean()) continue;
                sets[i][n] = @intCast(j);
                n += 1;
            }
            sets[i][n] = @intCast(64 + i);
            entry.* = .{ .lane = @intCast(i), .slots = sets[i][0 .. n + 1] };
            scalar(&c, q[i * dim ..][0..dim], entry.slots, expected[i * dim ..][0..dim]);
        }
        const result = try kv.attendShared(a, &c, view, 1, &q, &entries, 0.5);
        defer a.free(result.output);
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&expected), std.mem.sliceAsBytes(result.output));
        if (trial == 0) {
            try t.expectEqual(@as(u64, 520), result.traffic.requested);
            try t.expectEqual(@as(u64, 72), result.traffic.visited);
            try t.expectEqual(@as(u64, 448 * dim * 4), result.traffic.avoided_bytes);
        }
    }
    try c.abort(round);
    try t.expectError(error.StaleRound, kv.attendShared(a, &c, view, 1, &q, &entries, 0.5));
}

test "reject other lanes, holes, duplicate and reordered indices before reading a value" {
    const valid = [_]u8{ 1, 1, 0 };
    for ([_]struct { slots: []const u32, err: anyerror }{
        .{ .slots = &.{1}, .err = error.ForeignLane },
        .{ .slots = &.{2}, .err = error.InactiveSlot },
        .{ .slots = &.{ 0, 0 }, .err = error.InvalidSelection },
        .{ .slots = &.{ 2, 0 }, .err = error.InvalidSelection },
    }) |case| try t.expectError(case.err, read.Cursor.init(&.{.{ .lane = 1, .slots = case.slots }}, 2, 1, 3, if (case.slots.len == 1) &valid else null));
}
