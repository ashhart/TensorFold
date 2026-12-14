//! Distinct projection inputs and exact BF16 edge words for the staged row dot's frozen-baseline comparison.
const std = @import("std");
const c = @import("core").contract.spec;

pub const Pattern = enum { q, k, v, bits, nonfinite, overflow };

const shapes = [_]c.Shape{
    .{ .rows = 1, .n = 384, .k = 2304 },
    .{ .rows = 16, .n = 384, .k = 2304 },
    .{ .rows = 128, .n = 384, .k = 2304 },
    .{ .rows = 129, .n = 384, .k = 2304 },
    .{ .rows = 2048, .n = 384, .k = 2304 },
    .{ .rows = 129, .n = 40, .k = 2304 },
    .{ .rows = 159, .n = 33, .k = 256 },
    .{ .rows = 2048, .n = 3072, .k = 2304 },
    .{ .rows = 129, .n = 32, .k = 3072 },
    .{ .rows = 2048, .n = 2304, .k = 3072 },
    .{ .rows = 2048, .n = 24, .k = 2304 },
    .{ .rows = 129, .n = 384, .k = 127 },
    .{ .rows = 129, .n = 384, .k = 129 },
    .{ .rows = 129, .n = 32, .k = 128 },
    .{ .rows = 129, .n = 32, .k = 384 },
};

pub fn spec(pattern: Pattern, short: bool, offset: bool, probe: bool, depth: *const fn (c.Shape) usize) c.Spec {
    const names = [_][]const u8{
        "inkling2 ops tf_ink2_rowdot_tiles_bf16_staged distinct Q input",
        "inkling2 ops tf_ink2_rowdot_tiles_bf16_staged distinct K input",
        "inkling2 ops tf_ink2_rowdot_tiles_bf16_staged distinct V input",
        "inkling2 ops tf_ink2_rowdot_tiles_bf16_staged signed zeros and subnormal words",
        "inkling2 ops tf_ink2_rowdot_tiles_bf16_staged nonfinite words",
        "inkling2 ops tf_ink2_rowdot_tiles_bf16_staged finite overflow and cancellation",
    };
    return .{
        .name = if (probe) "inkling2 ops tf_ink2_rowdot_tiles_bf16_staged padded repeat and arithmetic probes" else if (short) "control: inkling2 ops tf_ink2_rowdot_tiles_bf16_staged missing last K128 stage" else if (offset) "inkling2 ops staged rowdot misaligned fallback" else names[@backingInt(pattern)],
        .accum = .f32,
        .depth = depth,
        .out = .bf16,
        .served = if (probe) shapes[3..4] else if (short) shapes[3..4] else if (offset) shapes[3..6] else &shapes,
        .tiles = .{ .{ .size = 32, .min = 129 }, .{ .size = 16, .min = 32 }, .{} },
        .replaces = "tf_ink2_rowdot_tiles_bf16 frozen tiled dispatch and tf_ink2_rowdot fallback",
    };
}

/// The fp32 sum of one lane's two overflow terms, product rounded before the add (false) or fused (true).
pub fn overflowSum(x: [2]u16, w: u16, fused: bool) f32 {
    var sum: f32 = 0;
    for (x) |word| {
        const a: f32 = @bitCast(@as(u32, word) << 16);
        const b: f32 = @bitCast(@as(u32, w) << 16);
        sum = if (fused) @mulAdd(f32, a, b, sum) else sum + a * b;
    }
    return sum;
}

/// Each role, input/weight row and column has independent data; signed subnormals get large finite multipliers.
pub fn fill(pattern: Pattern, x: []u16, w: []u16, cols: usize) void {
    if (pattern == .bits) {
        const a = [_]u16{ 0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x807f, 0x0080, 0x8080, 0x3f80, 0xbf80, 0x3f81, 0xbf81 };
        const b = [_]u16{ 0x3f80, 0x3f00, 0x7e80, 0xfe80, 0x7e00, 0xfe00, 0x3f80, 0xbf80, 0x3f01, 0xbf01, 0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x807f };
        for (x, 0..) |*v, i| v.* = a[(i % cols + i / cols * 5) % a.len];
        for (w, 0..) |*v, i| v.* = b[(i % cols * 5 + i / cols * 7) % b.len];
        return;
    }
    if (pattern == .overflow) { // each row: -2^63 then 2^64 in one lane (odd rows negated), weights all 2^64
        @memset(x, 0);
        @memset(w, 0x5f80);
        if (cols < 64) return;
        for (0..x.len / cols) |r| {
            const at = r * cols + (r * 33) % (cols - 32);
            x[at] = if (r % 2 == 0) 0xdf00 else 0x5f00;
            x[at + 32] = if (r % 2 == 0) 0x5f80 else 0xdf80;
        }
        return;
    }
    const role: usize = @backingInt(pattern) + 1;
    for ([_][]u16{ x, w }, 0..) |m, which| for (m, 0..) |*v, i| {
        const integer: i32 = @as(i32, @intCast((i % cols * (role * 2 + 1) + i / cols * 7 + which * 11) % 29)) - 14;
        v.* = c.toBf16(@as(f32, @floatFromInt(integer)) * (if (which == 0) @as(f32, 0.0625) else 0.03125));
    };
}

test "rowdot stage fixtures distinguish all projection inputs and carry exact edge words" {
    var x: [3][256]u16 = undefined;
    var w: [256]u16 = undefined;
    for ([_]Pattern{ .q, .k, .v }, 0..) |p, i| fill(p, &x[i], &w, 128);
    for (0..3) |i| for (i + 1..3) |j| try std.testing.expect(!std.mem.eql(u16, &x[i], &x[j]));
    fill(.bits, &x[0], &w, 128);
    for ([_]u16{ 0, 0x8000, 1, 0x8001, 0x7f, 0x807f, 0x80, 0x8080 }) |word|
        try std.testing.expect(std.mem.indexOfScalar(u16, &x[0], word) != null);
    for ([_]u16{ 0, 0x8000, 1, 0x8001, 0x7f, 0x807f }) |word|
        try std.testing.expect(std.mem.indexOfScalar(u16, &w, word) != null);
}

test "rowdot stage overflow words separate a rounded product from a fused one in both signs" {
    var x: [4 * 2304]u16 = undefined;
    var w: [2 * 2304]u16 = undefined;
    fill(.overflow, &x, &w, 2304);
    for (w) |word| try std.testing.expectEqual(@as(u16, 0x5f80), word);
    const inf = std.math.inf(f32);
    for (0..4) |r| {
        const row = x[r * 2304 ..][0..2304];
        const at = std.mem.indexOfNone(u16, row, &.{0}).?;
        try std.testing.expectEqual(@as(usize, 2302), std.mem.count(u16, row, &.{0}));
        try std.testing.expect(row[at + 32] != 0);
        const pair = [2]u16{ row[at], row[at + 32] };
        const sign: f32 = if (r % 2 == 0) 1 else -1;
        try std.testing.expectEqual(sign * inf, overflowSum(pair, w[0], false));
        try std.testing.expectEqual(sign * 0x1p127, overflowSum(pair, w[0], true));
    }
}
