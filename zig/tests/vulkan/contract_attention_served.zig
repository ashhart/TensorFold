//! The four chunk geometries of the 254-token served prompt and inputs that expose accidental BF16 rounding.
const std = @import("std");
pub const Case = struct { prefix: u64, rows: u64 };
pub const cases = [_]Case{
    .{ .prefix = 0, .rows = 64 },   .{ .prefix = 64, .rows = 64 },
    .{ .prefix = 128, .rows = 64 }, .{ .prefix = 192, .rows = 62 },
};

/// Partial four-row blocks (rows 2, 3, 5, 63), key tails of the 8-key score and 16-key value tiles, single keys.
pub const edges = [_]Case{
    .{ .prefix = 0, .rows = 2 },  .{ .prefix = 1, .rows = 3 },   .{ .prefix = 7, .rows = 5 },    .{ .prefix = 10, .rows = 63 },
    .{ .prefix = 0, .rows = 63 }, .{ .prefix = 250, .rows = 5 }, .{ .prefix = 7160, .rows = 5 },
};

/// What a comparison plants: nothing, NaN and ±Inf values past the causal end, or an Inf key every row sees.
pub const Fill = enum { plain, future_poison, visible_inf };

pub fn queryBits(i: usize) u32 {
    const x: u32 = @truncate(i *% 1664525 +% 1013904223);
    return (x & 0x80000000) | 0x3e800000 | (x & 0x007fffff) | 1;
}

pub fn equal(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

test "served chunks cover all 254 rows and every query retains genuine FP32 mantissa bits" {
    var prefix: u64 = 0;
    for (cases) |case| {
        try std.testing.expectEqual(prefix, case.prefix);
        try std.testing.expect(case.rows >= 2 and case.rows <= 64);
        for (0..@intCast(case.rows * 8 * 256)) |i| {
            const bits = queryBits(i);
            try std.testing.expect(bits & 0xffff != 0);
            try std.testing.expect(std.math.isFinite(@as(f32, @bitCast(bits))));
        }
        prefix += case.rows;
    }
    try std.testing.expectEqual(@as(u64, 254), prefix);
}

test "the edge chunks cover each partial four-row block, both tiles' key tails and single keys within shared scores" {
    var rows_mod4: [4]bool = @splat(false);
    var tail8 = false;
    var tail16 = false;
    var one_key8 = false;
    var single = false;
    for (edges) |case| {
        try std.testing.expect(case.rows >= 2 and case.rows <= 64); // the tiled BF16 route
        try std.testing.expect(case.prefix + case.rows + 17 <= 7168 + 17); // the shared-score baseline's keys
        const keys = case.prefix + case.rows;
        rows_mod4[@intCast(case.rows % 4)] = true;
        tail8 = tail8 or keys % 8 == 7;
        tail16 = tail16 or keys % 16 == 15;
        one_key8 = one_key8 or keys % 8 == 1;
        single = single or case.prefix == 0;
    }
    try std.testing.expect(rows_mod4[1] and rows_mod4[2] and rows_mod4[3]);
    try std.testing.expect(tail8 and tail16 and one_key8 and single);
    for ([_]u64{ 2, 3, 5, 63 }) |r| {
        var found = false;
        for (edges) |case| found = found or case.rows == r;
        try std.testing.expect(found);
    }
}

test "the byte gate refuses a single-bit drift and an omitted row" {
    const a = [_]u8{ 1, 2, 3, 4 };
    const b = [_]u8{ 1, 2, 3, 5 };
    try std.testing.expect(equal(&a, &a));
    try std.testing.expect(!equal(&a, &b));
    try std.testing.expect(!equal(&a, a[0..3]));
}
