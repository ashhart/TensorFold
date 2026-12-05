//! The four chunk geometries of the 254-token served prompt and inputs that expose accidental BF16 rounding.
const std = @import("std");
pub const Case = struct { prefix: u64, rows: u64 };
pub const cases = [_]Case{
    .{ .prefix = 0, .rows = 64 },   .{ .prefix = 64, .rows = 64 },
    .{ .prefix = 128, .rows = 64 }, .{ .prefix = 192, .rows = 62 },
};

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

test "the byte gate refuses a single-bit drift and an omitted row" {
    const a = [_]u8{ 1, 2, 3, 4 };
    const b = [_]u8{ 1, 2, 3, 5 };
    try std.testing.expect(equal(&a, &a));
    try std.testing.expect(!equal(&a, &b));
    try std.testing.expect(!equal(&a, a[0..3]));
}
