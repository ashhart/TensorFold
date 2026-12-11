//! Shared one-row BF16 matvec output multiplicity and its launch geometry.
const std = @import("std");
const sys = @import("sys");

pub const environment_name = "TF_BF16_MATVEC_OUTPUTS";
pub const Count = enum(u8) { one = 1, two = 2, four = 4, eight = 8 };

pub fn parse(value: u32) !Count {
    return switch (value) {
        1 => .one,
        2 => .two,
        4 => .four,
        8 => .eight,
        else => error.InvalidBf16MatvecOutputs,
    };
}

/// Four outputs amortize X reads without the eight-variant's extra accumulator pressure.
pub fn readCount() !Count {
    return parse(try sys.environment.read(u32, environment_name, 4));
}

/// Only the one-row shader has multi-output entries; all wider windows retain their kernels.
pub fn forRows(rows: usize, count: Count) Count {
    return if (rows == 1) count else .one;
}

/// Eight SIMD groups per 256-thread group, each producing `count` adjacent columns.
pub fn groups(n: usize, count: Count) usize {
    const columns = 8 * @backingInt(count);
    return (n + columns - 1) / columns;
}

test "BF16 matvec outputs accept the four variants and refuse unsupported counts" {
    const t = std.testing;
    try t.expectEqual(Count.one, try parse(1));
    try t.expectEqual(Count.two, try parse(2));
    try t.expectEqual(Count.four, try parse(4));
    try t.expectEqual(Count.eight, try parse(8));
    for ([_]u32{ 0, 3, 5, 16, std.math.maxInt(u32) }) |value| try t.expectError(error.InvalidBf16MatvecOutputs, parse(value));
    try t.expectEqual(Count.one, forRows(0, .eight));
    try t.expectEqual(Count.eight, forRows(1, .eight));
    try t.expectEqual(Count.one, forRows(2, .eight));
}

test "BF16 matvec groups round at the selected output multiplicity" {
    const t = std.testing;
    const cases = [_]struct { n: usize, one: usize, two: usize, four: usize, eight: usize }{
        .{ .n = 1, .one = 1, .two = 1, .four = 1, .eight = 1 },
        .{ .n = 8, .one = 1, .two = 1, .four = 1, .eight = 1 },
        .{ .n = 9, .one = 2, .two = 1, .four = 1, .eight = 1 },
        .{ .n = 16, .one = 2, .two = 1, .four = 1, .eight = 1 },
        .{ .n = 17, .one = 3, .two = 2, .four = 1, .eight = 1 },
        .{ .n = 32, .one = 4, .two = 2, .four = 1, .eight = 1 },
        .{ .n = 33, .one = 5, .two = 3, .four = 2, .eight = 1 },
        .{ .n = 64, .one = 8, .two = 4, .four = 2, .eight = 1 },
        .{ .n = 65, .one = 9, .two = 5, .four = 3, .eight = 2 },
        .{ .n = 144, .one = 18, .two = 9, .four = 5, .eight = 3 },
        .{ .n = 201024, .one = 25128, .two = 12564, .four = 6282, .eight = 3141 },
    };
    for (cases) |case| {
        try t.expectEqual(case.one, groups(case.n, .one));
        try t.expectEqual(case.two, groups(case.n, .two));
        try t.expectEqual(case.four, groups(case.n, .four));
        try t.expectEqual(case.eight, groups(case.n, .eight));
    }
}
