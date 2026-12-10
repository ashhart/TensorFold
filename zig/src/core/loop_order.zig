//! Execution order for a physical layer stack with a contiguous interval repeated in place.
const std = @import("std");

pub const Visit = struct {
    layer: usize,
    /// Zero for the initial pass, prelude, and coda.
    pass: usize = 0,
    /// First layer after a completed pass, when the repeated interval starts again.
    repeat_start: bool = false,
};

pub const Order = struct {
    first: usize,
    end: usize,
    repeat_end: usize,
    len: usize,

    pub fn init(layers: usize, first: usize, end: usize, passes: usize) error{ BadLoopConfig, ScheduleTooLarge }!Order {
        if (first >= end or end > layers or passes == 0) return error.BadLoopConfig;
        const extra = std.math.mul(usize, end - first, passes - 1) catch return error.ScheduleTooLarge;
        const len = std.math.add(usize, layers, extra) catch return error.ScheduleTooLarge;
        return .{ .first = first, .end = end, .repeat_end = end + extra, .len = len };
    }

    /// The logical visit index also serves as the KV slot when every visit has attention.
    /// Callers with mixed mixer types or separately allocated extra slots assign their own typed state indices.
    pub fn at(o: Order, slot: usize) Visit {
        std.debug.assert(slot < o.len);
        if (slot < o.end) return .{ .layer = slot };
        if (slot >= o.repeat_end) return .{ .layer = o.end + (slot - o.repeat_end) };
        const width = o.end - o.first;
        const in_loop = slot - o.first;
        const step = in_loop % width;
        return .{ .layer = o.first + step, .pass = in_loop / width, .repeat_start = step == 0 };
    }
};

test "full stacks and interior repeats preserve physical weight order and logical boundaries" {
    const full = try Order.init(22, 0, 22, 2);
    try std.testing.expectEqual(@as(usize, 44), full.len);
    try std.testing.expectEqual(Visit{ .layer = 21 }, full.at(21));
    try std.testing.expectEqual(Visit{ .layer = 0, .pass = 1, .repeat_start = true }, full.at(22));
    try std.testing.expectEqual(Visit{ .layer = 21, .pass = 1 }, full.at(43));

    const middle = try Order.init(7, 2, 5, 3);
    const layers = [_]usize{ 0, 1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 5, 6 };
    try std.testing.expectEqual(layers.len, middle.len);
    for (layers, 0..) |layer, slot| try std.testing.expectEqual(layer, middle.at(slot).layer);
    try std.testing.expectEqual(Visit{ .layer = 2, .pass = 2, .repeat_start = true }, middle.at(8));
    try std.testing.expectEqual(Visit{ .layer = 5 }, middle.at(11));
    try std.testing.expectError(error.BadLoopConfig, Order.init(7, 2, 2, 3));
    try std.testing.expectError(error.ScheduleTooLarge, Order.init(7, 2, 5, std.math.maxInt(usize)));
}
