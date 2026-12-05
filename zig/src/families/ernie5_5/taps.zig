//! The drafter's taps on the target: each tapped layer's mHC streams averaged, a call's rows side by side (bf16).
const std = @import("std");

/// The most layers a drafter reads (the release's DSpark reads 3).
pub const most = 4;

pub const Taps = struct {
    layers: [most]u32 = undefined,
    count: usize = 0,
    hidden: usize,
    /// bf16 [rows][count][hidden]: the last call's rows, each its taps in `layers` order.
    buf: u64,
    /// The positions those rows are at: [start, start + rows).
    start: usize = 0,
    rows: usize = 0,

    /// Taps of `layers` (in the drafter's order) for a model of `n_layers` layers, rows of `hidden` per tap.
    pub fn init(layers: []const u32, n_layers: usize, hidden: usize, buf: u64) !Taps {
        if (layers.len == 0 or layers.len > most) return error.TapCount;
        var t: Taps = .{ .count = layers.len, .hidden = hidden, .buf = buf };
        for (layers, 0..) |l, i| {
            if (l >= n_layers or std.mem.indexOfScalar(u32, layers[0..i], l) != null) return error.TapLayer;
            t.layers[i] = l;
        }
        return t;
    }

    /// A row's bytes: every tap's hidden width of bf16.
    pub fn rowBytes(t: *const Taps) usize {
        return t.count * t.hidden * 2;
    }

    /// Where layer `l`'s rows go in a row, if it is tapped.
    pub fn slot(t: *const Taps, l: usize) ?usize {
        return std.mem.indexOfScalar(u32, t.layers[0..t.count], @intCast(l));
    }

    /// The device address of position p's row, if the buffer holds it.
    pub fn row(t: *const Taps, p: usize) ?u64 {
        if (p < t.start or p >= t.start + t.rows) return null;
        return t.buf + (p - t.start) * t.rowBytes();
    }

    pub fn same(t: *const Taps, layers: []const u32) bool {
        return std.mem.eql(u32, t.layers[0..t.count], layers);
    }
};

test "taps: a row is its layers side by side in the drafter's order; the held rows are a call's positions" {
    var t = try Taps.init(&.{ 6, 5, 7 }, 8, 4096, 0x1000);
    try std.testing.expectEqual(@as(usize, 3 * 4096 * 2), t.rowBytes());
    try std.testing.expectEqual(@as(?usize, 1), t.slot(5));
    try std.testing.expectEqual(@as(?usize, 0), t.slot(6));
    try std.testing.expectEqual(@as(?usize, null), t.slot(4));
    try std.testing.expect(t.same(&.{ 6, 5, 7 }) and !t.same(&.{ 5, 6, 7 }));
    t.start, t.rows = .{ 100, 3 };
    try std.testing.expectEqual(@as(?u64, null), t.row(99));
    try std.testing.expectEqual(@as(?u64, 0x1000 + 2 * t.rowBytes()), t.row(102));
    try std.testing.expectEqual(@as(?u64, null), t.row(103));
    try std.testing.expectError(error.TapLayer, Taps.init(&.{ 5, 8 }, 8, 4096, 0));
    try std.testing.expectError(error.TapLayer, Taps.init(&.{ 5, 5 }, 8, 4096, 0));
    try std.testing.expectError(error.TapCount, Taps.init(&.{}, 8, 4096, 0));
}
