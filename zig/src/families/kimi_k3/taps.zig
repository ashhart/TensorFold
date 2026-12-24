//! Drafter tap planes for Kimi K3.1: the layers a drafter reads, their bf16 layout, and the verify-round limits.
const std = @import("std");
const r = @import("bf16_round");
const Config = @import("config.zig").Config;

/// The DSpark drafter reads layers 7, 23, 51, 67 and 83.
pub const dspark = [_]u32{ 7, 23, 51, 67, 83 };
/// The DFlash2 drafter (families/dflash/known.zig `kimi_k31`) reads layers 19, 37, 66, 78 and 90.
pub const dflash2 = [_]u32{ 19, 37, 66, 78, 90 };
/// The most taps one drafter reads: the shared DFlash runtime's bound (families/dflash/config.zig `max_taps`).
pub const max_taps = 8;
/// Rows one verified window holds: the pending token and up to 15 drafts.
pub const window: u32 = 16;

pub const Error = error{ KimiTapCount, KimiTapOrder, KimiTapLayer, KimiTapWidth, KimiTapRows, KimiWindow, KimiTreeUnsupported };

/// One bf16 plane of `rows_max` x `hidden` per tapped layer, in tap order, each a layer's output (prefix + delta).
pub const Layout = struct {
    ids: [max_taps]u32 = @splat(0),
    count: u32 = 0,
    rows_max: u32,
    hidden: u32,

    /// Taps strictly increasing within the config's layers; rows a round holds; widths k3_add2 reads 4 at a time.
    pub fn init(c: *const Config, wanted: []const u32, rows_max: u32) Error!Layout {
        if (wanted.len == 0 or wanted.len > max_taps) return error.KimiTapCount;
        if (rows_max == 0) return error.KimiTapRows;
        if (c.hidden == 0 or c.hidden % 4 != 0) return error.KimiTapWidth;
        var l: Layout = .{ .count = @intCast(wanted.len), .rows_max = rows_max, .hidden = c.hidden };
        for (wanted, 0..) |layer, j| {
            if (layer >= c.layers) return error.KimiTapLayer;
            if (j > 0 and layer <= wanted[j - 1]) return error.KimiTapOrder;
            l.ids[j] = layer;
        }
        _ = std.math.mul(usize, l.plane(), l.count) catch return error.KimiTapRows;
        return l;
    }

    pub fn layers(l: *const Layout) []const u32 {
        return l.ids[0..l.count];
    }

    /// Bytes of one tap's plane.
    pub fn plane(l: Layout) usize {
        return @as(usize, l.rows_max) * l.hidden * 2;
    }

    /// Bytes of every plane: the one buffer a drafter's taps take.
    pub fn bytes(l: Layout) usize {
        return l.plane() * l.count;
    }

    /// Byte offset of tap `j`'s plane.
    pub fn offset(l: Layout, j: u32) usize {
        std.debug.assert(j < l.count);
        return l.plane() * j;
    }

    /// The tap that reads layer `i`'s output, or null.
    pub fn slot(l: *const Layout, i: u32) ?u32 {
        for (l.layers(), 0..) |layer, j| if (layer == i) return @intCast(j);
        return null;
    }
};

/// Bytes the taps take: none when they are off.
pub fn bytesFor(l: ?Layout) usize {
    return if (l) |t| t.bytes() else 0;
}

/// k3_add2 on one value: bf16(float(a) + float(b)), the fp32 sum rounded to bf16 ties to even.
pub fn add(a: u16, b: u16) u16 {
    return r.bits(r.value(a) + r.value(b));
}

/// The tap step after layer `i`, as Stage.encode runs it: its tap's plane gets prefix + delta for `rows` rows.
pub fn capture(l: *const Layout, planes: []u16, i: u32, prefix: []const u16, delta: []const u16, rows: u32) void {
    const j = l.slot(i) orelse return;
    const n = @as(usize, rows) * l.hidden;
    std.debug.assert(rows <= l.rows_max and planes.len * 2 >= l.bytes());
    const out = planes[l.offset(j) / 2 ..][0..n];
    for (out, prefix[0..n], delta[0..n]) |*o, p, d| o.* = add(p, d);
}

/// A verify window of `rows` rows at position `pos`: at most `window` rows, and (K3.1) inside the 2047-token cap.
pub fn admitWindow(c: *const Config, pos: u32, rows: usize) !void {
    if (rows == 0 or rows > window) return error.KimiWindow;
    try c.checkEnd(pos, @intCast(rows));
}

/// A keep's path over a verified window of `rows` rows: a chain prefix 0, 1, ..., never a tree.
pub fn chain(path: []const u32, rows: usize) Error!void {
    if (path.len == 0 or path.len > rows) return error.KimiWindow;
    for (path, 0..) |p, i| if (p != i) return error.KimiTreeUnsupported;
}

/// The stream's position after keeping `kept` of `verified` rows from `start`: the rest rolls back.
pub fn keptPosition(start: u32, verified: u32, kept: u32) u32 {
    std.debug.assert(kept <= verified);
    return start + kept;
}

test {
    _ = @import("taps_test.zig");
}
