//! Grids whose z extent is a product of items and planes an item: launches of whole items within HIP's z limit.

// A launch of `items * per` planes past the limit runs as consecutive launches of whole items on the same stream.
// Their blocks see the coordinates and data they had in the one launch: the kernels these split run blocks that
// never read each other's writes, so splitting them changes no bits.

const std = @import("std");
const launch = @import("../launch.zig");

/// HIP's grid z limit.
pub const most = launch.most_yz;

/// One launch of a split grid: items `first ..` `first + len` of the whole grid's.
pub const Run = struct { first: usize, len: usize };

/// A grid's items in launches of at most `step` items; one launch (the original grid) when the whole grid fits.
pub const Runs = struct {
    items: usize,
    step: usize,

    /// Launches it takes, one at least: an empty grid still reaches the launch's own geometry checks.
    pub fn count(r: Runs) usize {
        return if (r.items == 0) 1 else (r.items + r.step - 1) / r.step;
    }

    pub fn at(r: Runs, i: usize) Run {
        const first = i * r.step;
        return .{ .first = first, .len = @min(r.step, r.items - first) };
    }
};

/// The launches of `items` items at `per` z planes an item; null when one item alone is past the limit.
pub fn runs(items: usize, per: usize) ?Runs {
    const planes = std.math.mul(usize, items, per) catch return null;
    if (planes <= most) return .{ .items = items, .step = @max(items, 1) };
    if (per > most) return null;
    return .{ .items = items, .step = most / per };
}

/// A device array's address `bytes` on; zero stays zero so a later run never invents an address.
pub fn shift(addr: u64, bytes: usize) u64 {
    return if (addr == 0) 0 else addr + bytes;
}

fn expectCovers(items: usize, per: usize, launches: usize) !void {
    const r = runs(items, per) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(launches, r.count());
    var next: usize = 0;
    for (0..r.count()) |i| {
        const run = r.at(i);
        // consecutive, no gap or overlap, every launch within the limit and non-empty
        try std.testing.expectEqual(next, run.first);
        try std.testing.expect(run.len > 0);
        try std.testing.expect(run.len * per <= most);
        next += run.len;
    }
    try std.testing.expectEqual(items, next);
}

test "grid planes: a grid within the z limit stays one launch of every item" {
    const r = runs(48, 64).?;
    try std.testing.expectEqual(@as(usize, 1), r.count());
    try std.testing.expectEqual(Run{ .first = 0, .len = 48 }, r.at(0));
    try std.testing.expectEqual(Run{ .first = 0, .len = most }, runs(most, 1).?.at(0));
    try std.testing.expectEqual(@as(usize, 1), runs(1, most).?.count());
    // empty grids keep their one launch so its z = 0 is still refused where it was
    try std.testing.expectEqual(Run{ .first = 0, .len = 0 }, runs(0, 64).?.at(0));
    try std.testing.expectEqual(Run{ .first = 0, .len = 7 }, runs(7, 0).?.at(0));
    try std.testing.expectEqual(@as(usize, 1), runs(0, most + 1).?.count());
}

test "grid planes: past the z limit, whole items in launches of at most 65535 planes" {
    // 64 slots of 1025 layers (65600 planes): 1023 layers, then 2
    try expectCovers(1025, 64, 2);
    try std.testing.expectEqual(Run{ .first = 1023, .len = 2 }, runs(1025, 64).?.at(1));
    // 64 slots of 1025 layers sliced by slot: 63 slots of every layer, then 1
    try expectCovers(64, 1025, 2);
    try std.testing.expectEqual(Run{ .first = 63, .len = 1 }, runs(64, 1025).?.at(1));
    try expectCovers(2048, 64, 3);
    try expectCovers(131072, 1, 3);
    try expectCovers(most + 1, 1, 2);
    try expectCovers(2, most, 2);
    try expectCovers(1 << 20, 48, 769);
}

test "grid planes: an item past the z limit alone cannot split, nor a product past usize" {
    try std.testing.expect(runs(2, most + 1) == null);
    try std.testing.expect(runs(std.math.maxInt(usize), 2) == null);
}

test "grid planes: shifted addresses keep zero" {
    try std.testing.expectEqual(@as(u64, 0), shift(0, 4 * 63));
    try std.testing.expectEqual(@as(u64, 0x1000 + 40 * 64 * 1023), shift(0x1000, 40 * 64 * 1023));
}
