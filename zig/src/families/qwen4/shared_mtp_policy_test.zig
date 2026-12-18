//! Synthetic policy tables test boundaries, not measured performance or serving integration.
const std = @import("std");
const t = std.testing;
const p = @import("shared_mtp_policy.zig");
const identity: [32]u8 = @splat(7);
const geometry: p.Geometry = .{ .runnable = 4, .selected = 4, .heads = 4, .context_min = 32, .context_max = 64 };
const cells = [_]p.Cell{.{ .geometry = geometry, .depth = 4 }};

const Loader = struct {
    calls: usize = 0,
    fail: bool = false,
    table: p.Table = .{ .identity = identity, .threshold = 4, .cells = &cells },
    pub fn load(l: *@This()) !p.Table {
        l.calls += 1;
        if (l.fail) return error.TableUnavailable;
        return l.table;
    }
};

fn ready(l: *Loader) p.Policy {
    return p.activate(.{ .enabled = true, .source = .mtp }, identity, l);
}

test "shared MTP policy: default and explicit off never acquire a table" {
    var l: Loader = .{ .fail = true };
    for ([_]p.Options{ .{}, .{ .enabled = false, .source = .mtp } }) |o| {
        const policy = p.activate(o, identity, &l);
        try t.expectEqual(.off, policy.status);
        const round = policy.snapshot(geometry, 1);
        try t.expectEqual(@as(?u8, null), round.head_cap);
        try t.expectEqual(@as(u32, 15), round.limit(15, 15));
        var grants = [_]u32{ 15, 15 };
        round.finish(&grants, &.{ 1, 1 }, 4, 4);
        try t.expectEqualSlices(u32, &.{ 15, 15 }, &grants);
    }
    try t.expectEqual(@as(usize, 0), l.calls);
}

test "shared MTP policy: no drafts, zero depth, absent head and DFlash2 bypass acquisition" {
    var l: Loader = .{ .fail = true };
    for ([_]p.Source{ .none, .dflash2 }) |source| {
        const policy = p.activate(.{ .enabled = true, .source = source }, identity, &l);
        try t.expectEqual(.ineligible, policy.status);
        try t.expectEqual(@as(?u8, null), policy.snapshot(geometry, 1).head_cap);
    }
    try t.expectEqual(@as(usize, 0), l.calls);
}

test "shared MTP policy: unavailable or invalid whole tables preserve explicit legacy depth" {
    var l: Loader = .{ .fail = true };
    try t.expectEqual(.unavailable, ready(&l).status);
    l.fail = false;
    l.table.identity[0] = 8;
    try t.expectEqual(.invalid, ready(&l).status);
    l.table.identity = identity;
    l.table.schema = 2;
    try t.expectEqual(.invalid, ready(&l).status);
    l.table.schema = 1;
    l.table.threshold = 129;
    try t.expectEqual(.invalid, ready(&l).status);
    const policy = ready(&l);
    try t.expectEqual(@as(u32, 15), policy.snapshot(geometry, 1).limit(15, 15));
}

test "shared MTP policy: bounded tables reject duplicate, oversized and malformed cells" {
    var l: Loader = .{};
    l.table.cells = &.{};
    try t.expectEqual(.invalid, ready(&l).status);
    l.table.cells = &.{ cells[0], cells[0] };
    try t.expectEqual(.invalid, ready(&l).status);
    var bad = cells[0];
    bad.depth = 16;
    l.table.cells = &.{bad};
    try t.expectEqual(.invalid, ready(&l).status);
    bad = cells[0];
    bad.geometry.selected = 5;
    l.table.cells = &.{bad};
    try t.expectEqual(.invalid, ready(&l).status);
    bad = cells[0];
    bad.geometry.context_min = 65;
    l.table.cells = &.{bad};
    try t.expectEqual(.invalid, ready(&l).status);
    const oversized: [257]p.Cell = @splat(cells[0]);
    l.table.cells = &oversized;
    try t.expectEqual(.invalid, ready(&l).status);
}

test "shared MTP policy: activated cells cap explicit depth but solo retains legacy behavior" {
    var l: Loader = .{};
    const policy = ready(&l);
    try t.expectEqual(.ready, policy.status);
    const round = policy.snapshot(geometry, 9);
    try t.expectEqual(@as(u64, 9), round.epoch);
    try t.expectEqual(@as(?u8, 4), round.head_cap);
    try t.expectEqual(@as(u32, 4), round.limit(15, 15));
    try t.expectEqual(@as(u32, 2), round.limit(15, 2));
    try t.expectEqual(@as(u32, 0), round.limit(15, 0));
    var solo = geometry;
    solo.runnable = 1;
    solo.selected = 1;
    solo.heads = 1;
    try t.expectEqual(@as(?u8, null), policy.snapshot(solo, 10).head_cap);
}

test "shared MTP policy: uncovered geometry and above threshold use zero head fallback" {
    var l: Loader = .{};
    const policy = ready(&l);
    for (0..7) |i| {
        var g = geometry;
        switch (i) {
            0 => g.runnable = 5,
            1 => g.selected = 1,
            2 => g.heads = 1,
            3 => g.context_max = 65,
            4 => g.sampled = true,
            5 => g.mix[0] = 1,
            else => g.runnable = 3,
        }
        const round = policy.snapshot(g, 2);
        try t.expectEqual(@as(?u8, 0), round.head_cap);
        try t.expectEqual(@as(u32, 0), round.limit(15, 15));
        try t.expect(!round.probeAllowed(15));
    }
    const disabled = [_]p.Cell{.{ .geometry = geometry, .depth = 0 }};
    l.table.cells = &disabled;
    try t.expectEqual(@as(?u8, 0), ready(&l).snapshot(geometry, 2).head_cap);
}

test "shared MTP policy: final cap dominates raised grants and old held head prefixes" {
    var l: Loader = .{};
    const round = ready(&l).snapshot(geometry, 3);
    var grants = [_]u32{ 15, 15, 15, 15 };
    round.finish(&grants, &.{ 15, 2, 0, 15 }, 4, 64);
    try t.expectEqualSlices(u32, &.{ 4, 2, 0, 4 }, &grants);
    try t.expect(round.probeAllowed(15));
    try t.expect(!round.probeAllowed(0));
    var joined = geometry;
    joined.runnable = 5;
    joined.heads = 1;
    const fallback = ready(&l).snapshot(joined, 4);
    try t.expectEqual(@as(u32, 0), fallback.limit(15, 15));
    for (0..10000) |_| try t.expect(!fallback.probeAllowed(15));
    fallback.finish(&grants, &.{ 15, 15, 15, 15 }, 4, 64);
    try t.expectEqualSlices(u32, &.{ 0, 0, 0, 0 }, &grants);
    try t.expectEqual(@as(u32, 4), round.limit(15, 15));
}

test "shared MTP policy: pending re-probes cannot cross epochs or escape a smaller cap" {
    var l: Loader = .{};
    const round = ready(&l).snapshot(geometry, 7);
    try t.expectEqual(@as(?u32, 4), round.reprobeRows(7, 15, 15));
    try t.expectEqual(@as(?u32, 2), round.reprobeRows(7, 15, 2));
    try t.expectEqual(@as(?u32, null), round.reprobeRows(6, 15, 15));
    try t.expectEqual(@as(?u32, null), round.reprobeRows(7, 15, 0));
    try t.expectEqual(@as(?u32, null), round.reprobeRows(7, null, 15));
    var g = geometry;
    g.runnable = 5;
    try t.expectEqual(@as(?u32, null), ready(&l).snapshot(g, 7).reprobeRows(7, 15, 15));
}

test "shared MTP policy: global rows include plain, copied and forced rows before heads" {
    var l: Loader = .{};
    for ([_]u16{ 2, 4, 8, 9, 16, 128 }) |b| {
        var cell = cells[0];
        cell.geometry.runnable = b;
        cell.geometry.selected = b;
        cell.geometry.heads = b;
        cell.depth = 15;
        l.table.threshold = 128;
        l.table.cells = &.{cell};
        const round = ready(&l).snapshot(cell.geometry, b);
        const ceiling: u32 = @min(128, @as(u32, b) * 16);
        try t.expectEqual(ceiling, round.rowCeiling(128));
        var grants: [128]u32 = @splat(15);
        const limits: [128]u32 = @splat(15);
        round.finish(grants[0..b], limits[0..b], b, 128);
        var total: u32 = b;
        for (grants[0..b]) |d| total += d;
        try t.expectEqual(ceiling, total);
        @memset(&grants, 15);
        const fixed = @max(b, ceiling - 1);
        round.finish(grants[0..b], limits[0..b], fixed, 128);
        total = fixed;
        for (grants[0..b]) |d| total += d;
        try t.expectEqual(ceiling, total);
        try t.expectEqual(@as(u32, 32), round.rowCeiling(32));
    }
}
