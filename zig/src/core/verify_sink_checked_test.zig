//! Checked pool geometry and arithmetic, strict map ownership and the non-finite committed-row scan, without devices.
const std = @import("std");
const vs = @import("verify_sink.zig");
const audit = @import("verify_sink_audit.zig");
const Engine = @import("verify_sink_ref.zig").Engine;
const base = @import("verify_sink_test.zig");
const t = std.testing;
const a = t.allocator;
const max32 = std.math.maxInt(u32);

const Bad = struct { what: []const u8, k: usize, pool: vs.Pool, err: vs.Error };

const bad = [_]Bad{
    .{ .what = "no live slot", .k = 0, .pool = .{ .kind = .full_kv, .live = 0, .rows = 64, .width = 4, .page_rows = 8 }, .err = error.VerifySinkBadGeometry },
    .{ .what = "no rows", .k = 0, .pool = .{ .kind = .full_kv, .live = 6, .rows = 0, .width = 4, .page_rows = 8 }, .err = error.VerifySinkBadGeometry },
    .{ .what = "zero width", .k = 3, .pool = .{ .kind = .drafter_kv, .live = 3, .rows = 64, .width = 0, .page_rows = 16 }, .err = error.VerifySinkBadGeometry },
    .{ .what = "zero page rows", .k = 1, .pool = .{ .kind = .swa_kv, .live = 6, .rows = 24, .width = 4, .page_rows = 0, .window = 8 }, .err = error.VerifySinkBadGeometry },
    .{ .what = "two-row state", .k = 2, .pool = .{ .kind = .recurrent, .live = 6, .rows = 2, .width = 8, .page_rows = 1 }, .err = error.VerifySinkBadGeometry },
    .{ .what = "windowed state", .k = 2, .pool = .{ .kind = .recurrent, .live = 6, .rows = 1, .width = 8, .page_rows = 1, .window = 1 }, .err = error.VerifySinkBadGeometry },
    .{ .what = "window fills the ring", .k = 1, .pool = .{ .kind = .swa_kv, .live = 6, .rows = 24, .width = 4, .page_rows = 8, .window = 24 }, .err = error.VerifySinkBadGeometry },
    .{ .what = "windowed full KV", .k = 0, .pool = .{ .kind = .full_kv, .live = 6, .rows = 64, .width = 4, .page_rows = 8, .window = 4 }, .err = error.VerifySinkBadGeometry },
    .{ .what = "pool at another kind's index", .k = 0, .pool = .{ .kind = .swa_kv, .live = 6, .rows = 24, .width = 4, .page_rows = 8, .window = 8 }, .err = error.VerifySinkPoolOrder },
    .{ .what = "sink slot past u32", .k = 0, .pool = .{ .kind = .full_kv, .live = max32, .rows = 1, .width = 1, .page_rows = 1 }, .err = error.VerifySinkOverflow },
    .{ .what = "floats past usize", .k = 3, .pool = .{ .kind = .drafter_kv, .live = max32 - 1, .rows = max32, .width = max32, .page_rows = 1 }, .err = error.VerifySinkOverflow },
};

test "verify sink checked: invalid geometry and pool order are refused by name before anything is allocated" {
    const none = t.failing_allocator;
    for (bad) |b| {
        var pools = base.pools;
        pools[b.k] = b.pool;
        errdefer std.debug.print("{s}\n", .{b.what});
        try t.expectError(b.err, vs.validate(&pools));
        if (b.err != error.VerifySinkPoolOrder) {
            try t.expectError(b.err, b.pool.validate());
            try t.expectError(b.err, vs.Leases.init(none, b.pool));
        }
        try t.expectError(b.err, Engine.init(none, pools, true));
        try t.expectError(b.err, audit.Audit.init(none, &pools));
        try t.expectError(b.err, vs.build(none, &pools, &.{}, 4));
        var found: vs.Finding = .{};
        const empty: vs.Map = .{ .bucket = 0, .owner = &.{}, .pos = &.{}, .to = @splat(&.{}) };
        try t.expectError(b.err, vs.check(&pools, &.{}, &empty, &found));
    }
    try vs.validate(&base.pools);
}

test "verify sink checked: extents, ceiling pages and row slices hold at their boundaries" {
    try t.expectError(error.VerifySinkOverflow, vs.sum(u32, max32, 1));
    try t.expectEqual(@as(u32, max32), try vs.sum(u32, max32 - 1, 1));
    try t.expectError(error.VerifySinkOverflow, vs.product(usize, std.math.maxInt(usize), 2));
    const p: vs.Pool = .{ .kind = .swa_kv, .live = 2, .rows = 25, .width = 3, .page_rows = 8, .window = 8 };
    try t.expectEqual(@as(u32, 4), try p.pages());
    try t.expectEqual(@as(u32, 3), try (vs.Pool{ .kind = .swa_kv, .live = 2, .rows = 24, .width = 3, .page_rows = 8 }).pages());
    try t.expectEqual(@as(u32, 1), try (vs.Pool{ .kind = .full_kv, .live = 1, .rows = 5, .width = 1, .page_rows = 64 }).pages());
    try t.expectEqual(@as(u32, 3), try p.slots());
    try t.expectEqual(@as(usize, 225), try p.floats());
    try t.expectEqual(@as(usize, 8), try p.digests());
    try t.expectEqual(@as(usize, 50), try p.liveRows());
    var mem: [225]f32 = undefined;
    const last = try p.at(&mem, p.sink(), 24);
    try t.expectEqual(@as(usize, 3), last.len);
    try t.expectEqual(@intFromPtr(&mem[222]), @intFromPtr(last.ptr));
    try t.expectError(error.VerifySinkSlotOutOfPool, p.at(&mem, p.sink() + 1, 0));
    try t.expectError(error.VerifySinkSlotOutOfPool, p.at(&mem, 0, 25));
    try t.expectError(error.VerifySinkBufferSize, p.at(mem[0..224], p.sink(), 24));
    try t.expectEqual(@as(usize, 74), try p.index(p.sink(), 24));
    const wide: vs.Pool = .{ .kind = .full_kv, .live = max32 - 1, .rows = max32, .width = 1, .page_rows = max32 };
    try t.expectEqual(@as(usize, max32) * max32 - 1, try wide.index(wide.sink(), max32 - 1));
}

test "verify sink checked: lane positions, reservations and windows past u32 are refused, not wrapped" {
    var r = try base.Rig.open(base.shapes[1]);
    defer r.close();
    const lanes = r.lanes();
    const keep = lanes[1];
    lanes[1].pos = max32 - 1;
    try t.expectError(error.VerifySinkOverflow, vs.build(a, &base.pools, lanes, 4));
    lanes[1] = keep;
    lanes[1].nodes = max32;
    try t.expectError(error.VerifySinkOverflow, vs.build(a, &base.pools, lanes, 4));
    lanes[1] = keep;
    var m = try vs.build(a, &base.pools, lanes, 4);
    defer m.deinit(a);
    var found: vs.Finding = .{};
    try vs.check(&base.pools, lanes, &m, &found);
    lanes[1].pos = max32 - 1;
    try t.expectError(error.VerifySinkOverflow, vs.check(&base.pools, lanes, &m, &found));
}

/// A bucket-16 map of the five-lane shape, edited by `plant`, then checked by name.
fn refused(plant: *const fn (*vs.Map, []vs.Lane) void, want: vs.Error) !vs.Finding {
    var r = try base.Rig.open(base.shapes[3]);
    defer r.close();
    var m = try vs.build(a, &base.pools, r.lanes(), 16);
    const whole = m;
    defer {
        m = whole;
        m.deinit(a);
    }
    plant(&m, r.lanes());
    var found: vs.Finding = .{};
    try t.expectError(want, vs.check(&base.pools, r.lanes(), &m, &found));
    return found;
}

fn sameSlotNextRow(m: *vs.Map, _: []vs.Lane) void {
    m.to[0][0].row += 1;
}
fn ringRowOff(m: *vs.Map, _: []vs.Lane) void {
    m.to[1][3].row = (m.to[1][3].row + 1) % base.pools[1].rows;
}
fn ownerOutOfRange(m: *vs.Map, _: []vs.Lane) void {
    m.owner[2] = 99;
}
fn ownerOtherLane(m: *vs.Map, _: []vs.Lane) void {
    m.owner[2] = 0;
}
fn draftRowOwned(m: *vs.Map, _: []vs.Lane) void {
    m.owner[6] = 2;
}
fn paddingOwned(m: *vs.Map, _: []vs.Lane) void {
    m.owner[15] = 4;
}
fn realRowUnowned(m: *vs.Map, _: []vs.Lane) void {
    m.owner[0] = null;
}
fn positionShifted(m: *vs.Map, _: []vs.Lane) void {
    m.pos[3] += 1;
}
fn shortOwners(m: *vs.Map, _: []vs.Lane) void {
    m.owner = m.owner[0..15];
}
fn shortTargets(m: *vs.Map, _: []vs.Lane) void {
    m.to[2] = m.to[2][0..3];
}
fn widerLanes(_: *vs.Map, lanes: []vs.Lane) void {
    lanes[4].nodes = 9;
}

test "verify sink checked: a map is refused unless every owner, position and target is the lane reservation's own" {
    const Case = struct { plant: *const fn (*vs.Map, []vs.Lane) void, err: vs.Error, row: ?u32 = null, pool: ?vs.Kind = null };
    for ([_]Case{
        .{ .plant = sameSlotNextRow, .err = error.VerifySinkWrongRow, .row = 0, .pool = .full_kv },
        .{ .plant = ringRowOff, .err = error.VerifySinkWrongRow, .row = 3, .pool = .swa_kv },
        .{ .plant = ownerOutOfRange, .err = error.VerifySinkWrongOwner, .row = 2 },
        .{ .plant = ownerOtherLane, .err = error.VerifySinkWrongOwner, .row = 2 },
        .{ .plant = draftRowOwned, .err = error.VerifySinkWrongOwner, .row = 6 },
        .{ .plant = paddingOwned, .err = error.VerifySinkWrongOwner, .row = 15 },
        .{ .plant = realRowUnowned, .err = error.VerifySinkWrongOwner, .row = 0 },
        .{ .plant = positionShifted, .err = error.VerifySinkWrongPosition, .row = 3 },
        .{ .plant = shortOwners, .err = error.VerifySinkMapShape },
        .{ .plant = shortTargets, .err = error.VerifySinkMapShape },
        .{ .plant = widerLanes, .err = error.VerifySinkRoundTooWide },
    }) |c| {
        const found = try refused(c.plant, c.err);
        if (c.row) |row| try t.expectEqual(row, found.row);
        if (c.pool) |k| try t.expectEqual(k, found.pool);
    }
}

test "verify sink checked: an audited step refuses a same-slot wrong-row target before any fill, hash or write" {
    var e = try Engine.init(a, base.pools, true);
    defer e.deinit(a);
    var r = try base.Rig.open(base.shapes[2]);
    defer r.close();
    var out: [16]f32 = undefined;
    try r.round(&e, &out);
    var before: [vs.kinds][]f32 = undefined;
    for (&before, e.mem) |*b, m| b.* = try a.dupe(f32, m);
    defer for (before) |b| a.free(b);
    var m = try vs.build(a, &e.pools, r.lanes(), 8);
    defer m.deinit(a);
    m.to[0][1].row += 2;
    var tokens: [8]u32 = @splat(1);
    try t.expectError(error.VerifySinkWrongRow, e.step(r.lanes(), &m, &tokens, &out));
    try t.expectEqual(vs.Finding{ .pool = .full_kv, .slot = m.to[0][1].slot, .row = 1 }, e.audit.?.found);
    for (before, e.mem) |b, now| try t.expectEqualSlices(u8, std.mem.sliceAsBytes(b), std.mem.sliceAsBytes(now));
    try t.expectError(error.VerifySinkNotArmed, e.audit.?.after(&e.pools, &e.mem));
}

/// An audit armed on a clean bucket-8 map whose committed rows are then written with finite values, as a step would.
const Armed = struct {
    e: Engine,
    r: base.Rig,
    m: vs.Map,

    fn init(x: *Armed) !void {
        x.e = try Engine.init(a, base.pools, true);
        errdefer x.e.deinit(a);
        x.r = try base.Rig.open(base.shapes[2]);
        errdefer x.r.close();
        x.m = try vs.build(a, &x.e.pools, x.r.lanes(), 8);
        errdefer x.m.deinit(a);
        try x.e.audit.?.before(&x.e.pools, &x.e.mem, x.r.lanes(), &x.m);
        for (x.e.pools, x.e.mem, 0..) |p, buf, k| for (x.m.owner, x.m.to[k]) |o, tg| if (o != null and tg.slot != p.sink()) {
            @memset(try p.at(buf, tg.slot, tg.row), 0.5);
        };
    }
    fn deinit(x: *Armed) void {
        x.m.deinit(a);
        x.r.close();
        x.e.deinit(a);
    }
    /// Committed row `n` (in map order) of pool `k`: its slot and row.
    fn committed(x: *const Armed, k: usize, n: usize) vs.Target {
        var seen: usize = 0;
        for (x.m.owner, x.m.to[k]) |o, tg| if (o != null and tg.slot != x.e.pools[k].sink()) {
            if (seen == n) return tg;
            seen += 1;
        };
        unreachable;
    }
};

test "verify sink checked: +Inf, -Inf and NaN in a committed row fail closed, naming pool, slot and row" {
    const inf = std.math.inf(f32);
    const Case = struct { k: usize, n: usize, at: usize, v: f32, err: ?vs.Error, blank_rest: bool = false };
    for ([_]Case{
        .{ .k = 0, .n = 1, .at = 2, .v = inf, .err = error.VerifySinkNonFinite },
        .{ .k = 0, .n = 0, .at = 0, .v = -inf, .err = error.VerifySinkNonFinite },
        .{ .k = 1, .n = 2, .at = 3, .v = inf, .err = error.VerifySinkNonFinite },
        .{ .k = 2, .n = 1, .at = 7, .v = -inf, .err = error.VerifySinkNonFinite },
        .{ .k = 3, .n = 0, .at = 1, .v = inf, .err = error.VerifySinkNonFinite },
        .{ .k = 0, .n = 1, .at = 1, .v = std.math.nan(f32), .err = error.VerifySinkCanaryRead },
        .{ .k = 1, .n = 0, .at = 0, .v = inf, .err = error.VerifySinkCanaryRead, .blank_rest = true },
        .{ .k = 0, .n = 2, .at = 0, .v = std.math.floatMax(f32), .err = null },
        .{ .k = 3, .n = 0, .at = 0, .v = -std.math.floatMax(f32), .err = null },
        .{ .k = 1, .n = 1, .at = 0, .v = std.math.floatMin(f32), .err = null },
    }) |c| {
        var x: Armed = undefined;
        try x.init();
        defer x.deinit();
        const p = x.e.pools[c.k];
        const tg = x.committed(c.k, c.n);
        const row = try p.at(x.e.mem[c.k], tg.slot, tg.row);
        if (c.blank_rest) @memset(row, @bitCast(audit.blank));
        row[c.at] = c.v;
        const got = x.e.audit.?.after(&x.e.pools, &x.e.mem);
        if (c.err) |want| {
            try t.expectError(want, got);
            try t.expectEqual(vs.Finding{ .pool = p.kind, .slot = tg.slot, .row = tg.row }, x.e.audit.?.found);
            const why = try x.e.audit.?.found.describe(a, want);
            defer a.free(why);
            var buf: [64]u8 = undefined;
            try t.expect(std.mem.indexOf(u8, why, try std.fmt.bufPrint(&buf, "pool {s} slot {d} row {d}", .{ @tagName(p.kind), tg.slot, tg.row })) != null);
        } else try got;
    }
}

test "verify sink checked: an all-blank committed row is unwritten, and a map edited after arming changes no mask" {
    {
        var x: Armed = undefined;
        try x.init();
        defer x.deinit();
        const tg = x.committed(0, 0);
        @memset(try x.e.pools[0].at(x.e.mem[0], tg.slot, tg.row), @bitCast(audit.blank));
        try t.expectError(error.VerifySinkRowUnwritten, x.e.audit.?.after(&x.e.pools, &x.e.mem));
    }
    var x: Armed = undefined;
    try x.init();
    defer x.deinit();
    const tg = x.committed(0, 0);
    x.m.to[0][0].row = tg.row + 9;
    @memset(try x.e.pools[0].at(x.e.mem[0], tg.slot, tg.row + 9), 2.0);
    try t.expectError(error.VerifySinkLiveMutated, x.e.audit.?.after(&x.e.pools, &x.e.mem));
    try t.expectEqual(vs.Finding{ .pool = .full_kv, .slot = tg.slot, .row = 8 }, x.e.audit.?.found);
}

test "verify sink checked: buffers of the wrong length are refused before any sink is filled" {
    var e = try Engine.init(a, base.pools, true);
    defer e.deinit(a);
    var r = try base.Rig.open(base.shapes[1]);
    defer r.close();
    var m = try vs.build(a, &e.pools, r.lanes(), 4);
    defer m.deinit(a);
    const full = e.mem[2];
    e.mem[2] = full[0 .. full.len - 1];
    defer e.mem[2] = full;
    try t.expectError(error.VerifySinkBufferSize, e.audit.?.before(&e.pools, &e.mem, r.lanes(), &m));
    for (e.mem) |buf| for (buf) |v| try t.expect(!std.math.isNan(v));
}
