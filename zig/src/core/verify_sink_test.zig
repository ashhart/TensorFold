//! Verify sink rows and TF_VERIFY_SINK_AUDIT on the host reference step: buckets 1/4/8/16 of mixed lanes, four pools.
const std = @import("std");
const vs = @import("verify_sink.zig");
const audit = @import("verify_sink_audit.zig");
const Engine = @import("verify_sink_ref.zig").Engine;
const t = std.testing;
const a = t.allocator;

pub const pools: vs.Pools = .{
    .{ .kind = .full_kv, .live = 6, .rows = 64, .width = 4, .page_rows = 8 },
    .{ .kind = .swa_kv, .live = 6, .rows = 24, .width = 4, .page_rows = 8, .window = 8 },
    .{ .kind = .recurrent, .live = 6, .rows = 1, .width = 8, .page_rows = 1 },
    .{ .kind = .drafter_kv, .live = 3, .rows = 64, .width = 2, .page_rows = 16 },
};

/// A round's streams: the rows each verifies and the rows its draft tree reserves (one and one: a plain stream).
pub const Shape = struct { bucket: u32, rows: []const u32, nodes: []const u32 };
pub const shapes = [_]Shape{
    .{ .bucket = 1, .rows = &.{1}, .nodes = &.{1} },
    .{ .bucket = 4, .rows = &.{ 1, 2 }, .nodes = &.{ 1, 2 } },
    .{ .bucket = 8, .rows = &.{ 1, 3, 2 }, .nodes = &.{ 1, 4, 2 } },
    .{ .bucket = 16, .rows = &.{ 1, 1, 4, 2, 1 }, .nodes = &.{ 1, 1, 6, 3, 2 } },
};
const drafter = @backingInt(vs.Kind.drafter_kv);

/// Leased slots for a shape's lanes: a drafted lane holds a drafter slot too; lane i starts at position 3 + 5i.
pub const Rig = struct {
    leases: [vs.kinds]vs.Leases,
    buf: [8]vs.Lane = undefined,
    n: usize = 0,
    bucket: u32,

    pub fn open(sh: Shape) !Rig {
        var r: Rig = .{ .leases = undefined, .bucket = sh.bucket };
        for (&r.leases, pools) |*l, p| l.* = try .init(a, p);
        errdefer r.close();
        for (sh.rows, sh.nodes) |rows, nodes| {
            var l: vs.Lane = .{ .slots = undefined, .pos = 3 + 5 * @as(u32, @intCast(r.n)), .rows = rows, .nodes = nodes };
            for (&l.slots, &r.leases, 0..) |*s, *x, k| s.* = if (k == drafter and nodes == 1) null else try x.take();
            r.buf[r.n] = l;
            r.n += 1;
        }
        return r;
    }
    pub fn close(r: *Rig) void {
        for (&r.leases) |*l| l.deinit(a);
    }
    pub fn lanes(r: *Rig) []vs.Lane {
        return r.buf[0..r.n];
    }
    /// One verify round: every lane commits its rows and moves on by them; `out` takes each row's logit stand-in.
    pub fn round(r: *Rig, e: *Engine, out: []f32) !void {
        var m = try vs.build(a, &e.pools, r.lanes(), r.bucket);
        defer m.deinit(a);
        var tokens: [64]u32 = undefined;
        for (m.owner, m.pos, 0..) |o, pos, i| tokens[i] = if (o) |li| 1 + (r.buf[li].slots[0].? * 31 + pos * 7) % 997 else 0;
        try e.step(r.lanes(), &m, tokens[0..m.bucket], out[0..m.bucket]);
        for (r.lanes()) |*l| l.pos += l.rows;
    }
};

/// Whether every live slot of every pool holds the same bytes in both engines (the sinks left out).
pub fn sameLive(x: *const Engine, y: *const Engine) bool {
    for (pools, x.mem, y.mem) |p, mx, my| {
        const n = (p.slotFloats() catch return false) * p.live;
        if (!std.mem.eql(u8, std.mem.sliceAsBytes(mx[0..n]), std.mem.sliceAsBytes(my[0..n]))) return false;
    }
    return true;
}

test "verify sink: every padded row of buckets 1/4/8/16 lands on its own pool's sink, every real row on its lane's slot" {
    for (shapes) |sh| {
        var r = try Rig.open(sh);
        defer r.close();
        var m = try vs.build(a, &pools, r.lanes(), sh.bucket);
        defer m.deinit(a);
        var found: vs.Finding = .{};
        try vs.check(&pools, r.lanes(), &m, &found);
        var pads: u32 = sh.bucket;
        for (sh.rows) |rows| pads -= rows;
        for (m.owner, 0..) |o, row| {
            if (o == null) pads -= 1;
            for (pools, m.to) |p, to| {
                const own = if (o) |li| r.lanes()[li].slots[@backingInt(p.kind)] else null;
                try t.expectEqual(own orelse p.sink(), to[row].slot);
                try t.expect(to[row].row < p.rows);
            }
        }
        try t.expectEqual(@as(u32, 0), pads);
    }
}

test "verify sink: audited clean steps change no live page outside their rows and equal unaudited and solo runs" {
    for (shapes) |sh| {
        var on = try Engine.init(a, pools, true);
        defer on.deinit(a);
        var off = try Engine.init(a, pools, false);
        defer off.deinit(a);
        var ron = try Rig.open(sh);
        defer ron.close();
        var roff = try Rig.open(sh);
        defer roff.close();
        const first = ron.buf;
        var outs: [2][4][16]f32 = @splat(@splat(@splat(0)));
        for (0..4) |i| {
            try ron.round(&on, &outs[0][i]);
            try roff.round(&off, &outs[1][i]);
        }
        try t.expect(sameLive(&on, &off));
        try t.expectEqualSlices(u8, std.mem.sliceAsBytes(&outs[0]), std.mem.sliceAsBytes(&outs[1]));
        var at: usize = 0;
        for (first[0..ron.n]) |lane| {
            var solo = try Engine.init(a, pools, true);
            defer solo.deinit(a);
            var one: Rig = .{ .leases = ron.leases, .bucket = lane.nodes, .n = 1 };
            one.buf[0] = lane;
            var got: [16]f32 = undefined;
            for (0..4) |i| {
                try one.round(&solo, &got);
                try t.expectEqualSlices(f32, got[0..lane.rows], outs[0][i][at..][0..lane.rows]);
            }
            for (pools, solo.mem, on.mem, lane.slots) |p, ms, mo, slot| if (slot) |s| {
                const n = try p.slotFloats();
                try t.expectEqualSlices(u8, std.mem.sliceAsBytes(ms[s * n ..][0..n]), std.mem.sliceAsBytes(mo[s * n ..][0..n]));
            };
            at += lane.nodes;
        }
    }
}

test "verify sink: TF_VERIFY_SINK_AUDIT is strict and off by default, and an unaudited step fills no canary" {
    try t.expect(!try audit.enabled(null));
    try t.expect(!try audit.enabled("0"));
    try t.expect(try audit.enabled("1"));
    for ([_][]const u8{ "", " ", "2", "01", " 1", "1 ", "true", "on", "yes", "off" }) |raw| {
        try t.expectError(error.InvalidEnvironment, audit.enabled(raw));
    }
    var off = try Engine.init(a, pools, false);
    defer off.deinit(a);
    try t.expect(off.audit == null);
    var r = try Rig.open(shapes[3]);
    defer r.close();
    var out: [16]f32 = undefined;
    for (0..3) |_| try r.round(&off, &out);
    for (off.mem) |m| for (m) |v| try t.expect(!std.math.isNan(v));
}

test "verify sink: leases never hand out a pool's sink and refuse it back" {
    for (pools) |p| {
        var l = try vs.Leases.init(a, p);
        defer l.deinit(a);
        for (0..p.live) |i| try t.expectEqual(@as(u32, @intCast(i)), try l.take());
        try t.expectError(error.VerifySinkPoolFull, l.take());
        try t.expectError(error.VerifySinkSlotOutOfPool, l.give(p.sink()));
        try l.give(1);
        try t.expectError(error.VerifySinkSlotOutOfPool, l.give(1));
        try t.expectEqual(@as(u32, 1), try l.take());
    }
}

test "verify sink: a map that sends padding live, a real row elsewhere, or two lanes to one slot is refused by name" {
    var r = try Rig.open(shapes[3]);
    defer r.close();
    const Plant = struct { k: vs.Kind, row: u32, to: vs.Target, err: vs.Error };
    const full = pools[0];
    for ([_]Plant{
        .{ .k = .full_kv, .row = 15, .to = .{ .slot = 0, .row = 0 }, .err = error.VerifySinkPaddingNotSink },
        .{ .k = .recurrent, .row = 14, .to = .{ .slot = 2, .row = 0 }, .err = error.VerifySinkPaddingNotSink },
        .{ .k = .swa_kv, .row = 0, .to = .{ .slot = 1, .row = 3 }, .err = error.VerifySinkCrossLane },
        .{ .k = .full_kv, .row = 1, .to = .{ .slot = full.sink(), .row = 8 }, .err = error.VerifySinkRealOnSink },
        .{ .k = .drafter_kv, .row = 2, .to = .{ .slot = 4, .row = 0 }, .err = error.VerifySinkSlotOutOfPool },
    }) |plant| {
        var m = try vs.build(a, &pools, r.lanes(), 16);
        defer m.deinit(a);
        m.to[@backingInt(plant.k)][plant.row] = plant.to;
        var found: vs.Finding = .{};
        try t.expectError(plant.err, vs.check(&pools, r.lanes(), &m, &found));
        try t.expectEqual(plant.k, found.pool);
        try t.expectEqual(plant.to.slot, found.slot);
        const why = try found.describe(a, plant.err);
        defer a.free(why);
        try t.expect(std.mem.indexOf(u8, why, @tagName(plant.k)) != null);
    }
    var m = try vs.build(a, &pools, r.lanes(), 16);
    defer m.deinit(a);
    var found: vs.Finding = .{};
    r.buf[1].slots[1] = r.buf[0].slots[1];
    try t.expectError(error.VerifySinkSharedSlot, vs.check(&pools, r.lanes(), &m, &found));
    try t.expectEqual(vs.Finding{ .pool = .swa_kv, .slot = 0 }, found);
    try t.expectError(error.VerifySinkRoundTooWide, vs.build(a, &pools, r.lanes(), 8));
    r.buf[2].rows = 7;
    try t.expectError(error.VerifySinkBadLane, vs.build(a, &pools, r.lanes(), 16));
    r.buf[2] = .{ .slots = r.buf[2].slots, .pos = 3, .rows = 4, .nodes = 17 };
    try t.expectError(error.VerifySinkRowPastSlot, vs.build(a, &pools, r.lanes(), 32));
}

test {
    _ = .{ @import("verify_sink_faults_test.zig"), @import("verify_sink_startup_test.zig"), @import("verify_sink_checked_test.zig") };
}
