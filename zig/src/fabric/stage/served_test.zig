//! A server's rank 0 over the fake engine: refusals before any load, rounds by cache, a lost ring, the keep-alive.
const std = @import("std");
const served = @import("served.zig");
const dt = @import("driver_test.zig");
const boot = @import("boot.zig");
const t = std.testing;
const Fake = dt.Fake;
const D = dt.D;
const Sv = served.Served(Fake);

/// A start's two steps, counted: the stage's weights loaded, the ring joined.
const Steps = struct {
    loads: u32 = 0,
    joins: u32 = 0,
    pub fn load(s: *Steps) !void {
        s.loads += 1;
    }
    pub fn join(s: *Steps) !void {
        s.joins += 1;
    }
};

test "stage served: each refusal fires by name before any weight is loaded or plan queued, and has its words" {
    const cases = [_]struct { ask: served.Ask, err: anyerror }{
        .{ .ask = .{ .prompt_cache = true }, .err = error.StagePromptCache },
        .{ .ask = .{ .kv_pages = true }, .err = error.StageKvPages },
        .{ .ask = .{ .drafter = true }, .err = error.StageDrafter },
        .{ .ask = .{ .vision = true }, .err = error.StageVision },
        .{ .ask = .{ .readout = true }, .err = error.StageReadout },
        .{ .ask = .{ .learning = true }, .err = error.StageLearning },
        .{ .ask = .{ .prompt_int8 = true }, .err = error.StagePromptInt8 },
        .{ .ask = .{ .rope_yarn = true }, .err = error.StageRopeYarn },
        .{ .ask = .{ .loop_adapter = true }, .err = error.StageLoopAdapter },
    };
    for (cases) |c| {
        var steps: Steps = .{};
        try t.expectError(c.err, served.start(c.ask, &steps));
        try t.expectEqual(@as(u32, 0), steps.loads);
        try t.expectEqual(@as(u32, 0), steps.joins);
        try t.expect(served.explain(c.err) != null);
    }
    var steps: Steps = .{};
    try served.start(.{ .lanes = 8 }, &steps);
    try t.expectEqual(@as(u32, 1), steps.loads);
    try t.expectEqual(@as(u32, 1), steps.joins);
    try t.expect(served.explain(error.StageLost) != null);
}

fn idsOf(seed: u32, out: []u32) []u32 {
    for (out, 0..) |*x, i| x.* = 1000 + (seed *% 131 +% 37 * @as(u32, @intCast(i))) % 50000;
    return out;
}

/// Rank 0's caller keeps `n` rows of `c`'s window, then tells the ring.
fn keep(e: *Fake.Engine, sv: *Sv, c: *Fake.Cache, n: u32) !void {
    try Fake.rollback(e, c, n);
    try sv.kept(c, n);
}

/// Two streams opened by cache, prompts, windows kept on rank 0, one closed between rounds, the other last.
fn servedBody(gpa: std.mem.Allocator, lead: *D.Lead, e: *Fake.Engine) ![]u32 {
    var sv: Sv = .{ .lead = lead, .io = t.io };
    var ids: [dt.most_rows]u32 = undefined;
    const a = try sv.open();
    const b = try sv.open();
    try sv.round(&.{a}, &.{10}, idsOf(1, ids[0..10]), .prompt);
    try sv.round(&.{b}, &.{5}, idsOf(2, ids[0..5]), .prompt);
    const before = lead.round;
    try t.expectError(error.UnorderedStreams, sv.round(&.{ b, a }, &.{ 1, 3 }, idsOf(3, ids[0..4]), .window));
    try t.expectEqual(before, lead.round); // refused before any plan left
    for (0..4) |j| {
        try sv.round(&.{ a, b }, &.{ 3, 1 }, idsOf(@intCast(4 + j), ids[0..4]), .window);
        try keep(e, &sv, a, @intCast(1 + j % 3));
        try keep(e, &sv, b, 1);
    }
    sv.close(b);
    try t.expectError(error.UnknownStream, sv.kept(b, 1));
    try sv.round(&.{a}, &.{1}, idsOf(9, ids[0..1]), .window);
    try keep(e, &sv, a, 1);
    const c = try sv.open(); // b's queued close rides this plan; c takes the slot b leaves
    try sv.round(&.{ a, c }, &.{ 1, 4 }, idsOf(10, ids[0..5]), .window);
    try keep(e, &sv, a, 1);
    try keep(e, &sv, c, 2);
    sv.close(a);
    sv.close(c);
    try lead.beat();
    return e.out.toOwnedSlice(gpa);
}

fn ringOf(gpa: std.mem.Allocator, c: dt.Case) !dt.Result {
    var res: [dt.most]dt.Result = @splat(.{});
    try dt.ringRun(gpa, c, &res);
    for (res[1..c.layout.len]) |x| try t.expectEqual(@as(?anyerror, null), x.err);
    return res[0];
}

test "stage served: rounds by cache, keeps on rank 0 and queued closes give one engine's bytes on 2 and 3 stages" {
    const gpa = t.allocator;
    var e: Fake.Engine = .{ .gpa = gpa, .first = 0, .end = dt.layers };
    defer e.out.deinit(gpa);
    var lead = try D.Lead.init(gpa, &e, null, dt.parallel, dt.context, 1);
    defer lead.deinit(gpa);
    const ref = try servedBody(gpa, &lead, &e);
    defer gpa.free(ref);
    for ([_][]const boot.Range{ &dt.two, &dt.three }) |layout| {
        const got = try ringOf(gpa, .{ .layout = layout, .body = servedBody, .width = dt.parallel });
        defer gpa.free(got.out);
        try t.expectEqual(@as(?anyerror, null), got.err);
        try t.expectEqualSlices(u32, ref, got.out);
    }
    const bad = try ringOf(gpa, .{ .layout = &dt.two, .body = servedBody, .width = dt.parallel, .plants = .{ .none, .no_restore, .none } });
    defer gpa.free(bad.out);
    try t.expect(!std.mem.eql(u32, ref, bad.out));
}

/// Rounds until the follower dies: that call and every later one fail StageLost, and the ring reads unhealthy.
fn lostBody(gpa: std.mem.Allocator, lead: *D.Lead, e: *Fake.Engine) ![]u32 {
    var sv: Sv = .{ .lead = lead, .io = t.io };
    var ids: [dt.most_rows]u32 = undefined;
    const a = try sv.open();
    try t.expect(sv.healthy());
    try sv.round(&.{a}, &.{3}, idsOf(1, ids[0..3]), .prompt);
    const first: anyerror = for (0..20) |j| {
        sv.round(&.{a}, &.{1}, idsOf(@intCast(j), ids[0..1]), .window) catch |err| break err;
        try keep(e, &sv, a, 1);
    } else return error.RingNeverFailed;
    try t.expectEqual(error.StageLost, first);
    try t.expect(lead.lost != null and lead.lost.? != error.StageLost); // the ring's own error, kept on the lead
    try t.expect(!sv.healthy());
    try t.expectError(error.StageLost, sv.open());
    try t.expectError(error.StageLost, sv.round(&.{a}, &.{1}, ids[0..1], .window));
    sv.close(a); // logged, never fatal
    return e.out.toOwnedSlice(gpa);
}

test "stage served: a follower lost mid-round fails the call StageLost, every later one too, and reads unhealthy" {
    const gpa = t.allocator;
    for ([_][]const boot.Range{ &dt.two, &dt.three }) |layout| {
        var res: [dt.most]dt.Result = @splat(.{});
        try dt.ringRun(gpa, .{ .layout = layout, .body = lostBody, .width = dt.parallel, .plants = .{ .none, .dies, .none } }, &res);
        defer gpa.free(res[0].out);
        try t.expectEqual(@as(?anyerror, null), res[0].err);
        try t.expectEqual(@as(?anyerror, error.PlantedDeath), res[1].err);
    }
}

/// An idle ring: the keep-alive thread sends beats; a follower's wait never runs out.
fn idleBody(gpa: std.mem.Allocator, lead: *D.Lead, e: *Fake.Engine) ![]u32 {
    var sv: Sv = .{ .lead = lead, .io = t.io, .poll_ns = std.time.ns_per_ms };
    lead.beats.interval_ns = 10 * std.time.ns_per_ms;
    const before = lead.round;
    try sv.start();
    std.Io.sleep(t.io, .fromMilliseconds(150), .awake) catch {};
    sv.stop();
    try t.expect(lead.round >= before + 3);
    try t.expect(sv.healthy());
    return e.out.toOwnedSlice(gpa);
}

test "stage served: the keep-alive thread beats an idle ring until stopped" {
    const got = try ringOf(t.allocator, .{ .layout = &dt.two, .body = idleBody, .width = dt.parallel });
    defer t.allocator.free(got.out);
    try t.expectEqual(@as(?anyerror, null), got.err);
}

/// `served.join`'s steps over a counted fake link: what a follower's serve or rank 0's lead returns.
const Joins = struct {
    stops: u32 = 0,
    closes: u32 = 0,
    leader: bool = false,
    fail: ?anyerror = null,
    const Link = struct {
        n: *Joins,
        pub fn stop(l: *Link) void {
            l.n.stops += 1;
        }
        pub fn close(l: *Link) void {
            l.n.closes += 1;
        }
    };
    const R = struct { link: Link };
    pub fn open(j: *Joins) !Link {
        return .{ .n = j };
    }
    pub fn boot(_: *Joins, _: *Link) !u64 {
        return 7;
    }
    pub fn leads(j: *Joins) bool {
        return j.leader;
    }
    pub fn serve(j: *Joins, _: *Link, next: u64) !void {
        try t.expectEqual(@as(u64, 7), next);
        if (j.fail) |err| return err;
    }
    pub fn lead(j: *Joins, _: *R, _: u64) !void {
        if (j.fail) |err| return err;
    }
};

test "stage served: a follower's or rank 0's ring is stopped, closed and freed once, ended or failed" {
    for ([_]bool{ false, true }) |leader| {
        for ([_]?anyerror{ null, error.StageLost }) |fail| {
            var j: Joins = .{ .leader = leader, .fail = fail };
            const got = served.join(Joins.R, t.allocator, &j);
            if (fail) |err| {
                try t.expectError(err, got);
            } else if (leader) {
                const r = (try got).?;
                r.link.stop();
                r.link.close();
                t.allocator.destroy(r);
            } else {
                try t.expectEqual(@as(?*Joins.R, null), try got);
            }
            try t.expectEqual(@as(u32, 1), j.stops);
            try t.expectEqual(@as(u32, 1), j.closes);
        }
    }
}
