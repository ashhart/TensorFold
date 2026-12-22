//! Zero-grant shared streams: a profitable head returns after a re-probe, failures back off, the floor holds.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const lanes = @import("lanes.zig");
const win = lanes.windows;
const Cost = lanes.config.Cost;
const reprobe = @import("shared_reprobe.zig");

/// Drafting streams (two unless asked) under a legacy cap and a timed hold pass, no plain guard; a fixed clock.
const Setup = struct {
    costs: [16]Cost = undefined,
    holds: [1]lanes.depth.HoldCost = .{.{ .streams = 1, .depth = 3, .ms = 2 }},
    cfg: lanes.Config = undefined,
    target: lanes.fake.Fake = undefined,
    clock: lanes.fake.FixedClock = .{},
    e: lanes.Engine = undefined,
    streams: [8]lanes.Stream = undefined,
    n: usize = 0,

    fn init(s: *Setup, after: u64) !void {
        try s.initN(after, 2);
    }

    fn initN(s: *Setup, after: u64, count: usize) !void {
        // a row 9 + width ms, overhead 8 ms: plain 2 rows 19 ms; three drafts a stream pay above ~0.4 a depth
        for (&s.costs, 1..) |*c, w| c.* = .{ .width = @intCast(w), .ms = 9 + @as(f64, @floatFromInt(w)) };
        const m: lanes.Model = .{ .exact_width = 16, .drafts = 3, .mtp = true, .speculate = true, .speculate_early = false, .allocate_shared_drafts = true, .limit_shared_drafts = true, .mtp_step_ms = 0.5, .window_costs = &s.costs, .hidden_rows = true, .batch_rows = 16, .max_streams = 16, .plain_guard = false, .draft_prior = &.{0.8}, .hold_costs = &s.holds };
        s.cfg = try lanes.Config.init(a, m, 16, 15);
        s.cfg.timed = false;
        s.cfg.k.reprobe_after = after;
        s.target = .{ .gpa = a, .head_accepts = 0 };
        s.e = lanes.Engine.init(a, &s.cfg, s.target.backend(), s.clock.clock());
        for (s.streams[0..count]) |*x| {
            x.* = try lanes.Stream.init(a, .{ .id = "reprobe", .prompt = &.{ 1, 2, 3 }, .max_new = 100_000 });
            s.n += 1;
            try s.e.addStream(x);
        }
    }

    fn deinit(s: *Setup) void {
        for (s.streams[0..s.n]) |*x| x.deinit(a);
        s.e.deinit();
        s.cfg.deinit(a);
        s.target.deinit();
    }

    fn steps(s: *Setup, n: usize) !void {
        for (0..n) |_| try s.e.step();
    }

    fn accepted(s: *const Setup) u64 {
        var n: u64 = 0;
        for (s.streams[0..s.n]) |x| n += x.accepted;
        return n;
    }

    fn drafted(s: *const Setup) u64 {
        var n: u64 = 0;
        for (s.streams[0..s.n]) |x| n += x.drafted;
        return n;
    }

    fn requested(s: *const Setup) u64 {
        var n: u64 = 0;
        for (s.streams[0..s.n]) |x| n += x.depth.?.reprobe.requested;
        return n;
    }

    fn track(s: *const Setup, i: usize) reprobe.Track {
        return s.streams[i].depth.?.reprobe;
    }
};

/// A head that misses every draft until its grants fall to zero, then one that keeps every draft.
fn frozen(s: *Setup) !void {
    try s.steps(40);
    const before = s.accepted();
    const drafted = s.drafted();
    try s.steps(8);
    try t.expectEqual(drafted, s.drafted()); // no grant, so no verify: plain
    try t.expectEqual(before, s.accepted());
    s.target.head_accepts = 8;
}

test "shared re-probe: a profitable head returns after a zero-grant run" {
    var s: Setup = .{};
    defer s.deinit();
    try s.init(16);
    try frozen(&s);
    const p0 = s.streams[0].depth.?.p[0];
    const accepted = s.accepted();
    try s.steps(600);
    try t.expect(s.streams[0].depth.?.p[0] > p0 + 0.3);
    try t.expect(s.accepted() > accepted + 200); // drafting pays again: most rounds keep drafts
    for (0..2) |i| try t.expect(s.track(i).verified > 0 and s.track(i).held >= s.track(i).verified);
}

test "shared re-probe: planted, an engine whose spacing never elapses fails by name (the guard's control)" {
    var s: Setup = .{};
    defer s.deinit();
    try s.init(16);
    try frozen(&s);
    s.target.head_accepts = 0;
    const p0 = s.streams[1].depth.?.p[0];
    const asked = s.requested();
    // the plant: the last re-probe is always this round's, so no stream is re-probed again
    const stuck = struct {
        fn run(x: *Setup, n: usize) !void {
            for (0..n) |_| {
                x.e.reprobe_round = x.e.reprobe_clock + 1;
                try x.e.step();
            }
        }
    }.run;
    try t.expectError(error.SharedFeedbackLost, stuck(&s, 800));
    try t.expectEqual(p0, s.streams[1].depth.?.p[0]); // the prior stayed frozen up to the refusal
    try t.expectEqual(asked, s.requested());
}

test "shared re-probe: off (reprobe_after 0) asks none and refuses none" {
    var s: Setup = .{};
    defer s.deinit();
    try s.init(0);
    try frozen(&s);
    try s.steps(2000);
    try t.expectEqual(@as(u64, 0), s.requested());
}

/// A family row policy that verifies no draft of any window, as DSpark's joint pricing may for as long as it likes.
const ZeroTrim = struct {
    fn choose(_: *anyopaque, windows: []const lanes.trim.Window, _: bool, _: std.mem.Allocator, out: []lanes.trim.Choice) anyerror!void {
        for (windows, out) |_, *c| c.* = .{ .count = 0 };
    }
    fn commit(_: *anyopaque, _: lanes.trim.Commit) anyerror!void {}
    const vtable: lanes.trim.Trim.VTable = .{ .choose = choose, .commit = commit };
};

test "shared re-probe: a family row policy verifying zero drafts for thousands of shared rounds is left alone" {
    var s: Setup = .{};
    defer s.deinit();
    try s.init(16);
    try frozen(&s);
    s.target.head_accepts = 0;
    var owner: u8 = 0;
    s.e.trim = .{ .ptr = &owner, .vtable = &ZeroTrim.vtable };
    const asked = s.requested(); // re-probes the warm-up asked before the policy took the rows
    try s.steps(2000); // without the gate: SharedFeedbackLost after cap + cap * peers rounds
    try t.expectEqual(asked, s.requested());
}

test "shared re-probe: a concurrency drop mid-wait keeps the bound of the wider run" {
    var s: Setup = .{};
    defer s.deinit();
    try s.initN(16, 8);
    try frozen(&s);
    s.target.head_accepts = 0;
    try s.steps(1000);
    // keep the two longest-waiting streams; the other six end their replies next round
    var order: [8]usize = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
    std.mem.sort(usize, &order, &s, struct {
        fn longer(x: *Setup, i: usize, j: usize) bool {
            return x.track(i).idle > x.track(j).idle;
        }
    }.longer);
    try t.expect(s.track(order[0]).idle > 128 + 128 * 2); // over a two-stream bound: the drop would refuse it
    for (order[2..]) |i| s.streams[i].max_new = @intCast(s.streams[i].emitted().len + 1);
    try s.steps(600);
    try t.expect(s.track(order[0]).requested > 0);
}

test "shared re-probe: a model without drafts (most_drafts 0) is never re-probed" {
    var s: Setup = .{};
    defer s.deinit();
    try s.init(16);
    try frozen(&s);
    // a backend that reports its own capacity: the model's zero must still rule
    var vt = s.e.backend.vtable.*;
    vt.draft_capacity = struct {
        fn four(_: *anyopaque, _: *lanes.Stream) u32 {
            return 4;
        }
    }.four;
    s.e.backend.vtable = &vt;
    s.cfg.most_drafts = 0;
    const asked = s.requested();
    try s.steps(600);
    try t.expectEqual(asked, s.requested());
}

test "shared re-probe: repeated failure backs off, one stream at a time" {
    var s: Setup = .{};
    defer s.deinit();
    try s.init(16);
    try frozen(&s);
    s.target.head_accepts = 0;
    try s.steps(600);
    // the engine's spacing doubles to 128 with each failed re-probe, each stream's own wait too: a few in 600 rounds
    var total: u64 = 0;
    for (0..2) |i| {
        const tr = s.track(i);
        try t.expect(tr.requested >= 2 and tr.requested == tr.verified and tr.wait >= 64);
        total += tr.requested;
    }
    try t.expect(total <= 10);
    try t.expectEqual(@as(u64, 128), s.e.reprobe_spacing);
}

test "shared re-probe: eight streams plain for a long run re-probe a few times, one block each" {
    var s: Setup = .{};
    defer s.deinit();
    try s.initN(16, 8);
    try frozen(&s);
    s.target.head_accepts = 0;
    // the engine spacing (8, 16, 32, 64, 128 eligible rounds) bounds the blocks of a 196-round reply
    try s.steps(196);
    const n = s.requested();
    errdefer std.debug.print("shared re-probe: {d} re-probes in 196 rounds\n", .{n});
    try t.expect(n >= 3 and n <= 5);
    try s.steps(1000);
    try t.expect(s.requested() - n <= 1000 / 128 + 1);
}

test "shared re-probe: joins and leaves neither starve the oldest streams nor restart the engine's spacing" {
    var s: Setup = .{};
    defer s.deinit();
    try s.init(16);
    try frozen(&s);
    s.target.head_accepts = 0;
    var short: [30]lanes.Stream = undefined;
    var made: usize = 0;
    defer for (short[0..made]) |*x| x.deinit(a);
    for (0..600) |r| {
        if (r % 20 == 0 and made < short.len) {
            short[made] = try lanes.Stream.init(a, .{ .id = "join", .prompt = &.{ 1, 2, 3 }, .max_new = 25 });
            made += 1;
            try s.e.addStream(&short[made - 1]);
        }
        try s.e.step();
    }
    // a newcomer's run starts at zero: the longest-waiting stays ahead; its missed grants leave the spacing grown
    for (0..2) |i| try t.expect(s.track(i).requested >= 2);
    try t.expect(s.requested() <= 10);
    try t.expect(s.e.reprobe_spacing >= 64);
}

test "shared re-probe: alternating paying and unpaid phases return to drafting each time" {
    var s: Setup = .{};
    defer s.deinit();
    try s.init(16);
    try frozen(&s);
    // a re-probe moves the average one step (weight 0.15) and the spacing doubles until a grant: some hundred rounds
    for (0..3) |_| {
        s.target.head_accepts = 0;
        try s.steps(150);
        s.target.head_accepts = 8;
        const before = s.accepted();
        var least: u64 = s.e.reprobe_spacing;
        for (0..400) |_| {
            try s.e.step();
            least = @min(least, s.e.reprobe_spacing);
        }
        try t.expect(s.accepted() > before + 30); // re-probes found the paying head within the phase
        // the first stream's paid grants restarted the spacing (a still-frozen stream's re-probes may regrow it)
        try t.expect(least <= 16 and (s.track(0).wait == 0 or s.track(1).wait == 0)); // restart, then a re-probe
    }
}

test "shared re-probe: a priced grant that keeps fewer drafts than its price expected leaves the backoff grown" {
    var short: reprobe.Track = .{ .wait = 64 };
    for (0..8) |_| short.observed(1.5, 1, 8); // eight grants in a row, 8 drafts kept of 12 expected
    try t.expect(short.wait == 64 and !short.returned);
    var once: reprobe.Track = .{ .wait = 64 };
    once.observed(0.5, 2, 8); // one grant a kept re-probe bought pays alone, but is not yet a run
    try t.expect(once.wait == 64 and !once.returned);
    var paid: reprobe.Track = .{ .wait = 64 };
    for (0..8) |_| paid.observed(1.0, 1, 8);
    try t.expect(paid.wait == 0 and paid.returned);
    var probe: reprobe.Track = .{ .wait = 64, .probed = true };
    probe.observed(0.5, 3, 1); // a re-probe's own verify is never a priced grant
    try t.expect(probe.wait == 64 and !probe.probed and probe.streak == 0);
}

test "shared re-probe: a fresh proposal below the confidence floor refreshes evidence, never a verify" {
    var cfg = try lanes.Config.init(a, .{ .exact_width = 16, .drafts = 3, .mtp = true, .batch_rows = 16, .draft_confidence = 0.5 }, 16, 3);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer e.deinit();
    var streams: [2]lanes.Stream = undefined;
    var plans: [2]win.Plan = undefined;
    const ids = [_]u32{ 5, 6, 7 };
    for (&streams, &plans) |*x, *p| {
        x.* = try lanes.Stream.init(a, .{ .id = "floor", .prompt = &.{1}, .max_new = 64 });
        _ = try e.rule.rates(win.who(x));
        x.depth.?.reprobe = .{ .idle = 40, .rows = 2 };
        p.* = .{ .stream = x, .position = 1, .kind = .head, .tokens = &ids };
    }
    defer for (&streams) |*x| x.deinit(a);
    var counts = [_]u32{ 0, 0 };
    const over = [_]f64{0.7}; // the first draft clears the floor, the second does not
    e.rule.k = cfg.k;
    reprobe.keep(&e, &plans, &counts, &.{ &.{}, &over });
    try t.expectEqualSlices(u32, &.{ 0, 1 }, &counts); // below the floor: not verified; above it: its one draft
    for (streams, [_]u64{ 0, 1 }) |x, verified| {
        const tr = x.depth.?.reprobe;
        try t.expect(tr.idle == 0 and tr.rows == null and tr.held == 1 and tr.verified == verified);
    }
}
