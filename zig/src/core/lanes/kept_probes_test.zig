//! keep_probes for sampled streams: the drafts a probe asks, the rows it keeps, and the grant it leaves.
const std = @import("std");
const depth = @import("depth.zig");
const lanes = @import("lanes.zig");
const probes = @import("kept_probes.zig");
const win = @import("windows.zig");
const Plan = win.Plan;
const Stream = @import("stream.zig").Stream;
const Table = @import("table.zig").Table;

const gpa = std.testing.allocator;

fn noCopy(_: *anyopaque, _: *const depth.Who) bool {
    return false;
}

const empty: Table = .{};

fn keeping(guard: bool) depth.Rule {
    var rule: depth.Rule = .{
        .gpa = gpa,
        .prior = &.{0.8},
        .most_drafts = 9,
        .family_costs = &empty,
        .shared_costs = &empty,
        .mtp_step_ms = 0.5,
        .plain_guard = guard,
        .node_probabilities = true,
        .granted_depth = true,
        .batch_rows = 32,
    };
    rule.k.keep_probes = true;
    return rule;
}

test "only a guarded sampled stream with kept probes marks the draft when its wait ends" {
    for (0..8) |i| {
        var rule = keeping(i & 1 != 0);
        defer rule.deinit();
        rule.k.keep_probes = i & 2 != 0;
        var st: ?depth.State = null;
        defer if (st) |*s| s.deinit(gpa);
        const who: depth.Who = .{
            .state = &st,
            .draft_room = 9,
            .finished = false,
            .forced = false,
            .granted = 0,
            .sampled = i & 4 != 0,
        };
        const probe: depth.Probe = .{ .ptr = &rule, .copy = noCopy };
        for (1..9) |round| {
            const asks = try rule.headDepth(&who, null, probe);
            try std.testing.expectEqual(if (round == 8 or !rule.plain_guard) @as(i64, 2) else 0, asks);
            try std.testing.expectEqual(if (i == 7 and round == 8) @as(?i64, 2) else null, st.?.probe);
        }
    }
}

test "kept drafts fit beside forced rows and never displace a copy or a priced row" {
    var s: Stream = undefined;
    s.granted = 0;
    const head: Plan = .{ .stream = &s, .position = 0, .kind = .head, .held = 2, .probe_rows = 2 };
    var plans = [_]Plan{
        .{ .stream = &s, .position = 0, .kind = .forced, .tokens = &.{ 1, 2 } },
        head,
        head,
    };
    const counts = [_]u32{ 0, 0, 1 };
    var room: ?usize = null;
    try std.testing.expectEqual(2, probes.keep(&plans[1], 0, 2, &plans, &counts, 8, &room));
    try std.testing.expectEqual(1, probes.keep(&plans[2], 1, 2, &plans, &counts, 8, &room));
    try std.testing.expectEqual(null, plans[2].probe_rows);
    for (0..4) |i| {
        var plan = head;
        const price: u32 = if (i == 0) 2 else 0;
        if (i == 1) plan.context_copy = true;
        if (i == 2) plan.kind = .copy;
        if (i == 3) plan.held = 1;
        room = null;
        try std.testing.expectEqual(price, probes.keep(&plan, price, 2, &plans, &counts, 32, &room));
        try std.testing.expectEqual(null, plan.probe_rows);
    }
}

test "probes that land are kept for eight rounds, then the price decides; the doubled wait stands either way" {
    var rule = keeping(true);
    defer rule.deinit();
    var s: Stream = undefined;
    s.depth = null;
    defer if (s.depth) |*st| st.deinit(gpa);
    const who: depth.Who = .{ .state = &s.depth, .draft_room = 9, .finished = false, .forced = false, .granted = 0, .sampled = true };
    const probe: depth.Probe = .{ .ptr = &rule, .copy = noCopy };
    var p: Plan = .{ .stream = &s, .position = 0, .kind = .head, .held = 2, .probe_rows = 2 };
    var wait: u32 = 8;
    for ([_]u32{ 0, 1, 8, 0, 8, 8, 3 }) |lands| { // how many probes in a row land
        for (1..wait) |_| try std.testing.expectEqual(0, try rule.headDepth(&who, null, probe));
        for (0..lands + 1) |i| {
            try std.testing.expectEqual(2, try rule.headDepth(&who, null, probe));
            // these are verified whatever their price
            try std.testing.expectEqual(if (i < 8) @as(?i64, 2) else null, s.depth.?.probe);
            p.probe_rows = if (s.depth.?.probe != null) 2 else null;
            s.depth.?.probe = null;
            probes.landed(&p, if (i < lands) 1 + i % 2 else 0);
        }
        wait = @min(2 * wait, 64);
    }
    p.probe_rows = null; // a probe left unverified, or drafts no probe asked for
    probes.landed(&p, 2);
    try std.testing.expect(!s.depth.?.landed);
}

/// The plain rounds before each of a stream's next probes, all of which miss.
fn waits(rule: *depth.Rule, who: *const depth.Who, comptime n: usize) ![n]u64 {
    var out: [n]u64 = undefined;
    for (&out) |*wait| {
        wait.* = 1;
        while (try rule.headDepth(who, null, .{ .ptr = rule, .copy = noCopy }) == 0) wait.* += 1;
    }
    return out;
}

test "missed probes wait twice as long each time, to 64 rounds over the round's streams and never under 8" {
    for ([_]usize{ 1, 2, 3, 4, 8, 16 }, [_]u64{ 64, 32, 21, 16, 8, 8 }) |streams, most| {
        for (0..3) |i| {
            var rule = keeping(true);
            defer rule.deinit();
            rule.k.keep_probes = i != 1;
            var st: ?depth.State = null;
            defer if (st) |*s| s.deinit(gpa);
            const who: depth.Who = .{ .state = &st, .draft_room = 9, .finished = false, .forced = false, .granted = 0, .sampled = i != 2, .streams = streams };
            const capped = if (i == 0) most else 128; // a stream that keeps no probes waits as before
            for (try waits(&rule, &who, 6), [_]u64{ 8, 16, 32, 64, 128, 256 }) |wait, doubled| {
                try std.testing.expectEqual(@min(doubled, capped), wait);
            }
        }
    }
}

test "a stream alone in a long wait probes sooner once others share its rounds" {
    var rule = keeping(true);
    defer rule.deinit();
    var st: ?depth.State = null;
    defer if (st) |*s| s.deinit(gpa);
    var who: depth.Who = .{ .state = &st, .draft_room = 9, .finished = false, .forced = false, .granted = 0, .sampled = true };
    const probe: depth.Probe = .{ .ptr = &rule, .copy = noCopy };
    _ = try waits(&rule, &who, 3); // the next wait is 64
    for (0..10) |_| try std.testing.expectEqual(0, try rule.headDepth(&who, null, probe));
    who.streams = 4;
    try std.testing.expectEqual([_]u64{ 6, 16, 16 }, try waits(&rule, &who, 3));
    who.streams = 1;
    try std.testing.expectEqual([_]u64{ 32, 64, 64 }, try waits(&rule, &who, 3));
}

const Limits = struct { floor: ?f64 = null, tile: u32 = 0, priced: bool = false };

/// Due probes of two drafts in a round whose rows are too dear to grant any: what the allocator does with them.
fn probed(comptime n: usize, l: Limits) !struct { held: [n]u32, granted: [n]?u32, trial: ?u32, modeled: f64 } {
    const costs = [_]lanes.config.Cost{ .{ .width = 1, .ms = 5 }, .{ .width = 2, .ms = 50 }, .{ .width = 3, .ms = 95 }, .{ .width = 8, .ms = 320 } };
    var cfg = try lanes.Config.init(gpa, .{
        .exact_width = 8,
        .hidden_rows = true,
        .drafts = 7,
        .mtp = true,
        .speculate = true,
        .draft_probabilities = true,
        .draft_confidence = l.floor,
        .granted_depth = true,
        .plain_guard = true,
        .keep_probes = true,
        .draft_prior = &.{ 0.8, 0.5 }, // the second draft lands with its first at 0.4
        .window_costs = &costs,
        .shared_costs = &costs,
        .lone_cost_tile = l.tile,
        .priced_windows = l.priced,
    }, 8, 7);
    defer cfg.deinit(gpa);
    var target: lanes.fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer e.deinit();
    e.alone = n == 1;
    var streams: [n]Stream = undefined;
    for (&streams) |*s| s.* = try Stream.init(gpa, .{ .id = "s", .prompt = &.{1}, .max_new = 32, .sampling = .{ .seed = 7 } });
    defer for (&streams) |*s| s.deinit(gpa);
    var plans: [n]Plan = undefined;
    for (&plans, &streams) |*p, *s| {
        s.granted = 0;
        s.rounds = 8; // a lone window's first width trial is due
        p.* = .{ .stream = s, .position = 0, .kind = .head, .held = 2, .probe_rows = 2 };
    }
    try win.allocate(&e, &plans);
    var held: [n]u32 = undefined;
    var granted: [n]?u32 = undefined;
    for (plans, &held, &granted) |p, *h, *g| h.*, g.* = .{ p.held, p.stream.granted };
    return .{ .held = held, .granted = granted, .trial = plans[0].cost_probe_rows, .modeled = if (e.priced_states.getPtr(&streams[0])) |x| x.modeled_ms else 0 };
}

test "a kept probe stays within the drafts a confidence floor admits, alone and shared" {
    for ([_]?f64{ null, 0, 0.5, 1 }, [_]u32{ 2, 2, 1, 1 }, [_]u32{ 0, 2, 1, 1 }) |floor, held, granted| {
        const lone = try probed(1, .{ .floor = floor });
        const pair = try probed(2, .{ .floor = floor });
        for (lone.held ++ pair.held) |h| try std.testing.expectEqual(held, h);
        for (lone.granted ++ pair.granted) |g| try std.testing.expectEqual(granted, g);
    }
}

test "a kept probe leaves a lone window's width trial alone, and is recorded at the price of the rows it takes" {
    const trial = try probed(1, .{ .tile = 16 });
    try std.testing.expectEqual(1, trial.trial);
    try std.testing.expectEqual(0, trial.held[0]);
    const priced = try probed(1, .{ .priced = true });
    try std.testing.expectEqual(2, priced.held[0]);
    try std.testing.expectEqual(95, priced.modeled);
}
