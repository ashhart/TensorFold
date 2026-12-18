//! The depth rule against a round's noise, and the probe a lone window must keep for it to recover.
const std = @import("std");
const depth = @import("depth.zig");
const win = @import("windows.zig");
const Stream = @import("stream.zig").Stream;
const Table = @import("table.zig").Table;
const t = std.testing;

fn rule(gpa: std.mem.Allocator, family: *const Table, shared: *const Table, most: u32, prior: []const f64) !depth.Rule {
    return .{ .gpa = gpa, .prior = prior, .most_drafts = most, .family_costs = family, .shared_costs = shared, .mtp_step_ms = 0.5, .plain_guard = true, .node_probabilities = false, .batch_rows = 8 };
}

test "depth: a noisy round does not take a stream off the depth it holds" {
    const gpa = t.allocator;
    var family: Table = .{};
    defer family.deinit(gpa);
    for ([_]f64{ 16, 20, 24 }, 1..) |ms, rows| try family.put(gpa, @intCast(rows), ms); // forward ms by rows
    const shared: Table = .{};
    var r = try rule(gpa, &family, &shared, 2, &.{ 0.72, 0.54 });
    defer r.deinit();
    var st: ?depth.State = null;
    defer if (st) |*s| s.deinit(gpa);
    const who: depth.Who = .{ .state = &st, .draft_room = 100, .finished = false, .forced = false };
    try r.observeCost(1, 18.1, false, who);
    try r.observeCost(2, 20.8, false, who);
    try t.expectEqual(@as(i64, 2), try r.depth(who)); // 1.72/18.1 against 2.1088/20.8: two drafts lead
    // a round inflated by the probe that followed it: two drafts now trail one, but by less than the margin
    for (0..12) |_| try r.observeCost(2, 22.65, false, who);
    try t.expectEqual(@as(i64, 2), try r.depth(who));
    // a depth that keeps losing by more than the margin still gives way
    try r.observeCost(2, 30.0, false, who);
    try t.expectEqual(@as(i64, 1), try r.depth(who));
}

test "depth: a probe asks one draft past the depth a stream holds" {
    const gpa = t.allocator;
    var family: Table = .{};
    defer family.deinit(gpa);
    for ([_]f64{ 16, 20, 24, 30 }, 1..) |ms, rows| try family.put(gpa, @intCast(rows), ms);
    const shared: Table = .{};
    var r = try rule(gpa, &family, &shared, 3, &.{ 0.72, 0.54, 0.5 });
    defer r.deinit();
    var st: ?depth.State = null;
    defer if (st) |*s| s.deinit(gpa);
    const who: depth.Who = .{ .state = &st, .draft_room = 100, .finished = false, .forced = false };
    try r.observeCost(1, 18.1, false, who);
    try r.observeCost(2, 20.8, false, who);
    try r.observeCost(3, 25.0, false, who);
    for (1..8) |_| try t.expectEqual(@as(i64, 2), try r.depth(who));
    try t.expectEqual(@as(i64, 3), try r.depth(who)); // every eighth round probes one deeper
    try t.expectEqual(@as(?i64, 3), st.?.probe);
}

test "windows: a lone window keeps the probe a depth rule asked for" {
    var s: Stream = undefined;
    const probed: win.Plan = .{ .stream = &s, .position = 0, .kind = .head, .held = 2, .probe_rows = 2 };
    var counts = [_]u32{1};
    win.keepProbe(&probed, &counts);
    try t.expectEqual(@as(u32, 2), counts[0]);
    counts[0] = 3;
    win.keepProbe(&probed, &counts); // an allocator already deeper than the probe keeps its own choice
    try t.expectEqual(@as(u32, 3), counts[0]);
    const priced: win.Plan = .{ .stream = &s, .position = 0, .kind = .head, .held = 2 };
    counts[0] = 1;
    win.keepProbe(&priced, &counts);
    try t.expectEqual(@as(u32, 1), counts[0]);
}

test "depth: greedy and sampled openings use alternate prices unless joining a shared forward" {
    const cfg = @import("config.zig");
    const fake = @import("fake.zig");
    const open = @import("open.zig");
    const a = t.allocator;
    const raw = [_]cfg.Cost{
        .{ .width = 1, .ms = 10 }, .{ .width = 2, .ms = 11 }, .{ .width = 3, .ms = 20 }, .{ .width = 4, .ms = 30 }, .{ .width = 5, .ms = 40 },
    };
    const first = [_]cfg.Cost{
        .{ .width = 1, .ms = 10 }, .{ .width = 2, .ms = 11 }, .{ .width = 3, .ms = 12 }, .{ .width = 4, .ms = 13 }, .{ .width = 5, .ms = 14 },
    };
    const Mode = enum { independent, joined, shared_first, shared_joined, long, nodes, confidence, ordinary, absent, short, last };
    const modes = [_]Mode{ .independent, .joined, .shared_first, .shared_joined, .long, .nodes, .confidence, .ordinary, .absent, .short, .last };
    for ([_]bool{ false, true }) |sampled| for (modes) |mode| {
        var c = try cfg.Config.init(a, .{
            .exact_width = 5,
            .drafts = 4,
            .mtp = true,
            .speculate = true,
            .fixed_draft_block = mode != .ordinary,
            .hidden_rows = mode == .shared_first or mode == .shared_joined,
            .window_costs = &raw,
            .opening_costs = if (mode == .absent) &.{} else &first,
            .draft_probabilities = mode == .nodes,
            .draft_confidence = if (mode == .confidence) 0.5 else null,
            .floor_rates = true,
        }, 5, 4);
        defer c.deinit(a);
        var back: fake.Fake = .{ .gpa = a };
        defer back.deinit();
        var clock: fake.FixedClock = .{};
        var e = @import("engine.zig").Engine.init(a, &c, back.backend(), clock.clock());
        defer e.deinit();
        var live = try Stream.init(a, .{ .id = "live", .prompt = &.{1}, .max_new = 32 });
        defer live.deinit(a);
        if (mode == .joined or mode == .shared_joined) try e.live.append(a, &live);
        defer e.live.clearRetainingCapacity();
        var s = try Stream.init(a, .{
            .id = "opening",
            .prompt = &.{1},
            .max_new = switch (mode) {
                .short => 4,
                .last => 2,
                else => 32,
            },
            .sampling = if (sampled) .{ .temperature = 1, .seed = 42 } else null,
        });
        defer s.deinit(a);
        if (mode == .long) s.cache_len = 2048;
        const want: u32 = switch (mode) {
            .independent, .joined, .shared_first => 4,
            .short => 2,
            .last => 0,
            else => 1,
        };
        try t.expectEqual(want, try open.firstDepth(&e, &s, .rule));
        try t.expectEqual(@as(?f64, 40), c.shared_costs.get(5));
        if (mode == .independent) {
            try t.expectEqual(@as(i64, 1), try e.rule.depth(win.who(&s)));
            try e.rule.observeCost(4, 7, false, win.who(&s));
            try t.expectEqual(@as(?f64, 7), try e.rule.roundCost(4, win.who(&s)));
        }
    };
}
