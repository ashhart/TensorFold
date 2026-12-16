const std = @import("std");
const t = std.testing;
const depth = @import("depth.zig");
const Table = @import("table.zig").Table;
const fixture = @import("drafted_test.zig");
const Config = @import("config.zig").Config;
const sys = @import("sys");

test "adaptive depth disabled: the main EMA is bit-identical and no predictor is allocated or observed" {
    const name = "TF_ADAPTIVE_DEPTH";
    const old = if (sys.environment.rawText(name)) |raw| try t.allocator.dupeSentinel(u8, raw, 0) else null;
    defer {
        if (old) |raw| {
            _ = sys.env.setenv(name, raw.ptr, 1);
            t.allocator.free(raw);
        } else _ = sys.env.unsetenv(name);
    }
    _ = sys.env.unsetenv(name);
    var cfg = try Config.init(t.allocator, .{}, 8, 7);
    defer cfg.deinit(t.allocator);
    try t.expect(!cfg.k.adaptive_depth);
    _ = sys.env.setenv(name, "poison-after-configuration", 1);
    var allocations = t.FailingAllocator.init(t.allocator, .{});
    var family: Table = .{};
    defer family.deinit(t.allocator);
    var rule: depth.Rule = .{
        .gpa = allocations.allocator(),
        .k = cfg.k,
        .prior = &.{ 0.1, 0.9, 0.5 },
        .most_drafts = 3,
        .family_costs = &family,
        .shared_costs = &family,
        .mtp_step_ms = 0,
        .plain_guard = false,
        .node_probabilities = false,
        .batch_rows = 8,
    };
    defer rule.deinit();
    var state: ?depth.State = null;
    defer if (state) |*s| s.deinit(rule.gpa);
    const who: depth.Who = .{ .state = &state, .draft_room = 3, .forced = false, .finished = false };
    var main_p = [_]f64{ 0.1, 0.9, 0.5 };
    for (0..96) |i| {
        const proposed: i64 = @intCast(i % 4);
        const accepted: i64 = @intCast(@min(i % 4, i * 7 % 4));
        try rule.observeDepth(who, proposed, accepted);
        for (0..@intCast(proposed)) |j| {
            const at: i64 = @intCast(j);
            if (accepted < at) break;
            const hit: f64 = if (accepted > at) 1 else 0;
            main_p[j] += cfg.k.depth_rate * (hit - main_p[j]);
        }
        for (main_p, state.?.p) |expected, actual|
            try t.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(actual)));
        try t.expectEqual(@as(usize, 0), state.?.predictors.len);
        try t.expectEqual(@as(usize, 2), allocations.alloc_index);
    }
    state.?.deinit(rule.gpa);
    state = null;
    try t.expectEqual(allocations.allocated_bytes, allocations.freed_bytes);
}

fn allocationScenario(a: std.mem.Allocator, enabled: bool) !void {
    const family: Table = .{};
    var rule: depth.Rule = .{
        .gpa = a,
        .k = .{ .adaptive_depth = enabled },
        .prior = &.{ 0.9, 0.9 },
        .most_drafts = 2,
        .family_costs = &family,
        .shared_costs = &family,
        .mtp_step_ms = 0,
        .plain_guard = false,
        .node_probabilities = false,
        .batch_rows = 8,
    };
    defer rule.deinit();
    var state: ?depth.State = null;
    defer if (state) |*s| s.deinit(a);
    const who: depth.Who = .{ .state = &state, .draft_room = 2, .forced = false, .finished = false };
    try rule.observeDepth(who, 2, 1);
}

test "adaptive depth owns per-stream predictions through every allocation failure" {
    for ([_]bool{ false, true }) |enabled|
        try t.checkAllAllocationFailures(t.allocator, allocationScenario, .{enabled});
}

test "adaptive depth isolates stream acceptance and respects recorded cost and draft-room bounds" {
    var family: Table = .{};
    defer family.deinit(t.allocator);
    try family.put(t.allocator, 2, 10);
    try family.put(t.allocator, 3, 12);
    var rule: depth.Rule = .{
        .gpa = t.allocator,
        .k = .{ .adaptive_depth = true },
        .prior = &.{ 0.9, 0.9 },
        .most_drafts = 2,
        .family_costs = &family,
        .shared_costs = &family,
        .mtp_step_ms = 0,
        .plain_guard = false,
        .node_probabilities = false,
        .batch_rows = 8,
    };
    defer rule.deinit();
    var states: [2]?depth.State = .{ null, null };
    defer for (&states) |*state| if (state.*) |*s| s.deinit(t.allocator);
    var who: [2]depth.Who = undefined;
    for (&who, &states) |*w, *s| {
        w.* = .{ .state = s, .draft_room = 2, .forced = false, .finished = false };
        _ = try rule.rates(w.*);
    }
    try t.expect(states[0].?.predictors.ptr != states[1].?.predictors.ptr);
    try rule.observeCost(1, 10, false, who[0]);
    try rule.observeCost(2, 12, false, who[0]);
    for (0..3) |_| try rule.observeDepth(who[0], 2, 1);
    try t.expect(states[0].?.p[1] < states[1].?.p[1]);
    try t.expectEqual(@as(f64, 0.9), states[1].?.p[1]);
    const before = try rule.depth(who[0]);
    for (0..8) |_| try rule.observeCost(2, 1e6, false, who[0]);
    const after = try rule.depth(who[0]);
    try t.expect(after >= 0 and after <= before);
    who[1].draft_room = 0;
    try t.expectEqual(@as(i64, 0), try rule.depth(who[1]));
}

test "adaptive depth shrinks after misses and grows after verified probes at the same measured costs" {
    var family: Table = .{};
    defer family.deinit(t.allocator);
    try family.put(t.allocator, 2, 10);
    try family.put(t.allocator, 3, 12);
    const shared = Table{};
    for ([_]bool{ false, true }) |enabled| {
        var rule = depth.Rule{
            .gpa = t.allocator,
            .k = .{ .adaptive_depth = enabled },
            .prior = &.{ 0.9, 0.9 },
            .most_drafts = 2,
            .family_costs = &family,
            .shared_costs = &shared,
            .mtp_step_ms = 0,
            .plain_guard = false,
            .node_probabilities = false,
            .batch_rows = 8,
        };
        defer rule.deinit();
        var st: ?depth.State = null;
        defer if (st) |*s| s.deinit(t.allocator);
        const who = depth.Who{ .state = &st, .draft_room = 60, .forced = false, .finished = false };
        try rule.observeCost(1, 10, false, who);
        try rule.observeCost(2, 12, false, who);
        try t.expectEqual(@as(i64, 2), try rule.depth(who));
        try rule.observeDepth(who, 2, 1);
        try rule.observeDepth(who, 2, 1);
        try t.expectEqual(@as(i64, 2), try rule.depth(who));
        try rule.observeDepth(who, 2, 1);
        try t.expectEqual(@as(i64, if (enabled) 1 else 2), try rule.depth(who));
        const previous = st.?.p[1];
        try rule.observeDepth(who, 2, 0);
        try t.expectEqual(previous, st.?.p[1]);
        for (0..6) |_| try rule.observeDepth(who, 2, 2);
        try t.expectEqual(@as(i64, 2), try rule.depth(who));
        try t.expectEqual(@as(usize, if (enabled) 2 else 0), st.?.predictors.len);
    }
}

test "adaptive depth preserves restored shared and solo greedy and seeded outputs" {
    for ([_]?@import("sampling.zig").Sampling{ null, fixture.sampled }) |sampling| {
        const ref = try fixture.run(&.{.{ .prompt = &fixture.long, .sampling = sampling, .drafts = false }}, .plain, false);
        defer fixture.freeOut(ref);
        for ([_]bool{ false, true }) |enabled| for ([_]u32{ 0, 5 }) |restored| {
            for ([_]bool{ false, true }) |shared| {
                const c: fixture.Case = .{ .prompt = &fixture.long, .restored = restored, .adaptive = enabled, .sampling = sampling };
                const result = try fixture.run(if (shared) &.{ c, c } else &.{c}, .wrapped, shared);
                defer fixture.freeOut(result);
                try t.expect(result.drafted > 0);
                for (result.tokens) |ids| try t.expectEqualSlices(u32, ref.tokens[0], ids);
            }
        };
    }
}

/// A rule over `cfg`'s constants with three prior depths, as the tests above build it.
fn telemetryRule(gpa: std.mem.Allocator, k: @FieldType(Config, "k"), family: *Table) depth.Rule {
    const prior = &[_]f64{ 0.1, 0.9, 0.5 };
    return .{ .gpa = gpa, .k = k, .prior = prior, .most_drafts = 3, .family_costs = family, .shared_costs = family, .mtp_step_ms = 0, .plain_guard = false, .node_probabilities = false, .batch_rows = 8 };
}

test "adaptive depth telemetry: each forecast moved is one adjusted estimate; none without TF_ADAPTIVE_DEPTH" {
    var cfg = try Config.init(t.allocator, .{}, 8, 7);
    defer cfg.deinit(t.allocator);
    for ([_]bool{ false, true }) |on| {
        var k = cfg.k;
        k.adaptive_depth = on;
        var family: Table = .{};
        defer family.deinit(t.allocator);
        var rule = telemetryRule(t.allocator, k, &family);
        defer rule.deinit();
        var state: ?depth.State = null;
        defer if (state) |*s| s.deinit(t.allocator);
        const who: depth.Who = .{ .state = &state, .draft_room = 3, .forced = false, .finished = false };
        var want: u64 = 0;
        for (0..96) |i| {
            const proposed: i64 = @intCast(i % 5); // 4 drafts is past the three estimates: only three move
            const accepted: i64 = @intCast(@min(i % 5, i * 7 % 5));
            try rule.observeDepth(who, proposed, accepted);
            const n = @min(proposed, 3);
            if (on) want += @intCast(@min(n, accepted + 1)); // drafts 1 .. accepted + 1 were tried
        }
        try t.expectEqual(want, state.?.adjusted);
        try t.expect(!on or want > 96);
    }
}

test "adaptive depth telemetry: a stream's count keeps the round states it dropped and adds the live one" {
    var cfg = try Config.init(t.allocator, .{}, 8, 7);
    defer cfg.deinit(t.allocator);
    var k = cfg.k;
    k.adaptive_depth = true;
    var family: Table = .{};
    defer family.deinit(t.allocator);
    var rule = telemetryRule(t.allocator, k, &family);
    defer rule.deinit();
    const prompt = [_]u32{ 1, 2, 3 };
    var s = try @import("stream.zig").Stream.init(t.allocator, .{ .id = "s", .prompt = &prompt, .max_new = 4, .eos = &.{} });
    defer s.deinit(t.allocator);
    const who: depth.Who = .{ .state = &s.depth, .draft_room = 3, .forced = false, .finished = false };
    try rule.observeDepth(who, 3, 1); // drafts 1 and 2 tried
    try t.expectEqual(@as(u64, 2), s.adjustedEstimates());
    s.dropRoundState(t.allocator); // a handover or release between rounds
    try t.expect(s.depth == null);
    try t.expectEqual(@as(u64, 2), s.adjustedEstimates());
    try rule.observeDepth(who, 3, 3); // all three tried and kept
    try t.expectEqual(@as(u64, 5), s.adjustedEstimates());
    s.dropRoundState(t.allocator);
    try t.expectEqual(@as(u64, 5), s.adjustedEstimates());
}
