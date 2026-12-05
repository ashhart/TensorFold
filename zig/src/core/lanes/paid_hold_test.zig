//! Paid-only holds compare the actual recovery offer with plain, without forcing an exploratory pass.
const std = @import("std");
const depth = @import("depth.zig");
const hold = @import("hold_offers.zig");
const price = @import("hold_price.zig");
const Table = @import("table.zig").Table;
const gpa = std.testing.allocator;

const holds = [_]price.HoldCost{
    .{ .streams = 1, .depth = 1, .ms = 2 },
    .{ .streams = 1, .depth = 2, .ms = 2 },
};

fn ruleFor(costs: *const Table, paid: bool) depth.Rule {
    return .{
        .gpa = gpa,
        .k = .{ .paid_holds_only = paid, .hold_costs = &holds, .hold_rows = 32, .hold_block_rows = 9, .depth_probe_every = 1 },
        .prior = &.{ 0.1, 0.1 },
        .most_drafts = 2,
        .family_costs = costs,
        .shared_costs = costs,
        .mtp_step_ms = 0,
        .plain_guard = true,
        .node_probabilities = true,
        .granted_depth = true,
        .batch_rows = 8,
    };
}

fn recovery(costs: *const Table, paid: bool, chances: []const f64, debt: u32, host_ms: f64) !i64 {
    return recoveryWith(costs, paid, chances, debt, host_ms, &.{});
}

fn recoveryWith(costs: *const Table, paid: bool, chances: []const f64, debt: u32, host_ms: f64, contexts: []const price.ContextCost) !i64 {
    var rule = ruleFor(costs, paid);
    defer rule.deinit();
    rule.k.hold_context_costs = contexts;
    var rates = [_]f64{ 0.1, 0.1 };
    var state: ?depth.State = .{ .p = &rates, .plain = 0, .wait = 1 };
    const who = [_]depth.Who{.{
        .state = &state,
        .draft_room = 3,
        .finished = false,
        .forced = false,
        .granted = 0,
        .prices = chances,
        .hold_context_rows = debt,
        .row_ms = host_ms,
    }};
    var out = [_]i64{@intCast(chances.len)};
    var base = price.Base.pending(1);
    base.host_ms = host_ms;
    try hold.pay(&rule, &who, host_ms > 0, &out, base);
    return out[0];
}

test "paid holds: a due losing recovery stays plain while the legacy probe is the planted control" {
    var slots = [_]?f64{ null, 10, 11, 12 };
    const costs: Table = .{ .slots = &slots };
    // Actual: 1.1 / 13 loses to 1 / 10; perfect acceptance could pay, which funds the legacy probe.
    try std.testing.expectEqual(@as(i64, 1), try recovery(&costs, false, &.{ 0.1, 0.01 }, 0, 0));
    try std.testing.expectEqual(@as(i64, 0), try recovery(&costs, true, &.{ 0.1, 0.01 }, 0, 0));
    // A changed measured gain can fund recovery without an unconditional trial.
    try std.testing.expectEqual(@as(i64, 1), try recovery(&costs, true, &.{0.9}, 0, 0));
}

test "paid holds: ties, missing baseline, context debt and host verification are not free" {
    var tied = [_]?f64{ null, 8, 10 };
    const tie: Table = .{ .slots = &tied };
    try std.testing.expectEqual(@as(i64, 0), try recovery(&tie, true, &.{0.5}, 0, 0));
    const unknown: Table = .{};
    try std.testing.expectEqual(@as(i64, 0), try recovery(&unknown, true, &.{0.9}, 0, 0));
    var slots = [_]?f64{ null, 10, 11 };
    const costs: Table = .{ .slots = &slots };
    try std.testing.expectEqual(@as(i64, 0), try recovery(&costs, true, &.{0.9}, 1, 0));
    try std.testing.expectEqual(@as(i64, 0), try recovery(&costs, true, &.{0.9}, 0, 100));
}

test "paid holds: actual context projection can veto or fund the same recovery" {
    var slots = [_]?f64{ null, 10, 11 };
    const costs: Table = .{ .slots = &slots };
    const dear = [_]price.ContextCost{.{ .streams = 1, .rows = 1, .ms = 100 }};
    const cheap = [_]price.ContextCost{.{ .streams = 1, .rows = 1, .ms = 0.1 }};
    try std.testing.expectEqual(@as(i64, 0), try recoveryWith(&costs, true, &.{0.9}, 1, 0, &dear));
    try std.testing.expectEqual(@as(i64, 1), try recoveryWith(&costs, true, &.{0.9}, 1, 0, &cheap));
    for ([_]f64{ 0, -1, std.math.inf(f64), std.math.nan(f64) }) |bad| {
        slots[1] = bad;
        try std.testing.expectEqual(@as(i64, 0), try recovery(&costs, true, &.{0.9}, 0, 0));
    }
}

fn noCopy(_: *anyopaque, _: *const depth.Who) bool {
    return false;
}

test "paid holds: the no-confidence allocation cannot force an unpaid plain-round probe" {
    var slots = [_]?f64{ null, 10, 11, 12 };
    const costs: Table = .{ .slots = &slots };
    for ([_]bool{ false, true }) |paid| {
        var rule = ruleFor(&costs, paid);
        defer rule.deinit();
        rule.node_probabilities = false;
        rule.granted_depth = false;
        var rates = [_]f64{ 0.1, 0.1 };
        var state: ?depth.State = .{ .p = &rates, .plain = 0, .wait = 1 };
        var who = [_]depth.Who{.{ .state = &state, .draft_room = 3, .finished = false, .forced = false }};
        var out: [1]i64 = undefined;
        try rule.budgets(&who, .{ .ptr = undefined, .copy = noCopy }, false, &out);
        try std.testing.expectEqual(@as(i64, if (paid) 0 else 1), out[0]);
    }
}

test "paid holds: no-confidence wins survive, while unknown context stands aside" {
    var slots = [_]?f64{ null, 10, 11, 12 };
    const costs: Table = .{ .slots = &slots };
    var rule = ruleFor(&costs, true);
    defer rule.deinit();
    rule.node_probabilities = false;
    rule.granted_depth = false;
    var rates = [_]f64{ 0.9, 0.9 };
    var state: ?depth.State = .{ .p = &rates };
    var who = [_]depth.Who{.{ .state = &state, .draft_room = 3, .finished = false, .forced = false }};
    var out: [1]i64 = undefined;
    const probe: depth.Probe = .{ .ptr = undefined, .copy = noCopy };
    try rule.budgets(&who, probe, false, &out);
    try std.testing.expectEqual(@as(i64, 2), out[0]);
    who[0].hold_context_rows = 1;
    try rule.budgets(&who, probe, false, &out);
    try std.testing.expectEqual(@as(i64, 0), out[0]);
}

test "paid holds: head-inclusive fixed overhead cannot make the bare target look slower" {
    var slots = [_]?f64{ null, 10, 11, 12 };
    const costs: Table = .{ .slots = &slots };
    for ([_]bool{ false, true }) |paid| {
        var rule = ruleFor(&costs, paid);
        defer rule.deinit();
        try rule.greedy_overhead.append(gpa, .{ .streams = 1, .ms = 10 });
        var rates = [_]f64{ 0.5, 0.5 };
        var state: ?depth.State = .{ .p = &rates };
        var who = [_]depth.Who{.{
            .state = &state,
            .draft_room = 3,
            .finished = false,
            .forced = false,
            .granted = 1,
            .gain = 0.5,
            .prices = &.{0.5},
        }};
        var out = [_]i64{1};
        try hold.pay(&rule, &who, false, &out, price.Base.pending(1));
        try std.testing.expectEqual(@as(i64, if (paid) 0 else 1), out[0]);
        rule.node_probabilities = false;
        rule.granted_depth = false;
        try rule.budgets(&who, .{ .ptr = undefined, .copy = noCopy }, false, &out);
        try std.testing.expectEqual(@as(i64, if (paid) 0 else 2), out[0]);
    }
}

test "paid holds: provider policy reaches the configured round rule without changing other providers" {
    const Drafted = @import("drafted.zig").Drafted;
    const FakeDrafter = @import("drafted_test.zig").FakeDrafter;
    const cfg = @import("config.zig");
    for ([_]bool{ false, true }) |paid| {
        var draft: FakeDrafter = .{};
        defer draft.deinit();
        draft.facts_.paid_holds_only = paid;
        var wrapper: Drafted = undefined;
        wrapper.drafter = draft.drafter();
        const model = wrapper.facts(.{ .exact_width = 8 });
        try std.testing.expectEqual(paid, model.paid_holds_only);
        var config = try cfg.Config.init(gpa, model, 8, 7);
        defer config.deinit(gpa);
        try std.testing.expectEqual(paid, config.k.paid_holds_only);
    }
}
