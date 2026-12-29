//! Shared target verification width and opt-in pricing by committed output tokens.
const std = @import("std");
const alloc = @import("allocate.zig");
const ctx = @import("ctx_bucket.zig");
const Engine = @import("engine.zig").Engine;
const win = @import("windows.zig");
const Plan = win.Plan;

/// Limit measured verification pricing to ordinary greedy shared heads.
pub fn eligible(e: *const Engine, plans: []const Plan) bool {
    if (!e.cfg.measured_shared_verify or !e.cfg.timed or plans.len < 2 or
        e.cfg.draft_confidence != null or e.trim != null) return false;
    for (plans) |p| {
        const s = p.stream;
        if ((p.kind != .head and p.kind != .none) or p.context_copy or p.parents != null or p.branch_from != 0 or
            !s.drafts or s.sampling != null or s.grammar != null or s.draft_hint != null or
            s.logprobs != null or s.finished or s.paused) return false;
    }
    return true;
}

/// The most rows a round's drafts may fill: one width while the shared calibration measures it.
pub fn rowCap(e: *const Engine, plans: []const Plan, explicit: bool) u64 {
    const most = @max(plans.len, e.cfg.batch_rows);
    return if (explicit) most else e.rule.row_cost.capRowsAt(plans.len, ctx.ofPlans(plans), win.anySampled(plans), most);
}

/// The drafts of a round of several streams (or of an explicit floor): the rule's verify price when it has one.
pub fn choose(e: *Engine, a: std.mem.Allocator, plans: []const Plan, fixed: []const u32, probs: []const []const f64, explicit: bool) ![]u32 {
    const untimed: @import("table.zig").Table = .{};
    const costs = if (explicit) &untimed else e.cfg.verifyCosts(plans.len);
    const bucket = ctx.ofPlans(plans);
    const sampled = win.anySampled(plans);
    const overhead = if (explicit) 0 else e.rule.overheadMsAt(plans.len, bucket, sampled);
    const paired = if (explicit) null else e.rule.verifyPriceAt(plans.len, bucket, sampled);
    const lone_rate = if (e.cfg.priced_windows and plans.len == 1 and plans[0].kind == .head and plans[0].parents == null) @import("window_price.zig").tokenRate(e, plans[0].stream, costs) else null;
    const shared_rate = if (paired != null and eligible(e, plans)) e.rule.shared_price.verifyWorkRate(plans.len, bucket) else null;
    const token_rate = if (lone_rate != null) lone_rate else shared_rate;
    const counts = if (paired) |p|
        try alloc.allocateDrafts(a, fixed, probs, costs, p.fixed, rowCap(e, plans, explicit), .{ .plain_ms = p.plain, .row_ms = p.row, .token_rate = token_rate, .least_rows = e.rule.row_cost.leastRowsAt(plans.len, bucket, sampled) })
    else
        try alloc.allocateDrafts(a, fixed, probs, costs, overhead, rowCap(e, plans, explicit), .{ .token_rate = token_rate, .row_ms = if (explicit) 0 else e.rule.row_cost.extraMsAt(plans.len, bucket, sampled), .least_rows = if (explicit) 0 else e.rule.row_cost.leastRowsAt(plans.len, bucket, sampled) });
    if (lone_rate != null) @import("window_price.zig").selected(e, plans[0].stream, counts[0], costs);
    if (shared_rate) |rate| if (try @import("price_log.zig").enabled(e)) {
        var drafts: u64 = 0;
        for (counts) |count| drafts += count;
        std.log.info("shared verify measured rate: streams={d} ctx={d} tok_ms={d:.3} drafts={d}", .{ plans.len, bucket, rate, drafts });
    };
    return counts;
}

test "measured shared verification changes only a calibrated, eligible cohort's legal prefix" {
    const gpa = std.testing.allocator;
    const costs: []const @import("config.zig").Cost = &.{
        .{ .width = 1, .ms = 6 },
        .{ .width = 2, .ms = 10 },
        .{ .width = 3, .ms = 12 },
        .{ .width = 4, .ms = 18 },
    };
    var cfg = try @import("config.zig").Config.init(gpa, .{
        .exact_width = 4,
        .drafts = 3,
        .mtp = true,
        .speculate = true,
        .fixed_draft_block = true,
        .plain_guard = true,
        .allocate_shared_drafts = true,
        .window_costs = costs,
        .batch_rows = 4,
        .hidden_rows = true,
    }, 4, 3);
    defer cfg.deinit(gpa);
    cfg.measured_shared_verify = true;

    const fake = @import("fake.zig");
    const Stream = @import("stream.zig").Stream;
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var engine = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer engine.deinit();
    var first = try Stream.init(gpa, .{ .id = "first", .prompt = &.{1}, .max_new = 64 });
    defer first.deinit(gpa);
    var second = try Stream.init(gpa, .{ .id = "second", .prompt = &.{2}, .max_new = 64 });
    defer second.deinit(gpa);
    const plans = [_]Plan{
        .{ .stream = &first, .position = 0, .kind = .head, .held = 1 },
        .{ .stream = &second, .position = 0, .kind = .head, .held = 1 },
    };
    const fixed: []const u32 = &.{ 1, 1 };
    const chances: []const []const f64 = &.{ &.{0.8}, &.{0.5} };
    const arena = engine.arena.allocator();
    const prices = &engine.rule.shared_price;
    try prices.observeHeadFor(gpa, 2, 0, 2, 0, 0, false, true, false);
    for (0..3) |_| {
        try prices.observeHeadFor(gpa, 2, 0, 3, 0, 0, false, false, false);
        prices.observeWork(2, 0, 4, 8);
    }

    try std.testing.expectEqualSlices(u32, &.{ 1, 0 }, try choose(&engine, arena, &plans, fixed, chances, false));
    try prices.observeHeadFor(gpa, 2, 0, 3, 0, 0, false, false, false);
    prices.observeWork(2, 0, 4, 8);
    try std.testing.expectEqual(@as(?f64, 0.5), prices.verifyWorkRate(2, 0));
    try std.testing.expectEqual(@as(?f64, null), prices.verifyWorkRate(2, 1));
    try std.testing.expectEqual(@as(?f64, null), prices.verifyWorkRate(3, 0));
    try std.testing.expectEqualSlices(u32, &.{ 0, 0 }, try choose(&engine, arena, &plans, fixed, chances, false));

    cfg.measured_shared_verify = false;
    try std.testing.expectEqualSlices(u32, &.{ 1, 0 }, try choose(&engine, arena, &plans, fixed, chances, false));
    cfg.measured_shared_verify = true;
    for (0..@import("shared_price.zig").stale) |_| {
        try prices.observeHeadFor(gpa, 2, 0, 3, 0, 0, false, false, false);
    }
    try std.testing.expectEqualSlices(u32, &.{ 1, 0 }, try choose(&engine, arena, &plans, fixed, chances, false));
    prices.observeWork(2, 0, 4, 8);
    try std.testing.expectEqual(@as(?f64, null), prices.verifyWorkRate(2, 0));
}
