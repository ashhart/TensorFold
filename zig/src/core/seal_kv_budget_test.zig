//! Bounded SealKV against a per-block greedy reference: tiers, steps, byte ledger, refusals and allocation failures.
const std = @import("std");
const seal_kv = @import("seal_kv.zig");
const budget = @import("seal_kv_budget.zig");
const testing = std.testing;
const Tier = budget.Tier;
const Step = budget.Step;

fn cost(c: budget.Costs, t: Tier) u64 {
    return switch (t) {
        .open => unreachable,
        .exact => c.exact,
        .seal_4bit => c.seal_4bit,
        .seal_2bit => c.seal_2bit,
        .evicted => 0,
    };
}

/// The reference: one block at a time, the most exact live tier's oldest block steps down until the frame fits.
const Frame = struct { cfg: seal_kv.Config, costs: budget.Costs, cap: u64 };

fn refAdvance(gpa: std.mem.Allocator, tiers: *std.ArrayList(Tier), f: Frame, pos: u32) !u64 {
    const cfg = f.cfg;
    const c = f.costs;
    const cap = f.cap;
    const p = try seal_kv.plan(cfg, pos);
    while (tiers.items.len < p.sealed / cfg.block) try tiers.append(gpa, .exact);
    var used = (@as(u64, p.sink) + p.open + p.window) * c.row;
    for (tiers.items) |t| used += cost(c, t);
    while (used > cap) {
        var best: ?usize = null;
        for (tiers.items, 0..) |t, i| {
            if (t == .evicted) continue;
            if (best == null or @backingInt(t) < @backingInt(tiers.items[best.?])) best = i;
        }
        const t = &tiers.items[best.?];
        const next: Tier = @fromBackingInt(@intCast(@backingInt(t.*) + 1));
        used = used - cost(c, t.*) + cost(c, next);
        t.* = next;
    }
    return used;
}

fn expectSteps(want: []const Step, got: []const Step) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| try testing.expectEqual(w, g);
}

test "seal kv budget: a pinned walk steps the oldest most exact blocks first and evicts only when all are 2-bit" {
    const cfg: seal_kv.Config = .{ .dim = 8, .block = 4, .sink = 2, .window = 4 };
    const c = try budget.costs(cfg);
    try testing.expectEqual(budget.Costs{ .row = 16, .exact = 64, .seal_4bit = 34, .seal_2bit = 26 }, c);
    try testing.expectEqual(@as(u64, 144), try budget.floorBytes(cfg, c));
    var b = try budget.Bounded.init(cfg, 212);
    var steps: std.ArrayList(Step) = .empty;
    defer steps.deinit(testing.allocator);
    const Want = struct { u32, budget.Counts, u64, []const Step };
    const walk = [_]Want{
        .{ 10, .{ .exact = 1 }, 160, &.{.{ .first = 0, .blocks = 1, .from = .open, .to = .exact }} },
        .{ 14, .{ .seal_4bit = 1, .exact = 1 }, 194, &.{
            .{ .first = 0, .blocks = 1, .from = .exact, .to = .seal_4bit },
            .{ .first = 1, .blocks = 1, .from = .open, .to = .exact },
        } },
        .{ 17, .{ .seal_4bit = 2 }, 212, &.{.{ .first = 1, .blocks = 1, .from = .exact, .to = .seal_4bit }} },
        .{ 18, .{ .seal_4bit = 3 }, 198, &.{.{ .first = 2, .blocks = 1, .from = .open, .to = .seal_4bit }} },
        .{ 22, .{ .seal_2bit = 3, .seal_4bit = 1 }, 208, &.{
            .{ .first = 0, .blocks = 3, .from = .seal_4bit, .to = .seal_2bit },
            .{ .first = 3, .blocks = 1, .from = .open, .to = .seal_4bit },
        } },
        .{ 26, .{ .evicted = 1, .seal_2bit = 4 }, 200, &.{
            .{ .first = 0, .blocks = 1, .from = .seal_2bit, .to = .evicted },
            .{ .first = 3, .blocks = 1, .from = .seal_4bit, .to = .seal_2bit },
            .{ .first = 4, .blocks = 1, .from = .open, .to = .seal_2bit },
        } },
    };
    for (walk) |w| {
        steps.clearRetainingCapacity();
        try b.advance(testing.allocator, w[0], &steps);
        try testing.expectEqual(w[1], b.counts);
        try testing.expectEqual(w[2], b.used);
        try expectSteps(w[3], steps.items);
        try b.audit();
    }
    try testing.expectEqual(@as(u64, 22), b.kept());
    try testing.expectEqual(@as(u64, 2), b.blockStart(0));
    try testing.expectEqual(@as(u64, 18), b.blockStart(4));
}

test "seal kv budget: refusals leave nothing half done" {
    try testing.expectError(error.TierNotSmaller, budget.costs(.{ .dim = 1, .block = 1 }));
    try testing.expectError(error.ZeroDim, budget.costs(.{ .dim = 0 }));
    try testing.expectError(error.UnsupportedBits, budget.costs(.{ .dim = 8, .bits = 2 }));
    try testing.expectError(error.DimTooLarge, budget.Bounded.init(.{ .dim = seal_kv.max_dim + 1 }, 1 << 40));
    const cfg: seal_kv.Config = .{ .dim = 8, .block = 4, .sink = 2, .window = 4 };
    try testing.expectError(error.BudgetBelowFloor, budget.Bounded.init(cfg, 143));
    _ = try budget.Bounded.init(cfg, 144);
    const wide: seal_kv.Config = .{ .dim = 8, .sink = std.math.maxInt(u32), .window = 1 };
    try testing.expectError(error.SizeOverflow, budget.Bounded.init(wide, std.math.maxInt(u64)));
    var b = try budget.Bounded.init(cfg, 144);
    var steps: std.ArrayList(Step) = .empty;
    defer steps.deinit(testing.allocator);
    try b.advance(testing.allocator, 30, &steps);
    const before = b;
    const len = steps.items.len;
    try testing.expectError(error.PositionRewound, b.advance(testing.allocator, 29, &steps));
    try testing.expectEqual(before, b);
    try testing.expectEqual(len, steps.items.len);
    try b.advance(testing.allocator, 30, &steps);
    try testing.expectEqual(len, steps.items.len);
    try testing.expectEqual(before, b);
    b.used -= 1;
    try testing.expectError(error.LedgerMismatch, b.audit());
    try testing.expectError(error.RowsLengthMismatch, budget.bytesAt(cfg, b.costs, 30, .{}));
}

test "seal kv budget: at the floor the middle holds only what a short open block leaves, and the sink and tail stay" {
    const cfg: seal_kv.Config = .{ .dim = 16, .block = 8, .sink = 4, .window = 16 };
    const c = try budget.costs(cfg);
    var b = try budget.Bounded.init(cfg, try budget.floorBytes(cfg, c));
    var steps: std.ArrayList(Step) = .empty;
    defer steps.deinit(testing.allocator);
    var pos: u32 = 0;
    while (pos < 4000) : (pos += 7) {
        steps.clearRetainingCapacity();
        try b.advance(testing.allocator, pos, &steps);
        try b.audit();
        try checkSteps(&b, steps.items);
        const p = try seal_kv.plan(cfg, pos);
        const middle = b.used - (@as(u64, p.sink) + p.open + p.window) * c.row;
        try testing.expect(middle <= (cfg.block - 1 - p.open) * c.row);
        try testing.expectEqual(@as(u32, 0), b.counts.exact);
        if (p.open == cfg.block - 1) try testing.expectEqual(p.sealed / cfg.block, b.counts.evicted);
    }
    try testing.expect(b.counts.evicted > 400);
}

test "seal kv budget: one jump to the last position at the widest dim keeps the ledger in u64" {
    const cfg: seal_kv.Config = .{ .dim = seal_kv.max_dim };
    const c = try budget.costs(cfg);
    try testing.expectEqual(budget.Costs{ .row = 8192, .exact = 524288, .seal_4bit = 135298, .seal_2bit = 69762 }, c);
    var b = try budget.Bounded.init(cfg, try budget.floorBytes(cfg, c) + 10 * c.exact);
    var steps: std.ArrayList(Step) = .empty;
    defer steps.deinit(testing.allocator);
    try b.advance(testing.allocator, std.math.maxInt(u32), &steps);
    try b.audit();
    const p = try seal_kv.plan(cfg, std.math.maxInt(u32));
    try testing.expectEqual(@as(u64, p.sealed / cfg.block), b.counts.total());
    try testing.expectEqual(@as(u32, 0), b.counts.exact);
    try testing.expectEqual(@as(u32, 0), b.counts.seal_4bit);
    const fixed = (@as(u64, p.sink) + p.open + p.window) * c.row;
    try testing.expectEqual(@as(u64, 79), (b.budget - fixed) / c.seal_2bit);
    try testing.expectEqual(@as(u32, 79), b.counts.seal_2bit);
    try expectSteps(&.{
        .{ .first = 0, .blocks = b.counts.evicted, .from = .open, .to = .evicted },
        .{ .first = b.counts.evicted, .blocks = 79, .from = .open, .to = .seal_2bit },
    }, steps.items);
}

/// Every step moves later along the tiers, in block order, and only over completed middle blocks.
fn checkSteps(b: *const budget.Bounded, steps: []const Step) !void {
    const p = try seal_kv.plan(b.cfg, b.pos);
    var next: u64 = 0;
    for (steps) |s| {
        try testing.expect(s.blocks > 0);
        try testing.expect(s.first >= next);
        try testing.expect(@backingInt(s.to) > @backingInt(s.from));
        next = @as(u64, s.first) + s.blocks;
        try testing.expect(b.blockStart(s.first) >= p.sink);
        try testing.expect(b.blockStart(s.first) + @as(u64, s.blocks) * b.cfg.block <= b.pos - p.open - p.window);
    }
}

test "seal kv budget: random frames match the per-block reference tier for tier, byte for byte and step for step" {
    const gpa = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5ea1b0d);
    const r = prng.random();
    var tiers: std.ArrayList(Tier) = .empty;
    defer tiers.deinit(gpa);
    var replay: std.ArrayList(Tier) = .empty;
    defer replay.deinit(gpa);
    var steps: std.ArrayList(Step) = .empty;
    defer steps.deinit(gpa);
    var frames: usize = 0;
    while (frames < 300) {
        const cfg: seal_kv.Config = .{
            .dim = r.intRangeAtMost(u32, 1, 96),
            .block = r.intRangeAtMost(u32, 1, 16),
            .sink = r.intRangeAtMost(u32, 0, 8),
            .window = r.intRangeAtMost(u32, 0, 40),
        };
        const c = budget.costs(cfg) catch |e| {
            try testing.expectEqual(error.TierNotSmaller, e);
            continue;
        };
        frames += 1;
        const cap = try budget.floorBytes(cfg, c) + r.uintAtMost(u64, 40 * c.exact);
        var b = try budget.Bounded.init(cfg, cap);
        tiers.clearRetainingCapacity();
        replay.clearRetainingCapacity();
        var pos: u32 = 0;
        for (0..120) |_| {
            pos += if (r.uintLessThan(u8, 10) == 0) r.uintAtMost(u32, 600) else r.uintAtMost(u32, 2 * cfg.block);
            steps.clearRetainingCapacity();
            try b.advance(gpa, pos, &steps);
            const used = try refAdvance(gpa, &tiers, .{ .cfg = cfg, .costs = c, .cap = cap }, pos);
            try testing.expectEqual(used, b.used);
            try b.audit();
            try testing.expectEqual(@as(u64, tiers.items.len), b.counts.total());
            for (tiers.items, 0..) |t, i| try testing.expectEqual(t, b.counts.tierOf(i));
            try checkSteps(&b, steps.items);
            while (replay.items.len < tiers.items.len) try replay.append(gpa, .open);
            for (steps.items) |s| for (replay.items[s.first..][0..s.blocks]) |*t| {
                try testing.expectEqual(s.from, t.*);
                t.* = s.to;
            };
            try testing.expectEqualSlices(Tier, tiers.items, replay.items);
            var evicted: u64 = 0;
            for (tiers.items) |t| evicted += @intFromBool(t == .evicted);
            try testing.expectEqual(pos - evicted * cfg.block, b.kept());
        }
    }
}

fn walkUnderFailures(gpa: std.mem.Allocator) !void {
    var b = try budget.Bounded.init(.{ .dim = 8, .block = 4, .sink = 2, .window = 4 }, 212);
    var steps: std.ArrayList(Step) = .empty;
    defer steps.deinit(gpa);
    for ([_]u32{ 10, 14, 17, 18, 22, 26, 90, 91, 400 }) |pos| {
        const before = b;
        const len = steps.items.len;
        b.advance(gpa, pos, &steps) catch |e| {
            try testing.expectEqual(before, b);
            try testing.expectEqual(len, steps.items.len);
            return e;
        };
        try b.audit();
    }
    try testing.expectEqual(@as(u32, 0), b.counts.exact);
}

test "seal kv budget: an allocation failure at any point leaves the frame and the step list as they were" {
    try testing.checkAllAllocationFailures(testing.allocator, walkUnderFailures, .{});
}
