//! Exercise the grant at the backend boundary, including the zero-depth reads a drafter still needs.
const std = @import("std");
const lanes = @import("lanes.zig");
const t = std.testing;
const a = t.allocator;
const Policy = enum { depth, node, allocate };

fn sharedDrafts(policy: Policy, enabled: bool, batched: bool) !usize {
    const m: lanes.Model = .{
        .exact_width = 8,
        .hidden_rows = true,
        .mtp = true,
        .speculate = true,
        .speculate_early = false,
        .drafts = 4,
        .copy_drafts = false,
        .shared_heads = enabled,
        .draft_streams = batched,
        .draft_probabilities = policy == .node,
        .allocate_shared_drafts = policy == .allocate,
    };
    var cfg = try lanes.Config.init(a, m, 8, 7);
    defer cfg.deinit(a);
    cfg.timed = false;
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer e.deinit();
    var first = try lanes.Stream.init(a, .{ .id = "a", .prompt = &.{ 1, 2, 3 }, .max_new = 160 });
    defer first.deinit(a);
    var second = try lanes.Stream.init(a, .{ .id = "b", .prompt = &.{ 4, 5, 6 }, .max_new = 160 });
    defer second.deinit(a);
    try e.addStream(&first);
    try e.addStream(&second);
    const before = target.drafts_calls;
    var total: usize = 0;
    for (0..10) |_| {
        try e.step();
        total += first.next.?.count + second.next.?.count;
    }
    try t.expectEqual(before + @as(usize, if (batched) 10 else 20), target.drafts_calls);
    second.paused = true;
    try e.step();
    try t.expect(first.next.?.count > 0);
    return total;
}

fn check(policy: Policy) !void {
    for ([_]bool{ true, false }) |batched| {
        const on = try sharedDrafts(policy, true, batched);
        const off = try sharedDrafts(policy, false, batched);
        try t.expect(on > 0);
        try t.expectEqual(0, off);
    }
}

test "drafter shared prices: shared_heads gates the depth rule" {
    try check(.depth);
}

test "drafter shared prices: shared_heads gates node chances" {
    try check(.node);
}

test "drafter shared prices: shared_heads gates row allocation" {
    try check(.allocate);
}

const Taken = struct { heads: [4]u64 = @splat(0), copied: u64 = 0 };

/// Drafts two streams take over 12 rounds with a third live, paused, back, then paused while a prompt fills.
fn sharedMost(copies: bool, lane_depth: u32) !Taken {
    const m: lanes.Model = .{ .exact_width = 8, .hidden_rows = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 4, .allocate_shared_drafts = true, .shared_most = 2, .lane_depth = lane_depth, .draft_streams = lane_depth > 0 };
    var cfg = try lanes.Config.init(a, m, 8, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a, .cycle_after = 0 }; // replies repeat, so their copies land
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer e.deinit();
    var lookups: [3]lanes.SuffixLookup = undefined;
    var streams: [3]lanes.Stream = undefined;
    var opened: usize = 0;
    defer for (streams[0..opened], lookups[0..opened]) |*s, *l| {
        s.deinit(a);
        l.deinit();
    };
    for (&streams, &lookups, 0..) |*s, *l, i| {
        l.* = try lanes.SuffixLookup.init(a, .{ .min_match = 4 });
        s.* = try lanes.Stream.init(a, .{ .id = "abc"[i..][0..1], .prompt = &.{ 1, 2, @intCast(3 + i) }, .max_new = 400, .proposer = if (copies) l.proposer() else null });
        opened += 1;
        try e.addStream(s);
    }
    var out: Taken = .{};
    for ([_]bool{ false, true, false, true }, [_]usize{ 0, 0, 0, 1 }, &out.heads) |two, filling, *heads| {
        e.arriving = &filling;
        streams[2].paused = two;
        for (0..12) |_| {
            const before = streams[0].drafted + streams[1].drafted;
            try e.step();
            for (streams[0..2]) |s| heads.* += s.next.?.count;
            if (!two) out.copied += streams[0].drafted + streams[1].drafted - before;
        }
    }
    return out;
}

test "drafter shared prices: shared_most holds heads to rounds of that many streams, and leaves their copies" {
    const drafted = try sharedMost(false, 0);
    try t.expect(drafted.heads[0] == 0 and drafted.heads[1] > 0 and drafted.heads[2] == 0 and drafted.heads[3] == 0);
    const copied = try sharedMost(true, 0);
    try t.expect(copied.heads[0] == 0 and copied.heads[2] == 0 and copied.copied > drafted.copied);
    const fixed = try sharedMost(false, 3); // Model.lane_depth: every lane drafts, whatever the count
    for (fixed.heads) |n| try t.expect(n > 0);
}

test "drafter shared prices: a lane depth that the drafter cannot hold leaves shared_most" {
    for ([_]bool{ true, false }) |heads| {
        const most: u32 = if (heads) 2 else 1; // a drafter that drafts only alone serves 1
        const m: lanes.Model = .{ .exact_width = 8, .hidden_rows = true, .mtp = true, .speculate = true, .drafts = 4, .shared_heads = heads, .shared_most = most, .lane_depth = 3 };
        var cfg = try lanes.Config.init(a, m, 8, 7);
        defer cfg.deinit(a);
        try t.expectEqual(@as(u32, if (heads) 3 else 0), cfg.k.lane_depth);
        try t.expectEqual(if (heads) 0 else most, cfg.shared_most);
    }
}

test "drafter shared prices: a stream opening ahead of rounds past shared_most asks for no first drafts" {
    for ([_]u32{ 2, 0 }) |most| {
        const m: lanes.Model = .{ .exact_width = 8, .hidden_rows = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 4, .allocate_shared_drafts = true, .shared_most = most };
        var cfg = try lanes.Config.init(a, m, 8, 7);
        defer cfg.deinit(a);
        var target: lanes.fake.Fake = .{ .gpa = a };
        defer target.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var e = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
        defer e.deinit();
        var streams: [3]lanes.Stream = undefined;
        var opened: usize = 0;
        defer for (streams[0..opened]) |*s| s.deinit(a);
        const first = @import("open.zig").firstDepth;
        for (&streams, 0..) |*s, i| {
            s.* = try lanes.Stream.init(a, .{ .id = "abc"[i..][0..1], .prompt = &.{ 1, 2, @intCast(3 + i) }, .max_new = 40 });
            opened += 1;
            for ([_]usize{ 0, 1, 2, 3 }) |n| {
                e.arriving = &n; // the host fills `n` prompts, this one among them
                const wide = most > 0 and i + @max(1, n) > most;
                try t.expectEqual(!wide, try first(&e, s, .rule) > 0);
            }
            e.arriving = &@as(usize, 0);
            try e.addStream(s);
            try t.expectEqual(most == 0 or i < most, s.next.?.count > 0);
        }
    }
}

test "drafter shared prices: a round holds blocks only while its streams' acceptance pays for them, more the wider it is" {
    // a round takes 58 ms and 0.15 a row, one block 12: each stream of the round costs every block 0.2 tokens
    const costs = [_]@import("config.zig").Cost{ .{ .width = 1, .ms = 57.8 }, .{ .width = 64, .ms = 67.3 } };
    const holds = [_]@import("hold_price.zig").HoldCost{.{ .streams = 1, .depth = 7, .ms = 12 }};
    const m: lanes.Model = .{ .exact_width = 16, .hidden_rows = true, .batch_rows = 64, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 7, .fixed_draft_block = true, .plain_guard = false, .allocate_shared_drafts = true, .shared_costs = &costs, .hold_costs = &holds, .shared_most = 4 };
    var cfg = try lanes.Config.init(a, m, 16, 7);
    defer cfg.deinit(a);
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer e.deinit();
    const win = @import("windows.zig");
    for ([_]struct { kept: i64, drafts: [5]bool }{
        .{ .kept = 7, .drafts = .{ false, true, true, true, true } }, // whole blocks land
        .{ .kept = 1, .drafts = .{ false, true, true, true, false } }, // one draft a block
        .{ .kept = 0, .drafts = .{ false, true, false, false, false } }, // none; a lone round prices its own depth
    }) |c| for ([_]usize{ 2, 3, 4 }) |n| {
        var streams: [4]lanes.Stream = undefined;
        for (streams[0..n], 0..) |*s, i| {
            s.* = try lanes.Stream.init(a, .{ .id = "abcd"[i..][0..1], .prompt = &.{ 1, 2, @intCast(3 + i) }, .max_new = 64 });
            for (0..40) |_| try e.rule.observeDepth(win.who(s), 7, c.kept);
        }
        defer for (streams[0..n]) |*s| s.deinit(a);
        var plans: [4]win.Plan = undefined;
        for (plans[0..n], streams[0..n]) |*p, *s| p.* = .{ .stream = s, .position = 0, .kind = .none };
        var out: [4]i64 = undefined;
        try @import("shared_drafts.zig").budgets(&e, plans[0..n], (&[_]usize{ 0, 1, 2, 3 })[0..n], out[0..n]);
        for (out[0..n]) |d| try t.expectEqual(c.drafts[n], d > 0);
    };
}

test "drafter shared prices: long contexts and filling prompts raise what a round's blocks must bring, a lone stream's too" {
    const costs = [_]@import("config.zig").Cost{ .{ .width = 1, .ms = 57.8 }, .{ .width = 64, .ms = 67.3 } };
    const holds = [_]@import("hold_price.zig").HoldCost{.{ .streams = 1, .depth = 7, .ms = 12 }};
    var m: lanes.Model = .{ .exact_width = 16, .hidden_rows = true, .batch_rows = 64, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 7, .fixed_draft_block = true, .plain_guard = false, .allocate_shared_drafts = true, .shared_costs = &costs, .hold_costs = &holds, .hold_row_ms = 0.0005, .verify_row_ms = 0.0005, .shared_most = 4 };
    var target: lanes.fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: lanes.fake.FixedClock = .{};
    {
        var cfg = try lanes.Config.init(a, m, 16, 7);
        defer cfg.deinit(a);
        var e = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
        defer e.deinit();
        const win = @import("windows.zig");
        var streams: [4]lanes.Stream = undefined;
        for (&streams, 0..) |*s, i| {
            s.* = try lanes.Stream.init(a, .{ .id = "abcd"[i..][0..1], .prompt = &.{ 1, 2, @intCast(3 + i) }, .max_new = 64 });
            for (0..40) |_| try e.rule.observeDepth(win.who(s), 7, 2); // two drafts a block land
        }
        defer for (&streams) |*s| s.deinit(a);
        for ([_]struct { n: usize, position: u64, filling: usize, drafts: bool }{
            .{ .n = 4, .position = 0, .filling = 0, .drafts = true },
            .{ .n = 4, .position = 6000, .filling = 0, .drafts = false },
            .{ .n = 2, .position = 3000, .filling = 0, .drafts = true },
            .{ .n = 2, .position = 3000, .filling = 2, .drafts = false },
        }) |c| {
            e.arriving = &c.filling;
            var plans: [4]win.Plan = undefined;
            for (plans[0..c.n], streams[0..c.n]) |*p, *s| p.* = .{ .stream = s, .position = c.position, .kind = .none };
            var out: [4]i64 = undefined;
            try @import("shared_drafts.zig").budgets(&e, plans[0..c.n], (&[_]usize{ 0, 1, 2, 3 })[0..c.n], out[0..c.n]);
            for (out[0..c.n]) |d| try t.expectEqual(c.drafts, d > 0);
        }
    }
    m.hold_row_ms = 10; // this fake's few positions stand for a long context
    var cfg = try lanes.Config.init(a, m, 16, 7);
    defer cfg.deinit(a);
    var e = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
    defer e.deinit();
    var s = try lanes.Stream.init(a, .{ .id = "lone", .prompt = &.{ 1, 2, 3, 4, 5 }, .max_new = 200 });
    defer s.deinit(a);
    e.arriving = &@as(usize, 2); // the stream among them: its block would pay but for its context
    try e.addStream(&s);
    try t.expectEqual(@as(u32, 0), s.next.?.count);
    for ([_]usize{ 1, 0, 1 }) |filling| {
        e.arriving = &filling;
        for (0..3) |_| {
            try e.step();
            try t.expectEqual(filling == 0, s.next.?.count > 0);
        }
    }
}

test "drafter shared prices: a stream too near its limit for a whole block asks for one only once a first draft landed" {
    const costs = [_]@import("config.zig").Cost{ .{ .width = 1, .ms = 57.8 }, .{ .width = 64, .ms = 67.3 } };
    const holds = [_]@import("hold_price.zig").HoldCost{.{ .streams = 1, .depth = 7, .ms = 7.5 }};
    const shared = @import("shared_drafts.zig");
    for ([_]u32{ 4, 0 }) |most| {
        const m: lanes.Model = .{ .exact_width = 16, .hidden_rows = true, .batch_rows = 64, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 7, .fixed_draft_block = true, .plain_guard = false, .allocate_shared_drafts = true, .shared_costs = &costs, .hold_costs = &holds, .shared_most = most };
        var cfg = try lanes.Config.init(a, m, 16, 7);
        defer cfg.deinit(a);
        var target: lanes.fake.Fake = .{ .gpa = a };
        defer target.deinit();
        var clock: lanes.fake.FixedClock = .{};
        var e = lanes.Engine.init(a, &cfg, target.backend(), clock.clock());
        defer e.deinit();
        const win = @import("windows.zig");
        for ([_]struct { left: u32, tried: i64 = 0, kept: i64 = 0, drafts: bool }{
            .{ .left = 8, .drafts = true }, // a whole block fits
            .{ .left = 7, .drafts = false },
            .{ .left = 7, .tried = 7, .drafts = false }, // one tried, none landed
            .{ .left = 7, .tried = 1, .kept = 1, .drafts = true },
        }) |c| {
            var streams: [4]lanes.Stream = undefined;
            var plans: [4]win.Plan = undefined;
            for (&streams, &plans, 0..) |*s, *p, i| {
                s.* = try lanes.Stream.init(a, .{ .id = "abcd"[i..][0..1], .prompt = &.{ 1, 2, @intCast(3 + i) }, .max_new = c.left });
                if (c.tried > 0) try e.rule.observeDepth(win.who(s), c.tried, c.kept);
                shared.markTrimmed(win.who(s), 1, 7); // a cut grant is no landed draft
                p.* = .{ .stream = s, .position = 0, .kind = .none };
            }
            defer for (&streams) |*s| s.deinit(a);
            var out: [4]i64 = undefined;
            try shared.budgets(&e, &plans, &.{ 0, 1, 2, 3 }, &out);
            for (out) |d| try t.expectEqual(c.drafts or most == 0, d > 0); // shared_most 0: another drafter's rules
        }
        e.arriving = &@as(usize, 2);
        for ([_]u32{ 9, 8 }) |new| { // the first token takes one of the room before a stream's first block
            var s = try lanes.Stream.init(a, .{ .id = "e", .prompt = &.{ 1, 2, 7 }, .max_new = new });
            defer s.deinit(a);
            try t.expectEqual(new == 9 or most == 0, try @import("open.zig").firstDepth(&e, &s, .head) > 0);
        }
    }
}
