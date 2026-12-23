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
fn sharedMost(copies: bool) !Taken {
    const m: lanes.Model = .{ .exact_width = 8, .hidden_rows = true, .mtp = true, .speculate = true, .speculate_early = false, .drafts = 4, .allocate_shared_drafts = true, .shared_most = 2 };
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
        e.arriving = filling;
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
    const drafted = try sharedMost(false);
    try t.expect(drafted.heads[0] == 0 and drafted.heads[1] > 0 and drafted.heads[2] == 0 and drafted.heads[3] == 0);
    const copied = try sharedMost(true);
    try t.expect(copied.heads[0] == 0 and copied.heads[2] == 0 and copied.copied > drafted.copied);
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
                e.arriving = n; // the host fills `n` prompts, this one among them
                const wide = most > 0 and i + @max(1, n) > most;
                try t.expectEqual(!wide, try first(&e, s, .rule) > 0);
            }
            e.arriving = 0;
            try e.addStream(s);
            try t.expectEqual(most == 0 or i < most, s.next.?.count > 0);
        }
    }
}
