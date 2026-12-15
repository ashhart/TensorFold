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
