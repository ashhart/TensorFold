//! Early dynamic blocks and a long chat reuse exact message-start snapshots under the existing cache limits.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const ms = @import("prompt_message_starts.zig");
const Fake = @import("prompt_cache_fake.zig").Fake;
const fresh = @import("prompt_cache_test.zig").fresh;
const t = std.testing;
const head = 1024;
const after_a = 1536;
const after_b = 2048;
const history = after_b + 40 * 512;
const length = history + 512;
const messages = blk: {
    var out: [43]u32 = undefined;
    out[0..3].* = .{ 0, head, after_a };
    for (out[3..], 0..) |*at, i| at.* = after_b + @as(u32, @intCast(i)) * 512;
    break :blk out;
};
const rules: pc.Rules = .{ .min_prompt = 0, .chunk = 512, .lookahead = 1, .message_starts = 4, .head_message_starts = 2 };

fn tokens(a: std.mem.Allocator) ![]u32 {
    const out = try a.alloc(u32, length);
    for (out, 0..) |*v, i| v.* = @intCast((i * 7 + 3) % 65521);
    return out;
}

test "head message starts: system and tools, block A, block B, then 40 messages" {
    for ([_]u8{ 0, 2, 255 }) |count| {
        var r = rules;
        r.head_message_starts = count;
        const got = try ms.cuts(t.allocator, r, length, history, 0, &messages, &.{ head, history });
        defer t.allocator.free(got);
        const want: []const u32 = switch (count) {
            0 => &.{ 20480, 20992, 21504, 22016 },
            2 => &.{ after_a, after_b, 21504, 22016 },
            else => &.{ after_a, after_b, 2560, 3072 },
        };
        try t.expectEqualSlices(u32, want, got);
    }
}

test "head message starts: short chats deduplicate and zero total remains off" {
    const cases = [_]struct { count: u8, total: u8, want: []const u32 }{
        .{ .count = 2, .total = 4, .want = &.{ after_a, after_b } },
        .{ .count = 255, .total = 1, .want = &.{after_a} },
        .{ .count = 2, .total = 0, .want = &.{} },
    };
    for (cases) |c| {
        var r = rules;
        r.message_starts = c.total;
        r.head_message_starts = c.count;
        const got = try ms.cuts(t.allocator, r, 4096, 3072, 0, &.{ 0, head, after_a, after_a, after_b, after_b }, &.{head});
        defer t.allocator.free(got);
        try t.expectEqualSlices(u32, c.want, got);
    }
}

test "head message starts: spacing, resume, history and lookahead exclude ineligible starts" {
    var r = rules;
    r.lookahead = 600;
    const got = try ms.cuts(t.allocator, r, 5000, 6000, 1000, &.{ 900, 1000, 1100, 1256, 1300, 1600, 1800, 2200, 4300, 4500, 5900, 6000 }, &.{1700});
    defer t.allocator.free(got);
    try t.expectEqualSlices(u32, &.{ 1256, 2200, 4300 }, got);
    r.min_gap = 0;
    const unique = try ms.cuts(t.allocator, r, 5000, 6000, 1000, &.{ 1000, 1256, 1256, 2200, 2200, 4300, 4300 }, &.{2200});
    defer t.allocator.free(unique);
    try t.expectEqualSlices(u32, &.{ 1256, 4300 }, unique);
}

test "head message starts: editing block B restores block A's exact state and matches a fresh pass" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try tokens(a);
    const edited = try a.dupe(u32, prompt);
    edited[after_a + 100] +%= 1;
    for ([_]u8{ 0, 2 }) |count| {
        var r = rules;
        r.head_message_starts = count;
        var f: Fake = .{ .gpa = t.allocator };
        var s = pc.Store.init(t.allocator, f.snapshots(), r, 1 << 24);
        defer s.deinit();
        s.message_starts = &messages;
        const cold = try s.beginUser(a, prompt, history, 0, 0, &.{head}, &.{}, null, &.{});
        try t.expectEqual(fresh(prompt), f.pass(&s, prompt, cold));
        const resumed = try s.beginUser(a, edited, history, 0, 0, &.{head}, &.{}, null, &.{});
        try t.expectEqual(@as(u32, if (count == 0) head else after_a), resumed.from);
        try t.expectEqual(fresh(edited[0..resumed.from]), f.sum);
        try t.expectEqual(fresh(edited), f.pass(&s, edited, resumed));
    }
}

test "head message starts: changed lookahead token invalidates the block A snapshot" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try tokens(a);
    const edited = try a.dupe(u32, prompt);
    edited[after_a] +%= 1;
    var f: Fake = .{ .gpa = t.allocator };
    var s = pc.Store.init(t.allocator, f.snapshots(), rules, 1 << 24);
    defer s.deinit();
    s.message_starts = &messages;
    const cold = try s.beginUser(a, prompt, history, 0, 0, &.{head}, &.{}, null, &.{});
    try t.expectEqual(fresh(prompt), f.pass(&s, prompt, cold));
    const resumed = try s.beginUser(a, edited, history, 0, 0, &.{head}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, head), resumed.from);
    try t.expectEqual(fresh(edited), f.pass(&s, edited, resumed));
}

test "head message starts: memory and slot caps keep required states first" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try tokens(a);
    const required = 100 + head + 100 + history;
    const cases = [_]struct { budget: u64, most: usize, extra: []const u32 }{
        .{ .budget = required, .most = 16, .extra = &.{} },
        .{ .budget = required + 100 + after_a, .most = 16, .extra = &.{after_a} },
        .{ .budget = 1 << 24, .most = 2, .extra = &.{} },
        .{ .budget = 1 << 24, .most = 3, .extra = &.{22016} },
        .{ .budget = 1 << 24, .most = 6, .extra = &.{ after_a, after_b, 21504, 22016 } },
    };
    for (cases) |c| {
        var f: Fake = .{ .gpa = t.allocator };
        var s = pc.Store.init(t.allocator, f.snapshots(), rules, c.budget);
        defer s.deinit();
        s.most = c.most;
        s.message_starts = &messages;
        const p = try s.beginUser(a, prompt, history, 0, 0, &.{head}, &.{}, null, &.{});
        var want: std.ArrayList(u32) = .empty;
        defer want.deinit(t.allocator);
        try want.appendSlice(t.allocator, &.{ head, history });
        try want.appendSlice(t.allocator, c.extra);
        std.mem.sort(u32, want.items, {}, std.sort.asc(u32));
        try t.expectEqualSlices(u32, want.items, p.marks);
        try t.expectEqual(fresh(prompt), f.pass(&s, prompt, p));
        try t.expect(s.held + s.spare() <= c.budget);
        try t.expect(s.entries.items.len <= c.most);
    }
}
