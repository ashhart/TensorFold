//! The stream's commit, loop guard and answer limits.
const std = @import("std");
const stream = @import("stream.zig");
const Stream = stream.Stream;
const Reason = stream.Reason;
const Row = @import("logprob.zig").Row;
const loop_warm_in = stream.loop_warm_in;

test "commit stops at eos and length" {
    const gpa = std.testing.allocator;
    var s = try Stream.init(gpa, .{ .id = "a", .prompt = &.{ 1, 2 }, .max_new = 3, .eos = &.{9} });
    defer s.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), try s.commit(gpa, &.{ 5, 9, 7 }, &.{}));
    try std.testing.expectEqualSlices(u32, &.{ 5, 9 }, s.emitted());
    try std.testing.expect(s.finished and s.reason == .stop);
}

test "a logprob stream lands a row with each token it lands, and refuses tokens without rows" {
    const gpa = std.testing.allocator;
    var s = try Stream.init(gpa, .{ .id = "a", .prompt = &.{ 1, 2 }, .max_new = 3, .eos = &.{9}, .logprobs = 0 });
    defer s.deinit(gpa);
    try std.testing.expectError(error.LogprobRowsMismatch, s.commit(gpa, &.{5}, &.{}));
    const rows = [_]Row{ .{ .token = 5, .logprob = -0.5 }, .{ .token = 9, .logprob = -1 }, .{ .token = 7, .logprob = -2 } };
    try std.testing.expectEqual(@as(usize, 2), try s.commit(gpa, &.{ 5, 9, 7 }, &rows));
    try std.testing.expectEqual(@as(usize, 2), s.rows.items.len);
    try std.testing.expectEqual(@as(u32, 9), s.rows.items[1].token);
}

test "answer_max limits the reply after the think block, not the reasoning" {
    const gpa = std.testing.allocator;
    var s = try Stream.init(gpa, .{ .id = "answer", .prompt = &.{1}, .max_new = 12, .think_end = 91, .answer_max = 2 });
    defer s.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 5), try s.commit(gpa, &.{ 5, 6, 7, 8, 91 }, &.{}));
    try std.testing.expect(!s.finished);
    try std.testing.expectEqual(@as(i64, 2), s.budgetLeft());
    try std.testing.expectEqual(@as(usize, 2), try s.commit(gpa, &.{ 10, 11, 12 }, &.{}));
    try std.testing.expect(s.finished);
    try std.testing.expectEqual(Reason.length, s.reason);
    var long = try Stream.init(gpa, .{ .id = "long", .prompt = &.{1}, .max_new = 4, .think_end = 91, .answer_max = 2 });
    defer long.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 4), try long.commit(gpa, &.{ 5, 6, 7, 8, 9 }, &.{}));
    try std.testing.expectEqual(Reason.length, long.reason);
}

test "think prefix: the budget counts from the end of the header, and a reply that skips it is an answer" {
    const gpa = std.testing.allocator;
    const spec: stream.Spec = .{
        .id = "p",
        .prompt = &.{1},
        .max_new = 90,
        .think_budget = 3,
        .think_close = &.{ 90, 91 },
        .think_end = 90,
        .think_prefix = &.{ 7, 8, 9 },
    };
    var s = try Stream.init(gpa, spec);
    defer s.deinit(gpa);
    // the header's three tokens, two of the thought, then the close at index 5
    try std.testing.expectEqual(@as(?usize, 5), s.thinkCut(&[_]u32{ 7, 8, 9, 20, 21, 22, 23 }));
    try std.testing.expectEqual(@as(?usize, null), s.thinkCut(&[_]u32{ 7, 8, 9, 20, 90, 22, 23 }));
    try std.testing.expectEqual(@as(?usize, null), s.thinkCut(&[_]u32{ 7, 8, 5, 20, 21, 22, 23 }));
    try std.testing.expectEqual(@as(i64, 6), s.draftRoom());
    try std.testing.expect(s.budgetWithin(6) and !s.budgetWithin(5));
    for ([_]u32{ 7, 8, 9, 20, 21 }) |t| {
        try std.testing.expect(!s.cutsNext());
        _ = try s.commit(gpa, &.{t}, &.{});
    }
    try std.testing.expect(s.cutsNext() and s.think_open and s.answer_from == null);
    for (0..3) |miss| {
        var skipped = try Stream.init(gpa, spec);
        defer skipped.deinit(gpa);
        var reply = [_]u32{ 7, 8, 9, 20, 21, 22 };
        reply[miss] = 5;
        _ = try skipped.commit(gpa, &reply, &.{});
        try std.testing.expect(!skipped.think_open and !skipped.cutsNext() and !skipped.budgetWithin(50));
        try std.testing.expectEqual(@as(?usize, 0), skipped.answer_from);
        try std.testing.expectEqual(@as(i64, 84), skipped.draftRoom());
    }
}

test "think prefix: answer_max holds a reply that skips its thought from its first token" {
    const gpa = std.testing.allocator;
    var s = try Stream.init(gpa, .{
        .id = "a",
        .prompt = &.{1},
        .max_new = 12,
        .think_end = 90,
        .think_prefix = &.{ 7, 8 },
        .answer_max = 4,
    });
    defer s.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 4), try s.commit(gpa, &.{ 7, 5, 6, 6, 6, 6 }, &.{}));
    try std.testing.expect(s.finished and s.reason == .length);
}

test "think prefix: drafted and plain rounds close one thought at one token, and never a reply that skips it" {
    const gpa = std.testing.allocator;
    const engine_test = @import("engine_test.zig");
    const fake = @import("fake.zig");
    var free: std.ArrayList(u32) = .empty; // the reply with no budget
    defer free.deinit(gpa);
    try free.appendSlice(gpa, &engine_test.p2);
    for (0..40) |_| try free.append(gpa, fake.next(free.items, null, free.items.len));
    const reply = free.items[engine_test.p2.len..];
    for (0..4) |miss| for ([_]bool{ true, false }) |drafts| { // 3: the reply opens with the whole header
        var header = [_]u32{ reply[0], reply[1], reply[2] };
        if (miss < 3) header[miss] += 1;
        var cfg = try engine_test.model();
        defer cfg.deinit(gpa);
        var target: fake.Fake = .{ .gpa = gpa };
        defer target.deinit();
        var clock: fake.FixedClock = .{};
        var engine = @import("engine.zig").Engine.init(gpa, &cfg, target.backend(), clock.clock());
        defer engine.deinit();
        var s = try Stream.init(gpa, .{
            .id = "s",
            .prompt = &engine_test.p2,
            .max_new = 40,
            .drafts = drafts,
            .think_budget = 5,
            .think_close = &.{ 90, 91, 92 },
            .think_end = 91,
            .think_prefix = &header,
            .loop_guard = true,
        });
        defer s.deinit(gpa);
        try engine.addStream(&s);
        while (engine.activeCount() > 0) try engine.step();
        const same = if (miss < 3) reply.len else header.len + 4;
        try std.testing.expectEqualSlices(u32, reply[0..same], s.emitted()[0..same]);
        if (miss == 3) try std.testing.expectEqualSlices(u32, &.{ 90, 91, 92 }, s.emitted()[same..][0..3]);
    };
}
