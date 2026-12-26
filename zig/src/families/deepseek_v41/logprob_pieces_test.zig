//! Piece completion selects the scored finish, prompt rows fill the first reply row, and wrappers keep capabilities.
const std = @import("std");
const lanes = @import("lanes");
const iface = @import("draft/iface.zig");
const a = std.testing.allocator;

const Target = struct {
    finishes: usize = 0,
    first_k: ?u8 = null,
    fn target(t: *Target) iface.Target {
        return .{ .ptr = t, .vtable = &table };
    }
    fn rowsTarget(t: *Target) iface.Target {
        return .{ .ptr = t, .vtable = &rows_table };
    }
    const rows_table: iface.Target.VTable = blk: {
        var v = table;
        v.prompt_rows = promptRows;
        break :blk v;
    };
    fn promptRows(p: *anyopaque, _: u32, ids: []const u32, _: ?lanes.Sampling, _: u64, _: u8, out: *std.ArrayList(lanes.logprob.Row), first: ?*lanes.logprob.Row, first_k: u8) anyerror!u32 {
        const t: *Target = @ptrCast(@alignCast(p));
        for (ids[1..]) |id| out.appendAssumeCapacity(.{ .token = id, .logprob = -0.5, .rank = 2 });
        if (first) |r| r.* = .{ .token = 17, .logprob = -1.25, .count = 1, .ids = @splat(17), .logprobs = @splat(-1.25) };
        if (first != null) t.first_k = first_k;
        return 17;
    }
    const table: iface.Target.VTable = .{ .prefill = prefill, .scored_prompt = scored, .window = window, .keep = keep, .taps = taps, .release = release, .begin = begin, .piece = piece, .finish = finish };
    fn prefill(_: *anyopaque, _: u32, _: []const u32, _: ?lanes.Sampling, _: u64) anyerror!u32 {
        return error.WrongPrefill;
    }
    fn finish(_: *anyopaque, _: u32, _: []const u32, _: ?lanes.Sampling, _: u64) anyerror!u32 {
        return error.WrongFinish;
    }
    fn scored(p: *anyopaque, _: u32, ids: []const u32, _: ?lanes.Sampling, draw: u64, k: u8, row: *lanes.logprob.Row, finishing: bool) anyerror!u32 {
        const t: *Target = @ptrCast(@alignCast(p));
        try std.testing.expect(finishing);
        try std.testing.expectEqual(@as(u64, ids.len), draw);
        try std.testing.expectEqual(@as(u8, 3), k);
        t.finishes += 1;
        row.* = .{ .token = 17, .logprob = -1.25, .count = 1, .ids = @splat(17), .logprobs = @splat(-1.25) };
        return 17;
    }
    fn begin(_: *anyopaque, _: u32, _: []const u32) anyerror!iface.Target.Begun {
        return .{};
    }
    fn piece(_: *anyopaque, _: u32, _: []const u32, _: u64, _: u64, _: bool) anyerror!void {}
    fn window(_: *anyopaque, _: []const iface.Segment, _: [][]u32) anyerror!void {}
    fn keep(_: *anyopaque, _: u32, _: []const u32) anyerror!void {}
    fn taps(_: *anyopaque, _: u32) iface.Taps {
        return .{ .address = 0, .rows = 0, .stride = 0 };
    }
    fn release(_: *anyopaque, _: u32) void {}
};

test "DeepSeek logprobs: pieces finish captures the first row before the draft handoff" {
    var target: Target = .{};
    var pass: @import("draft/drive.zig").NoDraft = .{};
    var prices = try @import("draft/costs.zig").defaults(a, 64);
    defer prices.deinit(a);
    const x = try @import("draft/lanes.zig").Lanes.init(a, target.target(), pass.pass(), prices, .{ .shape = .{}, .slots = 1 });
    defer x.deinit();
    var stream = try lanes.Stream.init(a, .{ .id = "pieces", .prompt = &.{ 3, 2, 1, 4 }, .max_new = 2, .logprobs = 3 });
    defer stream.deinit(a);
    const b = x.backend();
    _ = try b.vtable.begin.?(b.ptr, &stream);
    try b.vtable.piece.?(b.ptr, &stream, 0, 3, false);
    try b.vtable.finish.?(b.ptr, &stream);
    const row = try b.firstRow(&stream);
    try std.testing.expectEqual(@as(u32, 17), row.token);
    try std.testing.expectEqual(@as(f32, -1.25), row.logprob);
    try std.testing.expectEqual(@as(usize, 1), target.finishes);
    b.vtable.release(b.ptr, &stream);
}

test "DeepSeek logprobs: the phase wrapper preserves scored and unscored target admission" {
    var target: Target = .{};
    var timed: @import("phases_timed.zig").TimedTarget = .{ .inner = target.target(), .p = undefined, .gpa = a, .io = std.testing.io };
    try std.testing.expect(timed.target().vtable.scored_prompt != null);
    var unscored = Target.table;
    unscored.scored_prompt = null;
    timed.inner.vtable = &unscored;
    try std.testing.expect(timed.target().vtable.scored_prompt == null);
}

test "DeepSeek logprobs: a prompt-row pass fills the first reply row from the same choice when both are asked" {
    for ([_]?u8{ null, 0, 3 }) |asked| {
        var target: Target = .{};
        var pass: @import("draft/drive.zig").NoDraft = .{};
        var prices = try @import("draft/costs.zig").defaults(a, 64);
        defer prices.deinit(a);
        const x = try @import("draft/lanes.zig").Lanes.init(a, target.rowsTarget(), pass.pass(), prices, .{ .shape = .{}, .slots = 1 });
        defer x.deinit();
        const b = x.backend();
        try std.testing.expect(b.vtable.prompt_rows);
        var stream = try lanes.Stream.init(a, .{ .id = "both", .prompt = &.{ 3, 2, 1, 4 }, .max_new = 2, .logprobs = asked, .prompt_logprobs = 5 });
        defer stream.deinit(a);
        try b.prefill(&stream);
        try std.testing.expectEqual(@as(usize, 3), stream.prompt_rows.items.len);
        try std.testing.expectEqual(asked, target.first_k);
        if (asked != null) {
            const row = try b.firstRow(&stream);
            try std.testing.expectEqual(@as(u32, 17), row.token);
            try std.testing.expectEqual(@as(f32, -1.25), row.logprob);
            try std.testing.expectEqual(@as(u8, 1), row.count);
        }
        b.vtable.release(b.ptr, &stream);
    }
}

test "DeepSeek prompt rows: whole prompts and steps advertise a target's rows; the phase wrapper does not" {
    var target: Target = .{};
    var pass: @import("draft/drive.zig").NoDraft = .{};
    var prices = try @import("draft/costs.zig").defaults(a, 64);
    defer prices.deinit(a);
    for ([_]bool{ false, true }) |steps| for ([_]bool{ false, true }) |rows| {
        const tgt = if (rows) target.rowsTarget() else target.target();
        const x = try @import("draft/lanes.zig").Lanes.init(a, tgt, pass.pass(), prices, .{ .shape = .{}, .slots = 1, .steps = steps });
        defer x.deinit();
        try std.testing.expectEqual(rows, x.backend().vtable.prompt_rows);
        try std.testing.expectEqual(steps, x.backend().vtable.prefill_step != null);
    };
    var timed: @import("phases_timed.zig").TimedTarget = .{ .inner = target.rowsTarget(), .p = undefined, .gpa = a, .io = std.testing.io };
    try std.testing.expect(timed.target().vtable.prompt_rows == null);
}

test "DeepSeek prompt rows: under steps a prompt asking for them runs whole in one step, others step (#11854)" {
    var target: Target = .{};
    var pass: @import("draft/drive.zig").NoDraft = .{};
    var prices = try @import("draft/costs.zig").defaults(a, 64);
    defer prices.deinit(a);
    const x = try @import("draft/lanes.zig").Lanes.init(a, target.rowsTarget(), pass.pass(), prices, .{ .shape = .{}, .slots = 1, .steps = true, .step_rows = 1 });
    defer x.deinit();
    const b = x.backend();
    const step = b.vtable.prefill_step.?;
    // one-row steps: the scored prompt still opens in its first call, every row scored (Target.finish refuses)
    var scored = try lanes.Stream.init(a, .{ .id = "scored", .prompt = &.{ 3, 2, 1, 4 }, .max_new = 2, .prompt_logprobs = 5 });
    defer scored.deinit(a);
    try std.testing.expect(try step(b.ptr, &scored, 1));
    try std.testing.expectEqual(@as(usize, 3), scored.prompt_rows.items.len);
    for (scored.prompt_rows.items, [_]u32{ 2, 1, 4 }) |row, id| try std.testing.expectEqual(id, row.token);
    try std.testing.expectEqual(@as(u64, 4), scored.fill_at.load(.monotonic));
    b.vtable.release(b.ptr, &scored);
    // the same prompt without rows asked: a piece a call
    var plain = try lanes.Stream.init(a, .{ .id = "plain", .prompt = &.{ 3, 2, 1, 4 }, .max_new = 2 });
    defer plain.deinit(a);
    try std.testing.expect(!try step(b.ptr, &plain, 1));
    try std.testing.expectEqual(@as(u64, 1), plain.fill_at.load(.monotonic));
    try std.testing.expectEqual(@as(usize, 0), plain.prompt_rows.items.len);
    b.vtable.release(b.ptr, &plain);
}
