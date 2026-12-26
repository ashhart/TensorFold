//! Batched one-row CUDA rounds ping-pong frames in place and leave the copying owner's exact bytes and history.
const std = @import("std");
const st = @import("state_test.zig");
const cfg = @import("config.zig");
const T = std.testing;
const State = @import("state.zig").State(st.Backend);
const Batch = @import("batch_state.zig").Batch(State);
const Round = struct { tokens: []const u32, keep: ?usize, last: bool = false };
fn step(s: *State, in_place: bool, r: Round) !void {
    var batch: Batch = .{ .items = &.{.{ .state = s, .tokens = r.tokens }}, .last_only = r.last, .in_place = in_place };
    try batch.begin();
    const cur = try s.current(.{ .bytes = s.layout.state_bytes });
    var value: u8 = cur.buffer[cur.offset];
    for (0..r.tokens.len) |i| {
        value = value *% 3 +% @as(u8, @truncate(r.tokens[i]));
        if (r.last and i + 1 < r.tokens.len) continue;
        const view = try s.row(if (r.last) 0 else i, .{ .bytes = s.layout.state_bytes });
        @memset(view.buffer[view.offset..][0..view.len], value);
    }
    try batch.captured(0);
    for (1..s.layers()) |layer| try s.captured(layer);
    try batch.advanced(r.tokens);
}
fn bytes(s: *const State) ![]const u8 {
    const v = try s.current(.{ .bytes = s.layout.state_bytes });
    return v.buffer[v.offset..][0..v.len];
}
test "Qwen4 frames: batched one-row lanes copy no frame and keep, reject and abort the copying owner's bytes" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(T.allocator, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var b: st.Backend = .{};
    var fast = try State.open(T.allocator, &b, &c, 64, 4, std.math.maxInt(u64));
    defer fast.close() catch unreachable;
    var slow = try State.open(T.allocator, &b, &c, 64, 4, std.math.maxInt(u64));
    defer slow.close() catch unreachable;
    try fast.reset();
    try slow.reset();
    const plan = [_]Round{
        .{ .tokens = &.{5}, .keep = 1 },    .{ .tokens = &.{6}, .keep = 0 },                          .{ .tokens = &.{7}, .keep = 1 },
        .{ .tokens = &.{8}, .keep = null }, .{ .tokens = &.{12}, .keep = 1 },                         .{ .tokens = &.{ 9, 10, 11 }, .keep = 2 },
        .{ .tokens = &.{13}, .keep = 1 },   .{ .tokens = &.{ 14, 15 }, .keep = null },                .{ .tokens = &.{16}, .keep = 1, .last = true },
        .{ .tokens = &.{17}, .keep = 1 },   .{ .tokens = &.{ 18, 19, 20 }, .keep = 3, .last = true }, .{ .tokens = &.{21}, .keep = 1 },
    };
    var flips: usize = 0;
    for (plan) |r| {
        const before = b.copies;
        try step(&fast, true, r);
        if (r.keep) |k| try fast.keep(k) else try fast.abort();
        if (r.tokens.len == 1) try T.expectEqual(before, b.copies);
        if (r.tokens.len == 1 and r.keep == 1) flips += 1;
        try step(&slow, false, r);
        if (r.keep) |k| try slow.keep(k) else try slow.abort();
        try T.expectEqual(@as(u1, 0), slow.parityBit());
        try T.expectEqual(slow.pos, fast.pos);
        try T.expectEqualSlices(u32, slow.history(), fast.history());
        try T.expectEqualSlices(u8, try bytes(&slow), try bytes(&fast));
        try T.expect((try bytes(&fast))[0] != 0);
    }
    try T.expect(flips >= 6);
    try T.expectEqual(@as(u1, 1), fast.parityBit());
}
