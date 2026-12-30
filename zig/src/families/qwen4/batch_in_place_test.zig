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

test "Qwen4 frames: multi-row beginVerify skips backup copy across keep(0/1/k), abort, and parity normalization" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(T.allocator, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var fast_b: st.Backend = .{};
    var slow_b: st.Backend = .{};
    var fast = try State.open(T.allocator, &fast_b, &c, 64, 8, std.math.maxInt(u64));
    defer fast.close() catch unreachable;
    var slow = try State.open(T.allocator, &slow_b, &c, 64, 8, std.math.maxInt(u64));
    defer slow.close() catch unreachable;
    try fast.reset();
    try slow.reset();

    // From parity=0: keep(0), abort(), keep(1) do 0 copies; keep(k>1) does 1 copy (vs 2 for copying owner).
    const cases = [_]struct { r: Round, want_copies: usize, want_parity: u1 }{
        .{ .r = .{ .tokens = &.{ 1, 2, 3 }, .keep = 0 }, .want_copies = 0, .want_parity = 0 },
        .{ .r = .{ .tokens = &.{ 4, 5, 6 }, .keep = null }, .want_copies = 0, .want_parity = 0 },
        .{ .r = .{ .tokens = &.{ 7, 8, 9, 10 }, .keep = 3 }, .want_copies = 1, .want_parity = 0 },
        .{ .r = .{ .tokens = &.{ 11, 12, 13 }, .keep = 1 }, .want_copies = 0, .want_parity = 1 },
        // From parity=1: beginVerify normalizes bank 2 -> bank 0 (1 copy); keep(1) flips parity=1 (0 copies).
        .{ .r = .{ .tokens = &.{ 14, 15 }, .keep = 1 }, .want_copies = 1, .want_parity = 1 },
        // From parity=1: beginVerify normalizes (1 copy); abort() does 0 copies and leaves parity=0.
        .{ .r = .{ .tokens = &.{ 16, 17, 18 }, .keep = null }, .want_copies = 1, .want_parity = 0 },
        // Single-row delegation via beginVerify(1) does 0 copies and flips parity.
        .{ .r = .{ .tokens = &.{19}, .keep = 1 }, .want_copies = 0, .want_parity = 1 },
    };
    for (cases) |tc| {
        const before_fast = fast_b.copies;
        const before_slow = slow_b.copies;
        try step(&fast, true, tc.r);
        if (tc.r.keep) |k| try fast.keep(k) else try fast.abort();
        try T.expectEqual(tc.want_copies, fast_b.copies - before_fast);
        try T.expectEqual(tc.want_parity, fast.parityBit());

        try step(&slow, false, tc.r);
        if (tc.r.keep) |k| try slow.keep(k) else try slow.abort();
        try T.expect(slow_b.copies - before_slow >= tc.want_copies);
        try T.expectEqual(slow.pos, fast.pos);
        try T.expectEqualSlices(u32, slow.history(), fast.history());
        try T.expectEqualSlices(u8, try bytes(&slow), try bytes(&fast));
    }
    // Verify copy failure during keep(count > 1) poisons state cleanly.
    try step(&fast, true, .{ .tokens = &.{ 20, 21, 22 }, .keep = 2 });
    fast_b.fail_copy = true;
    try T.expectError(error.PlantedCopy, fast.keep(2));
    try T.expectEqual(@as(usize, 6), fast.base_pos);
    try T.expectEqual(@as(usize, 9), fast.pos);
    try T.expectError(error.Qwen4StatePhase, fast.canBegin(1));
}

test "Qwen4 frames: a cursor-flipping CUDA state verifies batched rows beside its committed frame" {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(T.allocator, @embedFile("fixtures/tiny-dense.json"), &p);
    defer c.deinit();
    var fast_b: st.Backend = .{};
    var slow_b: st.Backend = .{};
    var fast = try State.open(T.allocator, &fast_b, &c, 64, 8, std.math.maxInt(u64));
    defer fast.close() catch unreachable;
    var slow = try State.open(T.allocator, &slow_b, &c, 64, 8, std.math.maxInt(u64));
    defer slow.close() catch unreachable;
    fast.cursor.enabled = true;
    try fast.reset();
    try slow.reset();
    const plan = [_]Round{
        .{ .tokens = &.{ 1, 2, 3 }, .keep = 2 },    .{ .tokens = &.{4}, .keep = 1 },                    .{ .tokens = &.{ 5, 6, 7, 8 }, .keep = 3 },
        .{ .tokens = &.{ 9, 10 }, .keep = null },   .{ .tokens = &.{ 11, 12, 13 }, .keep = 1 },         .{ .tokens = &.{14}, .keep = 0 },
        .{ .tokens = &.{ 15, 16, 17 }, .keep = 0 }, .{ .tokens = &.{ 18, 19, 20, 21, 22 }, .keep = 5 },
    };
    for (plan) |r| {
        try step(&fast, true, r);
        if (r.keep) |k| try fast.keep(k) else try fast.abort();
        try step(&slow, false, r);
        if (r.keep) |k| try slow.keep(k) else try slow.abort();
        try T.expectEqual(slow.pos, fast.pos);
        try T.expectEqualSlices(u32, slow.history(), fast.history());
        try T.expectEqualSlices(u8, try bytes(&slow), try bytes(&fast));
    }
    try T.expect(fast_b.copies < slow_b.copies);
}
