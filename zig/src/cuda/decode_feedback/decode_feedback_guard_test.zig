//! Decode feedback guards: per-slot token words against lagged readback, fail-closed teardown, u32 position headroom.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const ring_mod = @import("ring.zig");
const session_mod = @import("session.zig");
const mock = @import("decode_feedback_mock.zig");
const MockOps = mock.MockOps;
const SimDecoder = mock.SimDecoder;
const Sess = session_mod.Session(MockOps, SimDecoder);
const RingT = ring_mod.Ring(MockOps);

const greedy = [_]session_mod.LaneSpec{.{
    .initial_token = 7,
    .initial_seq_len = 2,
    .initial_kv_pos = 2,
    .max_tokens = 8,
    .stop_token = 31,
    .seed = 9,
    .temperature = 0.0,
}};

fn tokens(shared: bool, out: []u32) !usize {
    var ops: MockOps = .{ .gpa = a };
    var model: SimDecoder = .{};
    var sess = try Sess.init(a, &ops, .{ .max_batch = 1, .max_blocks_per_seq = 4 }, 1, mock.copy_stream);
    defer sess.deinit();
    sess.ring.shared_token_word = shared;
    try sess.configureTurn(&greedy);
    try sess.runTurnPipelined(&model, 1);
    for (sess.emitted.items, 0..) |e, i| out[i] = e.token;
    return sess.emitted.items.len;
}

test "CUDA decode feedback: lagged readback copies each step's own token word, never step n+1's" {
    var sync_model: SimDecoder = .{};
    var base = try mock.runSyncBaseline(&sync_model, &greedy);
    defer base.deinit();
    var want: [8]u32 = undefined;
    for (base.emitted.items, 0..) |e, i| want[i] = e.token;
    var got: [8]u32 = undefined;
    const n = try tokens(false, &got);
    try t.expectEqualSlices(u32, want[0..base.emitted.items.len], got[0..n]);
    var raced: [8]u32 = undefined;
    const m = try tokens(true, &raced);
    try t.expect(m != base.emitted.items.len or !std.mem.eql(u32, want[0..m], raced[0..m]));
}

test "CUDA decode feedback: a failed stream drain keeps every buffer and event, and a later deinit frees them" {
    for ([_]usize{ 0, 1 }) |failing| {
        var ops: MockOps = .{ .gpa = a };
        var ring = try RingT.init(&ops, .{ .max_batch = 1, .max_blocks_per_seq = 4 }, 1, mock.copy_stream);
        try ring.seedFeedbackTokens(0, &.{3});
        try ring.stageSlotInputs(0, 0, &.{2}, &.{2}, &.{ 0, 1, 2, 3 }, false);
        try ring.markStepQueuedAndCopyD2H(0, 1);
        try t.expectEqual(@as(usize, 1), ops.queued_len);
        const live = .{ ops.live_dev, ops.live_pin, ops.live_ev };
        ops.fail_sync_stream_at = ops.sync_stream_calls + failing;
        ring.deinit();
        try t.expect(ring.retained and ring.failed);
        try t.expectEqual(live, .{ ops.live_dev, ops.live_pin, ops.live_ev });
        try t.expect(ring.slots[0].tokens_dev != null and ring.sample_done_ev != null);
        ring.deinit();
        try t.expect(!ring.retained);
        try t.expectEqual(@as(usize, 0), ops.queued_len);
        try t.expectEqual(.{ @as(usize, 0), @as(usize, 0), @as(usize, 0) }, .{ ops.live_dev, ops.live_pin, ops.live_ev });
    }
}

test "CUDA decode feedback: u32 headroom refuses a turn or step whose speculative position would overflow" {
    const max = std.math.maxInt(u32);
    try t.expect(Sess.headroom(max - 7, 6));
    try t.expect(!Sess.headroom(max - 6, 6));
    try t.expect(!Sess.headroom(max, 0));
    try t.expect(!Sess.headroom(5, max));
    for ([_]bool{ false, true }) |on_seq| {
        var ops: MockOps = .{ .gpa = a };
        var sess = try Sess.init(a, &ops, .{ .max_batch = 1, .max_blocks_per_seq = 4 }, 1, mock.copy_stream);
        defer sess.deinit();
        var spec = greedy[0];
        if (on_seq) spec.initial_seq_len = max - spec.max_tokens else spec.initial_kv_pos = max - spec.max_tokens;
        try t.expectError(error.PositionOverflow, sess.configureTurn(&.{spec}));
        try t.expect(!sess.lanes[0].active);
        if (on_seq) spec.initial_seq_len -= 1 else spec.initial_kv_pos -= 1;
        try sess.configureTurn(&.{spec});
        try t.expect(sess.lanes[0].active);
    }
    for (0..3) |field| {
        var ops: MockOps = .{ .gpa = a };
        var model: SimDecoder = .{};
        var sess = try Sess.init(a, &ops, .{ .max_batch = 1, .max_blocks_per_seq = 4 }, 1, mock.copy_stream);
        defer sess.deinit();
        try sess.configureTurn(&greedy);
        const lane = &sess.lanes[0];
        const at = switch (field) {
            0 => &lane.kv_pos,
            1 => &lane.seq_len,
            else => &lane.rng_pos,
        };
        at.* = max;
        try t.expectError(error.PositionOverflow, sess.runTurnPipelined(&model, 1));
        try t.expectEqual(@as(u32, max), at.*);
        try t.expectEqual(@as(u64, 0), sess.stats.steps_launched);
        try t.expect(!sess.ring.failed);
    }
}

test "CUDA decode feedback: init populates static block table once and configureTurn preallocates emitted without decode heap churn" {
    var ops: MockOps = .{ .gpa = a };
    var model: SimDecoder = .{};
    const specs = [_]session_mod.LaneSpec{
        .{ .initial_token = 3, .initial_seq_len = 2, .initial_kv_pos = 2, .max_tokens = 6, .stop_token = 999, .seed = 11, .temperature = 0.0 },
        .{ .initial_token = 5, .initial_seq_len = 4, .initial_kv_pos = 4, .max_tokens = 5, .stop_token = 999, .seed = 23, .temperature = 0.0 },
    };
    var sess = try Sess.init(a, &ops, .{ .max_batch = 2, .max_blocks_per_seq = 8 }, 1, mock.copy_stream);
    defer sess.deinit();

    // Block table scratch is populated once in Session.init() in exact identity order.
    for (sess.block_table_scratch, 0..) |entry, idx| {
        try t.expectEqual(@as(u32, @intCast(idx)), entry);
    }

    // OOM during configureTurn preallocation leaves existing lane state untouched.
    {
        var failing = t.FailingAllocator.init(a, .{ .fail_index = 0, .resize_fail_index = 0 });
        sess.gpa = failing.allocator();
        defer sess.gpa = a;
        try t.expectError(error.OutOfMemory, sess.configureTurn(&specs));
        try t.expect(!sess.lanes[0].active);
        try t.expect(!sess.lanes[1].active);
    }

    try sess.configureTurn(&specs);
    try t.expect(sess.emitted.capacity >= 11);

    // Hot pipelined decode loop executes with zero heap allocations after configureTurn.
    {
        var zero_alloc = t.FailingAllocator.init(a, .{ .fail_index = 0, .resize_fail_index = 0 });
        sess.gpa = zero_alloc.allocator();
        defer sess.gpa = a;
        try sess.runTurnPipelined(&model, specs.len);
        try t.expectEqual(@as(usize, 0), zero_alloc.alloc_index);
    }
    try t.expectEqual(@as(usize, 11), sess.emitted.items.len);
    for (sess.block_table_scratch, 0..) |entry, idx| {
        try t.expectEqual(@as(u32, @intCast(idx)), entry);
    }
}
