//! Host parity, overrun-rollback, fault-injection and negative mutation tests for decode feedback.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const policy = @import("policy.zig");
const ring_mod = @import("ring.zig");
const session_mod = @import("session.zig");
const cuda_ops = @import("cuda_ops.zig");
const mock = @import("decode_feedback_mock.zig");
const MockOps = mock.MockOps;
const SimDecoder = mock.SimDecoder;
const runSyncBaseline = mock.runSyncBaseline;

test "CUDA decode feedback: default off, and the CudaOps adapter fits the ring" {
    try t.expectEqual(false, try policy.enabled());
    const RealRing = ring_mod.Ring(cuda_ops.CudaOps);
    try t.expect(@sizeOf(RealRing) > 0);
}

test "CUDA decode feedback: checked overflow-safe layout math" {
    try t.expectError(error.InvalidConfig, ring_mod.Layout.compute(.{ .max_batch = 0, .max_blocks_per_seq = 4 }));
    try t.expectError(error.InvalidConfig, ring_mod.Layout.compute(.{ .max_batch = 4, .max_blocks_per_seq = 0 }));
    try t.expectError(error.Overflow, ring_mod.Layout.compute(.{ .max_batch = std.math.maxInt(usize), .max_blocks_per_seq = 1 }));
    try t.expectError(error.Overflow, ring_mod.Layout.compute(.{ .max_batch = 1024, .max_blocks_per_seq = std.math.maxInt(usize) / 512 }));
    const l = try ring_mod.Layout.compute(.{ .max_batch = 8, .max_blocks_per_seq = 16 });
    try t.expectEqual(@as(usize, 32), l.tokens_bytes);
    try t.expectEqual(@as(usize, 512), l.block_table_bytes);
    try t.expectEqual(@as(usize, 576), l.slot_input_bytes);
    try t.expectEqual(@as(usize, 2 * (576 + 32)), l.total_device_bytes);
    try t.expectEqual(@as(usize, 2 * (576 + 32)), l.total_pinned_bytes);
}

test "CUDA decode feedback: exact parity (=1 == =0) across greedy/seeded, batch 1/4/8, stop hit and max_tokens" {
    const batches = [_]usize{ 1, 4, 8 };
    const temps = [_]f32{ 0.0, 0.8 };
    for (batches) |batch| {
        for (temps) |temp| {
            var specs: [8]session_mod.LaneSpec = undefined;
            var sync_model: SimDecoder = .{};
            var pipe_model: SimDecoder = .{};
            for (0..batch) |i| {
                const max_toks: u32 = switch (i % 4) {
                    0 => 1,
                    1 => 5,
                    2 => 7,
                    else => 4,
                };
                specs[i] = .{
                    .initial_token = @intCast(3 + i),
                    .initial_seq_len = @intCast(2 + i),
                    .initial_kv_pos = @intCast(2 + i),
                    .max_tokens = max_toks,
                    .stop_token = @intCast(17 + (i % 5)),
                    .seed = 0x100 + i * 31,
                    .temperature = temp,
                };
                if (i == batch - 1) {
                    sync_model.forced_stop_pos[i] = specs[i].initial_kv_pos + @min(max_toks - 1, 2);
                    pipe_model.forced_stop_pos[i] = specs[i].initial_kv_pos + @min(max_toks - 1, 2);
                }
            }

            var base = try runSyncBaseline(&sync_model, specs[0..batch]);
            defer base.deinit();

            var ops: MockOps = .{ .gpa = a };
            const Sess = session_mod.Session(MockOps, SimDecoder);
            var sess = try Sess.init(a, &ops, .{ .max_batch = batch, .max_blocks_per_seq = 8 }, 1, 2);
            defer {
                sess.deinit();
                std.debug.assert(ops.live_dev == 0 and ops.live_pin == 0 and ops.live_ev == 0);
            }
            try sess.configureTurn(specs[0..batch]);
            try sess.runTurnPipelined(&pipe_model, batch);

            try t.expectEqual(base.emitted.items.len, sess.emitted.items.len);
            for (base.emitted.items, sess.emitted.items) |want, got| {
                try t.expectEqual(want.lane, got.lane);
                try t.expectEqual(want.token, got.token);
                try t.expectEqual(@as(u32, @bitCast(want.logprob)), @as(u32, @bitCast(got.logprob)));
            }
            for (0..batch) |i| {
                try t.expectEqual(base.lanes[i].seq_len, sess.lanes[i].seq_len);
                try t.expectEqual(base.lanes[i].kv_pos, sess.lanes[i].kv_pos);
                try t.expectEqual(base.lanes[i].rng_pos, sess.lanes[i].rng_pos);
                try t.expectEqualSlices(u64, &sync_model.kv[i], &pipe_model.kv[i]);
            }
            try t.expectEqual(@as(u64, 0), sess.stats.critical_path_syncs);
            try t.expect(base.syncs >= 1);
            try t.expect(sess.stats.overrun_rollbacks >= 1);
        }
    }
}

test "CUDA decode feedback: stop-overrun rollback preserves bit-exact subsequent resumed turn" {
    var sync_model: SimDecoder = .{};
    var pipe_model: SimDecoder = .{};
    sync_model.forced_stop_pos[0] = 6;
    pipe_model.forced_stop_pos[0] = 6;

    const turn1 = [_]session_mod.LaneSpec{.{
        .initial_token = 5,
        .initial_seq_len = 3,
        .initial_kv_pos = 3,
        .max_tokens = 10,
        .stop_token = 21,
        .seed = 777,
        .temperature = 0.7,
    }};

    var base1 = try runSyncBaseline(&sync_model, &turn1);
    defer base1.deinit();

    var ops: MockOps = .{ .gpa = a };
    const Sess = session_mod.Session(MockOps, SimDecoder);
    var sess = try Sess.init(a, &ops, .{ .max_batch = 1, .max_blocks_per_seq = 8 }, 1, 2);
    defer sess.deinit();
    try sess.configureTurn(&turn1);
    try sess.runTurnPipelined(&pipe_model, 1);
    try t.expect(sess.stats.overrun_rollbacks == 1);
    try t.expectEqual(base1.lanes[0].kv_pos, sess.lanes[0].kv_pos);
    try t.expectEqual(base1.lanes[0].rng_pos, sess.lanes[0].rng_pos);

    // Resumed Turn 2 starts directly at Turn 1's rolled-back KV position and sequence length.
    sync_model.forced_stop_pos[0] = null;
    pipe_model.forced_stop_pos[0] = null;
    const turn2_sync = [_]session_mod.LaneSpec{.{
        .initial_token = 9,
        .initial_seq_len = base1.lanes[0].seq_len,
        .initial_kv_pos = base1.lanes[0].kv_pos,
        .max_tokens = 6,
        .stop_token = 31,
        .seed = 777,
        .temperature = 0.7,
    }};
    const turn2_pipe = [_]session_mod.LaneSpec{.{
        .initial_token = 9,
        .initial_seq_len = sess.lanes[0].seq_len,
        .initial_kv_pos = sess.lanes[0].kv_pos,
        .max_tokens = 6,
        .stop_token = 31,
        .seed = 777,
        .temperature = 0.7,
    }};

    var base2 = try runSyncBaseline(&sync_model, &turn2_sync);
    defer base2.deinit();
    try sess.configureTurn(&turn2_pipe);
    try sess.runTurnPipelined(&pipe_model, 1);

    try t.expectEqual(base2.emitted.items.len, sess.emitted.items.len);
    for (base2.emitted.items, sess.emitted.items) |want, got| {
        try t.expectEqual(want.token, got.token);
        try t.expectEqual(@as(u32, @bitCast(want.logprob)), @as(u32, @bitCast(got.logprob)));
    }
    try t.expectEqualSlices(u64, &sync_model.kv[0], &pipe_model.kv[0]);
}

test "CUDA decode feedback: fail-closed teardown with zero leaks under injected alloc, sync and copy failures" {
    const RingT = ring_mod.Ring(MockOps);
    for (0..8) |i| {
        var ops: MockOps = .{ .gpa = a, .fail_dev_at = i };
        try t.expectError(error.OutOfDeviceMemory, RingT.init(&ops, .{ .max_batch = 2, .max_blocks_per_seq = 4 }, 1, 2));
        try t.expectEqual(@as(usize, 0), ops.live_dev);
        try t.expectEqual(@as(usize, 0), ops.live_pin);
        try t.expectEqual(@as(usize, 0), ops.live_ev);
    }
    for (0..8) |i| {
        var ops: MockOps = .{ .gpa = a, .fail_pin_at = i };
        try t.expectError(error.OutOfMemory, RingT.init(&ops, .{ .max_batch = 2, .max_blocks_per_seq = 4 }, 1, 2));
        try t.expectEqual(@as(usize, 0), ops.live_dev);
        try t.expectEqual(@as(usize, 0), ops.live_pin);
        try t.expectEqual(@as(usize, 0), ops.live_ev);
    }
    for (0..5) |i| {
        var ops: MockOps = .{ .gpa = a, .fail_ev_at = i };
        try t.expectError(error.CudaFailed, RingT.init(&ops, .{ .max_batch = 2, .max_blocks_per_seq = 4 }, 1, 2));
        try t.expectEqual(@as(usize, 0), ops.live_dev);
        try t.expectEqual(@as(usize, 0), ops.live_pin);
        try t.expectEqual(@as(usize, 0), ops.live_ev);
    }

    const Sess = session_mod.Session(MockOps, SimDecoder);
    const specs = [_]session_mod.LaneSpec{.{ .initial_token = 1, .initial_seq_len = 2, .initial_kv_pos = 2, .max_tokens = 6, .stop_token = 31, .seed = 1, .temperature = 0.0 }};
    for ([_]struct { h2d: ?usize = null, d2h: ?usize = null, sync: ?usize = null, rec: ?usize = null }{
        .{ .h2d = 2 },
        .{ .d2h = 0 },
        .{ .sync = 0 },
        .{ .rec = 1 },
    }) |fault| {
        var ops: MockOps = .{
            .gpa = a,
            .fail_h2d_at = fault.h2d,
            .fail_d2h_at = fault.d2h,
            .fail_sync_ev_at = fault.sync,
            .fail_record_ev_at = fault.rec,
        };
        var model: SimDecoder = .{};
        var sess = try Sess.init(a, &ops, .{ .max_batch = 1, .max_blocks_per_seq = 4 }, 1, 2);
        try sess.configureTurn(&specs);
        try t.expect(std.meta.isError(sess.runTurnPipelined(&model, 1)));
        try t.expect(sess.ring.failed);
        try t.expectError(error.DecodeFeedbackFailed, sess.ring.seedFeedbackTokens(0, &.{1}));
        sess.deinit();
        try t.expectEqual(@as(usize, 0), ops.live_dev);
        try t.expectEqual(@as(usize, 0), ops.live_pin);
        try t.expectEqual(@as(usize, 0), ops.live_ev);
    }
}

test "CUDA decode feedback: negative mutation controls catch missing fence, skipped rollback and corrupt ring index" {
    const Sess = session_mod.Session(MockOps, SimDecoder);
    const specs = [_]session_mod.LaneSpec{.{
        .initial_token = 4,
        .initial_seq_len = 2,
        .initial_kv_pos = 2,
        .max_tokens = 6,
        .stop_token = 20,
        .seed = 42,
        .temperature = 0.5,
    }};

    // Mutation 1: removing per-slot consumed_ev fence triggers immediate in-flight pinned slot overwrite.
    {
        var ops: MockOps = .{ .gpa = a };
        var model: SimDecoder = .{};
        var sess = try Sess.init(a, &ops, .{ .max_batch = 1, .max_blocks_per_seq = 4 }, 1, 2);
        defer sess.deinit();
        sess.mutations.skip_consumed_fence = true;
        try sess.configureTurn(&specs);
        try t.expectError(error.InFlightSlotOverwrite, sess.runTurnPipelined(&model, 1));
    }

    // Mutation 2: skipping overrun rollback causes KV/seq_len/rng_pos divergence from baseline.
    {
        var sync_model: SimDecoder = .{};
        var pipe_model: SimDecoder = .{};
        sync_model.forced_stop_pos[0] = 4;
        pipe_model.forced_stop_pos[0] = 4;
        var base = try runSyncBaseline(&sync_model, &specs);
        defer base.deinit();

        var ops: MockOps = .{ .gpa = a };
        var sess = try Sess.init(a, &ops, .{ .max_batch = 1, .max_blocks_per_seq = 4 }, 1, 2);
        defer sess.deinit();
        sess.mutations.skip_overrun_rollback = true;
        try sess.configureTurn(&specs);
        try sess.runTurnPipelined(&pipe_model, 1);
        try t.expect(sess.lanes[0].kv_pos != base.lanes[0].kv_pos);
        try t.expect(sess.lanes[0].seq_len != base.lanes[0].seq_len);
        try t.expect(pipe_model.kv[0][base.lanes[0].kv_pos] != sync_model.kv[0][base.lanes[0].kv_pos]);
    }

    // Mutation 3: corrupting slot ring index triggers immediate ring slot collision.
    {
        var ops: MockOps = .{ .gpa = a };
        var model: SimDecoder = .{};
        var sess = try Sess.init(a, &ops, .{ .max_batch = 1, .max_blocks_per_seq = 4 }, 1, 2);
        defer sess.deinit();
        sess.mutations.corrupt_slot_index = true;
        try sess.configureTurn(&specs);
        try t.expectError(error.RingSlotCollision, sess.runTurnPipelined(&model, 1));
    }
}
