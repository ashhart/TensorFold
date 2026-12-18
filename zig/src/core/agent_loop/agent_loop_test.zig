//! Tests for in-flight prefix sharing and partial-edit prefix resume planning.

const std = @import("std");
const testing = std.testing;
const inflight = @import("inflight_prefix.zig");
const resume_plan = @import("partial_resume.zig");

fn fillHash(byte: u8) [32]u8 {
    return @splat(byte);
}

test "inflight: concurrent subagents coalesce and receive artifact on completion" {
    var coord = try inflight.Coordinator.init(testing.allocator, .{
        .max_active_jobs = 8,
        .max_waiters_per_job = 4,
    });
    defer coord.deinit();

    const tokens = [_]u32{ 101, 202, 303, 404, 505 };
    const layout = inflight.packKvLayoutTag(2, 16, 1, 3);
    const key = try inflight.makeKey(fillHash(0xaa), &tokens, layout);

    const r1 = try coord.joinOrStart(key, 10);
    const leader = switch (r1) {
        .leader => |t| t,
        .waiter => return error.ExpectedLeader,
    };

    const r2 = try coord.joinOrStart(key, 20);
    const w2 = switch (r2) {
        .waiter => |t| t,
        .leader => return error.ExpectedWaiter,
    };
    try testing.expectEqual(@as(usize, 0), w2.queue_pos);

    const r3 = try coord.joinOrStart(key, 30);
    const w3 = switch (r3) {
        .waiter => |t| t,
        .leader => return error.ExpectedWaiter,
    };
    try testing.expectEqual(@as(usize, 1), w3.queue_pos);

    try testing.expectError(error.DuplicateRequest, coord.joinOrStart(key, 10));
    try testing.expectError(error.DuplicateRequest, coord.joinOrStart(key, 20));

    const artifact: inflight.PrefillArtifact = .{
        .checkpoint_slot = 77,
        .model_rev_hash = key.model_rev_hash,
        .token_prefix_hash = key.token_prefix_hash,
        .prefix_len = key.prefix_len,
        .kv_layout_tag = key.kv_layout_tag,
    };

    var tiny_buf: [1]inflight.WaiterNotice = undefined;
    try testing.expectError(error.BufferTooSmall, coord.complete(leader, artifact, &tiny_buf));

    var notices: [4]inflight.WaiterNotice = undefined;
    const delivered = try coord.complete(leader, artifact, &notices);
    try testing.expectEqual(@as(usize, 2), delivered.len);
    try testing.expectEqual(@as(u64, 20), delivered[0].request_id);
    try testing.expectEqual(@as(u64, 30), delivered[1].request_id);

    const s = coord.stats();
    try testing.expectEqual(@as(usize, 0), s.active_jobs);
    try testing.expectEqual(@as(usize, 0), s.active_waiters);
    try testing.expectEqual(@as(u64, 1), s.total_completed);
    try testing.expect(!coord.cancelWaiter(w2));
    try testing.expectError(error.InvalidTicket, coord.complete(leader, artifact, &notices));
}

test "inflight: refuses coalescing on weight revision, kv layout, loop gear, or length mismatch" {
    var coord = try inflight.Coordinator.init(testing.allocator, .{});
    defer coord.deinit();

    const tokens_a = [_]u32{ 11, 22, 33, 44 };
    const tokens_b = [_]u32{ 11, 22, 33, 45 };
    const layout_a = inflight.packKvLayoutTag(1, 16, 0, 1);
    const layout_gear = inflight.packKvLayoutTag(1, 16, 2, 1);
    const layout_rec = inflight.packKvLayoutTag(1, 16, 0, 2);

    const key_base = try inflight.makeKey(fillHash(0x11), &tokens_a, layout_a);
    const key_rev = try inflight.makeKey(fillHash(0x22), &tokens_a, layout_a);
    const key_gear = try inflight.makeKey(fillHash(0x11), &tokens_a, layout_gear);
    const key_rec = try inflight.makeKey(fillHash(0x11), &tokens_a, layout_rec);
    const key_tok = try inflight.makeKey(fillHash(0x11), &tokens_b, layout_a);
    const key_len: inflight.PrefixKey = .{
        .model_rev_hash = key_base.model_rev_hash,
        .token_prefix_hash = key_base.token_prefix_hash,
        .prefix_len = key_base.prefix_len + 1,
        .kv_layout_tag = key_base.kv_layout_tag,
    };

    const keys = [_]inflight.PrefixKey{ key_base, key_rev, key_gear, key_rec, key_tok, key_len };
    var leader_base: inflight.LeaderTicket = undefined;
    for (keys, 0..) |k, idx| {
        const res = try coord.joinOrStart(k, @as(u64, idx + 1));
        switch (res) {
            .leader => |t| if (idx == 0) {
                leader_base = t;
            },
            .waiter => return error.UnexpectedCoalesce,
        }
    }
    try testing.expectEqual(@as(usize, keys.len), coord.stats().active_jobs);

    const bad_artifact: inflight.PrefillArtifact = .{
        .checkpoint_slot = 5,
        .model_rev_hash = fillHash(0x22),
        .token_prefix_hash = key_base.token_prefix_hash,
        .prefix_len = key_base.prefix_len,
        .kv_layout_tag = key_base.kv_layout_tag,
    };
    var out: [2]inflight.WaiterNotice = undefined;
    try testing.expectError(error.ArtifactMismatch, coord.complete(leader_base, bad_artifact, &out));
}

test "inflight: bounded queues, waiter detachment, leader handoff, and failure fanout" {
    var coord = try inflight.Coordinator.init(testing.allocator, .{
        .max_active_jobs = 1,
        .max_waiters_per_job = 2,
    });
    defer coord.deinit();

    const tokens = [_]u32{ 7, 8, 9 };
    const key = try inflight.makeKey(fillHash(0x01), &tokens, 99);
    const other_key = try inflight.makeKey(fillHash(0x02), &tokens, 99);

    const leader = (try coord.joinOrStart(key, 1)).leader;
    try testing.expectError(error.MaxActiveJobsReached, coord.joinOrStart(other_key, 2));

    const w1 = (try coord.joinOrStart(key, 2)).waiter;
    const w2 = (try coord.joinOrStart(key, 3)).waiter;
    try testing.expectError(error.WaiterQueueFull, coord.joinOrStart(key, 4));

    try testing.expect(coord.cancelWaiter(w1));
    try testing.expect(!coord.cancelWaiter(w1));

    const w3 = (try coord.joinOrStart(key, 4)).waiter;
    try testing.expectEqual(@as(usize, 1), w3.queue_pos);

    const handoff = try coord.cancelLeader(leader);
    const promoted = switch (handoff) {
        .promoted => |p| p,
        .abandoned => return error.ExpectedPromotion,
    };
    try testing.expectEqual(w2.waiter_id, promoted.waiter_id);
    try testing.expectEqual(@as(u64, 3), promoted.ticket.request_id);

    var out: [4]inflight.WaiterNotice = undefined;
    try testing.expectError(error.InvalidTicket, coord.fail(leader, &out));
    const failed = try coord.fail(promoted.ticket, &out);
    try testing.expectEqual(@as(usize, 1), failed.len);
    try testing.expectEqual(@as(u64, 4), failed[0].request_id);
    try testing.expect(!coord.cancelWaiter(w3));
    try testing.expectEqual(@as(u64, 1), coord.stats().total_failed);
}

test "inflight: empty prefix, invalid config, and leader abandon clean up cleanly" {
    try testing.expectError(error.InvalidConfig, inflight.Coordinator.init(testing.allocator, .{
        .max_active_jobs = 0,
    }));
    try testing.expectError(error.EmptyPrefix, inflight.makeKey(fillHash(1), &.{}, 1));

    var coord = try inflight.Coordinator.init(testing.allocator, .{
        .max_active_jobs = 2,
        .max_waiters_per_job = 0,
    });
    defer coord.deinit();

    const empty_key: inflight.PrefixKey = .{
        .model_rev_hash = fillHash(1),
        .token_prefix_hash = fillHash(2),
        .prefix_len = 0,
        .kv_layout_tag = 1,
    };
    try testing.expectError(error.EmptyPrefix, coord.joinOrStart(empty_key, 1));

    const valid_key = try inflight.makeKey(fillHash(1), &[_]u32{42}, 7);
    const leader = (try coord.joinOrStart(valid_key, 100)).leader;
    try testing.expectError(error.WaiterQueueFull, coord.joinOrStart(valid_key, 101));
    try testing.expectEqual(inflight.CancelLeaderResult.abandoned, try coord.cancelLeader(leader));
    try testing.expectEqual(@as(usize, 0), coord.stats().active_jobs);
}

test "partial resume: esc-cancel mid-prompt partial edit aligns to KV, recurrent, and UTF-8" {
    const rev = fillHash(0x55);
    const layout = inflight.packKvLayoutTag(2, 16, 1, 2);
    const prev = [_]u32{ 10, 20, 30, 40, 50, 60, 70, 80 };
    const next = [_]u32{ 10, 20, 30, 40, 50, 60, 99, 80 };

    const checkpoints = [_]resume_plan.SavedCheckpoint{
        .{ .token_pos = 2, .checkpoint_slot = 10, .model_rev_hash = rev, .kv_layout_tag = layout },
        .{ .token_pos = 4, .checkpoint_slot = 20, .model_rev_hash = rev, .kv_layout_tag = layout },
        .{ .token_pos = 5, .checkpoint_slot = 30, .model_rev_hash = rev, .kv_layout_tag = layout },
        .{ .token_pos = 6, .checkpoint_slot = 40, .model_rev_hash = rev, .kv_layout_tag = layout },
        .{ .token_pos = 8, .checkpoint_slot = 50, .model_rev_hash = rev, .kv_layout_tag = layout },
    };

    const plan = try resume_plan.planResume(testing.allocator, .{
        .previous_tokens = &prev,
        .new_tokens = &next,
        .saved_checkpoints = &checkpoints,
        .recurrent_checkpoint_positions = &[_]u32{ 6, 4, 2 },
        .utf8_boundaries = &[_]u32{ 2, 4, 5, 7, 8 },
        .model_rev_hash = rev,
        .kv_layout_tag = layout,
    });

    try testing.expectEqual(@as(u32, 4), plan.reuse_tokens);
    try testing.expectEqual(@as(u32, 4), plan.recompute_tokens);
    try testing.expectEqual(@as(?u64, 20), plan.checkpoint_slot);
    try testing.expectEqual(@as(u32, 4), plan.invalidated_tail);
    try testing.expectEqual(@as(u32, 6), plan.first_diverged_token);
    try testing.expectEqual(resume_plan.FallbackReason.none, plan.fallback_reason);
}

test "partial resume: refuses KV-only checkpoint when GDN/Mamba recurrent checkpoint is missing" {
    const rev = fillHash(0x33);
    const layout: u64 = 0x1234;
    const prev = [_]u32{ 1, 2, 3, 4, 5, 6 };
    const next = [_]u32{ 1, 2, 3, 4, 5, 9 };

    const checkpoints = [_]resume_plan.SavedCheckpoint{
        .{ .token_pos = 5, .checkpoint_slot = 55, .model_rev_hash = rev, .kv_layout_tag = layout },
        .{ .token_pos = 3, .checkpoint_slot = 33, .model_rev_hash = rev, .kv_layout_tag = layout },
    };

    const hybrid = try resume_plan.planResume(testing.allocator, .{
        .previous_tokens = &prev,
        .new_tokens = &next,
        .saved_checkpoints = &checkpoints,
        .recurrent_checkpoint_positions = &[_]u32{3},
        .utf8_boundaries = &[_]u32{ 3, 5 },
        .model_rev_hash = rev,
        .kv_layout_tag = layout,
        .require_recurrent_checkpoint = true,
    });
    try testing.expectEqual(@as(u32, 3), hybrid.reuse_tokens);
    try testing.expectEqual(@as(?u64, 33), hybrid.checkpoint_slot);

    const no_recurrent = try resume_plan.planResume(testing.allocator, .{
        .previous_tokens = &prev,
        .new_tokens = &next,
        .saved_checkpoints = &checkpoints,
        .recurrent_checkpoint_positions = &.{},
        .utf8_boundaries = &[_]u32{ 3, 5 },
        .model_rev_hash = rev,
        .kv_layout_tag = layout,
        .require_recurrent_checkpoint = true,
    });
    try testing.expectEqual(@as(u32, 0), no_recurrent.reuse_tokens);
    try testing.expectEqual(@as(u32, 6), no_recurrent.recompute_tokens);
    try testing.expectEqual(@as(?u64, null), no_recurrent.checkpoint_slot);
    try testing.expectEqual(@as(u32, 6), no_recurrent.invalidated_tail);
}

test "partial resume: enforces dropped reasoning_content boundaries and identity tags" {
    const rev = fillHash(0x44);
    const other_rev = fillHash(0x99);
    const layout: u64 = 77;
    const tokens = [_]u32{ 5, 6, 7, 8, 9, 10 };

    const checkpoints = [_]resume_plan.SavedCheckpoint{
        .{ .token_pos = 2, .checkpoint_slot = 2, .model_rev_hash = rev, .kv_layout_tag = layout, .reasoning_tag = 1 },
        .{ .token_pos = 4, .checkpoint_slot = 4, .model_rev_hash = rev, .kv_layout_tag = layout, .reasoning_tag = 1 },
        .{ .token_pos = 6, .checkpoint_slot = 6, .model_rev_hash = other_rev, .kv_layout_tag = layout, .reasoning_tag = 1 },
    };

    const dropped = try resume_plan.planResume(testing.allocator, .{
        .previous_tokens = &tokens,
        .new_tokens = &tokens,
        .saved_checkpoints = &checkpoints,
        .recurrent_checkpoint_positions = &[_]u32{ 2, 4, 6 },
        .utf8_boundaries = &[_]u32{ 2, 4, 6 },
        .model_rev_hash = rev,
        .kv_layout_tag = layout,
        .reasoning_tag = 1,
        .previous_reasoning_spans = &[_]resume_plan.ReasoningSpan{
            .{ .start_pos = 3, .end_pos = 5, .content_hash = 0xabc },
        },
        .new_reasoning_spans = &.{},
    });
    try testing.expectEqual(@as(u32, 2), dropped.reuse_tokens);
    try testing.expectEqual(@as(u32, 4), dropped.recompute_tokens);
    try testing.expectEqual(@as(?u64, 2), dropped.checkpoint_slot);
    try testing.expectEqual(@as(u32, 4), dropped.invalidated_tail);

    const tag_mismatch = try resume_plan.planResume(testing.allocator, .{
        .previous_tokens = &tokens,
        .new_tokens = &tokens,
        .saved_checkpoints = &checkpoints,
        .recurrent_checkpoint_positions = &[_]u32{ 2, 4, 6 },
        .utf8_boundaries = &[_]u32{ 2, 4, 6 },
        .model_rev_hash = rev,
        .kv_layout_tag = layout,
        .reasoning_tag = 2,
    });
    try testing.expectEqual(@as(u32, 0), tag_mismatch.reuse_tokens);
    try testing.expectEqual(@as(?u64, null), tag_mismatch.checkpoint_slot);

    const explicit_drop = try resume_plan.planResume(testing.allocator, .{
        .previous_tokens = &tokens,
        .new_tokens = &tokens,
        .saved_checkpoints = &checkpoints,
        .recurrent_checkpoint_positions = &[_]u32{ 2, 4, 6 },
        .utf8_boundaries = &[_]u32{ 2, 4, 6 },
        .model_rev_hash = rev,
        .kv_layout_tag = layout,
        .reasoning_tag = 1,
        .dropped_reasoning_pos = 0,
    });
    try testing.expectEqual(@as(u32, 0), explicit_drop.reuse_tokens);
    try testing.expectEqual(resume_plan.FallbackReason.reasoning_mismatch, explicit_drop.fallback_reason);
}

test "partial resume: edge cases for zero tokens, identical prompts, diverged 0, and overflow guards" {
    const rev = fillHash(0x77);
    const layout: u64 = 5;

    const empty = try resume_plan.planResume(testing.allocator, .{
        .previous_tokens = &.{},
        .new_tokens = &.{},
        .saved_checkpoints = &.{},
        .model_rev_hash = rev,
        .kv_layout_tag = layout,
    });
    try testing.expectEqual(@as(u32, 0), empty.reuse_tokens);
    try testing.expectEqual(@as(u32, 0), empty.recompute_tokens);
    try testing.expectEqual(@as(u32, 0), empty.invalidated_tail);
    try testing.expectEqual(@as(?u64, null), empty.checkpoint_slot);
    try testing.expectEqual(resume_plan.FallbackReason.empty_sequence, empty.fallback_reason);

    const tokens = [_]u32{ 1, 2, 3, 4 };
    const div0 = [_]u32{ 9, 2, 3, 4 };
    const cps = [_]resume_plan.SavedCheckpoint{
        .{ .token_pos = 3, .checkpoint_slot = 30, .model_rev_hash = rev, .kv_layout_tag = layout },
        .{ .token_pos = 4, .checkpoint_slot = 40, .model_rev_hash = rev, .kv_layout_tag = layout },
        .{ .token_pos = std.math.maxInt(u32), .checkpoint_slot = 999, .model_rev_hash = rev, .kv_layout_tag = layout },
    };

    const at_zero = try resume_plan.planResume(testing.allocator, .{
        .previous_tokens = &tokens,
        .new_tokens = &div0,
        .saved_checkpoints = &cps,
        .recurrent_checkpoint_positions = &[_]u32{ 3, 4 },
        .utf8_boundaries = &[_]u32{ 3, 4 },
        .model_rev_hash = rev,
        .kv_layout_tag = layout,
    });
    try testing.expectEqual(@as(u32, 0), at_zero.reuse_tokens);
    try testing.expectEqual(@as(u32, 4), at_zero.recompute_tokens);
    try testing.expectEqual(@as(u32, 4), at_zero.invalidated_tail);
    try testing.expectEqual(resume_plan.FallbackReason.diverged_at_zero, at_zero.fallback_reason);

    const identical_full = try resume_plan.planResume(testing.allocator, .{
        .previous_tokens = &tokens,
        .new_tokens = &tokens,
        .saved_checkpoints = &cps,
        .recurrent_checkpoint_positions = &[_]u32{ 3, 4, std.math.maxInt(u32) },
        .utf8_boundaries = &[_]u32{ 3, 4, std.math.maxInt(u32) },
        .model_rev_hash = rev,
        .kv_layout_tag = layout,
    });
    try testing.expectEqual(@as(u32, 4), identical_full.reuse_tokens);
    try testing.expectEqual(@as(u32, 0), identical_full.recompute_tokens);
    try testing.expectEqual(@as(u32, 0), identical_full.invalidated_tail);
    try testing.expectEqual(@as(?u64, 40), identical_full.checkpoint_slot);

    const identical_keep = try resume_plan.planResume(testing.allocator, .{
        .previous_tokens = &tokens,
        .new_tokens = &tokens,
        .saved_checkpoints = &cps,
        .recurrent_checkpoint_positions = &[_]u32{ 3, 4 },
        .utf8_boundaries = &[_]u32{ 3, 4 },
        .model_rev_hash = rev,
        .kv_layout_tag = layout,
        .keep_final_token_for_logits = true,
    });
    try testing.expectEqual(@as(u32, 3), identical_keep.reuse_tokens);
    try testing.expectEqual(@as(u32, 1), identical_keep.recompute_tokens);
    try testing.expectEqual(@as(u32, 1), identical_keep.invalidated_tail);
    try testing.expectEqual(@as(?u64, 30), identical_keep.checkpoint_slot);

    try testing.expectError(error.InvalidReasoningSpan, resume_plan.planResume(testing.allocator, .{
        .previous_tokens = &tokens,
        .new_tokens = &tokens,
        .saved_checkpoints = &cps,
        .model_rev_hash = rev,
        .kv_layout_tag = layout,
        .previous_reasoning_spans = &[_]resume_plan.ReasoningSpan{
            .{ .start_pos = 5, .end_pos = 2, .content_hash = 1 },
        },
    }));
}

fn exerciseCoordinatorOom(gpa: std.mem.Allocator) !void {
    var coord = try inflight.Coordinator.init(gpa, .{
        .max_active_jobs = 4,
        .max_waiters_per_job = 4,
    });
    defer coord.deinit();

    const tokens = [_]u32{ 1, 2, 3, 4 };
    const key = try inflight.makeKey(fillHash(0xab), &tokens, inflight.packKvLayoutTag(1, 16, 0, 1));
    const leader = (try coord.joinOrStart(key, 1)).leader;
    const w1 = (try coord.joinOrStart(key, 2)).waiter;
    _ = try coord.joinOrStart(key, 3);
    try testing.expect(coord.cancelWaiter(w1));
    const handoff = try coord.cancelLeader(leader);
    const next_leader = switch (handoff) {
        .promoted => |p| p.ticket,
        .abandoned => return error.ExpectedPromotion,
    };
    const artifact: inflight.PrefillArtifact = .{
        .checkpoint_slot = 11,
        .model_rev_hash = key.model_rev_hash,
        .token_prefix_hash = key.token_prefix_hash,
        .prefix_len = key.prefix_len,
        .kv_layout_tag = key.kv_layout_tag,
    };
    var out: [4]inflight.WaiterNotice = undefined;
    const notices = try coord.complete(next_leader, artifact, &out);
    try testing.expectEqual(@as(usize, 0), notices.len);
}

fn exerciseResumeOom(gpa: std.mem.Allocator) !void {
    const rev = fillHash(0xcd);
    const layout: u64 = 17;
    const prev = [_]u32{ 1, 2, 3, 4, 5 };
    const next = [_]u32{ 1, 2, 3, 4, 9, 10 };
    const cps = [_]resume_plan.SavedCheckpoint{
        .{ .token_pos = 2, .checkpoint_slot = 1, .model_rev_hash = rev, .kv_layout_tag = layout },
        .{ .token_pos = 4, .checkpoint_slot = 9, .model_rev_hash = rev, .kv_layout_tag = layout },
        .{ .token_pos = 4, .checkpoint_slot = 3, .model_rev_hash = rev, .kv_layout_tag = layout },
    };
    const plan = try resume_plan.planResume(gpa, .{
        .previous_tokens = &prev,
        .new_tokens = &next,
        .saved_checkpoints = &cps,
        .recurrent_checkpoint_positions = &[_]u32{ 4, 2 },
        .utf8_boundaries = &[_]u32{ 4, 2 },
        .model_rev_hash = rev,
        .kv_layout_tag = layout,
    });
    try testing.expectEqual(@as(u32, 4), plan.reuse_tokens);
    try testing.expectEqual(@as(u32, 2), plan.recompute_tokens);
    try testing.expectEqual(@as(u32, 1), plan.invalidated_tail);
    try testing.expectEqual(@as(?u64, 9), plan.checkpoint_slot);
}

test "agent loop: zero leaks on OOM and active shutdown plus asymmetric resume lengths" {
    try testing.checkAllAllocationFailures(testing.allocator, exerciseCoordinatorOom, .{});
    try testing.checkAllAllocationFailures(testing.allocator, exerciseResumeOom, .{});

    var active = try inflight.Coordinator.init(testing.allocator, .{});
    const key = try inflight.makeKey(fillHash(0xef), &[_]u32{ 1, 2 }, 3);
    _ = try active.joinOrStart(key, 1);
    _ = try active.joinOrStart(key, 2);
    active.deinit();

    const rev = fillHash(0x12);
    const prev = [_]u32{ 10, 20, 30, 40, 50 };
    const shorter = [_]u32{ 10, 20, 30 };
    const cps = [_]resume_plan.SavedCheckpoint{
        .{ .token_pos = 3, .checkpoint_slot = 8, .model_rev_hash = rev, .kv_layout_tag = 4 },
        .{ .token_pos = 5, .checkpoint_slot = 12, .model_rev_hash = rev, .kv_layout_tag = 4 },
    };
    const shrunk = try resume_plan.planResume(testing.allocator, .{
        .previous_tokens = &prev,
        .new_tokens = &shorter,
        .saved_checkpoints = &cps,
        .model_rev_hash = rev,
        .kv_layout_tag = 4,
        .require_recurrent_checkpoint = false,
        .require_utf8_boundary = false,
    });
    try testing.expectEqual(@as(u32, 3), shrunk.reuse_tokens);
    try testing.expectEqual(@as(u32, 0), shrunk.recompute_tokens);
    try testing.expectEqual(@as(u32, 2), shrunk.invalidated_tail);
    try testing.expectEqual(@as(?u64, 8), shrunk.checkpoint_slot);

    try testing.expectError(error.InvalidReasoningSpan, resume_plan.planResume(testing.allocator, .{
        .previous_tokens = &prev,
        .new_tokens = &prev,
        .saved_checkpoints = &cps,
        .model_rev_hash = rev,
        .kv_layout_tag = 4,
        .previous_reasoning_spans = &[_]resume_plan.ReasoningSpan{
            .{ .start_pos = 3, .end_pos = 4, .content_hash = 1 },
            .{ .start_pos = 1, .end_pos = 2, .content_hash = 2 },
        },
    }));
}
