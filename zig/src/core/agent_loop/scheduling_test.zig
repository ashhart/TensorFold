//! Tests for adaptive speculative draft-length control and starvation-proof SPF scheduling.

const std = @import("std");
const testing = std.testing;
const draft = @import("adaptive_draft.zig");
const spf = @import("shortest_prefill.zig");

test "adaptive draft: shape classification and initial bounds preserve exact verification" {
    try testing.expectEqual(draft.WorkloadShape.structured_tool, draft.classifyShape(.{
        .has_tool_schema = true,
        .json_grammar_active = true,
    }));
    try testing.expectEqual(draft.WorkloadShape.code_json, draft.classifyShape(.{
        .json_grammar_active = true,
    }));
    try testing.expectEqual(draft.WorkloadShape.code_json, draft.classifyShape(.{
        .code_symbol_ratio_bps = 1_600,
    }));
    try testing.expectEqual(draft.WorkloadShape.prose, draft.classifyShape(.{
        .prose_like = true,
    }));
    try testing.expectEqual(draft.WorkloadShape.unknown, draft.classifyShape(.{}));

    const cfg: draft.Config = .{ .max_draft_tokens = 10 };
    const c_tool = try draft.Controller.init(cfg, .structured_tool);
    const c_code = try draft.Controller.init(cfg, .code_json);
    const c_prose = try draft.Controller.init(cfg, .prose);
    const c_unk = try draft.Controller.init(cfg, .unknown);

    const d_tool = c_tool.nextDraft();
    const d_code = c_code.nextDraft();
    const d_prose = c_prose.nextDraft();
    const d_unk = c_unk.nextDraft();

    try testing.expect(d_tool.draft_tokens >= d_code.draft_tokens);
    try testing.expect(d_code.draft_tokens >= d_prose.draft_tokens);
    try testing.expect(d_prose.draft_tokens >= d_unk.draft_tokens);
    for ([_]draft.DraftDecision{ d_tool, d_code, d_prose, d_unk }) |d| {
        try testing.expect(d.draft_tokens <= cfg.max_draft_tokens);
        try testing.expect(d.exact_target_verify);
        try testing.expect(d.preserve_full_target_vocab);
        try testing.expect(d.strict_acceptance_criterion);
    }
}

test "adaptive draft: EWMA ramp-up, exponential rejection backoff, cooldown probe, and recovery" {
    var ctrl = try draft.Controller.init(.{
        .max_draft_tokens = 10,
        .min_active_draft_tokens = 1,
        .ewma_alpha_bps = 5_000,
        .ramp_up_threshold_bps = 7_500,
        .ramp_down_threshold_bps = 4_000,
        .disable_threshold_bps = 2_000,
        .ramp_up_streak = 2,
        .backoff_initial_rounds = 1,
        .backoff_max_rounds = 4,
        .probe_after_cooldown = 1,
    }, .code_json);

    const start_k = ctrl.nextDraft().draft_tokens;
    _ = try ctrl.observeVerify(.{ .proposed = start_k, .accepted = start_k });
    const ramped = try ctrl.observeVerify(.{ .proposed = start_k, .accepted = start_k });
    try testing.expect(ramped.draft_tokens > start_k);
    try testing.expect(ramped.draft_tokens <= 10);

    var d = try ctrl.observeVerify(.{ .proposed = ramped.draft_tokens, .accepted = 0 });
    try testing.expect(d.draft_tokens < ramped.draft_tokens);

    d = try ctrl.observeVerify(.{ .proposed = @max(@as(u16, 1), d.draft_tokens), .accepted = 0 });
    try testing.expectEqual(@as(u16, 0), d.draft_tokens);
    try testing.expectEqual(@as(u16, 1), d.cooldown_remaining);

    d = try ctrl.observeVerify(.{ .proposed = 0, .accepted = 0 });
    try testing.expectEqual(@as(u16, 1), d.draft_tokens);
    try testing.expectEqual(@as(u16, 0), d.cooldown_remaining);

    d = try ctrl.observeVerify(.{ .proposed = 1, .accepted = 0 });
    try testing.expectEqual(@as(u16, 0), d.draft_tokens);
    try testing.expectEqual(@as(u16, 2), d.cooldown_remaining);

    d = try ctrl.observeVerify(.{ .proposed = 0, .accepted = 0 });
    try testing.expectEqual(@as(u16, 0), d.draft_tokens);
    try testing.expectEqual(@as(u16, 1), d.cooldown_remaining);

    d = try ctrl.observeVerify(.{ .proposed = 0, .accepted = 0 });
    try testing.expectEqual(@as(u16, 1), d.draft_tokens);

    d = try ctrl.observeVerify(.{ .proposed = 1, .accepted = 1 });
    try testing.expectEqual(@as(u16, 0), d.cooldown_remaining);
    try testing.expect(d.draft_tokens >= 1);
    try testing.expect(d.exact_target_verify);
}

test "adaptive draft: zero max_draft_tokens, invalid configs, and leak-free controller pool" {
    var zero = try draft.Controller.init(.{ .max_draft_tokens = 0 }, .structured_tool);
    try testing.expectEqual(@as(u16, 0), zero.nextDraft().draft_tokens);
    const after = try zero.observeVerify(.{ .proposed = 0, .accepted = 0 });
    try testing.expectEqual(@as(u16, 0), after.draft_tokens);

    try testing.expectError(error.AcceptedExceedsProposed, zero.observeVerify(.{ .proposed = 2, .accepted = 3 }));
    try testing.expectError(error.InvalidConfig, draft.Controller.init(.{ .ewma_alpha_bps = 0 }, .prose));
    try testing.expectError(error.InvalidConfig, draft.Controller.init(.{ .ewma_alpha_bps = 10_001 }, .prose));
    try testing.expectError(error.InvalidConfig, draft.Controller.init(.{
        .ramp_down_threshold_bps = 8_000,
        .ramp_up_threshold_bps = 7_000,
    }, .prose));

    var pool = try draft.ControllerPool.init(testing.allocator, .{ .max_draft_tokens = 8 }, 2);
    defer pool.deinit();

    const c1 = try pool.getOrCreate(10, .code_json);
    try testing.expect(c1.nextDraft().draft_tokens > 0);
    _ = try pool.getOrCreate(20, .prose);
    try testing.expectError(error.PoolFull, pool.getOrCreate(30, .unknown));

    const dec = try pool.observe(10, .{ .proposed = 4, .accepted = 4 });
    try testing.expect(dec.exact_target_verify);
    try testing.expectError(error.UnknownRequest, pool.observe(99, .{ .proposed = 1, .accepted = 1 }));
    try testing.expect(pool.remove(10));
    try testing.expect(!pool.remove(10));
    try testing.expectEqual(@as(usize, 1), pool.count());
}

test "spf scheduler: prioritizes short tool turns over giant cold prefill without starvation" {
    var sched = try spf.Scheduler.init(testing.allocator, .{
        .parallel_limit = 1,
        .max_queued_and_running = 32,
        .aging_tokens_per_tick = 1_000,
        .max_wait_ticks = 5,
    });
    defer sched.deinit();

    try sched.enqueue(1, 65_536);
    try sched.enqueue(2, 256);
    try sched.enqueue(3, 128);

    const first = sched.dispatchNext() orelse return error.ExpectedDispatch;
    try testing.expectEqual(@as(u64, 3), first.request_id);
    try testing.expect(!first.promoted_by_aging);
    _ = try sched.complete(3);

    const second = sched.dispatchNext() orelse return error.ExpectedDispatch;
    try testing.expectEqual(@as(u64, 2), second.request_id);
    _ = try sched.complete(2);

    var next_short_id: u64 = 10;
    for (0..5) |_| {
        try sched.advanceTick(1);
        try sched.enqueue(next_short_id, 64);
        next_short_id += 1;
    }

    const aged = sched.dispatchNext() orelse return error.ExpectedDispatch;
    try testing.expectEqual(@as(u64, 1), aged.request_id);
    try testing.expect(aged.promoted_by_aging);
    try testing.expectEqual(@as(u64, 5), aged.wait_ticks);
    try testing.expectEqual(@as(u64, 5), aged.total_wait_ticks);
    try testing.expectEqual(@as(u64, 1), sched.stats().total_aging_promotions);
}

test "spf scheduler: runtime parallel ceiling updates, preemption progress, and cancel safety" {
    var sched = try spf.Scheduler.init(testing.allocator, .{
        .parallel_limit = 2,
        .max_queued_and_running = 16,
        .aging_tokens_per_tick = 256,
        .max_wait_ticks = 10,
        .max_prefill_quantum = 1_024,
    });
    defer sched.deinit();

    try testing.expectError(error.InvalidParallelLimit, sched.setParallelLimit(0));
    try testing.expectError(error.EmptyPrompt, sched.enqueue(99, 0));

    try sched.enqueue(10, 4_000);
    try sched.enqueue(20, 500);
    try sched.enqueue(30, 200);
    try testing.expectError(error.DuplicateRequest, sched.enqueue(10, 100));

    const d1 = sched.dispatchNext() orelse return error.ExpectedDispatch;
    const d2 = sched.dispatchNext() orelse return error.ExpectedDispatch;
    try testing.expectEqual(@as(u64, 30), d1.request_id);
    try testing.expectEqual(@as(u32, 200), d1.quantum_tokens);
    try testing.expectEqual(@as(u64, 20), d2.request_id);
    try testing.expectEqual(@as(?spf.DispatchDecision, null), sched.dispatchNext());

    try sched.setParallelLimit(3);
    const d3 = sched.dispatchNext() orelse return error.ExpectedDispatch;
    try testing.expectEqual(@as(u64, 10), d3.request_id);
    try testing.expectEqual(@as(u32, 1_024), d3.quantum_tokens);

    const prog = try sched.recordProgress(10, 1_500);
    try testing.expectEqual(@as(u32, 1_500), prog.committed_tokens);
    try testing.expectEqual(@as(u32, 2_500), prog.remaining_tokens);
    try testing.expectError(error.ProgressExceedsPrompt, sched.recordProgress(10, 2_501));

    try sched.setParallelLimit(2);
    try testing.expectEqual(@as(usize, 1), sched.overLimitCount());
    try testing.expectEqual(@as(?u64, 10), sched.selectPreemptVictim());

    try sched.advanceTick(4);
    const pre = try sched.preempt(10, 500);
    try testing.expectEqual(@as(u32, 2_000), pre.committed_tokens);
    try testing.expectEqual(@as(u32, 2_000), pre.remaining_tokens);
    try testing.expectEqual(@as(u32, 1), pre.preempt_count);
    try testing.expect(!pre.completed);
    try testing.expectEqual(@as(usize, 0), sched.overLimitCount());

    const cancelled_running = sched.cancel(20) orelse return error.ExpectedCancel;
    try testing.expect(cancelled_running.was_running);
    try testing.expectEqual(@as(?spf.CancelReceipt, null), sched.cancel(20));

    const resumed = sched.dispatchNext() orelse return error.ExpectedDispatch;
    try testing.expectEqual(@as(u64, 10), resumed.request_id);
    try testing.expectEqual(@as(u32, 2_000), resumed.committed_tokens);
    try testing.expectEqual(@as(u32, 2_000), resumed.remaining_tokens);
    try testing.expectEqual(@as(u64, 0), resumed.wait_ticks);
    try testing.expectEqual(@as(u64, 4), resumed.total_wait_ticks);

    const done_pre = try sched.preempt(10, 2_000);
    try testing.expect(done_pre.completed);
    try testing.expectEqual(@as(u32, 4_000), done_pre.committed_tokens);
}

test "spf scheduler: fair service under repeated positive-progress and zero-progress preemption" {
    var sched = try spf.Scheduler.init(testing.allocator, .{
        .parallel_limit = 1,
        .max_queued_and_running = 8,
        .aging_tokens_per_tick = 0,
        .max_wait_ticks = 2,
        .max_prefill_quantum = 10,
    });
    defer sched.deinit();

    try sched.enqueue(1, 100);
    const a0 = sched.dispatchNext() orelse return error.ExpectedDispatch;
    try testing.expectEqual(@as(u64, 1), a0.request_id);
    try testing.expectEqual(@as(u32, 10), a0.quantum_tokens);

    try sched.advanceTick(1);
    try sched.enqueue(2, 100);
    try testing.expectEqual(@as(?spf.YieldAdvisory, null), sched.selectDeadlineYieldVictim());

    try sched.advanceTick(2);
    try testing.expect(sched.hasStarvingWaiter());
    const advisory = sched.selectDeadlineYieldVictim() orelse return error.ExpectedYieldAdvisory;
    try testing.expectEqual(@as(u64, 1), advisory.victim_request_id);
    try testing.expectEqual(@as(u64, 2), advisory.starving_request_id);
    try testing.expectEqual(@as(u64, 2), advisory.starving_wait_ticks);

    const p_a1 = try sched.preempt(1, 1);
    try testing.expectEqual(@as(u32, 1), p_a1.committed_tokens);
    const b1 = sched.dispatchNext() orelse return error.ExpectedDispatch;
    try testing.expectEqual(@as(u64, 2), b1.request_id);
    try testing.expect(b1.promoted_by_aging);
    try testing.expectEqual(@as(u64, 2), b1.total_wait_ticks);

    try sched.advanceTick(2);
    const p_b1 = try sched.preempt(2, 2);
    try testing.expectEqual(@as(u32, 2), p_b1.committed_tokens);
    const a2 = sched.dispatchNext() orelse return error.ExpectedDispatch;
    try testing.expectEqual(@as(u64, 1), a2.request_id);
    try testing.expectEqual(@as(u32, 1), a2.committed_tokens);
    try testing.expectEqual(@as(u64, 2), a2.wait_ticks);
    try testing.expectEqual(@as(u64, 5), a2.total_wait_ticks);

    const p_a_zero = try sched.preempt(1, 0);
    try testing.expectEqual(@as(u32, 1), p_a_zero.committed_tokens);
    try sched.advanceTick(2);
    const b2 = sched.dispatchNext() orelse return error.ExpectedDispatch;
    try testing.expectEqual(@as(u64, 2), b2.request_id);
    try testing.expectEqual(@as(u32, 2), b2.committed_tokens);

    const p_b_zero = try sched.preempt(2, 0);
    try testing.expectEqual(@as(u32, 2), p_b_zero.committed_tokens);
    try sched.advanceTick(2);
    const a3 = sched.dispatchNext() orelse return error.ExpectedDispatch;
    try testing.expectEqual(@as(u64, 1), a3.request_id);
    try testing.expectEqual(@as(u32, 1), a3.committed_tokens);
}

test "spf scheduler: rejects clock overflow explicitly instead of stalling aging" {
    var sched = try spf.Scheduler.init(testing.allocator, .{
        .parallel_limit = 1,
        .max_queued_and_running = 4,
        .max_wait_ticks = 2,
    });
    defer sched.deinit();

    const near_max = std.math.maxInt(u64) - 2;
    try sched.advanceTick(near_max);
    try sched.enqueue(1, 1_000);
    try sched.advanceTick(2);
    try testing.expectEqual(std.math.maxInt(u64), sched.stats().current_tick);
    try testing.expect(sched.hasStarvingWaiter());
    try testing.expectError(error.ClockOverflow, sched.advanceTick(1));
    try testing.expectEqual(std.math.maxInt(u64), sched.stats().current_tick);
}

fn exerciseSchedulerOom(gpa: std.mem.Allocator) !void {
    var sched = try spf.Scheduler.init(gpa, .{
        .parallel_limit = 2,
        .max_queued_and_running = 8,
    });
    defer sched.deinit();
    try sched.enqueue(1, 2_048);
    try sched.enqueue(2, 128);
    const d = sched.dispatchNext() orelse return error.ExpectedDispatch;
    _ = try sched.recordProgress(d.request_id, 64);
    _ = try sched.preempt(d.request_id, 32);
    _ = sched.cancel(1);
}

fn exercisePoolOom(gpa: std.mem.Allocator) !void {
    var pool = try draft.ControllerPool.init(gpa, .{ .max_draft_tokens = 8 }, 4);
    defer pool.deinit();
    _ = try pool.getOrCreate(1, .code_json);
    _ = try pool.getOrCreate(2, .structured_tool);
    _ = try pool.observe(1, .{ .proposed = 4, .accepted = 3 });
}

test "scheduling: zero leaks under OOM injection and active teardown" {
    try testing.checkAllAllocationFailures(testing.allocator, exerciseSchedulerOom, .{});
    try testing.checkAllAllocationFailures(testing.allocator, exercisePoolOom, .{});
}

test "adaptive draft: partial acceptance steps down gently and backoff caps at backoff_max_rounds" {
    var ctrl = try draft.Controller.init(.{
        .max_draft_tokens = 8,
        .min_active_draft_tokens = 2,
        .ewma_alpha_bps = 5_000,
        .ramp_up_threshold_bps = 7_500,
        .ramp_down_threshold_bps = 4_000,
        .disable_threshold_bps = 1_500,
        .backoff_initial_rounds = 1,
        .backoff_max_rounds = 2,
    }, .prose);

    try testing.expectEqual(@as(u16, 4), ctrl.nextDraft().draft_tokens);
    var d = try ctrl.observeVerify(.{ .proposed = 4, .accepted = 1 });
    try testing.expectEqual(@as(u16, 3), d.draft_tokens);
    d = try ctrl.observeVerify(.{ .proposed = 3, .accepted = 1 });
    try testing.expectEqual(@as(u16, 2), d.draft_tokens);
    d = try ctrl.observeVerify(.{ .proposed = 2, .accepted = 1 });
    try testing.expectEqual(@as(u16, 2), d.draft_tokens);

    d = try ctrl.observeVerify(.{ .proposed = 2, .accepted = 0 });
    d = try ctrl.observeVerify(.{ .proposed = 2, .accepted = 0 });
    try testing.expectEqual(@as(u16, 1), d.cooldown_remaining);
    _ = try ctrl.observeVerify(.{ .proposed = 0, .accepted = 0 });
    d = try ctrl.observeVerify(.{ .proposed = 1, .accepted = 0 });
    try testing.expectEqual(@as(u16, 2), d.cooldown_remaining);
    _ = try ctrl.observeVerify(.{ .proposed = 0, .accepted = 0 });
    _ = try ctrl.observeVerify(.{ .proposed = 0, .accepted = 0 });
    d = try ctrl.observeVerify(.{ .proposed = 1, .accepted = 0 });
    try testing.expectEqual(@as(u16, 2), d.cooldown_remaining);
}

test "spf scheduler: smooth aging, multi-starving FIFO order, queue bounds, and state guards" {
    try testing.expectError(error.InvalidConfig, spf.Scheduler.init(testing.allocator, .{
        .parallel_limit = 0,
    }));
    try testing.expectError(error.InvalidConfig, spf.Scheduler.init(testing.allocator, .{
        .max_prefill_quantum = 0,
    }));
    var sched = try spf.Scheduler.init(testing.allocator, .{
        .parallel_limit = 1,
        .max_queued_and_running = 3,
        .aging_tokens_per_tick = 200,
        .max_wait_ticks = 6,
    });
    defer sched.deinit();

    try sched.enqueue(1, 500);
    try sched.advanceTick(2);
    try sched.enqueue(2, 250);

    try testing.expectError(error.NotRunning, sched.recordProgress(1, 10));
    try testing.expectError(error.NotRunning, sched.preempt(1, 10));
    try testing.expectError(error.NotRunning, sched.complete(1));

    const smooth = sched.dispatchNext() orelse return error.ExpectedDispatch;
    try testing.expectEqual(@as(u64, 1), smooth.request_id);
    try testing.expect(!smooth.promoted_by_aging);
    _ = try sched.complete(1);

    try sched.enqueue(3, 10_000);
    try sched.advanceTick(1);
    try sched.enqueue(4, 9_000);
    try testing.expectError(error.QueueFull, sched.enqueue(5, 100));

    try sched.advanceTick(10);
    const oldest_starving = sched.dispatchNext() orelse return error.ExpectedDispatch;
    try testing.expectEqual(@as(u64, 2), oldest_starving.request_id);
    try testing.expect(oldest_starving.promoted_by_aging);
    _ = try sched.complete(2);

    const next_starving = sched.dispatchNext() orelse return error.ExpectedDispatch;
    try testing.expectEqual(@as(u64, 3), next_starving.request_id);
    try testing.expect(next_starving.promoted_by_aging);

    const queued_cancel = sched.cancel(4) orelse return error.ExpectedCancel;
    try testing.expect(!queued_cancel.was_running);
    try testing.expectEqual(@as(u32, 0), queued_cancel.committed_tokens);
    try testing.expectEqual(@as(u32, 9_000), queued_cancel.remaining_tokens);
}

test "spf scheduler: multi-slot deadline yield picks longest-running slot and compacts service_seq" {
    var sched = try spf.Scheduler.init(testing.allocator, .{
        .parallel_limit = 2,
        .max_queued_and_running = 8,
        .aging_tokens_per_tick = 0,
        .max_wait_ticks = 2,
    });
    defer sched.deinit();

    try sched.enqueue(1, 150);
    _ = sched.dispatchNext() orelse return error.ExpectedDispatch;
    try sched.advanceTick(1);
    try sched.enqueue(2, 300);
    _ = sched.dispatchNext() orelse return error.ExpectedDispatch;
    try sched.enqueue(3, 200);
    try sched.advanceTick(2);

    const adv = sched.selectDeadlineYieldVictim() orelse return error.ExpectedYieldAdvisory;
    try testing.expectEqual(@as(u64, 1), adv.victim_request_id);
    try testing.expectEqual(@as(u64, 3), adv.starving_request_id);

    sched.service_seq = std.math.maxInt(u64);
    _ = try sched.preempt(1, 10);
    const next = sched.dispatchNext() orelse return error.ExpectedDispatch;
    try testing.expectEqual(@as(u64, 3), next.request_id);
    try testing.expect(sched.service_seq <= 4);
}
