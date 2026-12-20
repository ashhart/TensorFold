const std = @import("std");
const t = std.testing;
const root = @import("root.zig");
const FairScheduler = root.FairScheduler;
const PriorityClass = root.PriorityClass;
const Config = root.Config;
const Admission = root.Admission;
const Telemetry = root.Telemetry;

fn finishGranted(s: *FairScheduler, admitted: Admission) !void {
    const target = admitted.next_token + admitted.granted_tokens;
    _ = try s.recordProgress(admitted.id, target);
    if (target == s.snapshot(admitted.id).?.progress.prompt_tokens) {
        _ = try s.complete(admitted.id);
    } else {
        const res = try s.preempt(admitted.id);
        try t.expectEqual(root.PreemptDisposition.requeued, res.disposition);
    }
}

test "fair scheduler: cold-start class priority prefers interactive over agent_turn over batch_prefill" {
    var s = try FairScheduler.init(t.allocator, .{ .max_queued = 8, .max_running = 1, .step_token_budget = 256 });
    defer s.deinit();
    try s.enqueue(.{ .id = 1, .class = .batch_prefill, .prompt_tokens = 128 });
    try s.enqueue(.{ .id = 2, .class = .agent_turn, .prompt_tokens = 128 });
    try s.enqueue(.{ .id = 3, .class = .interactive, .prompt_tokens = 128 });

    const first = (try s.admit()).?;
    try t.expectEqual(@as(u64, 3), first.id);
    try t.expectEqual(PriorityClass.interactive, first.class);
    try t.expectEqual(@as(u64, 128), first.granted_tokens);
    try finishGranted(&s, first);

    const second = (try s.admit()).?;
    try t.expectEqual(@as(u64, 2), second.id);
    try t.expectEqual(PriorityClass.agent_turn, second.class);
    try finishGranted(&s, second);

    const third = (try s.admit()).?;
    try t.expectEqual(@as(u64, 1), third.id);
    try t.expectEqual(PriorityClass.batch_prefill, third.class);
    try finishGranted(&s, third);

    try t.expect((try s.admit()) == null);
    try t.expectEqual(@as(usize, 0), s.totalCount());
    try t.expectEqual(@as(u64, 0), s.inFlightTokens());
}

test "fair scheduler: sustained mixed traffic shares token budget near configured class weights" {
    var s = try FairScheduler.init(t.allocator, .{
        .max_queued = 64,
        .max_running = 1,
        .step_token_budget = 256,
        .age_weight = 0,
    });
    defer s.deinit();

    var next_id: u64 = 1;
    for (0..130) |_| {
        if (s.waitingCountForClass(.interactive) == 0) {
            try s.enqueue(.{ .id = next_id, .class = .interactive, .prompt_tokens = 256 });
            next_id += 1;
        }
        if (s.waitingCountForClass(.agent_turn) == 0) {
            try s.enqueue(.{ .id = next_id, .class = .agent_turn, .prompt_tokens = 256 });
            next_id += 1;
        }
        if (s.waitingCountForClass(.batch_prefill) == 0) {
            try s.enqueue(.{ .id = next_id, .class = .batch_prefill, .prompt_tokens = 256 });
            next_id += 1;
        }
        const admitted = (try s.admit()).?;
        try finishGranted(&s, admitted);
    }

    const i_tok = s.telemetry.class_tokens_committed[PriorityClass.interactive.index()];
    const a_tok = s.telemetry.class_tokens_committed[PriorityClass.agent_turn.index()];
    const b_tok = s.telemetry.class_tokens_committed[PriorityClass.batch_prefill.index()];
    try t.expect(i_tok > a_tok);
    try t.expect(a_tok > b_tok);
    try t.expect(b_tok >= 2_048);
    try t.expect(i_tok >= b_tok * 5 and i_tok <= b_tok * 11);
    try t.expect(a_tok >= b_tok * 2 and a_tok <= b_tok * 6);
}

test "fair scheduler: max_vtime_lead bounds catch-up after long solo interactive burst" {
    const cfg: Config = .{
        .max_queued = 16,
        .max_running = 1,
        .step_token_budget = 256,
        .max_vtime_lead = 2048,
        .age_weight = 0,
    };
    var s = try FairScheduler.init(t.allocator, cfg);
    defer s.deinit();

    var id: u64 = 1;
    for (0..200) |_| {
        try s.enqueue(.{ .id = id, .class = .interactive, .prompt_tokens = 256 });
        id += 1;
        try finishGranted(&s, (try s.admit()).?);
    }
    try t.expectEqual(cfg.max_vtime_lead, s.classVtime(.interactive));

    var batch_streak: usize = 0;
    for (0..8) |_| {
        if (s.waitingCountForClass(.interactive) == 0) {
            try s.enqueue(.{ .id = id, .class = .interactive, .prompt_tokens = 256 });
            id += 1;
        }
        if (s.waitingCountForClass(.batch_prefill) == 0) {
            try s.enqueue(.{ .id = id, .class = .batch_prefill, .prompt_tokens = 256 });
            id += 1;
        }
        const admitted = (try s.admit()).?;
        try finishGranted(&s, admitted);
        if (admitted.class == .batch_prefill) batch_streak += 1 else break;
    }
    try t.expect(batch_streak >= 1 and batch_streak <= 2);
}

test "fair scheduler: bounded prefix-locality credit prefers warm turns without breaking class order" {
    var s = try FairScheduler.init(t.allocator, .{
        .max_queued = 8,
        .max_running = 1,
        .step_token_budget = 1024,
        .locality = .{ .max_credit = 128, .tokens_per_credit = 64, .hot_prefix_bonus = 32 },
    });
    defer s.deinit();

    try s.enqueue(.{ .id = 10, .class = .interactive, .prompt_tokens = 64, .warm_prefix_tokens = 0 });
    try s.enqueue(.{
        .id = 20,
        .class = .interactive,
        .prompt_tokens = 576,
        .cached_tokens = 512,
        .warm_prefix_tokens = 512,
        .prefix_hash = 0xfeedface,
    });
    try s.enqueue(.{
        .id = 30,
        .class = .batch_prefill,
        .prompt_tokens = 1_000_000,
        .warm_prefix_tokens = 1_000_000,
        .prefix_hash = 0xfeedface,
    });

    const first = (try s.admit()).?;
    try t.expectEqual(@as(u64, 20), first.id);
    try t.expectEqual(@as(u64, 8), first.locality_credit);
    try t.expectEqual(@as(u64, 1), s.telemetry.locality_boosts);
    try finishGranted(&s, first);

    try s.enqueue(.{
        .id = 25,
        .class = .interactive,
        .prompt_tokens = 64,
        .warm_prefix_tokens = 0,
        .prefix_hash = 0xfeedface,
    });
    const second = (try s.admit()).?;
    try t.expectEqual(@as(u64, 25), second.id);
    try t.expectEqual(@as(u64, 32), second.locality_credit);
    try finishGranted(&s, second);

    const third = (try s.admit()).?;
    try t.expectEqual(@as(u64, 10), third.id);
    try t.expectEqual(@as(u64, 0), third.locality_credit);
    try finishGranted(&s, third);

    const fourth = (try s.admit()).?;
    try t.expectEqual(@as(u64, 30), fourth.id);
    try t.expectEqual(@as(u64, 128), fourth.locality_credit);
    _ = try s.cancel(30);
}

fn fillSyntheticKv(kv: []u32, visits: []u8, start: usize, end: usize) void {
    for (start..end) |i| {
        const prev: u32 = if (i == 0) 0x51a7c0de else kv[i - 1];
        kv[i] = std.math.rotl(u32, prev, 9) *% 0x9e3779b9 +% @as(u32, @intCast(i));
        visits[i] += 1;
    }
}

test "fair scheduler: preempt and cancel track exact block-aligned committed progress with zero replay" {
    var reference: [95]u32 = undefined;
    var ref_visits: [95]u8 = @splat(0);
    fillSyntheticKv(&reference, &ref_visits, 0, 95);

    var resumed: [95]u32 = @splat(0);
    var visits: [95]u8 = @splat(0);

    var s = try FairScheduler.init(t.allocator, .{ .max_queued = 4, .max_running = 2, .step_token_budget = 256 });
    defer s.deinit();
    try s.enqueue(.{ .id = 7, .class = .agent_turn, .prompt_tokens = 95, .block_tokens = 16 });

    _ = (try s.admit()).?;
    var cursor: usize = 0;
    for ([_]usize{ 43, 71 }) |cut| {
        fillSyntheticKv(&resumed, &visits, cursor, cut);
        const upd = try s.recordProgress(7, cut);
        const expected_commit = cut - (cut % 16);
        try t.expectEqual(@as(u64, expected_commit), upd.committed_tokens);
        const pre = try s.preempt(7);
        try t.expectEqual(root.PreemptDisposition.requeued, pre.disposition);
        try t.expectEqual(@as(u64, expected_commit), pre.next_token);
        try t.expectEqual(@as(u64, cut - expected_commit), pre.discarded_tokens);
        try t.expectEqual(@as(u64, 0), s.inFlightTokens());
        cursor = @intCast(pre.next_token);
        const kept_visits = visits;
        @memset(resumed[cursor..], 0xdeadbeef);
        const again = (try s.admit()).?;
        try t.expectEqual(@as(u64, cursor), again.next_token);
        const next_cut: usize = if (cut == 43) 71 else 95;
        fillSyntheticKv(&resumed, &visits, cursor, next_cut);
        try t.expectEqualSlices(u8, kept_visits[0..cursor], visits[0..cursor]);
        cursor = next_cut;
    }
    _ = try s.recordProgress(7, 95);
    const done = try s.complete(7);
    try t.expectEqual(@as(u64, 95), done.committed_tokens);
    try t.expectEqualSlices(u8, std.mem.asBytes(&reference), std.mem.asBytes(&resumed));
    try t.expectEqual(@as(u64, 95), s.telemetry.tokens_committed);
    try t.expectEqual(@as(u64, 18), s.telemetry.tokens_discarded);
    for (0..95) |i| {
        const repeated = (i >= 32 and i < 43) or (i >= 64 and i < 71);
        try t.expectEqual(@as(u8, if (repeated) 2 else 1), visits[i]);
    }

    try s.enqueue(.{ .id = 8, .class = .batch_prefill, .prompt_tokens = 80, .block_tokens = 16 });
    _ = (try s.admit()).?;
    _ = try s.recordProgress(8, 39);
    const cancelled = try s.cancel(8);
    try t.expect(cancelled.was_running);
    try t.expectEqual(@as(u64, 32), cancelled.committed_tokens);
    try t.expectEqual(@as(u64, 7), cancelled.discarded_tokens);
    try t.expectEqual(@as(u64, 48), cancelled.remaining_tokens);
    try t.expectEqual(@as(usize, 0), s.totalCount());
    try t.expectEqual(@as(u64, 0), s.inFlightTokens());
}

test "fair scheduler: preempt and cancel refund unused fair-share virtual time" {
    var s = try FairScheduler.init(t.allocator, .{
        .max_queued = 4,
        .max_running = 1,
        .step_token_budget = 1024,
    });
    defer s.deinit();

    try s.enqueue(.{ .id = 1, .class = .interactive, .prompt_tokens = 1024, .block_tokens = 16 });
    _ = (try s.admit()).?;
    try t.expectEqual(@as(u64, 1024), s.classVtime(.interactive));
    _ = try s.cancel(1);
    try t.expectEqual(@as(u64, 0), s.classVtime(.interactive));

    try s.enqueue(.{ .id = 2, .class = .interactive, .prompt_tokens = 1024, .block_tokens = 16 });
    _ = (try s.admit()).?;
    _ = try s.recordProgress(2, 260);
    _ = try s.preempt(2);
    try t.expectEqual(@as(u64, 256), s.classVtime(.interactive));
    _ = try s.cancel(2);
}

test "fair scheduler: admitBatch respects token budget, zero-remaining cached prompts, and live caps" {
    var s = try FairScheduler.init(t.allocator, .{
        .max_queued = 8,
        .max_running = 4,
        .step_token_budget = 100,
    });
    defer s.deinit();

    try s.enqueue(.{ .id = 1, .class = .interactive, .prompt_tokens = 60, .block_tokens = 16 });
    try s.enqueue(.{ .id = 2, .class = .interactive, .prompt_tokens = 80, .block_tokens = 16 });
    try s.enqueue(.{ .id = 3, .class = .batch_prefill, .prompt_tokens = 32, .cached_tokens = 32, .block_tokens = 16 });
    try s.enqueue(.{ .id = 4, .class = .agent_turn, .prompt_tokens = 50, .block_tokens = 16 });

    var batch_buf: [4]Admission = undefined;
    const batch = try s.admitBatch(&batch_buf);
    try t.expectEqual(@as(usize, 3), batch.len);
    try t.expectEqual(@as(u64, 1), batch[0].id);
    try t.expectEqual(@as(u64, 60), batch[0].granted_tokens);
    try t.expectEqual(@as(u64, 2), batch[1].id);
    try t.expectEqual(@as(u64, 40), batch[1].granted_tokens);
    try t.expectEqual(@as(u64, 3), batch[2].id);
    try t.expectEqual(@as(u64, 0), batch[2].granted_tokens);
    try t.expectEqual(@as(u64, 100), s.inFlightTokens());
    try t.expectEqual(@as(u64, 0), s.availableTokenBudget());
    try t.expect((try s.admit()) == null);

    try s.setStepTokenBudget(20);
    try s.setMaxRunning(1);
    try t.expectEqual(@as(usize, 3), s.runningCount());
    try t.expectEqual(@as(u64, 0), s.availableTokenBudget());
    try t.expect((try s.admit()) == null);

    _ = try s.complete(3);
    _ = try s.cancel(1);
    _ = try s.cancel(2);
    try t.expectEqual(@as(u64, 20), s.availableTokenBudget());

    const last = (try s.admit()).?;
    try t.expectEqual(@as(u64, 4), last.id);
    try t.expectEqual(@as(u64, 20), last.granted_tokens);
    _ = try s.cancel(4);
}

test "fair scheduler: invalid configs and runtime operations fail atomically" {
    try t.expectError(error.InvalidCapacity, FairScheduler.init(t.allocator, .{ .max_queued = 0, .max_running = 1 }));
    try t.expectError(error.InvalidParallel, FairScheduler.init(t.allocator, .{ .max_queued = 2, .max_running = 0 }));
    try t.expectError(error.InvalidParallel, FairScheduler.init(t.allocator, .{ .max_queued = 2, .max_running = 3 }));
    try t.expectError(error.InvalidTokenBudget, FairScheduler.init(t.allocator, .{ .step_token_budget = 0 }));
    try t.expectError(error.InvalidFairScale, FairScheduler.init(t.allocator, .{ .fair_scale = 0 }));
    try t.expectError(error.InvalidVtimeLead, FairScheduler.init(t.allocator, .{ .max_vtime_lead = 0 }));
    try t.expectError(error.InvalidLocalityUnit, FairScheduler.init(t.allocator, .{
        .locality = .{ .tokens_per_credit = 0 },
    }));
    var bad_cfg: Config = .{};
    bad_cfg.classes[0].weight = 0;
    try t.expectError(error.InvalidClassWeight, FairScheduler.init(t.allocator, bad_cfg));
    bad_cfg = .{};
    bad_cfg.classes[1].starvation_age_ticks = 0;
    try t.expectError(error.InvalidStarvationAge, FairScheduler.init(t.allocator, bad_cfg));
    bad_cfg = .{};
    bad_cfg.classes[2].max_chunk_tokens = 0;
    try t.expectError(error.InvalidChunkCap, FairScheduler.init(t.allocator, bad_cfg));

    var s = try FairScheduler.init(t.allocator, .{ .max_queued = 1, .max_running = 1, .step_token_budget = 64 });
    defer s.deinit();

    try t.expectError(error.InvalidBlockSize, s.enqueue(.{
        .id = 1,
        .class = .interactive,
        .prompt_tokens = 64,
        .block_tokens = 0,
    }));
    try t.expectError(error.InvalidCachedTokens, s.enqueue(.{
        .id = 1,
        .class = .interactive,
        .prompt_tokens = 64,
        .cached_tokens = 5,
        .block_tokens = 16,
    }));
    try t.expectError(error.InvalidWarmPrefix, s.enqueue(.{
        .id = 1,
        .class = .interactive,
        .prompt_tokens = 64,
        .warm_prefix_tokens = 65,
    }));

    try s.enqueue(.{ .id = 1, .class = .interactive, .prompt_tokens = 128, .block_tokens = 16 });
    const waiting_snap = s.snapshot(1).?;
    try t.expectError(error.DuplicateRequest, s.enqueue(.{ .id = 1, .class = .interactive, .prompt_tokens = 16 }));
    try t.expectError(error.QueueFull, s.enqueue(.{ .id = 2, .class = .interactive, .prompt_tokens = 16 }));
    try t.expectError(error.NotRunning, s.recordProgress(1, 16));
    try t.expectError(error.NotRunning, s.preempt(1));
    try t.expectError(error.NotRunning, s.complete(1));
    try t.expectError(error.UnknownRequest, s.cancel(99));
    try t.expectError(error.InvalidParallel, s.setMaxRunning(0));
    try t.expectError(error.InvalidParallel, s.setMaxRunning(2));
    try t.expectError(error.InvalidTokenBudget, s.setStepTokenBudget(0));
    try t.expectEqualDeep(waiting_snap, s.snapshot(1).?);
    try t.expectEqualDeep(Telemetry{}, s.telemetry);

    const admitted = (try s.admit()).?;
    try t.expectEqual(@as(u64, 64), admitted.granted_tokens);
    try t.expectError(error.IncompleteRequest, s.complete(1));
    try t.expectError(error.GrantBudgetExceeded, s.recordProgress(1, 65));
    _ = try s.recordProgress(1, 32);
    try t.expectError(error.InvalidProgress, s.recordProgress(1, 31));
    try t.expectError(error.InvalidProgress, s.recordProgress(1, 129));
    _ = try s.cancel(1);
}

test "fair scheduler: hot-prefix match is still found past the 64-entry inline running set" {
    var s = try FairScheduler.init(t.allocator, .{
        .max_queued = 96,
        .max_running = 82,
        .step_token_budget = 1 << 20,
    });
    defer s.deinit();

    for (1..81) |id| {
        try s.enqueue(.{
            .id = @intCast(id),
            .class = .batch_prefill,
            .prompt_tokens = 64,
            .prefix_hash = @as(u64, @intCast(id)) * 0x9e37,
        });
    }
    for (0..80) |_| _ = (try s.admit()).?;

    const spilled_hash = @as(u64, 70) * 0x9e37;
    try s.enqueue(.{ .id = 90, .class = .batch_prefill, .prompt_tokens = 64, .prefix_hash = spilled_hash });
    try s.enqueue(.{ .id = 91, .class = .batch_prefill, .prompt_tokens = 64, .prefix_hash = 0xc01d });

    const hot = (try s.admit()).?;
    try t.expectEqual(@as(u64, 90), hot.id);
    try t.expectEqual(@as(u64, 32), hot.locality_credit);

    const cold = (try s.admit()).?;
    try t.expectEqual(@as(u64, 91), cold.id);
    try t.expectEqual(@as(u64, 0), cold.locality_credit);
}
