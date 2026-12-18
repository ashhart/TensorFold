const std = @import("std");
const t = std.testing;
const root = @import("root.zig");
const FairScheduler = root.FairScheduler;
const PriorityClass = root.PriorityClass;
const Config = root.Config;
const RequestSpec = root.RequestSpec;
const Admission = root.Admission;
const PreemptDisposition = root.PreemptDisposition;

test "adversarial: batch_prefill never starves under continuous hot-prefix interactive flood" {
    var cfg: Config = .{
        .max_queued = 32,
        .max_running = 1,
        .step_token_budget = 64,
        .age_weight = 0,
        .locality = .{ .max_credit = 128, .tokens_per_credit = 1, .hot_prefix_bonus = 64 },
    };
    cfg.classes[PriorityClass.interactive.index()] = .{
        .weight = 1000,
        .priority_bias = 10_000,
        .starvation_age_ticks = 3,
        .max_chunk_tokens = 64,
    };
    cfg.classes[PriorityClass.batch_prefill.index()] = .{
        .weight = 1,
        .priority_bias = 0,
        .starvation_age_ticks = 5,
        .max_chunk_tokens = 32,
    };

    var s = try FairScheduler.init(t.allocator, cfg);
    defer s.deinit();

    try s.enqueue(.{ .id = 900, .class = .batch_prefill, .prompt_tokens = 96, .block_tokens = 16 });
    var next_interactive: u64 = 1;
    var batch_chunks: usize = 0;
    var rescued_chunks: usize = 0;
    var steps: usize = 0;
    while (s.contains(900) and steps < 64) : (steps += 1) {
        try s.enqueue(.{
            .id = next_interactive,
            .class = .interactive,
            .prompt_tokens = 1,
            .block_tokens = 1,
            .prefix_hash = 0xa11ce,
            .warm_prefix_tokens = 1,
        });
        next_interactive += 1;
        const admitted = (try s.admit()).?;
        const target = admitted.next_token + admitted.granted_tokens;
        _ = try s.recordProgress(admitted.id, target);
        if (admitted.id == 900) {
            batch_chunks += 1;
            if (admitted.rescued) rescued_chunks += 1;
            if (target == 96) {
                _ = try s.complete(900);
            } else {
                const pre = try s.preempt(900);
                try t.expectEqual(PreemptDisposition.requeued, pre.disposition);
            }
        } else {
            _ = try s.complete(admitted.id);
        }
    }
    try t.expect(!s.contains(900));
    try t.expectEqual(@as(usize, 3), batch_chunks);
    try t.expectEqual(@as(usize, 3), rescued_chunks);
    try t.expectEqual(@as(u64, 3), s.telemetry.starvation_rescues);
    try t.expect(steps <= 24);
}

test "adversarial: full-completion preempt frees slots with zero slot or budget leaks" {
    var s = try FairScheduler.init(t.allocator, .{
        .max_queued = 1,
        .max_running = 1,
        .step_token_budget = 128,
    });
    defer s.deinit();

    const cases = [_]struct { prompt: u64, cached: u64, block: u64 }{
        .{ .prompt = 64, .cached = 0, .block = 16 },
        .{ .prompt = 95, .cached = 0, .block = 16 },
        .{ .prompt = 48, .cached = 48, .block = 16 },
        .{ .prompt = 0, .cached = 0, .block = 1 },
    };

    var id: u64 = 1;
    for (0..25) |_| {
        for (cases) |c| {
            try s.enqueue(.{
                .id = id,
                .class = .agent_turn,
                .prompt_tokens = c.prompt,
                .cached_tokens = c.cached,
                .block_tokens = c.block,
            });
            const admitted = (try s.admit()).?;
            if (c.prompt > c.cached) {
                _ = try s.recordProgress(id, c.prompt);
            }
            const pre = try s.preempt(id);
            try t.expectEqual(PreemptDisposition.completed, pre.disposition);
            try t.expectEqual(c.prompt, pre.committed_tokens);
            try t.expectEqual(@as(u64, 0), pre.discarded_tokens);
            try t.expectEqual(@as(u64, 0), pre.remaining_tokens);
            try t.expectEqual(c.prompt, pre.next_token);
            try t.expect(!s.contains(id));
            try t.expectEqual(@as(usize, 0), s.totalCount());
            try t.expectEqual(@as(usize, 0), s.runningCount());
            try t.expectEqual(@as(usize, 0), s.waitingCount());
            try t.expectEqual(@as(u64, 0), s.inFlightTokens());
            try t.expectEqual(@as(u64, 128), s.availableTokenBudget());
            _ = admitted;
            id += 1;
        }
    }
    try t.expectEqual(@as(u64, 100), s.telemetry.preemptions);
    try t.expectEqual(@as(u64, 100), s.telemetry.preempt_completions);
    try t.expectEqual(@as(u64, 100), s.telemetry.completions);
    try t.expect((try s.admit()) == null);
}

test "adversarial: u64 max counter overflow preflight refuses every mutation atomically" {
    const max_u64 = std.math.maxInt(u64);
    var s = try FairScheduler.init(t.allocator, .{
        .max_queued = 4,
        .max_running = 2,
        .step_token_budget = 128,
    });
    defer s.deinit();

    try s.enqueue(.{ .id = 1, .class = .interactive, .prompt_tokens = 64, .block_tokens = 16 });
    try s.enqueue(.{ .id = 2, .class = .batch_prefill, .prompt_tokens = 64, .block_tokens = 16 });

    s.logical_tick = max_u64;
    try t.expectError(error.CounterOverflow, s.tick(1));
    try t.expectEqual(@as(u64, 0), s.snapshot(1).?.wait_ticks);
    try t.expectEqual(@as(u64, 0), s.snapshot(2).?.wait_ticks);
    s.logical_tick = 0;

    s.slots.getPtr(2).?.wait_ticks = max_u64;
    try t.expectError(error.CounterOverflow, s.tick(1));
    try t.expectEqual(@as(u64, 0), s.logical_tick);
    try t.expectEqual(@as(u64, 0), s.snapshot(1).?.wait_ticks);
    try t.expectEqual(max_u64, s.snapshot(2).?.wait_ticks);
    s.slots.getPtr(2).?.wait_ticks = 0;

    s.slots.getPtr(2).?.wait_ticks = max_u64;
    s.slots.getPtr(1).?.wait_ticks = max_u64;
    try t.expectError(error.CounterOverflow, s.admit());
    try t.expectEqual(@as(usize, 0), s.runningCount());
    try t.expectEqual(@as(u64, 0), s.inFlightTokens());
    s.slots.getPtr(1).?.wait_ticks = 0;
    s.slots.getPtr(2).?.wait_ticks = 0;

    s.telemetry.admissions = max_u64;
    try t.expectError(error.CounterOverflow, s.admit());
    try t.expectEqual(@as(usize, 0), s.runningCount());
    s.telemetry.admissions = 0;

    s.telemetry.class_admissions[PriorityClass.interactive.index()] = max_u64;
    try t.expectError(error.CounterOverflow, s.admit());
    try t.expectEqual(@as(usize, 0), s.runningCount());
    s.telemetry.class_admissions[PriorityClass.interactive.index()] = 0;

    s.telemetry.tokens_granted = max_u64 - 10;
    try t.expectError(error.CounterOverflow, s.admit());
    try t.expectEqual(@as(usize, 0), s.runningCount());
    s.telemetry.tokens_granted = 0;

    s.slots.getPtr(2).?.wait_ticks = 30;
    s.telemetry.starvation_rescues = max_u64;
    try t.expectError(error.CounterOverflow, s.admit());
    try t.expectEqual(@as(usize, 0), s.runningCount());
    s.telemetry.starvation_rescues = 0;
    s.slots.getPtr(2).?.wait_ticks = 0;

    try s.enqueue(.{ .id = 3, .class = .interactive, .prompt_tokens = 64, .warm_prefix_tokens = 64 });
    s.telemetry.locality_boosts = max_u64;
    try t.expectError(error.CounterOverflow, s.admit());
    try t.expectEqual(@as(usize, 0), s.runningCount());
    s.telemetry.locality_boosts = 0;
    _ = try s.cancel(3);
    s.telemetry.cancellations = 0;

    _ = (try s.admit()).?;

    s.telemetry.tokens_committed = max_u64 - 15;
    try t.expectError(error.CounterOverflow, s.recordProgress(1, 32));
    try t.expectEqual(@as(u64, 0), s.snapshot(1).?.progress.done_tokens);
    s.telemetry.tokens_committed = 0;

    s.telemetry.class_tokens_committed[PriorityClass.interactive.index()] = max_u64 - 15;
    try t.expectError(error.CounterOverflow, s.recordProgress(1, 32));
    try t.expectEqual(@as(u64, 0), s.snapshot(1).?.progress.done_tokens);
    s.telemetry.class_tokens_committed[PriorityClass.interactive.index()] = 0;

    _ = try s.recordProgress(1, 20);
    s.telemetry.preemptions = max_u64;
    try t.expectError(error.CounterOverflow, s.preempt(1));
    try t.expectEqual(root.State.running, s.snapshot(1).?.state);
    try t.expectEqual(@as(u64, 20), s.snapshot(1).?.progress.done_tokens);
    s.telemetry.preemptions = 0;

    s.telemetry.tokens_discarded = max_u64 - 2;
    try t.expectError(error.CounterOverflow, s.preempt(1));
    try t.expectEqual(root.State.running, s.snapshot(1).?.state);
    try t.expectError(error.CounterOverflow, s.cancel(1));
    try t.expectEqual(root.State.running, s.snapshot(1).?.state);
    s.telemetry.tokens_discarded = 0;

    s.telemetry.tokens_preserved = max_u64 - 10;
    try t.expectError(error.CounterOverflow, s.preempt(1));
    try t.expectEqual(root.State.running, s.snapshot(1).?.state);
    s.telemetry.tokens_preserved = 0;

    _ = try s.recordProgress(1, 64);
    s.telemetry.completions = max_u64;
    try t.expectError(error.CounterOverflow, s.complete(1));
    try t.expectEqual(root.State.running, s.snapshot(1).?.state);
    try t.expectError(error.CounterOverflow, s.preempt(1));
    try t.expectEqual(root.State.running, s.snapshot(1).?.state);
    s.telemetry.completions = 0;

    s.telemetry.preempt_completions = max_u64;
    try t.expectError(error.CounterOverflow, s.preempt(1));
    try t.expectEqual(root.State.running, s.snapshot(1).?.state);
    s.telemetry.preempt_completions = 0;

    s.telemetry.cancellations = max_u64;
    try t.expectError(error.CounterOverflow, s.cancel(2));
    try t.expect(s.contains(2));
    s.telemetry.cancellations = 0;

    _ = try s.preempt(1);
    _ = try s.cancel(2);
    try t.expectEqual(@as(usize, 0), s.totalCount());
}

fn runCohort(order: []const usize, specs: []const RequestSpec, out: *[64]Admission) !struct {
    count: usize,
    telemetry: root.Telemetry,
} {
    var cfg: Config = .{
        .max_queued = 32,
        .max_running = 2,
        .step_token_budget = 192,
    };
    cfg.classes[PriorityClass.interactive.index()].max_chunk_tokens = 128;
    cfg.classes[PriorityClass.agent_turn.index()].max_chunk_tokens = 96;
    cfg.classes[PriorityClass.batch_prefill.index()].max_chunk_tokens = 64;
    cfg.classes[PriorityClass.batch_prefill.index()].starvation_age_ticks = 4;

    var s = try FairScheduler.init(t.allocator, cfg);
    defer s.deinit();
    for (order) |idx| try s.enqueue(specs[idx]);

    var n: usize = 0;
    while (s.totalCount() > 0) {
        var batch: [2]Admission = undefined;
        const admitted = try s.admitBatch(&batch);
        try t.expect(admitted.len > 0);
        for (admitted) |adm| {
            out[n] = adm;
            n += 1;
        }
        for (admitted) |adm| {
            const target = adm.next_token + adm.granted_tokens;
            const total = s.snapshot(adm.id).?.progress.prompt_tokens;
            if (target == total) {
                _ = try s.recordProgress(adm.id, target);
                _ = try s.complete(adm.id);
            } else {
                const cut = @min(target, adm.next_token + 41);
                _ = try s.recordProgress(adm.id, cut);
                _ = try s.preempt(adm.id);
            }
        }
    }
    return .{ .count = n, .telemetry = s.telemetry };
}

test "adversarial: 100% insertion-order permutation invariance across all 24 tie orders and mixed cohorts" {
    const tie_specs = [_]RequestSpec{
        .{ .id = 400, .class = .agent_turn, .prompt_tokens = 64, .warm_prefix_tokens = 32 },
        .{ .id = 100, .class = .agent_turn, .prompt_tokens = 64, .warm_prefix_tokens = 32 },
        .{ .id = 300, .class = .agent_turn, .prompt_tokens = 64, .warm_prefix_tokens = 32 },
        .{ .id = 200, .class = .agent_turn, .prompt_tokens = 64, .warm_prefix_tokens = 32 },
    };

    var perms: [24][4]usize = undefined;
    var p_count: usize = 0;
    for (0..4) |a| {
        for (0..4) |b| {
            if (b == a) continue;
            for (0..4) |c| {
                if (c == a or c == b) continue;
                const d = 6 - a - b - c;
                perms[p_count] = .{ a, b, c, d };
                p_count += 1;
            }
        }
    }
    try t.expectEqual(@as(usize, 24), p_count);

    var ref_log: [64]Admission = undefined;
    const ref_res = try runCohort(&perms[0], &tie_specs, &ref_log);
    try t.expectEqual(@as(usize, 4), ref_res.count);
    for ([_]u64{ 100, 200, 300, 400 }, 0..) |want_id, i| {
        try t.expectEqual(want_id, ref_log[i].id);
    }

    for (perms[1..]) |perm| {
        var log: [64]Admission = undefined;
        const res = try runCohort(&perm, &tie_specs, &log);
        try t.expectEqual(ref_res.count, res.count);
        try t.expectEqualSlices(Admission, ref_log[0..ref_res.count], log[0..res.count]);
        try t.expectEqualDeep(ref_res.telemetry, res.telemetry);
    }

    const mixed_specs = [_]RequestSpec{
        .{ .id = 11, .class = .interactive, .prompt_tokens = 128, .prefix_hash = 0x1111, .warm_prefix_tokens = 64 },
        .{ .id = 12, .class = .interactive, .prompt_tokens = 128, .prefix_hash = 0x1111, .warm_prefix_tokens = 64 },
        .{ .id = 13, .class = .interactive, .prompt_tokens = 96, .warm_prefix_tokens = 0 },
        .{ .id = 21, .class = .agent_turn, .prompt_tokens = 160, .prefix_hash = 0x2222, .warm_prefix_tokens = 128 },
        .{ .id = 22, .class = .agent_turn, .prompt_tokens = 160, .prefix_hash = 0x2222, .warm_prefix_tokens = 128 },
        .{ .id = 23, .class = .agent_turn, .prompt_tokens = 80, .warm_prefix_tokens = 0 },
        .{ .id = 31, .class = .batch_prefill, .prompt_tokens = 192, .warm_prefix_tokens = 128 },
        .{ .id = 32, .class = .batch_prefill, .prompt_tokens = 192, .warm_prefix_tokens = 0 },
    };

    const mixed_orders = [_][8]usize{
        .{ 0, 1, 2, 3, 4, 5, 6, 7 },
        .{ 7, 6, 5, 4, 3, 2, 1, 0 },
        .{ 4, 0, 7, 2, 5, 1, 6, 3 },
        .{ 6, 3, 1, 7, 0, 4, 2, 5 },
        .{ 2, 5, 0, 6, 3, 7, 4, 1 },
    };

    var mixed_ref_log: [64]Admission = undefined;
    const mixed_ref = try runCohort(&mixed_orders[0], &mixed_specs, &mixed_ref_log);
    for (mixed_orders[1..]) |ord| {
        var log: [64]Admission = undefined;
        const res = try runCohort(&ord, &mixed_specs, &log);
        try t.expectEqual(mixed_ref.count, res.count);
        try t.expectEqualSlices(Admission, mixed_ref_log[0..mixed_ref.count], log[0..res.count]);
        try t.expectEqualDeep(mixed_ref.telemetry, res.telemetry);
    }
}

test "adversarial: deterministic mixed-workload stress preserves invariants with zero leaks" {
    var s = try FairScheduler.init(t.allocator, .{
        .max_queued = 24,
        .max_running = 4,
        .step_token_budget = 512,
    });
    defer s.deinit();

    var prng = std.Random.DefaultPrng.init(0x7f4a7c15_12345678);
    const rng = prng.random();
    var next_id: u64 = 1;
    var active_ids: [24]u64 = undefined;

    for (0..1_500) |step| {
        if (step % 2 == 0) {
            const class_roll = rng.uintLessThan(u8, 10);
            const class: PriorityClass = if (class_roll < 5)
                .interactive
            else if (class_roll < 8)
                .agent_turn
            else
                .batch_prefill;
            const prompt: u64 = 32 + rng.uintLessThan(u64, 320);
            const warm: u64 = rng.uintLessThan(u64, prompt + 1);
            const prefix: u64 = if (rng.boolean()) 0xabc0 + rng.uintLessThan(u64, 4) else 0;
            s.enqueue(.{
                .id = next_id,
                .class = class,
                .prompt_tokens = prompt,
                .block_tokens = 16,
                .prefix_hash = prefix,
                .warm_prefix_tokens = warm,
            }) catch |err| try t.expectEqual(error.QueueFull, err);
            next_id += 1;
        }
        try s.setMaxRunning(1 + (step % 4));
        try s.setStepTokenBudget(128 + @as(u64, step % 4) * 128);
        if (step % 5 == 0) try s.tick(1);

        var batch_buf: [4]Admission = undefined;
        _ = try s.admitBatch(&batch_buf);

        var active_len: usize = 0;
        for (s.slots.values()) |slot| {
            if (slot.state == .running) {
                active_ids[active_len] = slot.id;
                active_len += 1;
            }
        }
        for (active_ids[0..active_len]) |id| {
            const snap = s.snapshot(id).?;
            const limit = snap.grant_start_done + snap.active_grant_tokens;
            const action = rng.uintLessThan(u8, 6);
            if (action == 0) {
                _ = try s.cancel(id);
            } else if (action == 1) {
                const advance = @min(limit, snap.progress.done_tokens + 19);
                _ = try s.recordProgress(id, advance);
                const pre = try s.preempt(id);
                if (advance == snap.progress.prompt_tokens) {
                    try t.expectEqual(PreemptDisposition.completed, pre.disposition);
                    try t.expect(!s.contains(id));
                } else {
                    try t.expectEqual(PreemptDisposition.requeued, pre.disposition);
                }
            } else if (action <= 3) {
                _ = try s.recordProgress(id, limit);
                if (limit == snap.progress.prompt_tokens) {
                    _ = try s.complete(id);
                } else {
                    const pre = try s.preempt(id);
                    try t.expectEqual(PreemptDisposition.requeued, pre.disposition);
                }
            }
        }

        var running: usize = 0;
        var waiting: usize = 0;
        var in_flight: u64 = 0;
        for (s.slots.values()) |slot| {
            try t.expect(slot.progress.done_tokens <= slot.progress.prompt_tokens);
            try t.expect(slot.progress.committed_tokens <= slot.progress.done_tokens);
            if (slot.state == .running) {
                running += 1;
                in_flight += slot.active_grant_tokens;
            } else {
                waiting += 1;
                try t.expectEqual(slot.progress.committed_tokens, slot.progress.done_tokens);
                try t.expectEqual(@as(u64, 0), slot.active_grant_tokens);
            }
        }
        try t.expectEqual(running, s.runningCount());
        try t.expectEqual(waiting, s.waitingCount());
        try t.expectEqual(running + waiting, s.totalCount());
        try t.expectEqual(in_flight, s.inFlightTokens());
    }

    var remain_len: usize = 0;
    for (s.slots.values()) |slot| {
        active_ids[remain_len] = slot.id;
        remain_len += 1;
    }
    for (active_ids[0..remain_len]) |id| _ = try s.cancel(id);
    try t.expectEqual(@as(usize, 0), s.totalCount());
    try t.expectEqual(@as(usize, 0), s.runningCount());
    try t.expectEqual(@as(u64, 0), s.inFlightTokens());
}

test "adversarial: allocator OOM during enqueue preserves scheduler state with zero leaks" {
    var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = 1 });
    var s = try FairScheduler.init(failing.allocator(), .{
        .max_queued = 32,
        .max_running = 2,
        .step_token_budget = 256,
    });
    defer s.deinit();

    var inserted: u64 = 0;
    var saw_oom = false;
    for (1..33) |id| {
        s.enqueue(.{ .id = id, .class = .interactive, .prompt_tokens = 32 }) catch |err| {
            try t.expectEqual(error.OutOfMemory, err);
            saw_oom = true;
            break;
        };
        inserted += 1;
    }
    try t.expect(saw_oom);
    try t.expectEqual(@as(usize, @intCast(inserted)), s.totalCount());
    while (try s.admit()) |adm| {
        _ = try s.recordProgress(adm.id, adm.next_token + adm.granted_tokens);
        _ = try s.complete(adm.id);
    }
    try t.expectEqual(@as(usize, 0), s.totalCount());
}
