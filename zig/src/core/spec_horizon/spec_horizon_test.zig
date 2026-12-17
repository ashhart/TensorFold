const std = @import("std");
const testing = std.testing;
const spec_horizon = @import("root.zig");
const horizon = spec_horizon.horizon;
const budget = spec_horizon.checkpoint_budget;

fn targetGreedyToken(step_idx: usize) u32 {
    const x: u64 = @as(u64, step_idx) *% 6364136223846793005 +% 1442695040888963407;
    return @intCast((x >> 33) & 0xffff);
}

fn draftToken(step_idx: usize, mismatch_mod: usize) u32 {
    const exact = targetGreedyToken(step_idx);
    if (mismatch_mod != 0 and (step_idx % mismatch_mod == mismatch_mod - 1)) {
        return exact ^ 1;
    }
    return exact;
}

test "horizon validates alpha, concurrency, depth, roofline, prior, and observations" {
    const nan = std.math.nan(f64);
    const inf = std.math.inf(f64);

    try testing.expectError(error.InvalidAlpha, horizon.Controller.init(.{ .alpha = 0.0 }, .code, 1));
    try testing.expectError(error.InvalidAlpha, horizon.Controller.init(.{ .alpha = -0.1 }, .code, 1));
    try testing.expectError(error.InvalidAlpha, horizon.Controller.init(.{ .alpha = 1.01 }, .code, 1));
    try testing.expectError(error.InvalidAlpha, horizon.Controller.init(.{ .alpha = nan }, .code, 1));
    try testing.expectError(error.InvalidAlpha, horizon.Controller.init(.{ .alpha = inf }, .code, 1));

    try testing.expectError(error.InvalidMaxDepth, horizon.Controller.init(.{ .max_depth = 65 }, .code, 1));
    try testing.expectError(error.InvalidConcurrency, horizon.Controller.init(.{}, .code, 0));
    try testing.expectError(error.InvalidConcurrency, horizon.Controller.init(.{}, .code, 257));
    try testing.expectError(error.InvalidHysteresis, horizon.Controller.init(.{ .hysteresis_margin = -0.01 }, .code, 1));
    try testing.expectError(error.InvalidHysteresis, horizon.Controller.init(.{ .hysteresis_margin = nan }, .code, 1));

    try testing.expectError(
        error.InvalidRoofline,
        horizon.Controller.init(.{ .roofline = .{ .ridge_rows = 0.0 } }, .code, 1),
    );
    try testing.expectError(
        error.InvalidRoofline,
        horizon.Controller.init(.{ .roofline = .{ .draft_base_cost = -0.1 } }, .code, 1),
    );
    try testing.expectError(
        error.InvalidRoofline,
        horizon.Controller.init(.{ .roofline = .{ .draft_step_cost = inf } }, .code, 1),
    );
    try testing.expectError(
        error.InvalidRoofline,
        horizon.Controller.init(.{ .roofline = .{ .min_speedup_margin = -0.5 } }, .code, 1),
    );

    try testing.expectError(error.InvalidPrior, horizon.Controller.initWithPrior(.{}, .unknown, -0.01, 1));
    try testing.expectError(error.InvalidPrior, horizon.Controller.initWithPrior(.{}, .unknown, 1.01, 1));
    try testing.expectError(error.InvalidPrior, horizon.Controller.initWithPrior(.{}, .unknown, nan, 1));

    var ctrl = try horizon.Controller.init(.{}, .code, 1);
    try testing.expectError(error.InvalidObservation, ctrl.observeRound(4, 5));
    try testing.expectError(error.InvalidObservation, ctrl.observeRound(0, 1));
    try testing.expectError(error.InvalidConcurrency, ctrl.selectDepth(0));
    try testing.expectError(error.InvalidConcurrency, ctrl.selectDepth(257));
}

test "horizon roofline optimality scales cleanly from C=1 to C=256 and obeys monotonicity" {
    const cfg: horizon.Config = .{ .max_depth = 8 };
    const concurrencies = [_]u16{ 1, 2, 4, 8, 16, 32, 48, 64, 128, 256 };
    const rates = [_]f64{ 0.0, 0.05, 0.25, 0.50, 0.60, 0.75, 0.85, 0.90, 0.95, 1.0 };

    // High acceptance at C=1 hits max_depth, while C=32..64 narrows and low acceptance disables drafting.
    try testing.expectEqual(@as(u16, 8), try horizon.Controller.rawOptimalDepth(cfg, 0.90, 1));
    try testing.expectEqual(@as(u16, 8), try horizon.Controller.rawOptimalDepth(cfg, 0.85, 1));
    const k_c32 = try horizon.Controller.rawOptimalDepth(cfg, 0.85, 32);
    const k_c64 = try horizon.Controller.rawOptimalDepth(cfg, 0.85, 64);
    try testing.expect(k_c32 > 0 and k_c32 < cfg.max_depth);
    try testing.expect(k_c64 <= k_c32 and k_c64 <= 2);

    // Static deep depth k=8 at C=32..64 would be slower than plain decode, proving adaptive narrowing is vital.
    const static_k8_c32 = try cfg.roofline.expectedSpeedup(0.85, 32, 8);
    const adaptive_c32 = try cfg.roofline.expectedSpeedup(0.85, 32, k_c32);
    try testing.expect(static_k8_c32 < 1.0);
    try testing.expect(adaptive_c32 > 1.15);

    // Low acceptance or extreme concurrency cleanly chooses k=0 when draft overhead exceeds expected tokens.
    try testing.expectEqual(@as(u16, 0), try horizon.Controller.rawOptimalDepth(cfg, 0.05, 1));
    try testing.expectEqual(@as(u16, 0), try horizon.Controller.rawOptimalDepth(cfg, 0.60, 64));
    try testing.expectEqual(@as(u16, 0), try horizon.Controller.rawOptimalDepth(cfg, 0.85, 256));

    // Monotonicity: non-increasing in concurrency C for every fixed acceptance rate p.
    for (rates) |p| {
        var prev_k: u16 = cfg.max_depth;
        for (concurrencies) |c| {
            const k = try horizon.Controller.rawOptimalDepth(cfg, p, c);
            try testing.expect(k <= prev_k);
            prev_k = k;
        }
    }

    // Monotonicity: non-decreasing in acceptance rate p for every fixed concurrency C.
    for (concurrencies) |c| {
        var prev_k: u16 = 0;
        for (rates) |p| {
            const k = try horizon.Controller.rawOptimalDepth(cfg, p, c);
            try testing.expect(k >= prev_k);
            prev_k = k;
        }
    }
}

test "content priors, EMA convergence, dwell/hysteresis anti-oscillation, and safety downshift" {
    const cfg: horizon.Config = .{
        .alpha = 0.35,
        .max_depth = 8,
        .dwell_rounds = 2,
        .hysteresis_margin = 0.03,
    };

    const c_json = try horizon.Controller.init(cfg, .json, 1);
    const c_code = try horizon.Controller.init(cfg, .code, 1);
    const c_prose = try horizon.Controller.init(cfg, .prose, 1);
    var c_unk = try horizon.Controller.init(cfg, .unknown, 1);

    try testing.expect(c_json.ema_acceptance > c_code.ema_acceptance);
    try testing.expect(c_code.ema_acceptance > c_prose.ema_acceptance);
    try testing.expect(c_prose.ema_acceptance > c_unk.ema_acceptance);
    try testing.expect(c_json.current_depth >= c_code.current_depth);
    try testing.expect(c_code.current_depth > c_prose.current_depth);
    try testing.expect(c_prose.current_depth >= c_unk.current_depth);

    // An unknown request producing structured output smoothly converges up to max_depth.
    var r: usize = 0;
    while (r < 12) : (r += 1) {
        const dec = try c_unk.step(c_unk.current_depth, c_unk.current_depth, 1);
        try testing.expect(dec.ema_acceptance <= 1.0 and dec.ema_acceptance >= 0.50);
    }
    try testing.expectEqual(@as(u16, 8), c_unk.current_depth);
    try testing.expect(c_unk.ema_acceptance > 0.99);

    // Sudden concurrency spike C=1 -> C=64 triggers immediate safety downshift without waiting for dwell.
    var high_code = try horizon.Controller.init(cfg, .code, 1);
    try testing.expectEqual(@as(u16, 8), high_code.current_depth);
    const spike = try high_code.selectDepth(64);
    try testing.expectEqual(horizon.TransitionReason.safety_downshift, spike.reason);
    try testing.expect(spike.draft_depth <= 2);
    try testing.expectEqual(@as(u64, 1), high_code.telemetry.safety_downshifts);

    // Alternating noisy observations around the prose threshold stay steady under dwell + hysteresis.
    var steady = try horizon.Controller.init(cfg, .prose, 1);
    const baseline_depth = steady.current_depth;
    const changes_before = steady.telemetry.depth_changes;
    var step_i: usize = 0;
    while (step_i < 20) : (step_i += 1) {
        const accepted: u16 = if (step_i % 2 == 0) baseline_depth - 1 else baseline_depth / 2;
        _ = try steady.step(baseline_depth, accepted, 1);
    }
    try testing.expect(steady.telemetry.depth_changes - changes_before <= 1);
}

test "zero-depth preservation across proposed=0 rounds, recovery probe, and capped max_depth=0" {
    const probe_cfg: horizon.Config = .{
        .alpha = 0.5,
        .max_depth = 6,
        .dwell_rounds = 1,
        .hysteresis_margin = 0.02,
        .zero_probe_interval = 3,
    };

    var ctrl = try horizon.Controller.init(probe_cfg, .prose, 64);
    try testing.expectEqual(@as(u16, 0), ctrl.current_depth);
    const saved_ema = ctrl.ema_acceptance;

    // Plain decode rounds (proposed=0, accepted=0) keep EMA intact and trigger a 1-token probe on round 3.
    const d1 = try ctrl.step(0, 0, 64);
    try testing.expectEqual(@as(u16, 0), d1.draft_depth);
    try testing.expectApproxEqAbs(saved_ema, ctrl.ema_acceptance, 1e-12);
    const d2 = try ctrl.step(0, 0, 64);
    try testing.expectEqual(@as(u16, 0), d2.draft_depth);
    const d3 = try ctrl.step(0, 0, 64);
    try testing.expectEqual(@as(u16, 1), d3.draft_depth);
    try testing.expectEqual(horizon.TransitionReason.probe, d3.reason);
    try testing.expectEqual(@as(u64, 1), ctrl.telemetry.probe_rounds);
    try testing.expectEqual(@as(u64, 3), ctrl.telemetry.zero_depth_rounds);

    // Dropping concurrency back to C=1 cleanly restores deep drafting from the preserved EMA.
    const back_c1 = try ctrl.step(0, 0, 1);
    try testing.expect(back_c1.draft_depth >= 3);

    // Explicit max_depth=0 always returns 0 without mutating acceptance math.
    var disabled = try horizon.Controller.init(.{ .max_depth = 0 }, .json, 1);
    const z = try disabled.selectDepth(1);
    try testing.expectEqual(@as(u16, 0), z.draft_depth);
    try testing.expectEqual(horizon.TransitionReason.capped_zero, z.reason);
    try disabled.reset(.code, 1);
    try testing.expectEqual(@as(u16, 0), (try disabled.peek(1)).draft_depth);
}

test "adaptive horizon is 100% lossless against plain T=0 greedy decode under varying concurrency" {
    const total_tokens: usize = 256;
    var plain_tokens: [total_tokens]u32 = undefined;
    for (0..total_tokens) |i| {
        plain_tokens[i] = targetGreedyToken(i);
    }

    var adaptive_tokens: [total_tokens]u32 = undefined;
    var ctrl = try horizon.Controller.init(.{ .alpha = 0.35, .max_depth = 8 }, .unknown, 1);
    const schedule = [_]u16{ 1, 1, 4, 16, 32, 64, 32, 8, 1, 1 };

    var emitted: usize = 0;
    var rounds: usize = 0;
    while (emitted < total_tokens) : (rounds += 1) {
        const concurrency = schedule[rounds % schedule.len];
        const dec = try ctrl.selectDepth(concurrency);
        const remaining = total_tokens - emitted;
        const proposed: u16 = @intCast(@min(@as(usize, dec.draft_depth), remaining - 1));

        // Exact speculative verify: accept matching greedy prefix, then emit target token at first divergence.
        var accepted: u16 = 0;
        const mismatch_mod: usize = if (emitted < 128) 6 else 2;
        while (accepted < proposed) : (accepted += 1) {
            const pos = emitted + accepted;
            const proposed_tok = draftToken(pos, mismatch_mod);
            const target_tok = targetGreedyToken(pos);
            if (proposed_tok != target_tok) break;
            adaptive_tokens[pos] = target_tok;
        }
        adaptive_tokens[emitted + accepted] = targetGreedyToken(emitted + accepted);
        emitted += @as(usize, accepted) + 1;
        try ctrl.observeRound(proposed, accepted);
    }

    try testing.expectEqualSlices(u32, &plain_tokens, &adaptive_tokens);
    try testing.expect(rounds < total_tokens);
    try testing.expectEqual(@as(u64, rounds), ctrl.telemetry.rounds_observed);
}

test "checkpoint budget rejects invalid inputs and proves zero checkpoints when disabled or short" {
    const nan = std.math.nan(f64);
    const inf = std.math.inf(f64);

    try testing.expectError(
        error.InvalidChunkTokens,
        budget.planSummary(.{ .prompt_tokens = 32768, .chunk_tokens = 0, .block_tokens = 64 }),
    );
    try testing.expectError(
        error.InvalidBlockTokens,
        budget.planSummary(.{ .prompt_tokens = 32768, .chunk_tokens = 2048, .block_tokens = 0 }),
    );
    try testing.expectError(
        error.InvalidExtraWorkFraction,
        budget.planSummary(.{
            .prompt_tokens = 32768,
            .chunk_tokens = 2048,
            .block_tokens = 64,
            .extra_work_fraction = -0.01,
        }),
    );
    try testing.expectError(
        error.InvalidExtraWorkFraction,
        budget.planSummary(.{
            .prompt_tokens = 32768,
            .chunk_tokens = 2048,
            .block_tokens = 64,
            .extra_work_fraction = 1.01,
        }),
    );
    try testing.expectError(
        error.InvalidExtraWorkFraction,
        budget.planSummary(.{
            .prompt_tokens = 32768,
            .chunk_tokens = 2048,
            .block_tokens = 64,
            .extra_work_fraction = nan,
        }),
    );
    try testing.expectError(
        error.InvalidCostModel,
        budget.planSummary(.{
            .prompt_tokens = 32768,
            .chunk_tokens = 2048,
            .block_tokens = 64,
            .cost_model = .{ .barrier_chunk_fraction = -0.1 },
        }),
    );
    try testing.expectError(
        error.InvalidCostModel,
        budget.planSummary(.{
            .prompt_tokens = 32768,
            .chunk_tokens = 2048,
            .block_tokens = 64,
            .cost_model = .{ .write_cost_ratio = inf },
        }),
    );

    // extra_work_fraction == 0.0 cleanly disables checkpoints even on 1M prompts.
    const disabled = try budget.planSummary(.{
        .prompt_tokens = 1_048_576,
        .chunk_tokens = 4096,
        .block_tokens = 64,
        .extra_work_fraction = 0.0,
        .max_checkpoints = 32,
    });
    try testing.expectEqual(@as(u32, 0), disabled.checkpoint_count);
    try testing.expectEqual(@as(f64, 0.0), disabled.actual_extra_work_fraction);

    // Prompts shorter than 2 * chunk_tokens always emit zero checkpoints even at 100% budget.
    const short_cases = [_]u64{ 0, 1, 64, 2048, 4095 };
    for (short_cases) |prompt_len| {
        const s = try budget.planSummary(.{
            .prompt_tokens = prompt_len,
            .chunk_tokens = 2048,
            .block_tokens = 64,
            .extra_work_fraction = 1.0,
            .max_checkpoints = 32,
        });
        try testing.expectEqual(@as(u32, 0), s.checkpoint_count);
        try testing.expectEqual(@as(f64, 0.0), s.actual_extra_work_fraction);
    }

    // max_checkpoints == 0 cleanly emits zero checkpoints.
    const zero_cap = try budget.planSummary(.{
        .prompt_tokens = 131_072,
        .chunk_tokens = 2048,
        .block_tokens = 64,
        .extra_work_fraction = 0.05,
        .max_checkpoints = 0,
    });
    try testing.expectEqual(@as(u32, 0), zero_cap.checkpoint_count);
}

test "checkpoint budget plans 32K to 1M prompts with exact LCM grid alignment and bounded overhead" {
    const Case = struct {
        prompt: u64,
        chunk: u64,
        block: u64,
        budget_frac: f64,
        max_ckpts: u32,
        expect_grid: u64,
    };
    const cases = [_]Case{
        .{ .prompt = 32_768, .chunk = 2048, .block = 64, .budget_frac = 0.05, .max_ckpts = 32, .expect_grid = 2048 },
        .{ .prompt = 131_072, .chunk = 2048, .block = 64, .budget_frac = 0.05, .max_ckpts = 32, .expect_grid = 2048 },
        .{ .prompt = 262_144, .chunk = 4096, .block = 128, .budget_frac = 0.05, .max_ckpts = 32, .expect_grid = 4096 },
        .{ .prompt = 1_048_576, .chunk = 4096, .block = 64, .budget_frac = 0.05, .max_ckpts = 32, .expect_grid = 4096 },
        .{ .prompt = 131_072, .chunk = 768, .block = 512, .budget_frac = 0.05, .max_ckpts = 16, .expect_grid = 1536 },
        .{ .prompt = 131_072, .chunk = 500, .block = 64, .budget_frac = 0.05, .max_ckpts = 16, .expect_grid = 8000 },
        .{ .prompt = 4096, .chunk = 2048, .block = 64, .budget_frac = 0.10, .max_ckpts = 8, .expect_grid = 2048 },
    };

    var scratch: [64]u64 = undefined;
    for (cases) |tc| {
        const req: budget.Request = .{
            .prompt_tokens = tc.prompt,
            .chunk_tokens = tc.chunk,
            .block_tokens = tc.block,
            .extra_work_fraction = tc.budget_frac,
            .max_checkpoints = tc.max_ckpts,
        };
        const res = try budget.planInto(req, &scratch);
        try testing.expectEqual(tc.expect_grid, res.summary.grid_tokens);
        try testing.expect(res.positions.len > 0);
        try testing.expect(res.positions.len <= tc.max_ckpts);
        try testing.expect(res.summary.actual_extra_work_fraction <= tc.budget_frac);
        try testing.expect(res.summary.actual_extra_work_fraction > 0.0);

        var prev: u64 = 0;
        for (res.positions) |pos| {
            try testing.expect(pos > prev);
            try testing.expect(pos < tc.prompt);
            try testing.expectEqual(@as(u64, 0), pos % tc.chunk);
            try testing.expectEqual(@as(u64, 0), pos % tc.block);
            prev = pos;
        }
        try testing.expectEqual(prev, res.summary.last_checkpoint_token);

        // Re-computing exact extra work from placed positions matches summary and respects cap.
        const verified_frac = try budget.extraWorkFraction(req, @intCast(res.positions.len), prev);
        try testing.expectApproxEqAbs(res.summary.actual_extra_work_fraction, verified_frac, 1e-12);
        try testing.expect(verified_frac <= tc.budget_frac);
    }

    // BufferTooSmall is reported cleanly when output slice is shorter than checkpoint_count.
    var tiny: [1]u64 = undefined;
    try testing.expectError(
        error.BufferTooSmall,
        budget.planInto(.{
            .prompt_tokens = 131_072,
            .chunk_tokens = 2048,
            .block_tokens = 64,
            .extra_work_fraction = 0.05,
            .max_checkpoints = 32,
        }, &tiny),
    );

    // Warm-hit prefix reuse on a 128K prompt with an edit near the tail recovers >90% of prefix tokens.
    var warm_buf: [32]u64 = undefined;
    const plan_128k = try budget.planInto(.{
        .prompt_tokens = 131_072,
        .chunk_tokens = 2048,
        .block_tokens = 64,
        .extra_work_fraction = 0.05,
        .max_checkpoints = 32,
    }, &warm_buf);
    const stats = budget.warmHitStats(plan_128k.positions, 131_072, 128_000);
    try testing.expect(stats.reused_tokens >= 118_000);
    try testing.expect(stats.recompute_tokens == 131_072 - stats.reused_tokens);
    try testing.expect(stats.reuse_fraction > 0.90);
    try testing.expectEqual(@as(?u64, null), budget.nearestCheckpointForEdit(plan_128k.positions, 0));
}

test "checkpoint budget handles u64 overflow boundaries and allocation failures safely" {
    const max_u64 = std.math.maxInt(u64);

    // Overflowing 2 * chunk_tokens treats prompt as too short without integer overflow.
    const huge_chunk = try budget.planSummary(.{
        .prompt_tokens = max_u64,
        .chunk_tokens = max_u64 / 2 + 1,
        .block_tokens = 64,
        .extra_work_fraction = 0.05,
        .max_checkpoints = 16,
    });
    try testing.expectEqual(@as(u32, 0), huge_chunk.checkpoint_count);

    // Overflowing lcm(chunk_tokens, block_tokens) returns zero checkpoints cleanly.
    const coprime_a: u64 = (@as(u64, 1) << 33) + 1;
    const coprime_b: u64 = (@as(u64, 1) << 33) + 3;
    try testing.expectEqual(@as(?u64, null), budget.checkedLcm(coprime_a, coprime_b));
    const lcm_overflow = try budget.planSummary(.{
        .prompt_tokens = max_u64,
        .chunk_tokens = coprime_a,
        .block_tokens = coprime_b,
        .extra_work_fraction = 0.50,
        .max_checkpoints = 16,
    });
    try testing.expectEqual(@as(u32, 0), lcm_overflow.checkpoint_count);
    try testing.expectEqual(@as(u64, 0), lcm_overflow.grid_tokens);

    // Huge prompt near maxInt(u64) with normal chunk/block produces exact grid-aligned positions safely.
    var huge_buf: [16]u64 = undefined;
    const huge_prompt = try budget.planInto(.{
        .prompt_tokens = max_u64 - 7,
        .chunk_tokens = 4096,
        .block_tokens = 64,
        .extra_work_fraction = 0.05,
        .max_checkpoints = 16,
    }, &huge_buf);
    try testing.expectEqual(@as(usize, 16), huge_prompt.positions.len);
    var prev: u64 = 0;
    for (huge_prompt.positions) |pos| {
        try testing.expect(pos > prev and pos < max_u64 - 7);
        try testing.expectEqual(@as(u64, 0), pos % 4096);
        prev = pos;
    }
    try testing.expect(huge_prompt.summary.actual_extra_work_fraction <= 0.05);

    // Monotonicity in extra_work_fraction: higher budget never reduces checkpoint count.
    const budgets = [_]f64{ 0.0, 0.01, 0.02, 0.03, 0.05, 0.10, 0.25 };
    var prev_count: u32 = 0;
    for (budgets) |b_frac| {
        const s = try budget.planSummary(.{
            .prompt_tokens = 131_072,
            .chunk_tokens = 2048,
            .block_tokens = 64,
            .extra_work_fraction = b_frac,
            .max_checkpoints = 32,
        });
        try testing.expect(s.checkpoint_count >= prev_count);
        try testing.expect(s.actual_extra_work_fraction <= b_frac);
        prev_count = s.checkpoint_count;
    }

    // OOM safety across all allocation failure points with zero leaks.
    const oom_req: budget.Request = .{
        .prompt_tokens = 131_072,
        .chunk_tokens = 2048,
        .block_tokens = 64,
        .extra_work_fraction = 0.05,
        .max_checkpoints = 16,
    };
    const OomHarness = struct {
        fn run(alloc: std.mem.Allocator, req: budget.Request) !void {
            var owned = try budget.plan(alloc, req);
            defer owned.deinit(alloc);
            try testing.expect(owned.positions.len > 0);
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, OomHarness.run, .{oom_req});
}
