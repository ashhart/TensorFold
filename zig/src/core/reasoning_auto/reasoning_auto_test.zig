const std = @import("std");
const ra = @import("root.zig");

const cue_seq = [_]i32{ 501, 502, 503 };
const close_seq = [_]i32{ 901, 902 };
const break_seq = [_]i32{ 13, 46 };

test "effort mode parsing handles static, auto, empty, and invalid inputs" {
    try std.testing.expectEqual(ra.EffortMode.unset, try ra.EffortMode.parse(null));
    try std.testing.expectEqual(ra.EffortMode.unset, try ra.EffortMode.parse("   "));
    try std.testing.expectEqual(ra.EffortMode.auto, try ra.EffortMode.parse("AUTO"));
    try std.testing.expectEqual(ra.EffortMode.low, try ra.EffortMode.parse(" low "));
    try std.testing.expectEqual(ra.EffortMode.medium, try ra.EffortMode.parse("Medium"));
    try std.testing.expectEqual(ra.EffortMode.high, try ra.EffortMode.parse("high"));
    try std.testing.expectEqual(ra.EffortMode.xhigh, try ra.EffortMode.parse("xhigh"));
    try std.testing.expectEqual(ra.EffortMode.max, try ra.EffortMode.parse("max"));
    try std.testing.expectEqual(ra.EffortMode.off, try ra.EffortMode.parse("off"));
    try std.testing.expectEqual(ra.EffortMode.none, try ra.EffortMode.parse("none"));
    try std.testing.expectEqual(ra.EffortMode.minimal, try ra.EffortMode.parse("minimal"));
    try std.testing.expect(ra.EffortMode.auto.isAuto());
    try std.testing.expect(!ra.EffortMode.high.isAuto());
    try std.testing.expect(ra.EffortMode.medium.isExplicitStatic());
    try std.testing.expect(!ra.EffortMode.unset.isExplicitStatic());
    try std.testing.expect(!ra.EffortMode.auto.isExplicitStatic());
    try std.testing.expectError(error.InvalidEffort, ra.EffortMode.parse("turbo"));
}

test "static and disabled modes pass through without mutating budgets" {
    const profile = ra.extractPromptProfile("Prove invariant and debug race condition", 300, 3, 2, true);
    const enabled_policy = ra.BudgetPolicy{ .auto_enabled = true };
    const disabled_policy = ra.BudgetPolicy{ .auto_enabled = false };
    const static_modes = [_]ra.EffortMode{ .unset, .off, .none, .minimal, .low, .medium, .high, .xhigh, .max };
    for (static_modes) |mode| {
        const d = try ra.decideBudget(mode, null, profile, 1024, enabled_policy);
        try std.testing.expect(!d.active);
        try std.testing.expect(d.pass_through);
        try std.testing.expectEqual(@as(u32, 0), d.think_budget);
    }
    const disabled = try ra.decideBudget(.auto, null, profile, 1024, disabled_policy);
    try std.testing.expect(!disabled.active);
    try std.testing.expect(disabled.pass_through);
    const explicit = try ra.decideBudget(.auto, 777, profile, 1024, enabled_policy);
    try std.testing.expect(!explicit.active);
    try std.testing.expect(explicit.pass_through);
    try std.testing.expectEqual(@as(u32, 777), explicit.think_budget);
}

test "auto complexity estimator scales deterministically across prompt tiers" {
    const policy = ra.BudgetPolicy{ .auto_enabled = true, .context_limit = 16384 };
    const trivial_p = ra.extractPromptProfile("What is the capital of France?", 12, 0, 0, false);
    const trivial_d = try ra.decideBudget(.auto, null, trivial_p, 4096, policy);
    const repeat_d = try ra.decideBudget(.auto, null, trivial_p, 4096, policy);
    try std.testing.expectEqualDeep(trivial_d, repeat_d);
    try std.testing.expect(trivial_d.active);
    try std.testing.expectEqual(ra.ComplexityBand.trivial, trivial_d.band);
    try std.testing.expectEqual(@as(u32, 64), trivial_d.think_budget);

    const medium_prompt =
        "Analyze this algorithm and debug the race:\n```zig\nconst x = a + b;\n```\nVerify constraints.";
    const medium_p = ra.extractPromptProfile(medium_prompt, 240, 2, 1, false);
    const medium_d = try ra.decideBudget(.auto, null, medium_p, 4096, policy);
    try std.testing.expect(medium_d.score_bps > trivial_d.score_bps);
    try std.testing.expect(medium_d.think_budget > trivial_d.think_budget);

    const hard_prompt =
        "Prove theorem, derive invariant, optimize architecture tradeoff, debug deadlock, refactor schedule.\n" ++
        "```zig\nconst y = (a + b) * c ^ d;\n```\n```zig\nconst z = x < y && y > 0;\n```\n" ++
        "Benchmark algorithm and verify counterexample constraints.";
    const hard_p = ra.extractPromptProfile(hard_prompt, 900, 4, 6, true);
    const hard_d = try ra.decideBudget(.auto, null, hard_p, 8192, policy);
    try std.testing.expect(hard_d.score_bps > medium_d.score_bps);
    try std.testing.expect(hard_d.think_budget >= medium_d.think_budget);
    try std.testing.expectEqual(ra.ComplexityBand.exhaustive, hard_d.band);
    try std.testing.expectEqual(@as(u32, 4096), hard_d.think_budget);
}

test "headroom clamping and fail-closed budget errors" {
    const policy = ra.BudgetPolicy{
        .auto_enabled = true,
        .min_think_tokens = 64,
        .max_think_tokens = 2048,
        .answer_reserve_tokens = 128,
        .context_limit = 1024,
    };
    const deep_p = ra.extractPromptProfile("Prove theorem, derive invariant, optimize architecture.", 700, 3, 2, true);
    const clamped = try ra.decideBudget(.auto, null, deep_p, 512, policy);
    try std.testing.expect(clamped.active);
    try std.testing.expect(clamped.clamped_by_headroom);
    try std.testing.expectEqual(@as(u32, 196), clamped.available_headroom);
    try std.testing.expectEqual(@as(u32, 196), clamped.think_budget);

    const overflow_p = ra.PromptProfile{ .prompt_tokens = 1024 };
    try std.testing.expectError(error.PromptExceedsContext, ra.decideBudget(.auto, null, overflow_p, 512, policy));

    const tight_p = ra.PromptProfile{ .prompt_tokens = 920 };
    try std.testing.expectError(error.InsufficientAnswerReserve, ra.decideBudget(.auto, null, tight_p, 512, policy));

    const bad_policy = ra.BudgetPolicy{ .auto_enabled = true, .min_think_tokens = 500, .max_think_tokens = 100 };
    try std.testing.expectError(error.InvalidPolicy, ra.decideBudget(.auto, null, deep_p, 512, bad_policy));
}

test "pure-integer NLL EMA convergence monitor distinguishes easy vs hard and rolls back" {
    var mon = try ra.ConvergenceMonitor.init(.{
        .enabled = true,
        .min_tokens_before_check = 8,
        .ema_alpha_bps = 2500,
        .settle_nll_mnats = 300,
        .settle_streak_required = 4,
        .hard_nll_mnats = 1400,
    });
    for (0..7) |_| try std.testing.expect(!mon.observeMilliNats(120));
    const cp = mon.checkpoint();
    try std.testing.expect(!mon.observeMilliNats(120));
    try std.testing.expect(!mon.observeMilliNats(120));
    try std.testing.expect(!mon.observeMilliNats(120));
    try std.testing.expect(mon.observeMilliNats(120));
    try std.testing.expect(mon.converged);

    mon.restore(cp);
    try std.testing.expect(!mon.converged);
    try std.testing.expectEqual(@as(u32, 7), mon.tokens_seen);

    // High-surprise spike resets settle streak so hard problems retain full budget.
    try std.testing.expect(!mon.observeMilliNats(120));
    try std.testing.expect(!mon.observeMilliNats(1800));
    try std.testing.expectEqual(@as(u32, 0), mon.settle_streak);
    try std.testing.expectEqual(@as(u32, 1), mon.hard_spikes);
    try std.testing.expect(!mon.converged);

    // Outlier clamp stays overflow-safe near u32 max.
    _ = mon.observeMilliNats(std.math.maxInt(u32));
    try std.testing.expect(mon.ema_mnats <= mon.cfg.max_nll_clamp_mnats);
}

test "answer-phase sampling schedule is strictly opt-in and inactive during thinking" {
    const base = ra.SamplingParams{ .temperature_milli = 1000, .top_p_bps = 9500, .top_k = 40 };
    const opt_in = ra.AnswerScheduleConfig{
        .enabled = true,
        .answer_temperature_milli = 600,
        .answer_top_p_bps = 9000,
    };
    const during_think = try ra.resolveSampling(.thinking, true, base, opt_in);
    try std.testing.expect(!during_think.override_applied);
    try std.testing.expectEqualDeep(base, during_think.params);

    const static_closed = try ra.resolveSampling(.closed_natural, false, base, opt_in);
    try std.testing.expect(!static_closed.override_applied);
    try std.testing.expectEqualDeep(base, static_closed.params);

    const opt_out = ra.AnswerScheduleConfig{ .enabled = false, .answer_temperature_milli = 600 };
    const disabled_closed = try ra.resolveSampling(.closed_hard, true, base, opt_out);
    try std.testing.expect(!disabled_closed.override_applied);
    try std.testing.expectEqualDeep(base, disabled_closed.params);

    const after_close = try ra.resolveSampling(.closed_hard, true, base, opt_in);
    try std.testing.expect(after_close.override_applied);
    try std.testing.expectEqual(@as(u32, 600), after_close.params.temperature_milli);
    try std.testing.expectEqual(@as(u16, 9000), after_close.params.top_p_bps);
    try std.testing.expectEqual(@as(u32, 40), after_close.params.top_k);
    try std.testing.expectApproxEqAbs(@as(f32, 0.6), after_close.params.temperatureF32(), 1e-6);

    const bad_cfg = ra.AnswerScheduleConfig{ .enabled = true, .answer_temperature_milli = 9999 };
    try std.testing.expectError(error.InvalidSamplingConfig, ra.resolveSampling(.closed_hard, true, base, bad_cfg));
}

test "multi-turn session drives early convergence, full budget, natural close, and static pass-through" {
    var sess = try ra.ReasoningAutoSession.init(.{
        .budget_policy = .{
            .auto_enabled = true,
            .min_think_tokens = 32,
            .max_think_tokens = 2048,
            .band_budgets = .{ 120, 240, 480, 960, 2048 },
        },
        .convergence = .{
            .enabled = true,
            .min_tokens_before_check = 6,
            .ema_alpha_bps = 3000,
            .settle_nll_mnats = 300,
            .settle_streak_required = 3,
            .hard_nll_mnats = 1500,
        },
        .answer_schedule = .{
            .enabled = true,
            .answer_temperature_milli = 550,
        },
        .landing_margin = 16,
        .early_grace_tokens = 6,
        .max_defer_tokens = 0,
        .soft_cue_tokens = &cue_seq,
        .hard_close_tokens = &close_seq,
        .think_end_token = 902,
        .sentence_break_tokens = &break_seq,
    });

    const plan = try sess.capacityPlan();
    try std.testing.expectEqual(@as(usize, 3), plan.force_slots);
    try std.testing.expectEqual(@as(usize, 5), plan.total_injected_max);

    // Turn 0: easy auto prompt settles early via integer NLL convergence and lands cleanly.
    const d0 = try sess.beginTurn(.{
        .mode = .auto,
        .prompt = "2 + 2?",
        .prompt_tokens = 8,
        .max_new_tokens = 1024,
        .base_sampling = .{ .temperature_milli = 900, .top_p_bps = 9500 },
    });
    try std.testing.expectEqual(@as(u32, 120), d0.think_budget);
    try std.testing.expect(!(try sess.effectiveSampling()).override_applied);

    var steps: u32 = 0;
    while (steps < 64) : (steps += 1) {
        switch (sess.nextAction()) {
            .allow_sample => _ = try sess.commitToken(100, 100),
            .force_cue_token => |tok| _ = try sess.commitToken(tok, null),
            .force_close_token => |tok| _ = try sess.commitToken(tok, null),
            .answer_ready => break,
        }
    }
    const post_s0 = try sess.effectiveSampling();
    try std.testing.expect(post_s0.override_applied);
    try std.testing.expectEqual(@as(u32, 550), post_s0.params.temperature_milli);
    const sum0 = try sess.endTurn();
    try std.testing.expect(sum0.early_converged);
    try std.testing.expectEqual(ra.CloseReason.hard_after_early_convergence, sum0.close_reason);
    try std.testing.expect(sum0.thinking_tokens < d0.think_budget);
    try std.testing.expectEqual(@as(u32, 3), sum0.cue_tokens_emitted);
    try std.testing.expectEqual(@as(u32, 2), sum0.close_tokens_emitted);
    try std.testing.expect(sum0.handles_clean);

    // Turn 1: hard auto prompt with high NLL never triggers early landing and closes naturally.
    _ = try sess.beginTurn(.{
        .mode = .auto,
        .prompt = "Prove theorem and analyze deadlock invariant",
        .prompt_tokens = 80,
        .max_new_tokens = 1024,
    });
    for (0..12) |_| _ = try sess.commitToken(200, 1600);
    try std.testing.expect(!sess.landing.early_converged);
    const cp = sess.checkpoint();
    _ = try sess.commitToken(902, 100);
    try std.testing.expectEqual(ra.Phase.closed_natural, sess.landing.phase);
    sess.rollback(cp);
    try std.testing.expectEqual(ra.Phase.thinking, sess.landing.phase);
    _ = try sess.commitToken(902, 100);
    const sum1 = try sess.endTurn();
    try std.testing.expectEqual(ra.CloseReason.natural, sum1.close_reason);
    try std.testing.expect(sum1.handles_clean);

    // Turn 2: explicit static mode passes through untouched with zero sampling override.
    const d2 = try sess.beginTurn(.{
        .mode = .high,
        .prompt = "Hello",
        .prompt_tokens = 4,
        .max_new_tokens = 256,
        .base_sampling = .{ .temperature_milli = 800, .top_p_bps = 9500 },
    });
    try std.testing.expect(d2.pass_through);
    try std.testing.expectEqual(ra.StepAction.allow_sample, sess.nextAction());
    try std.testing.expect(!(try sess.effectiveSampling()).override_applied);
    const sum2 = try sess.endTurn();
    try std.testing.expect(sum2.handles_clean);
    try std.testing.expect(sess.landing.handles.isClean());
    try std.testing.expectEqual(@as(u32, 3), sess.completed_turns);
}

test "early convergence refreshes StepOutcome remaining_before_hard_close consistently" {
    // Direct transition to hard_close when cue=0 and early_grace=0 must report remaining=0.
    var direct = try ra.ReasoningAutoSession.init(.{
        .budget_policy = .{
            .auto_enabled = true,
            .min_think_tokens = 32,
            .max_think_tokens = 2048,
            .band_budgets = .{ 120, 240, 480, 960, 2048 },
        },
        .convergence = .{
            .enabled = true,
            .min_tokens_before_check = 6,
            .ema_alpha_bps = 3000,
            .settle_nll_mnats = 300,
            .settle_streak_required = 3,
            .hard_nll_mnats = 1500,
        },
        .landing_margin = 16,
        .early_grace_tokens = 0,
        .max_defer_tokens = 0,
        .soft_cue_tokens = &.{},
        .hard_close_tokens = &close_seq,
        .think_end_token = 902,
    });
    _ = try direct.beginTurn(.{ .mode = .auto, .prompt = "2 + 2?", .prompt_tokens = 8, .max_new_tokens = 1024 });
    var triggered_direct = false;
    for (0..16) |_| {
        const out = try direct.commitToken(100, 100);
        if (direct.landing.early_converged) {
            try std.testing.expectEqual(ra.Phase.hard_close, out.phase);
            try std.testing.expectEqual(@as(u32, 0), out.remaining_before_hard_close);
            triggered_direct = true;
            break;
        }
    }
    try std.testing.expect(triggered_direct);

    // Cue + grace early landing must report shrunk cue + grace remaining (not pre-convergence budget).
    var staged = try ra.ReasoningAutoSession.init(.{
        .budget_policy = .{
            .auto_enabled = true,
            .min_think_tokens = 32,
            .max_think_tokens = 2048,
            .band_budgets = .{ 120, 240, 480, 960, 2048 },
        },
        .convergence = .{
            .enabled = true,
            .min_tokens_before_check = 6,
            .ema_alpha_bps = 3000,
            .settle_nll_mnats = 300,
            .settle_streak_required = 3,
            .hard_nll_mnats = 1500,
        },
        .landing_margin = 16,
        .early_grace_tokens = 6,
        .max_defer_tokens = 0,
        .soft_cue_tokens = &cue_seq,
        .hard_close_tokens = &close_seq,
        .think_end_token = 902,
    });
    _ = try staged.beginTurn(.{ .mode = .auto, .prompt = "2 + 2?", .prompt_tokens = 8, .max_new_tokens = 1024 });
    var triggered_staged = false;
    for (0..16) |_| {
        const out = try staged.commitToken(100, 100);
        if (staged.landing.early_converged) {
            try std.testing.expectEqual(ra.Phase.warning_cue, out.phase);
            try std.testing.expectEqual(@as(u32, 9), out.remaining_before_hard_close);
            triggered_staged = true;
            break;
        }
    }
    try std.testing.expect(triggered_staged);
}
