//! Host unit tests for deterministic reasoning_effort="auto" budgeting and soft thinking landing.
const std = @import("std");
const ae = @import("root.zig");
const controller = ae.controller;
const landing = ae.landing;
const t = std.testing;

const cue_tokens = [_]u32{ 501, 502, 503 };
const close_tokens = [_]u32{ 900, 901 };
const think_end: u32 = 901;
const sentence_stops = [_]u32{ 13, 46, 63 };

const HookRecorder = struct {
    arm_count: u32 = 0,
    rollback_count: u32 = 0,
    last_armed_at: ?u32 = null,
    last_soft_threshold: ?u32 = null,
    last_hard_budget: ?u32 = null,
    last_cue_len: usize = 0,
    last_rewound_to: ?u32 = null,

    fn hook(self: *HookRecorder) landing.CueHook {
        return .{
            .ctx = self,
            .on_arm = onArm,
            .on_rollback = onRollback,
        };
    }

    fn onArm(ctx: *anyopaque, event: landing.CueEvent) void {
        const self: *HookRecorder = @ptrCast(@alignCast(ctx));
        self.arm_count += 1;
        self.last_armed_at = event.armed_at_think_tokens;
        self.last_soft_threshold = event.soft_threshold;
        self.last_hard_budget = event.hard_budget;
        self.last_cue_len = event.cue_tokens.len;
    }

    fn onRollback(ctx: *anyopaque, rewound_think_tokens: u32) void {
        const self: *HookRecorder = @ptrCast(@alignCast(ctx));
        self.rollback_count += 1;
        self.last_rewound_to = rewound_think_tokens;
    }
};

test "controller: static modes, disabled opt-in, and explicit budgets pass through untouched" {
    const valid_names = [_]struct { text: []const u8, mode: controller.EffortMode }{
        .{ .text = "off", .mode = .off },
        .{ .text = "none", .mode = .off },
        .{ .text = "minimal", .mode = .minimal },
        .{ .text = "low", .mode = .low },
        .{ .text = "medium", .mode = .medium },
        .{ .text = "high", .mode = .high },
        .{ .text = "xhigh", .mode = .xhigh },
        .{ .text = "max", .mode = .max },
        .{ .text = "auto", .mode = .auto },
    };
    for (valid_names) |case| {
        try t.expectEqual(case.mode, try controller.EffortMode.parse(case.text));
    }
    for ([_][]const u8{ "", "Auto", "AUTO", " auto", "auto ", "fast", "ultra" }) |bad| {
        try t.expectError(error.InvalidEffortMode, controller.EffortMode.parse(bad));
    }

    const zero_ctx: controller.PromptSignals = .{
        .prompt_tokens = 12,
        .context_window = 0,
        .context_remaining = 0,
    };
    const policy: controller.BudgetPolicy = .{};
    const static_modes = [_]controller.EffortMode{ .off, .minimal, .low, .medium, .high, .xhigh, .max };
    for (static_modes) |mode| {
        for ([_]bool{ false, true }) |opt_in| {
            const d_none = try controller.resolve(.{ .mode = mode, .auto_enabled = opt_in }, policy, zero_ctx);
            try t.expectEqual(.passthrough, d_none.kind);
            try t.expectEqual(@as(?u32, null), d_none.budget);
            const d_exp = try controller.resolve(
                .{ .mode = mode, .explicit_budget = 777, .auto_enabled = opt_in },
                policy,
                zero_ctx,
            );
            try t.expectEqual(.passthrough, d_exp.kind);
            try t.expectEqual(@as(?u32, 777), d_exp.budget);
        }
    }

    const auto_off = try controller.resolve(.{ .mode = .auto, .auto_enabled = false }, policy, zero_ctx);
    try t.expectEqual(.passthrough, auto_off.kind);
    try t.expectEqual(@as(?u32, null), auto_off.budget);

    const auto_explicit = try controller.resolve(
        .{ .mode = .auto, .explicit_budget = 512, .auto_enabled = true },
        policy,
        zero_ctx,
    );
    try t.expectEqual(.passthrough, auto_explicit.kind);
    try t.expectEqual(@as(?u32, 512), auto_explicit.budget);
}

test "controller: deterministic auto-budget sizing across complexity tiers and tight contexts" {
    const policy: controller.BudgetPolicy = .{
        .min_budget = 64,
        .max_budget = 4096,
        .answer_reserve = 256,
        .headroom_cap_bps = 5000,
    };
    const req: controller.RequestEffort = .{ .mode = .auto, .auto_enabled = true };

    const trivial_sig = controller.extractSignals("What is 2 plus 2?", 8, 16384, 16000);
    const medium_sig = controller.extractSignals(
        "Compare merge sort and quicksort; analyze worst-case complexity?\nProvide examples.",
        240,
        16384,
        16000,
    );
    var complex_sig = controller.extractSignals(
        "Prove and derive the optimal lock-free algorithm; debug and refactor:\n```zig\nx = y ^ 2;\n```\n```zig\n$a = b$\n```\nVerify architecture, optimize complexity, and implement tests?",
        1800,
        16384,
        14584,
    );
    complex_sig.tool_definitions = 4;
    complex_sig.turn_count = 6;

    const d_trivial = try controller.resolve(req, policy, trivial_sig);
    const d_medium = try controller.resolve(req, policy, medium_sig);
    const d_complex = try controller.resolve(req, policy, complex_sig);

    try t.expectEqual(.auto, d_trivial.kind);
    try t.expectEqual(.auto, d_medium.kind);
    try t.expectEqual(.auto, d_complex.kind);
    try t.expectEqual(controller.ComplexityTier.trivial, d_trivial.complexity.?.tier);
    try t.expectEqual(controller.ComplexityTier.medium, d_medium.complexity.?.tier);
    try t.expectEqual(controller.ComplexityTier.complex, d_complex.complexity.?.tier);

    const b_triv = d_trivial.budget.?;
    const b_med = d_medium.budget.?;
    const b_comp = d_complex.budget.?;
    try t.expect(b_triv >= policy.min_budget and b_triv < b_med);
    try t.expect(b_med < b_comp and b_comp <= policy.max_budget);
    try t.expect(!d_trivial.clamped_by_context and !d_complex.clamped_by_context);

    const repeat = try controller.resolve(req, policy, complex_sig);
    try t.expectEqualDeep(d_complex, repeat);

    var tight_sig = complex_sig;
    tight_sig.context_remaining = 512;
    const d_tight = try controller.resolve(req, policy, tight_sig);
    try t.expect(d_tight.clamped_by_context);
    try t.expectEqual(@as(?u32, 128), d_tight.budget);
    try t.expect(d_tight.budget.? >= policy.min_budget and d_tight.budget.? <= tight_sig.context_remaining);

    var floor_sig = complex_sig;
    floor_sig.context_remaining = 120;
    try t.expectError(error.InsufficientContext, controller.resolve(req, policy, floor_sig));

    var prev_budget: u32 = 0;
    for ([_]u32{ 1, 16, 64, 256, 1024, 4096, 32768 }) |toks| {
        const s: controller.PromptSignals = .{
            .prompt_tokens = toks,
            .context_window = 131072,
            .context_remaining = 65536,
        };
        const d = try controller.resolve(req, policy, s);
        try t.expect(d.budget.? >= prev_budget);
        try t.expect(d.budget.? >= policy.min_budget and d.budget.? <= policy.max_budget);
        prev_budget = d.budget.?;
    }

    const huge: controller.PromptSignals = .{
        .prompt_tokens = std.math.maxInt(u32),
        .context_window = std.math.maxInt(u32),
        .context_remaining = std.math.maxInt(u32),
        .code_blocks = std.math.maxInt(u16),
        .math_markers = std.math.maxInt(u16),
        .question_marks = std.math.maxInt(u16),
        .clause_breaks = std.math.maxInt(u16),
        .reasoning_keywords = std.math.maxInt(u16),
        .tool_definitions = std.math.maxInt(u16),
        .turn_count = std.math.maxInt(u16),
    };
    const d_huge = try controller.resolve(req, .{ .min_budget = 1, .max_budget = std.math.maxInt(u32) }, huge);
    try t.expect(d_huge.budget.? >= 1 and d_huge.budget.? <= std.math.maxInt(u32));
}

test "landing: Stage 1 cue injection followed by natural close skips Stage 2" {
    const cfg: landing.LandingConfig = .{
        .hard_budget = 12,
        .landing_margin = 5,
        .wrap_up_cue = &cue_tokens,
        .think_close = &close_tokens,
        .think_end_token = think_end,
    };
    try t.expectEqual(@as(u32, 7), cfg.softThreshold());

    var rec: HookRecorder = .{};
    var sm = try landing.StateMachine.init(cfg, rec.hook());
    try t.expectEqual(@as(u32, 7), sm.maxSpeculativeRoom());

    for (0..6) |_| {
        try t.expectEqual(landing.Action.allow_model, sm.nextAction());
        const tr = try sm.commitToken(42);
        try t.expectEqual(landing.Phase.thinking, tr.phase);
        try t.expectEqual(landing.Event.none, tr.event);
    }
    const armed = try sm.commitToken(42);
    try t.expectEqual(landing.Phase.soft_cue_armed, armed.phase);
    try t.expectEqual(landing.Event.soft_armed, armed.event);
    try t.expectEqual(@as(u32, 1), rec.arm_count);
    try t.expectEqual(@as(?u32, 7), rec.last_armed_at);
    try t.expectEqual(@as(?u32, 7), rec.last_soft_threshold);
    try t.expectEqual(@as(?u32, 12), rec.last_hard_budget);
    try t.expectEqual(@as(usize, 3), rec.last_cue_len);
    try t.expectEqual(@as(u32, 0), sm.maxSpeculativeRoom());

    for (cue_tokens, 0..) |ct, idx| {
        try t.expectEqual(landing.Action{ .inject_cue = ct }, sm.nextAction());
        const tr = try sm.commitToken(ct);
        if (idx + 1 < cue_tokens.len) {
            try t.expectEqual(landing.Phase.soft_cue_armed, tr.phase);
        } else {
            try t.expectEqual(landing.Phase.soft_landing, tr.phase);
            try t.expectEqual(landing.Event.soft_cue_finished, tr.event);
        }
    }

    try t.expectEqual(@as(u32, 2), sm.maxSpeculativeRoom());
    try t.expectEqual(landing.Action.allow_model, sm.nextAction());
    _ = try sm.commitToken(77);
    const closed = try sm.commitToken(think_end);
    try t.expectEqual(landing.Phase.closed_natural, closed.phase);
    try t.expectEqual(landing.Event.natural_closed, closed.event);
    try t.expectEqual(@as(?u32, 11), sm.natural_close_at);
    try t.expectEqual(@as(u32, 0), sm.hard_triggers);
    try t.expectEqual(landing.Action.inactive, sm.nextAction());
}

test "landing: Stage 1 defers cleanly to sentence boundary and Stage 2 enforces hard close" {
    const cfg: landing.LandingConfig = .{
        .hard_budget = 14,
        .landing_margin = 7,
        .wrap_up_cue = &cue_tokens,
        .think_close = &close_tokens,
        .think_end_token = think_end,
        .sentence_boundary_tokens = &sentence_stops,
        .max_defer_tokens = 2,
    };
    var rec: HookRecorder = .{};
    var sm = try landing.StateMachine.init(cfg, rec.hook());

    for (0..6) |_| _ = try sm.commitToken(10);
    const def = try sm.commitToken(10);
    try t.expectEqual(landing.Phase.soft_deferring, def.phase);
    try t.expectEqual(landing.Event.soft_deferred, def.event);
    try t.expectEqual(@as(u32, 0), rec.arm_count);
    try t.expectEqual(@as(u32, 2), sm.maxSpeculativeRoom());

    const armed = try sm.commitToken(46);
    try t.expectEqual(landing.Phase.soft_cue_armed, armed.phase);
    try t.expectEqual(landing.Event.soft_armed, armed.event);
    try t.expectEqual(@as(?u32, 8), rec.last_armed_at);

    for (cue_tokens) |ct| _ = try sm.commitToken(ct);
    try t.expectEqual(landing.Phase.soft_landing, sm.phase);
    try t.expectEqual(@as(u32, 3), sm.maxSpeculativeRoom());

    _ = try sm.commitToken(11);
    _ = try sm.commitToken(12);
    const hard = try sm.commitToken(13);
    try t.expectEqual(landing.Phase.hard_closing, hard.phase);
    try t.expectEqual(landing.Event.hard_armed, hard.event);
    try t.expectEqual(@as(u32, 1), sm.hard_triggers);
    try t.expectEqual(@as(?u32, 14), sm.hard_armed_at);

    try t.expectEqual(landing.Action{ .force_close = close_tokens[0] }, sm.nextAction());
    const step0 = try sm.commitToken(close_tokens[0]);
    try t.expectEqual(landing.Phase.hard_closing, step0.phase);
    try t.expectEqual(landing.Action{ .force_close = close_tokens[1] }, sm.nextAction());
    const step1 = try sm.commitToken(close_tokens[1]);
    try t.expectEqual(landing.Phase.closed_hard, step1.phase);
    try t.expectEqual(landing.Event.hard_closed, step1.event);
    try t.expectEqual(landing.Action.inactive, sm.nextAction());
}

test "landing: early close, defer timeout, natural close during defer, and forced token mismatch" {
    const cfg: landing.LandingConfig = .{
        .hard_budget = 14,
        .landing_margin = 7,
        .wrap_up_cue = &cue_tokens,
        .think_close = &close_tokens,
        .think_end_token = think_end,
        .sentence_boundary_tokens = &sentence_stops,
        .max_defer_tokens = 2,
    };

    var early = try landing.StateMachine.init(cfg, null);
    _ = try early.commitToken(10);
    const closed_early = try early.commitToken(think_end);
    try t.expectEqual(landing.Phase.closed_natural, closed_early.phase);
    try t.expectEqual(@as(u32, 0), early.soft_triggers);
    try t.expectEqual(@as(u32, 0), early.hard_triggers);
    try t.expectEqual(@as(?u32, 1), early.natural_close_at);

    var defer_close = try landing.StateMachine.init(cfg, null);
    for (0..7) |_| _ = try defer_close.commitToken(10);
    try t.expectEqual(landing.Phase.soft_deferring, defer_close.phase);
    const closed_def = try defer_close.commitToken(think_end);
    try t.expectEqual(landing.Phase.closed_natural, closed_def.phase);
    try t.expectEqual(@as(u32, 0), defer_close.soft_triggers);

    var defer_cap = try landing.StateMachine.init(cfg, null);
    for (0..7) |_| _ = try defer_cap.commitToken(10);
    try t.expectEqual(landing.Phase.soft_deferring, defer_cap.phase);
    _ = try defer_cap.commitToken(10);
    try t.expectEqual(landing.Phase.soft_deferring, defer_cap.phase);
    const cap_armed = try defer_cap.commitToken(10);
    try t.expectEqual(landing.Phase.soft_cue_armed, cap_armed.phase);
    try t.expectEqual(@as(?u32, 9), defer_cap.soft_armed_at);

    try t.expectError(error.UnexpectedForcedToken, defer_cap.commitToken(777));
    try t.expectEqual(@as(u32, 0), defer_cap.cue_cursor);
    for (cue_tokens) |ct| _ = try defer_cap.commitToken(ct);
    _ = try defer_cap.commitToken(11);
    _ = try defer_cap.commitToken(12);
    try t.expectEqual(landing.Phase.hard_closing, defer_cap.phase);
    try t.expectError(error.UnexpectedForcedToken, defer_cap.commitToken(777));
    try t.expectEqual(@as(u32, 0), defer_cap.close_cursor);
    for (close_tokens) |ct| _ = try defer_cap.commitToken(ct);
    try t.expectEqual(landing.Phase.closed_hard, defer_cap.phase);
}

test "landing: speculative draft rejection and partial rewind match 1-token reference bit-for-bit" {
    const cfg: landing.LandingConfig = .{
        .hard_budget = 11,
        .landing_margin = 5,
        .wrap_up_cue = &cue_tokens,
        .think_close = &close_tokens,
        .think_end_token = think_end,
    };
    const draft_seq = [_]u32{ 21, 22, 501, 502, 503, 33, 34, 900, 901 };

    var rec: HookRecorder = .{};
    var sm = try landing.StateMachine.init(cfg, rec.hook());
    for (0..4) |i| _ = try sm.commitToken(@intCast(100 + i));
    const snap = sm.checkpoint();

    for (draft_seq) |tok| _ = try sm.commitToken(tok);
    try t.expectEqual(landing.Phase.closed_hard, sm.phase);
    try t.expectEqual(@as(u32, 1), rec.arm_count);

    try sm.rollback(snap);
    try t.expectEqualDeep(snap, sm.checkpoint());
    try t.expectEqual(@as(u32, 1), rec.rollback_count);
    try t.expectEqual(@as(?u32, 4), rec.last_rewound_to);

    for (0..draft_seq.len + 1) |accepted_len| {
        var spec_sm = try landing.StateMachine.init(cfg, null);
        var ref_sm = try landing.StateMachine.init(cfg, null);
        for (0..4) |i| {
            const tok: u32 = @intCast(100 + i);
            _ = try spec_sm.commitToken(tok);
            _ = try ref_sm.commitToken(tok);
        }
        const pre_snap = spec_sm.checkpoint();
        for (draft_seq) |tok| _ = try spec_sm.commitToken(tok);
        try spec_sm.rewindTo(pre_snap, draft_seq[0..accepted_len]);

        for (draft_seq[0..accepted_len]) |tok| _ = try ref_sm.commitToken(tok);
        try t.expectEqualDeep(ref_sm.checkpoint(), spec_sm.checkpoint());
        try t.expectEqual(ref_sm.nextAction(), spec_sm.nextAction());
        try t.expectEqual(ref_sm.maxSpeculativeRoom(), spec_sm.maxSpeculativeRoom());
    }

    var bad_sm = try landing.StateMachine.init(cfg, null);
    for (0..4) |i| _ = try bad_sm.commitToken(@intCast(100 + i));
    const bad_snap = bad_sm.checkpoint();
    for (draft_seq[0..4]) |tok| _ = try bad_sm.commitToken(tok);
    try t.expectError(error.UnexpectedForcedToken, bad_sm.rewindTo(bad_snap, &.{ 21, 22, 999 }));
    try t.expectEqualDeep(bad_snap, bad_sm.checkpoint());

    bad_sm.reset();
    try t.expectEqual(landing.Phase.thinking, bad_sm.phase);
    try t.expectEqual(@as(u32, 0), bad_sm.think_tokens);
    try t.expectError(error.InvalidCheckpoint, bad_sm.rollback(bad_snap));
}

test "landing: mid-batch think_arm capacity reservation never allocates or panics under loop-guard" {
    const think_arm: u32 = 888;
    const batch = [_]u32{ 10, 11, think_arm, 12, 13, 14, 15, 16 };

    var inactive_sm = try landing.StateMachine.initInactive(.{
        .hard_budget = 10,
        .landing_margin = 5,
        .wrap_up_cue = &cue_tokens,
        .think_close = &close_tokens,
        .think_end_token = think_end,
    }, null);
    try t.expectEqual(landing.Phase.inactive, inactive_sm.phase);
    inactive_sm.armThinking();
    try t.expectEqual(landing.Phase.thinking, inactive_sm.phase);

    const req = landing.analyzeBatchForReservation(
        &batch,
        think_arm,
        40,
        false,
        true,
        2,
        cue_tokens.len,
        close_tokens.len,
        0,
        0,
        32,
    );
    try t.expect(req.think_armed_mid_batch);

    var fail = t.FailingAllocator.init(t.allocator, .{});
    const gpa = fail.allocator();
    var bufs: landing.LandingBuffers = .{};
    defer bufs.deinit(gpa);
    try bufs.force.appendSlice(gpa, &.{ 7, 8 });

    const plan = try landing.reserveLandingCapacity(gpa, &bufs, req);
    try t.expectEqual(@as(usize, 2 + cue_tokens.len + close_tokens.len), plan.force_capacity);
    try t.expectEqual(@as(usize, 40 + batch.len + cue_tokens.len + close_tokens.len), plan.long_loop_prev_capacity);
    try t.expect(plan.long_loop_new_entries > 0);
    try t.expectEqual(@as(usize, batch.len), plan.answer_loop_prev_capacity);

    fail.fail_index = fail.alloc_index;
    bufs.force.appendSliceAssumeCapacity(&cue_tokens);
    bufs.force.appendSliceAssumeCapacity(&close_tokens);
    try t.expectEqual(@as(usize, 2 + cue_tokens.len + close_tokens.len), bufs.force.items.len);

    for (0..plan.long_loop_prev_capacity) |i| {
        bufs.long_loop_prev.appendAssumeCapacity(@intCast(i));
    }
    for (0..plan.long_loop_new_entries) |i| {
        const gop = bufs.long_loop_last.getOrPutAssumeCapacity(@as(u64, i) + 1);
        gop.value_ptr.* = @intCast(i + 32);
    }
    for (0..plan.answer_loop_prev_capacity) |i| {
        bufs.answer_loop_prev.appendAssumeCapacity(@intCast(i));
    }
    try t.expect(!fail.has_induced_failure);
}

test "errors: invalid configs, capacity overflows, unexpected forced tokens, and OOM rollback" {
    const auto_req: controller.RequestEffort = .{ .mode = .auto, .auto_enabled = true };
    const ok_sig: controller.PromptSignals = .{
        .prompt_tokens = 32,
        .context_window = 4096,
        .context_remaining = 2048,
    };
    try t.expectError(error.InvalidBudgetBounds, controller.resolve(auto_req, .{ .min_budget = 0, .max_budget = 100 }, ok_sig));
    try t.expectError(error.InvalidBudgetBounds, controller.resolve(auto_req, .{ .min_budget = 200, .max_budget = 100 }, ok_sig));
    try t.expectError(error.InvalidBasisPoints, controller.resolve(auto_req, .{ .headroom_cap_bps = 0 }, ok_sig));
    try t.expectError(error.InvalidBasisPoints, controller.resolve(auto_req, .{ .headroom_cap_bps = 10_001 }, ok_sig));
    try t.expectError(error.InvalidBasisPoints, controller.resolve(auto_req, .{ .low_tier_bps = 6000, .medium_tier_bps = 5000 }, ok_sig));
    try t.expectError(
        error.InvalidContextWindow,
        controller.resolve(auto_req, .{}, .{ .prompt_tokens = 10, .context_window = 100, .context_remaining = 101 }),
    );
    try t.expectError(
        error.InsufficientContext,
        controller.resolve(auto_req, .{ .min_budget = 64, .max_budget = 512 }, .{ .prompt_tokens = 10, .context_window = 512, .context_remaining = 63 }),
    );
    try t.expectError(
        error.InsufficientContext,
        controller.resolve(auto_req, .{ .min_budget = 64, .max_budget = 512 }, .{ .prompt_tokens = 10, .context_window = 512, .context_remaining = 0 }),
    );

    const bad_cue = [_]u32{ 501, think_end };
    const bad_close = [_]u32{ 900, 902 };
    try t.expectError(error.InvalidHardBudget, landing.StateMachine.init(.{ .hard_budget = 0, .landing_margin = 5, .wrap_up_cue = &cue_tokens, .think_close = &close_tokens, .think_end_token = think_end }, null));
    try t.expectError(error.EmptyWrapUpCue, landing.StateMachine.init(.{ .hard_budget = 20, .landing_margin = 5, .wrap_up_cue = &.{}, .think_close = &close_tokens, .think_end_token = think_end }, null));
    try t.expectError(error.EmptyThinkClose, landing.StateMachine.init(.{ .hard_budget = 20, .landing_margin = 5, .wrap_up_cue = &cue_tokens, .think_close = &.{}, .think_end_token = think_end }, null));
    try t.expectError(error.InvalidLandingMargin, landing.StateMachine.init(.{ .hard_budget = 20, .landing_margin = 0, .wrap_up_cue = &cue_tokens, .think_close = &close_tokens, .think_end_token = think_end }, null));
    try t.expectError(error.MarginExceedsBudget, landing.StateMachine.init(.{ .hard_budget = 20, .landing_margin = 20, .wrap_up_cue = &cue_tokens, .think_close = &close_tokens, .think_end_token = think_end }, null));
    try t.expectError(error.MarginTooSmallForCue, landing.StateMachine.init(.{ .hard_budget = 20, .landing_margin = 3, .wrap_up_cue = &cue_tokens, .think_close = &close_tokens, .think_end_token = think_end }, null));
    try t.expectError(error.DeferExceedsMargin, landing.StateMachine.init(.{ .hard_budget = 20, .landing_margin = 5, .wrap_up_cue = &cue_tokens, .think_close = &close_tokens, .think_end_token = think_end, .max_defer_tokens = 2 }, null));
    try t.expectError(error.DeferExceedsMargin, landing.StateMachine.init(.{ .hard_budget = std.math.maxInt(u32), .landing_margin = 10, .wrap_up_cue = &cue_tokens, .think_close = &close_tokens, .think_end_token = think_end, .max_defer_tokens = std.math.maxInt(u32) }, null));
    try t.expectError(error.MissingThinkEndInClose, landing.StateMachine.init(.{ .hard_budget = 20, .landing_margin = 5, .wrap_up_cue = &cue_tokens, .think_close = &bad_close, .think_end_token = think_end }, null));
    try t.expectError(error.CueContainsThinkEnd, landing.StateMachine.init(.{ .hard_budget = 20, .landing_margin = 5, .wrap_up_cue = &bad_cue, .think_close = &close_tokens, .think_end_token = think_end }, null));

    try t.expectError(error.InvalidLoopGram, landing.planLandingCapacity(.{
        .emitted_len = 0,
        .batch_len = 4,
        .think_open_initially = true,
        .loop_guard_active = true,
        .long_loop_gram = 0,
    }));
    try t.expectError(error.CapacityOverflow, landing.planLandingCapacity(.{
        .emitted_len = std.math.maxInt(usize),
        .batch_len = 1,
        .think_open_initially = true,
    }));
    try t.expectError(error.CapacityOverflow, landing.planLandingCapacity(.{
        .emitted_len = 0,
        .batch_len = 1,
        .think_open_initially = true,
        .wrap_up_cue_len = std.math.maxInt(usize),
        .think_close_len = 1,
    }));
    try t.expectError(error.CapacityOverflow, landing.planLandingCapacity(.{
        .emitted_len = @as(usize, std.math.maxInt(u32)),
        .batch_len = 1,
        .think_open_initially = true,
        .loop_guard_active = true,
    }));

    const oom_req: landing.CapacityRequest = .{
        .emitted_len = 32,
        .batch_len = 40,
        .think_open_initially = false,
        .think_armed_mid_batch = true,
        .loop_guard_active = true,
        .existing_force_len = 1,
        .wrap_up_cue_len = 4,
        .think_close_len = 3,
    };
    var fail_at: usize = 0;
    while (fail_at < 16) : (fail_at += 1) {
        var bufs: landing.LandingBuffers = .{};
        defer bufs.deinit(t.allocator);
        try bufs.force.append(t.allocator, 99);
        var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = fail_at, .resize_fail_index = fail_at });
        const res = landing.reserveLandingCapacity(failing.allocator(), &bufs, oom_req);
        if (failing.has_induced_failure) {
            try t.expectError(error.OutOfMemory, res);
            try t.expectEqualSlices(u32, &.{99}, bufs.force.items);
            try t.expectEqual(@as(usize, 0), bufs.long_loop_prev.items.len);
            try t.expectEqual(@as(usize, 0), bufs.long_loop_last.count());
        } else {
            _ = try res;
            break;
        }
    }
    try t.expect(fail_at > 0 and fail_at < 16);
}

test {
    _ = @import("regression_test.zig");
}
