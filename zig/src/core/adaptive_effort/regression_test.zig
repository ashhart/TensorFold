const std = @import("std");
const controller = @import("controller.zig");
const landing = @import("landing.zig");
const t = std.testing;

const think_arm: u32 = 888;
const cfg: landing.LandingConfig = .{
    .hard_budget = 10,
    .landing_margin = 5,
    .wrap_up_cue = &.{ 501, 502, 503 },
    .think_close = &.{ 900, 901 },
    .think_end_token = 901,
    .think_arm_token = think_arm,
};
const draft = [_]u32{ 10, 11, think_arm, 12, 13, think_arm, 15, 16, 501, 502, 503, 17, 18, 900, 901, 42 };

const Recorder = struct {
    arms: u32 = 0,
    rollbacks: u32 = 0,
    rewound_to: ?u32 = null,

    fn hook(self: *Recorder) landing.CueHook {
        return .{ .ctx = self, .on_arm = onArm, .on_rollback = onRollback };
    }

    fn onArm(ctx: *anyopaque, event: landing.CueEvent) void {
        const self: *Recorder = @ptrCast(@alignCast(ctx));
        std.debug.assert(event.armed_at_think_tokens == 5);
        self.arms += 1;
    }

    fn onRollback(ctx: *anyopaque, rewound_to: u32) void {
        const self: *Recorder = @ptrCast(@alignCast(ctx));
        self.rollbacks += 1;
        self.rewound_to = rewound_to;
    }
};

fn ordinaryToken(sm: *landing.StateMachine, token: u32) !void {
    if (sm.phase == .inactive and token == think_arm) {
        sm.armThinking();
    } else {
        _ = try sm.commitToken(token);
    }
}

fn expectParity(reference: *const landing.StateMachine, replay: *const landing.StateMachine) !void {
    try t.expectEqualDeep(reference.checkpoint(), replay.checkpoint());
    try t.expectEqual(reference.nextAction(), replay.nextAction());
    try t.expectEqual(reference.maxSpeculativeRoom(), replay.maxSpeculativeRoom());
}

test "regression: every inactive prefix replays activation, cue injection, and hard close" {
    for (0..draft.len + 1) |accepted_len| {
        var rec: Recorder = .{};
        var replay = try landing.StateMachine.initInactive(cfg, rec.hook());
        var reference = try landing.StateMachine.initInactive(cfg, null);
        const snap = replay.checkpoint();
        for (draft) |token| try ordinaryToken(&replay, token);
        try t.expectEqual(landing.Phase.closed_hard, replay.phase);

        try replay.rewindTo(snap, draft[0..accepted_len]);
        for (draft[0..accepted_len]) |token| try ordinaryToken(&reference, token);
        try expectParity(&reference, &replay);
        try t.expectEqual(@as(u32, 1), rec.rollbacks);
        try t.expectEqual(@as(?u32, 0), rec.rewound_to);
        try t.expectEqual(@as(u32, if (accepted_len >= 8) 2 else 1), rec.arms);

        for (draft[accepted_len..]) |token| {
            try ordinaryToken(&reference, token);
            try ordinaryToken(&replay, token);
            try expectParity(&reference, &replay);
        }
        try t.expectEqual(landing.Phase.closed_hard, replay.phase);
        try t.expectEqual(@as(u32, 10), replay.think_tokens);
        try t.expectEqual(@as(u64, 13), replay.steps_committed);
        try t.expectEqual(@as(u32, 1), replay.soft_triggers);
        try t.expectEqual(@as(u32, 1), replay.hard_triggers);
        try t.expectEqual(@as(u32, 2), rec.arms);
    }
}

test "regression: replay errors undo activation and both landing stages atomically" {
    for ([_]usize{ 9, 14 }) |bad_index| {
        var rec: Recorder = .{};
        var sm = try landing.StateMachine.initInactive(cfg, rec.hook());
        const snap = sm.checkpoint();
        for (draft) |token| try ordinaryToken(&sm, token);
        var invalid = draft;
        invalid[bad_index] = 999;
        try t.expectError(error.UnexpectedForcedToken, sm.rewindTo(snap, &invalid));
        try t.expectEqualDeep(snap, sm.checkpoint());
        try t.expectEqual(@as(u32, 2), rec.rollbacks);
        try t.expectEqual(@as(u32, 2), rec.arms);
        try t.expectEqual(@as(?u32, 0), rec.rewound_to);
        try sm.rewindTo(snap, &draft);
        try t.expectEqual(landing.Phase.closed_hard, sm.phase);
        sm.reset();
        try t.expectEqual(landing.Phase.inactive, sm.phase);
        try t.expectError(error.InvalidCheckpoint, sm.rewindTo(snap, &draft));
    }
}

test "regression: configured marker matches manual arming and cannot reopen closed thinking" {
    const natural = [_]u32{ 10, think_arm, 12, 901, think_arm };
    for ([_][]const u32{ &draft, &natural }) |tokens| {
        var manual = try landing.StateMachine.initInactive(cfg, null);
        var automatic = try landing.StateMachine.initInactive(cfg, null);
        const snap = automatic.checkpoint();
        for (tokens) |token| {
            try ordinaryToken(&manual, token);
            _ = try automatic.commitToken(token);
            try expectParity(&manual, &automatic);
        }
        for (0..tokens.len + 1) |accepted_len| {
            var reference = try landing.StateMachine.initInactive(cfg, null);
            try automatic.rewindTo(snap, tokens[0..accepted_len]);
            for (tokens[0..accepted_len]) |token| try ordinaryToken(&reference, token);
            try expectParity(&reference, &automatic);
            for (tokens[accepted_len..]) |token| _ = try automatic.commitToken(token);
        }
    }
    var unconfigured = cfg;
    unconfigured.think_arm_token = null;
    var inactive = try landing.StateMachine.initInactive(unconfigured, null);
    _ = try inactive.commitToken(think_arm);
    try t.expectEqual(landing.Phase.inactive, inactive.phase);
    inactive.armThinking();
    try t.expectEqual(landing.Phase.thinking, inactive.phase);
}

test "regression: auto budget refuses infeasible headroom and preserves the answer reserve" {
    const req: controller.RequestEffort = .{ .mode = .auto, .auto_enabled = true };
    var signals: controller.PromptSignals = .{
        .prompt_tokens = 32,
        .context_window = 4096,
        .context_remaining = 300,
    };
    try t.expectError(error.InsufficientContext, controller.resolve(req, .{}, signals));
    signals.context_window = std.math.maxInt(u32);

    for ([_]u16{ 1, 3333, 5000, 9999, 10_000 }) |bps| {
        const policy: controller.BudgetPolicy = .{ .headroom_cap_bps = bps };
        const threshold: u32 = policy.answer_reserve + @as(u32, @intCast(
            (@as(u64, policy.min_budget) * 10_000 + bps - 1) / bps,
        ));
        for ([_]u32{ 0, 63, 120, 255, 256, 300, threshold - 2, threshold - 1 }) |remaining| {
            signals.context_remaining = remaining;
            try t.expectError(error.InsufficientContext, controller.resolve(req, policy, signals));
        }
        for ([_]u32{ threshold, threshold + 1, threshold + 2, std.math.maxInt(u32) }) |remaining| {
            signals.context_remaining = remaining;
            const decision = try controller.resolve(req, policy, signals);
            const budget = decision.budget.?;
            const cap = (@as(u64, remaining - policy.answer_reserve) * bps) / 10_000;
            try t.expect(budget >= policy.min_budget and budget <= policy.max_budget);
            try t.expect(budget <= cap);
            try t.expect(remaining - budget >= policy.answer_reserve);
            if (remaining == threshold) try t.expectEqual(policy.min_budget, budget);
        }
    }

    for (0..701) |remaining| {
        signals.context_remaining = @intCast(remaining);
        if (remaining < 384) {
            try t.expectError(error.InsufficientContext, controller.resolve(req, .{}, signals));
        } else {
            const decision = try controller.resolve(req, .{}, signals);
            try t.expectEqual(@as(?u32, @intCast(@min(160, (remaining - 256) / 2))), decision.budget);
        }
    }
}

test "regression: budget feasibility handles full integer bounds and static pass-through" {
    const req: controller.RequestEffort = .{ .mode = .auto, .auto_enabled = true };
    const max = std.math.maxInt(u32);
    var signals: controller.PromptSignals = .{ .prompt_tokens = 32, .context_window = 0, .context_remaining = max };
    var policy: controller.BudgetPolicy = .{
        .min_budget = max,
        .max_budget = max,
        .answer_reserve = 0,
        .headroom_cap_bps = 10_000,
    };
    const full = try controller.resolve(req, policy, signals);
    try t.expectEqual(@as(?u32, max), full.budget);
    try t.expectEqual(@as(?u16, 10_000), full.headroom_bps);
    policy.answer_reserve = 1;
    try t.expectError(error.InsufficientContext, controller.resolve(req, policy, signals));
    policy.answer_reserve = 0;
    policy.headroom_cap_bps = 9999;
    try t.expectError(error.InsufficientContext, controller.resolve(req, policy, signals));
    try t.expectError(error.InsufficientContext, controller.resolve(req, .{ .answer_reserve = max }, signals));

    signals.context_remaining = 10_000;
    const unit = try controller.resolve(req, .{
        .min_budget = 1,
        .max_budget = 1,
        .answer_reserve = 0,
        .headroom_cap_bps = 1,
    }, signals);
    try t.expectEqual(@as(?u32, 1), unit.budget);
    signals.context_remaining -= 1;
    try t.expectError(error.InsufficientContext, controller.resolve(req, .{
        .min_budget = 1,
        .max_budget = 1,
        .answer_reserve = 0,
        .headroom_cap_bps = 1,
    }, signals));

    const invalid_policy: controller.BudgetPolicy = .{ .min_budget = 0, .headroom_cap_bps = 0 };
    const invalid_signals: controller.PromptSignals = .{ .prompt_tokens = 32, .context_window = 1, .context_remaining = 2 };
    for ([_]controller.RequestEffort{
        .{ .mode = .auto, .auto_enabled = false },
        .{ .mode = .high, .auto_enabled = true },
        .{ .mode = .auto, .auto_enabled = true, .explicit_budget = 0 },
    }) |static| {
        const decision = try controller.resolve(static, invalid_policy, invalid_signals);
        try t.expectEqual(.passthrough, decision.kind);
        try t.expectEqual(static.explicit_budget, decision.budget);
    }
}
