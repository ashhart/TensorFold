const estimator = @import("estimator.zig");
const landing = @import("landing.zig");
const answer_temp = @import("answer_temp.zig");

pub const Error = estimator.Error || landing.Error || answer_temp.Error || error{
    TurnNotActive,
};

pub const SessionConfig = struct {
    budget_policy: estimator.BudgetPolicy = .{},
    convergence: estimator.ConvergenceConfig = .{},
    answer_schedule: answer_temp.AnswerScheduleConfig = .{},
    landing_margin: u32 = 48,
    early_grace_tokens: u32 = 24,
    max_defer_tokens: u32 = 0,
    soft_cue_tokens: []const i32 = &.{},
    hard_close_tokens: []const i32,
    think_open_token: ?i32 = null,
    think_end_token: i32,
    sentence_break_tokens: []const i32 = &.{},

    pub fn validate(self: SessionConfig) Error!void {
        try self.budget_policy.validate();
        try self.convergence.validate();
        try self.answer_schedule.validate();
        if (self.hard_close_tokens.len == 0) return error.InvalidLandingConfig;
    }
};

pub const TurnRequest = struct {
    mode: estimator.EffortMode = .unset,
    explicit_budget: ?u32 = null,
    prompt: []const u8 = "",
    prompt_tokens: u32 = 0,
    max_new_tokens: u32 = 2048,
    tool_count: u16 = 0,
    turn_depth: u16 = 0,
    structured_output: bool = false,
    start_in_think: bool = true,
    base_sampling: answer_temp.SamplingParams = .{},
};

pub const SessionCheckpoint = struct {
    turn_active: bool,
    turn_tokens: u32,
    landing_cp: landing.LandingCheckpoint,
    convergence_cp: estimator.ConvergenceSnapshot,
};

pub const TurnSummary = struct {
    turn_index: u32,
    decision: estimator.BudgetDecision,
    phase: landing.Phase,
    close_reason: landing.CloseReason,
    thinking_tokens: u32,
    answer_tokens: u32,
    cue_tokens_emitted: u32,
    close_tokens_emitted: u32,
    early_converged: bool,
    handles_clean: bool,
};

// Coordinates complexity estimation, integer NLL convergence, soft landing, and answer sampling.
pub const ReasoningAutoSession = struct {
    cfg: SessionConfig,
    convergence: estimator.ConvergenceMonitor,
    landing: landing.LandingMachine,
    turn_active: bool = false,
    completed_turns: u32 = 0,
    turn_tokens: u32 = 0,
    base_sampling: answer_temp.SamplingParams = .{},
    current_decision: estimator.BudgetDecision = .{
        .active = false,
        .pass_through = true,
        .mode = .unset,
        .band = .trivial,
        .score_bps = 0,
        .think_budget = 0,
        .available_headroom = 0,
        .clamped_by_headroom = false,
    },

    pub fn init(cfg: SessionConfig) Error!ReasoningAutoSession {
        try cfg.validate();
        return .{
            .cfg = cfg,
            .convergence = try estimator.ConvergenceMonitor.init(cfg.convergence),
            .landing = landing.LandingMachine.initDisabled(cfg.think_end_token),
        };
    }

    pub fn capacityPlan(self: *const ReasoningAutoSession) Error!landing.CapacityPlan {
        const close_len: u32 = @intCast(self.cfg.hard_close_tokens.len);
        const probe_budget = @max(self.cfg.budget_policy.min_think_tokens, close_len);
        return landing.planCapacity(.{
            .hard_budget = probe_budget,
            .landing_margin = self.cfg.landing_margin,
            .early_grace_tokens = self.cfg.early_grace_tokens,
            .max_defer_tokens = self.cfg.max_defer_tokens,
            .soft_cue_tokens = self.cfg.soft_cue_tokens,
            .hard_close_tokens = self.cfg.hard_close_tokens,
            .think_open_token = self.cfg.think_open_token,
            .think_end_token = self.cfg.think_end_token,
            .sentence_break_tokens = self.cfg.sentence_break_tokens,
        });
    }

    pub fn beginTurn(self: *ReasoningAutoSession, req: TurnRequest) Error!estimator.BudgetDecision {
        try req.base_sampling.validate();
        const profile = estimator.extractPromptProfile(
            req.prompt,
            req.prompt_tokens,
            req.tool_count,
            req.turn_depth,
            req.structured_output,
        );
        const decision = try estimator.decideBudget(
            req.mode,
            req.explicit_budget,
            profile,
            req.max_new_tokens,
            self.cfg.budget_policy,
        );
        const close_len: u32 = @intCast(self.cfg.hard_close_tokens.len);
        if (decision.active and decision.think_budget < close_len) {
            return error.InsufficientAnswerReserve;
        }
        var next_landing = if (decision.active)
            try landing.LandingMachine.init(.{
                .hard_budget = decision.think_budget,
                .landing_margin = self.cfg.landing_margin,
                .early_grace_tokens = self.cfg.early_grace_tokens,
                .max_defer_tokens = self.cfg.max_defer_tokens,
                .soft_cue_tokens = self.cfg.soft_cue_tokens,
                .hard_close_tokens = self.cfg.hard_close_tokens,
                .think_open_token = self.cfg.think_open_token,
                .think_end_token = self.cfg.think_end_token,
                .sentence_break_tokens = self.cfg.sentence_break_tokens,
            }, req.start_in_think)
        else
            landing.LandingMachine.initDisabled(self.cfg.think_end_token);
        if (self.turn_active) {
            self.landing.abort();
            self.turn_active = false;
        }
        const carried_handles = self.landing.handles;
        next_landing.handles.acquired_total += carried_handles.acquired_total;
        next_landing.handles.released_total += carried_handles.released_total;
        next_landing.handles.peak_active = @max(
            next_landing.handles.peak_active,
            carried_handles.peak_active,
        );
        self.convergence.reset();
        self.base_sampling = req.base_sampling;
        self.current_decision = decision;
        self.turn_tokens = 0;
        self.landing = next_landing;
        self.turn_active = true;
        return decision;
    }

    pub fn nextAction(self: *const ReasoningAutoSession) landing.StepAction {
        if (!self.turn_active) return .allow_sample;
        return self.landing.nextAction();
    }

    pub fn effectiveSampling(self: *const ReasoningAutoSession) Error!answer_temp.ResolvedSampling {
        return answer_temp.resolveSampling(
            self.landing.phase,
            self.turn_active and self.current_decision.active,
            self.base_sampling,
            self.cfg.answer_schedule,
        );
    }

    pub fn commitToken(
        self: *ReasoningAutoSession,
        token_id: i32,
        chosen_nll_mnats: ?u32,
    ) Error!landing.StepOutcome {
        if (!self.turn_active) return error.TurnNotActive;
        const was_thinking = self.landing.phase == .thinking;
        var step = try self.landing.commitToken(token_id);
        self.turn_tokens = self.turn_tokens +| 1;
        if (was_thinking and self.landing.phase == .thinking) {
            if (chosen_nll_mnats) |nll| {
                if (self.convergence.observeMilliNats(nll)) {
                    if (self.landing.triggerEarlyLanding()) {
                        step = self.landing.currentOutcome(false);
                    }
                }
            }
        }
        return step;
    }

    pub fn checkpoint(self: *const ReasoningAutoSession) SessionCheckpoint {
        return .{
            .turn_active = self.turn_active,
            .turn_tokens = self.turn_tokens,
            .landing_cp = self.landing.checkpoint(),
            .convergence_cp = self.convergence.checkpoint(),
        };
    }

    pub fn rollback(self: *ReasoningAutoSession, cp: SessionCheckpoint) void {
        self.turn_active = cp.turn_active;
        self.turn_tokens = cp.turn_tokens;
        self.landing.rollback(cp.landing_cp);
        self.convergence.restore(cp.convergence_cp);
    }

    pub fn endTurn(self: *ReasoningAutoSession) Error!TurnSummary {
        if (!self.turn_active) return error.TurnNotActive;
        if (self.landing.enabled and !self.landing.phase.isClosed()) {
            self.landing.abort();
        }
        self.turn_active = false;
        const summary = TurnSummary{
            .turn_index = self.completed_turns,
            .decision = self.current_decision,
            .phase = self.landing.phase,
            .close_reason = self.landing.close_reason,
            .thinking_tokens = self.landing.thinking_tokens,
            .answer_tokens = self.landing.answer_tokens,
            .cue_tokens_emitted = self.landing.cue_tokens_emitted,
            .close_tokens_emitted = self.landing.close_tokens_emitted,
            .early_converged = self.landing.early_converged,
            .handles_clean = self.landing.handles.isClean(),
        };
        self.completed_turns += 1;
        return summary;
    }

    pub fn resetSession(self: *ReasoningAutoSession) void {
        self.landing.abort();
        self.turn_active = false;
        self.turn_tokens = 0;
        self.convergence.reset();
    }
};
