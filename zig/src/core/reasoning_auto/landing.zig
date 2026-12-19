const std = @import("std");

pub const Error = error{
    InvalidLandingConfig,
    ForcedTokenMismatch,
    TurnAborted,
};

pub const LandingConfig = struct {
    hard_budget: u32,
    landing_margin: u32 = 48,
    early_grace_tokens: u32 = 24,
    max_defer_tokens: u32 = 0,
    soft_cue_tokens: []const i32 = &.{},
    hard_close_tokens: []const i32,
    think_open_token: ?i32 = null,
    think_end_token: i32,
    sentence_break_tokens: []const i32 = &.{},

    pub fn validate(self: LandingConfig) Error!void {
        if (self.hard_budget == 0) return error.InvalidLandingConfig;
        if (self.hard_close_tokens.len == 0) return error.InvalidLandingConfig;
        if (self.hard_close_tokens.len > self.hard_budget) return error.InvalidLandingConfig;
        if (self.soft_cue_tokens.len > std.math.maxInt(u32)) return error.InvalidLandingConfig;
        if (self.hard_close_tokens.len > std.math.maxInt(u32)) return error.InvalidLandingConfig;
    }
};

pub const CapacityPlan = struct {
    force_slots: usize,
    total_injected_max: usize,
    long_loop_reserve: usize,
    pre_arm_required: bool,
};

// Computes exact ring slots required before decode so mid-batch arming never overflows.
pub fn planCapacity(cfg: LandingConfig) Error!CapacityPlan {
    try cfg.validate();
    const cue_len = cfg.soft_cue_tokens.len;
    const close_len = cfg.hard_close_tokens.len;
    const total = cue_len + close_len;
    return .{
        .force_slots = @max(cue_len, close_len),
        .total_injected_max = total,
        .long_loop_reserve = total + 1,
        .pre_arm_required = cfg.think_open_token != null,
    };
}

pub const Phase = enum {
    idle,
    thinking,
    soft_defer,
    warning_cue,
    wrap_up_grace,
    hard_close,
    closed_natural,
    closed_hard,
    aborted,

    pub fn isClosed(self: Phase) bool {
        return self == .closed_natural or self == .closed_hard;
    }

    pub fn isInThinkingRegion(self: Phase) bool {
        return switch (self) {
            .thinking, .soft_defer, .warning_cue, .wrap_up_grace, .hard_close => true,
            else => false,
        };
    }
};

pub const CloseReason = enum {
    none,
    natural,
    natural_during_grace,
    hard_budget_exhausted,
    hard_after_early_convergence,
    aborted,
};

pub const StepAction = union(enum) {
    allow_sample,
    force_cue_token: i32,
    force_close_token: i32,
    answer_ready,
};

pub const StepOutcome = struct {
    phase: Phase,
    close_reason: CloseReason,
    thinking_tokens: u32,
    remaining_before_hard_close: u32,
    closed_this_step: bool,
};

pub const RingHandleLedger = struct {
    active_cue_handles: u32 = 0,
    active_close_handles: u32 = 0,
    acquired_total: u32 = 0,
    released_total: u32 = 0,
    peak_active: u32 = 0,

    pub fn activeCount(self: RingHandleLedger) u32 {
        return self.active_cue_handles + self.active_close_handles;
    }

    pub fn isClean(self: RingHandleLedger) bool {
        return self.activeCount() == 0 and self.acquired_total == self.released_total;
    }

    fn acquireCue(self: *RingHandleLedger) void {
        self.active_cue_handles += 1;
        self.acquired_total += 1;
        self.peak_active = @max(self.peak_active, self.activeCount());
    }

    fn releaseCue(self: *RingHandleLedger) void {
        if (self.active_cue_handles > 0) {
            self.active_cue_handles -= 1;
            self.released_total += 1;
        }
    }

    fn acquireClose(self: *RingHandleLedger) void {
        self.active_close_handles += 1;
        self.acquired_total += 1;
        self.peak_active = @max(self.peak_active, self.activeCount());
    }

    fn releaseClose(self: *RingHandleLedger) void {
        if (self.active_close_handles > 0) {
            self.active_close_handles -= 1;
            self.released_total += 1;
        }
    }

    fn releaseAll(self: *RingHandleLedger) void {
        while (self.active_cue_handles > 0) self.releaseCue();
        while (self.active_close_handles > 0) self.releaseClose();
    }
};

pub const LandingCheckpoint = struct {
    phase: Phase,
    close_reason: CloseReason,
    effective_hard_budget: u32,
    thinking_tokens: u32,
    answer_tokens: u32,
    defer_tokens_used: u32,
    cue_cursor: u32,
    close_cursor: u32,
    cue_tokens_emitted: u32,
    close_tokens_emitted: u32,
    early_converged: bool,
    armed_by_open_token: bool,
    last_token_was_sentence_break: bool,
    handles: RingHandleLedger,
};

pub const LandingMachine = struct {
    cfg: LandingConfig,
    enabled: bool = true,
    phase: Phase = .idle,
    close_reason: CloseReason = .none,
    effective_hard_budget: u32 = 0,
    thinking_tokens: u32 = 0,
    answer_tokens: u32 = 0,
    defer_tokens_used: u32 = 0,
    cue_cursor: u32 = 0,
    close_cursor: u32 = 0,
    cue_tokens_emitted: u32 = 0,
    close_tokens_emitted: u32 = 0,
    early_converged: bool = false,
    armed_by_open_token: bool = false,
    last_token_was_sentence_break: bool = false,
    handles: RingHandleLedger = .{},

    pub fn initDisabled(think_end_token: i32) LandingMachine {
        return .{
            .cfg = .{
                .hard_budget = 0,
                .hard_close_tokens = &.{},
                .think_end_token = think_end_token,
            },
            .enabled = false,
            .phase = .idle,
        };
    }

    pub fn init(cfg: LandingConfig, start_in_think: bool) Error!LandingMachine {
        try cfg.validate();
        var m = LandingMachine{
            .cfg = cfg,
            .enabled = true,
            .effective_hard_budget = cfg.hard_budget,
        };
        if (start_in_think) m.enterThinkingInitial();
        return m;
    }

    fn closeLen(self: *const LandingMachine) u32 {
        return @intCast(self.cfg.hard_close_tokens.len);
    }

    fn cueLen(self: *const LandingMachine) u32 {
        return @intCast(self.cfg.soft_cue_tokens.len);
    }

    fn hardCloseStart(self: *const LandingMachine) u32 {
        const cl = self.closeLen();
        if (self.effective_hard_budget <= cl) return 0;
        return self.effective_hard_budget - cl;
    }

    fn softWatermark(self: *const LandingMachine) u32 {
        const hcs = self.hardCloseStart();
        const span = @max(self.cfg.landing_margin, self.cueLen());
        if (hcs <= span) return 0;
        return hcs - span;
    }

    fn isSentenceBreak(self: *const LandingMachine, token_id: i32) bool {
        for (self.cfg.sentence_break_tokens) |tok| {
            if (tok == token_id) return true;
        }
        return false;
    }

    fn enterHardClose(self: *LandingMachine) void {
        self.handles.releaseCue();
        self.phase = .hard_close;
        self.close_cursor = 0;
        self.handles.acquireClose();
    }

    fn enterStage1CueOrGrace(self: *LandingMachine) void {
        const hcs = self.hardCloseStart();
        if (self.thinking_tokens >= hcs) {
            self.enterHardClose();
            return;
        }
        const cl = self.cueLen();
        if (cl > 0 and hcs - self.thinking_tokens >= cl) {
            self.phase = .warning_cue;
            self.cue_cursor = 0;
            self.handles.acquireCue();
            return;
        }
        self.phase = .wrap_up_grace;
    }

    fn enterStage1MaybeDefer(self: *LandingMachine) void {
        const hcs = self.hardCloseStart();
        if (self.thinking_tokens >= hcs) {
            self.enterHardClose();
            return;
        }
        const cl = self.cueLen();
        const can_defer = self.cfg.max_defer_tokens > 0 and
            self.cfg.sentence_break_tokens.len > 0 and
            !self.last_token_was_sentence_break and
            hcs - self.thinking_tokens > cl;
        if (can_defer) {
            self.phase = .soft_defer;
            self.defer_tokens_used = 0;
            return;
        }
        self.enterStage1CueOrGrace();
    }

    fn enterThinkingInitial(self: *LandingMachine) void {
        self.phase = .thinking;
        const hcs = self.hardCloseStart();
        if (self.thinking_tokens >= hcs) {
            self.enterHardClose();
        } else if (self.thinking_tokens >= self.softWatermark()) {
            self.enterStage1CueOrGrace();
        }
    }

    // Pulls Stage 1 + Stage 2 forward on convergence without extending hard_budget.
    pub fn triggerEarlyLanding(self: *LandingMachine) bool {
        if (!self.enabled or self.phase != .thinking) return false;
        const cl: u64 = self.closeLen();
        const cue: u64 = self.cueLen();
        const grace: u64 = self.cfg.early_grace_tokens;
        const proposed: u64 = @as(u64, self.thinking_tokens) + cue + grace + cl;
        if (proposed >= self.effective_hard_budget) return false;
        self.effective_hard_budget = @intCast(proposed);
        self.early_converged = true;
        self.enterStage1MaybeDefer();
        return true;
    }

    pub fn nextAction(self: *const LandingMachine) StepAction {
        if (!self.enabled) return .allow_sample;
        return switch (self.phase) {
            .idle, .thinking, .soft_defer, .wrap_up_grace => .allow_sample,
            .warning_cue => .{ .force_cue_token = self.cfg.soft_cue_tokens[self.cue_cursor] },
            .hard_close => .{ .force_close_token = self.cfg.hard_close_tokens[self.close_cursor] },
            .closed_natural, .closed_hard => .answer_ready,
            .aborted => .answer_ready,
        };
    }

    pub fn currentOutcome(self: *const LandingMachine, closed_now: bool) StepOutcome {
        const hcs = if (self.enabled) self.hardCloseStart() else 0;
        const rem = if (self.enabled and self.phase.isInThinkingRegion() and hcs > self.thinking_tokens)
            hcs - self.thinking_tokens
        else
            0;
        return .{
            .phase = self.phase,
            .close_reason = self.close_reason,
            .thinking_tokens = self.thinking_tokens,
            .remaining_before_hard_close = rem,
            .closed_this_step = closed_now,
        };
    }

    pub fn commitToken(self: *LandingMachine, token_id: i32) Error!StepOutcome {
        if (!self.enabled) return self.currentOutcome(false);
        if (self.phase == .aborted) return error.TurnAborted;
        if (self.phase.isClosed()) {
            self.answer_tokens = self.answer_tokens +| 1;
            return self.currentOutcome(false);
        }
        if (self.phase == .idle) {
            if (self.cfg.think_open_token) |open_tok| {
                if (token_id == open_tok) {
                    self.armed_by_open_token = true;
                    self.enterThinkingInitial();
                }
            }
            return self.currentOutcome(false);
        }
        if (self.phase == .warning_cue) {
            const expected = self.cfg.soft_cue_tokens[self.cue_cursor];
            if (token_id != expected) return error.ForcedTokenMismatch;
            self.thinking_tokens += 1;
            self.cue_tokens_emitted += 1;
            self.cue_cursor += 1;
            if (self.cue_cursor >= self.cueLen()) {
                self.handles.releaseCue();
                if (self.thinking_tokens >= self.hardCloseStart()) {
                    self.enterHardClose();
                } else {
                    self.phase = .wrap_up_grace;
                }
            }
            return self.currentOutcome(false);
        }
        if (self.phase == .hard_close) {
            const expected = self.cfg.hard_close_tokens[self.close_cursor];
            if (token_id != expected) return error.ForcedTokenMismatch;
            self.thinking_tokens += 1;
            self.close_tokens_emitted += 1;
            self.close_cursor += 1;
            if (self.close_cursor >= self.closeLen()) {
                self.handles.releaseClose();
                self.phase = .closed_hard;
                self.close_reason = if (self.early_converged)
                    .hard_after_early_convergence
                else
                    .hard_budget_exhausted;
                return self.currentOutcome(true);
            }
            return self.currentOutcome(false);
        }
        if (token_id == self.cfg.think_end_token) {
            const was_grace = self.phase == .wrap_up_grace or self.phase == .soft_defer;
            self.thinking_tokens += 1;
            self.handles.releaseAll();
            self.phase = .closed_natural;
            self.close_reason = if (was_grace) .natural_during_grace else .natural;
            return self.currentOutcome(true);
        }
        self.thinking_tokens += 1;
        self.last_token_was_sentence_break = self.isSentenceBreak(token_id);
        const hcs = self.hardCloseStart();
        switch (self.phase) {
            .thinking => {
                if (self.thinking_tokens >= hcs) {
                    self.enterHardClose();
                } else if (self.thinking_tokens >= self.softWatermark()) {
                    self.enterStage1MaybeDefer();
                }
            },
            .soft_defer => {
                self.defer_tokens_used += 1;
                const defer_done = self.defer_tokens_used >= self.cfg.max_defer_tokens;
                if (self.thinking_tokens >= hcs) {
                    self.enterHardClose();
                } else {
                    const no_cue_room = hcs - self.thinking_tokens <= self.cueLen();
                    if (self.last_token_was_sentence_break or defer_done or no_cue_room) {
                        self.enterStage1CueOrGrace();
                    }
                }
            },
            .wrap_up_grace => {
                if (self.thinking_tokens >= hcs) self.enterHardClose();
            },
            else => unreachable,
        }
        return self.currentOutcome(false);
    }

    pub fn abort(self: *LandingMachine) void {
        if (!self.enabled) return;
        self.handles.releaseAll();
        if (!self.phase.isClosed()) {
            self.phase = .aborted;
            self.close_reason = .aborted;
        }
    }

    pub fn checkpoint(self: *const LandingMachine) LandingCheckpoint {
        return .{
            .phase = self.phase,
            .close_reason = self.close_reason,
            .effective_hard_budget = self.effective_hard_budget,
            .thinking_tokens = self.thinking_tokens,
            .answer_tokens = self.answer_tokens,
            .defer_tokens_used = self.defer_tokens_used,
            .cue_cursor = self.cue_cursor,
            .close_cursor = self.close_cursor,
            .cue_tokens_emitted = self.cue_tokens_emitted,
            .close_tokens_emitted = self.close_tokens_emitted,
            .early_converged = self.early_converged,
            .armed_by_open_token = self.armed_by_open_token,
            .last_token_was_sentence_break = self.last_token_was_sentence_break,
            .handles = self.handles,
        };
    }

    pub fn rollback(self: *LandingMachine, cp: LandingCheckpoint) void {
        self.phase = cp.phase;
        self.close_reason = cp.close_reason;
        self.effective_hard_budget = cp.effective_hard_budget;
        self.thinking_tokens = cp.thinking_tokens;
        self.answer_tokens = cp.answer_tokens;
        self.defer_tokens_used = cp.defer_tokens_used;
        self.cue_cursor = cp.cue_cursor;
        self.close_cursor = cp.close_cursor;
        self.cue_tokens_emitted = cp.cue_tokens_emitted;
        self.close_tokens_emitted = cp.close_tokens_emitted;
        self.early_converged = cp.early_converged;
        self.armed_by_open_token = cp.armed_by_open_token;
        self.last_token_was_sentence_break = cp.last_token_was_sentence_break;
        self.handles = cp.handles;
    }

    // Validates new budget before releasing handles or mutating turn state.
    pub fn reset(self: *LandingMachine, new_hard_budget: ?u32, start_in_think: bool) Error!void {
        if (!self.enabled) {
            self.handles.releaseAll();
            return;
        }
        var next_cfg = self.cfg;
        if (new_hard_budget) |budget| {
            next_cfg.hard_budget = budget;
            try next_cfg.validate();
        }
        self.handles.releaseAll();
        self.cfg = next_cfg;
        self.phase = .idle;
        self.close_reason = .none;
        self.effective_hard_budget = self.cfg.hard_budget;
        self.thinking_tokens = 0;
        self.answer_tokens = 0;
        self.defer_tokens_used = 0;
        self.cue_cursor = 0;
        self.close_cursor = 0;
        self.cue_tokens_emitted = 0;
        self.close_tokens_emitted = 0;
        self.early_converged = false;
        self.armed_by_open_token = false;
        self.last_token_was_sentence_break = false;
        if (start_in_think) self.enterThinkingInitial();
    }
};
