//! Two-stage soft thinking landing state machine, capacity reservation, and speculative rollback.
const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Error = error{
    InvalidHardBudget,
    InvalidLandingMargin,
    EmptyWrapUpCue,
    EmptyThinkClose,
    MarginExceedsBudget,
    MarginTooSmallForCue,
    DeferExceedsMargin,
    MissingThinkEndInClose,
    CueContainsThinkEnd,
    UnexpectedForcedToken,
    InvalidCheckpoint,
    InvalidLoopGram,
    CapacityOverflow,
    OutOfMemory,
};

/// Immutable configuration for Stage 1 soft wrap-up cue and Stage 2 hard </think> landing.
pub const LandingConfig = struct {
    hard_budget: u32,
    landing_margin: u32,
    wrap_up_cue: []const u32,
    think_close: []const u32,
    think_end_token: u32,
    /// Committing this marker activates inactive thinking, including during accepted-prefix replay.
    think_arm_token: ?u32 = null,
    sentence_boundary_tokens: []const u32 = &.{},
    max_defer_tokens: u32 = 0,

    pub fn validate(self: LandingConfig) Error!void {
        if (self.hard_budget == 0) return error.InvalidHardBudget;
        if (self.wrap_up_cue.len == 0) return error.EmptyWrapUpCue;
        if (self.think_close.len == 0) return error.EmptyThinkClose;
        if (self.landing_margin == 0) return error.InvalidLandingMargin;
        if (self.landing_margin >= self.hard_budget) return error.MarginExceedsBudget;
        if (@as(u64, self.landing_margin) <= @as(u64, self.wrap_up_cue.len)) {
            return error.MarginTooSmallForCue;
        }
        const defer_plus_cue = std.math.add(u64, self.max_defer_tokens, self.wrap_up_cue.len) catch {
            return error.DeferExceedsMargin;
        };
        if (defer_plus_cue >= @as(u64, self.landing_margin)) return error.DeferExceedsMargin;
        if (std.mem.indexOfScalar(u32, self.think_close, self.think_end_token) == null) {
            return error.MissingThinkEndInClose;
        }
        if (std.mem.indexOfScalar(u32, self.wrap_up_cue, self.think_end_token) != null) {
            return error.CueContainsThinkEnd;
        }
    }

    /// Exact Stage 1 trigger position (strictly < hard_budget and >= 1 after validation).
    pub fn softThreshold(self: LandingConfig) u32 {
        return self.hard_budget - self.landing_margin;
    }

    fn isSentenceBoundary(self: LandingConfig, token: u32) bool {
        return std.mem.indexOfScalar(u32, self.sentence_boundary_tokens, token) != null;
    }
};

/// Deterministic payload delivered to an optional cue-injection hook when Stage 1 arms.
pub const CueEvent = struct {
    armed_at_think_tokens: u32,
    soft_threshold: u32,
    hard_budget: u32,
    cue_tokens: []const u32,
};

/// Optional callback observing Stage 1 cue arming and speculative rollback.
pub const CueHook = struct {
    ctx: *anyopaque,
    on_arm: *const fn (ctx: *anyopaque, event: CueEvent) void,
    on_rollback: ?*const fn (ctx: *anyopaque, rewound_think_tokens: u32) void = null,
};

/// Lifecycle phase of the two-stage thinking landing state machine.
pub const Phase = enum {
    inactive,
    thinking,
    soft_deferring,
    soft_cue_armed,
    soft_landing,
    hard_closing,
    closed_natural,
    closed_hard,
};

/// Next deterministic token action requested by the state machine.
pub const Action = union(enum) {
    inactive,
    allow_model,
    inject_cue: u32,
    force_close: u32,
};

/// Discrete state transition signal emitted by `commitToken`.
pub const Event = enum {
    none,
    soft_deferred,
    soft_armed,
    soft_cue_finished,
    natural_closed,
    hard_armed,
    hard_closed,
};

/// Result of advancing the state machine by one token.
pub const Transition = struct {
    phase: Phase,
    event: Event,
    think_tokens: u32,
};

/// Exact value-type snapshot enabling bit-exact speculative rollback without allocation.
pub const Checkpoint = struct {
    generation: u64,
    steps_committed: u64,
    phase: Phase,
    think_tokens: u32,
    cue_cursor: u32,
    close_cursor: u32,
    soft_armed_at: ?u32,
    hard_armed_at: ?u32,
    natural_close_at: ?u32,
    defer_tokens_used: u32,
    soft_triggers: u32,
    hard_triggers: u32,
};

/// Two-stage soft thinking landing state machine with rollback and reset semantics.
pub const StateMachine = struct {
    cfg: LandingConfig,
    hook: ?CueHook = null,
    initial_active: bool = true,
    generation: u64 = 1,
    steps_committed: u64 = 0,
    phase: Phase = .thinking,
    think_tokens: u32 = 0,
    cue_cursor: u32 = 0,
    close_cursor: u32 = 0,
    soft_armed_at: ?u32 = null,
    hard_armed_at: ?u32 = null,
    natural_close_at: ?u32 = null,
    defer_tokens_used: u32 = 0,
    soft_triggers: u32 = 0,
    hard_triggers: u32 = 0,

    pub fn init(cfg: LandingConfig, hook: ?CueHook) Error!StateMachine {
        try cfg.validate();
        return .{ .cfg = cfg, .hook = hook, .initial_active = true, .phase = .thinking };
    }

    pub fn initInactive(cfg: LandingConfig, hook: ?CueHook) Error!StateMachine {
        try cfg.validate();
        return .{ .cfg = cfg, .hook = hook, .initial_active = false, .phase = .inactive };
    }

    /// Arm manually; configure think_arm_token and commit the marker to preserve activation during replay.
    pub fn armThinking(self: *StateMachine) void {
        if (self.phase != .inactive) return;
        self.phase = .thinking;
        self.steps_committed += 1;
    }

    /// Full reset to post-init state; invalidates prior checkpoints via generation bump.
    pub fn reset(self: *StateMachine) void {
        self.generation += 1;
        self.steps_committed = 0;
        self.phase = if (self.initial_active) .thinking else .inactive;
        self.think_tokens = 0;
        self.cue_cursor = 0;
        self.close_cursor = 0;
        self.soft_armed_at = null;
        self.hard_armed_at = null;
        self.natural_close_at = null;
        self.defer_tokens_used = 0;
        self.soft_triggers = 0;
        self.hard_triggers = 0;
    }

    pub fn checkpoint(self: *const StateMachine) Checkpoint {
        return .{
            .generation = self.generation,
            .steps_committed = self.steps_committed,
            .phase = self.phase,
            .think_tokens = self.think_tokens,
            .cue_cursor = self.cue_cursor,
            .close_cursor = self.close_cursor,
            .soft_armed_at = self.soft_armed_at,
            .hard_armed_at = self.hard_armed_at,
            .natural_close_at = self.natural_close_at,
            .defer_tokens_used = self.defer_tokens_used,
            .soft_triggers = self.soft_triggers,
            .hard_triggers = self.hard_triggers,
        };
    }

    /// Rewind strictly to a prior snapshot taken from this generation on draft rejection.
    pub fn rollback(self: *StateMachine, snap: Checkpoint) Error!void {
        if (snap.generation != self.generation or snap.steps_committed > self.steps_committed) {
            return error.InvalidCheckpoint;
        }
        if (snap.think_tokens > self.think_tokens) return error.InvalidCheckpoint;
        const undid_soft = self.soft_armed_at != null and snap.soft_armed_at == null;
        self.steps_committed = snap.steps_committed;
        self.phase = snap.phase;
        self.think_tokens = snap.think_tokens;
        self.cue_cursor = snap.cue_cursor;
        self.close_cursor = snap.close_cursor;
        self.soft_armed_at = snap.soft_armed_at;
        self.hard_armed_at = snap.hard_armed_at;
        self.natural_close_at = snap.natural_close_at;
        self.defer_tokens_used = snap.defer_tokens_used;
        self.soft_triggers = snap.soft_triggers;
        self.hard_triggers = snap.hard_triggers;
        if (undid_soft) {
            if (self.hook) |h| if (h.on_rollback) |cb| cb(h.ctx, snap.think_tokens);
        }
    }

    /// Atomically rewind to `snap` and replay `accepted_tokens` after partial draft acceptance.
    pub fn rewindTo(self: *StateMachine, snap: Checkpoint, accepted_tokens: []const u32) Error!void {
        try self.rollback(snap);
        errdefer self.rollback(snap) catch {};
        for (accepted_tokens) |tok| {
            _ = try self.commitToken(tok);
        }
    }

    pub fn nextAction(self: *const StateMachine) Action {
        return switch (self.phase) {
            .inactive, .closed_natural, .closed_hard => .inactive,
            .thinking, .soft_deferring, .soft_landing => .allow_model,
            .soft_cue_armed => .{ .inject_cue = self.cfg.wrap_up_cue[self.cue_cursor] },
            .hard_closing => .{ .force_close = self.cfg.think_close[self.close_cursor] },
        };
    }

    /// Maximum free model tokens before the next forced Stage 1 cue or Stage 2 close boundary.
    pub fn maxSpeculativeRoom(self: *const StateMachine) u32 {
        return switch (self.phase) {
            .thinking => self.cfg.softThreshold() -| self.think_tokens,
            .soft_deferring => self.cfg.max_defer_tokens -| self.defer_tokens_used,
            .soft_landing => self.cfg.hard_budget -| self.think_tokens,
            .inactive, .soft_cue_armed, .hard_closing, .closed_natural, .closed_hard => 0,
        };
    }

    fn armSoftCue(self: *StateMachine) void {
        self.phase = .soft_cue_armed;
        self.cue_cursor = 0;
        self.soft_armed_at = self.think_tokens;
        self.soft_triggers +|= 1;
        if (self.hook) |h| {
            h.on_arm(h.ctx, .{
                .armed_at_think_tokens = self.think_tokens,
                .soft_threshold = self.cfg.softThreshold(),
                .hard_budget = self.cfg.hard_budget,
                .cue_tokens = self.cfg.wrap_up_cue,
            });
        }
    }

    /// Commit one emitted token and return the resulting deterministic phase transition.
    pub fn commitToken(self: *StateMachine, token: u32) Error!Transition {
        switch (self.phase) {
            .inactive => {
                if (self.cfg.think_arm_token == token) self.armThinking();
                return .{ .phase = self.phase, .event = .none, .think_tokens = self.think_tokens };
            },
            .closed_natural, .closed_hard => {
                return .{ .phase = self.phase, .event = .none, .think_tokens = self.think_tokens };
            },
            .thinking => {
                const pos = self.think_tokens;
                self.think_tokens += 1;
                self.steps_committed += 1;
                if (token == self.cfg.think_end_token) {
                    self.phase = .closed_natural;
                    self.natural_close_at = pos;
                    return .{ .phase = self.phase, .event = .natural_closed, .think_tokens = self.think_tokens };
                }
                if (self.think_tokens >= self.cfg.softThreshold()) {
                    const should_defer = self.cfg.max_defer_tokens > 0 and
                        self.cfg.sentence_boundary_tokens.len > 0 and
                        !self.cfg.isSentenceBoundary(token);
                    if (should_defer) {
                        self.phase = .soft_deferring;
                        self.defer_tokens_used = 0;
                        return .{ .phase = self.phase, .event = .soft_deferred, .think_tokens = self.think_tokens };
                    }
                    self.armSoftCue();
                    return .{ .phase = self.phase, .event = .soft_armed, .think_tokens = self.think_tokens };
                }
                return .{ .phase = self.phase, .event = .none, .think_tokens = self.think_tokens };
            },
            .soft_deferring => {
                const pos = self.think_tokens;
                self.think_tokens += 1;
                self.steps_committed += 1;
                self.defer_tokens_used += 1;
                if (token == self.cfg.think_end_token) {
                    self.phase = .closed_natural;
                    self.natural_close_at = pos;
                    return .{ .phase = self.phase, .event = .natural_closed, .think_tokens = self.think_tokens };
                }
                if (self.cfg.isSentenceBoundary(token) or self.defer_tokens_used >= self.cfg.max_defer_tokens) {
                    self.armSoftCue();
                    return .{ .phase = self.phase, .event = .soft_armed, .think_tokens = self.think_tokens };
                }
                return .{ .phase = self.phase, .event = .none, .think_tokens = self.think_tokens };
            },
            .soft_cue_armed => {
                if (token != self.cfg.wrap_up_cue[self.cue_cursor]) {
                    return error.UnexpectedForcedToken;
                }
                self.think_tokens += 1;
                self.steps_committed += 1;
                self.cue_cursor += 1;
                if (self.cue_cursor >= self.cfg.wrap_up_cue.len) {
                    self.phase = .soft_landing;
                    return .{ .phase = self.phase, .event = .soft_cue_finished, .think_tokens = self.think_tokens };
                }
                return .{ .phase = self.phase, .event = .none, .think_tokens = self.think_tokens };
            },
            .soft_landing => {
                const pos = self.think_tokens;
                self.think_tokens += 1;
                self.steps_committed += 1;
                if (token == self.cfg.think_end_token) {
                    self.phase = .closed_natural;
                    self.natural_close_at = pos;
                    return .{ .phase = self.phase, .event = .natural_closed, .think_tokens = self.think_tokens };
                }
                if (self.think_tokens >= self.cfg.hard_budget) {
                    self.phase = .hard_closing;
                    self.close_cursor = 0;
                    self.hard_armed_at = self.think_tokens;
                    self.hard_triggers +|= 1;
                    return .{ .phase = self.phase, .event = .hard_armed, .think_tokens = self.think_tokens };
                }
                return .{ .phase = self.phase, .event = .none, .think_tokens = self.think_tokens };
            },
            .hard_closing => {
                if (token != self.cfg.think_close[self.close_cursor]) {
                    return error.UnexpectedForcedToken;
                }
                self.steps_committed += 1;
                self.close_cursor += 1;
                if (self.close_cursor >= self.cfg.think_close.len) {
                    self.phase = .closed_hard;
                    return .{ .phase = self.phase, .event = .hard_closed, .think_tokens = self.think_tokens };
                }
                return .{ .phase = self.phase, .event = .none, .think_tokens = self.think_tokens };
            },
        }
    }
};

/// Inputs describing worst-case force and loop-guard storage growth for a candidate batch.
pub const CapacityRequest = struct {
    emitted_len: usize,
    batch_len: usize,
    think_open_initially: bool,
    think_armed_mid_batch: bool = false,
    loop_guard_active: bool = false,
    existing_force_len: usize = 0,
    wrap_up_cue_len: usize = 0,
    think_close_len: usize = 0,
    long_loop_upto: usize = 0,
    answer_long_loop_upto: usize = 0,
    long_loop_gram: usize = 32,
};

/// Checked capacity requirements guaranteed not to overflow usize or u32 loop indices.
pub const CapacityPlan = struct {
    force_capacity: usize,
    long_loop_prev_capacity: usize,
    long_loop_new_entries: u32,
    answer_loop_prev_capacity: usize,
    answer_loop_new_entries: u32,
    total_context_capacity: usize,
};

/// Pre-reservable force and loop-guard buffers used by soft landing and `--loop-guard`.
pub const LandingBuffers = struct {
    force: std.ArrayList(u32) = .empty,
    long_loop_prev: std.ArrayList(u32) = .empty,
    long_loop_last: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    answer_loop_prev: std.ArrayList(u32) = .empty,
    answer_loop_last: std.AutoHashMapUnmanaged(u64, u32) = .empty,

    pub fn deinit(self: *LandingBuffers, gpa: Allocator) void {
        self.force.deinit(gpa);
        self.long_loop_prev.deinit(gpa);
        self.long_loop_last.deinit(gpa);
        self.answer_loop_prev.deinit(gpa);
        self.answer_loop_last.deinit(gpa);
    }
};

/// Scan a candidate batch for mid-batch `think_arm` activation and build a CapacityRequest.
pub fn analyzeBatchForReservation(
    tokens: []const u32,
    think_arm_token: ?u32,
    emitted_len: usize,
    think_open_initially: bool,
    loop_guard_active: bool,
    existing_force_len: usize,
    wrap_up_cue_len: usize,
    think_close_len: usize,
    long_loop_upto: usize,
    answer_long_loop_upto: usize,
    long_loop_gram: usize,
) CapacityRequest {
    const mid_batch_arm = if (think_arm_token) |arm|
        std.mem.indexOfScalar(u32, tokens, arm) != null
    else
        false;
    return .{
        .emitted_len = emitted_len,
        .batch_len = tokens.len,
        .think_open_initially = think_open_initially,
        .think_armed_mid_batch = mid_batch_arm,
        .loop_guard_active = loop_guard_active,
        .existing_force_len = existing_force_len,
        .wrap_up_cue_len = wrap_up_cue_len,
        .think_close_len = think_close_len,
        .long_loop_upto = long_loop_upto,
        .answer_long_loop_upto = answer_long_loop_upto,
        .long_loop_gram = long_loop_gram,
    };
}

/// Compute checked capacities for mid-batch think_arm, force, and loop-guard indices.
pub fn planLandingCapacity(req: CapacityRequest) Error!CapacityPlan {
    if (req.long_loop_gram == 0) return error.InvalidLoopGram;
    const think_possible = req.think_open_initially or req.think_armed_mid_batch;
    const forced_stage = if (think_possible)
        std.math.add(usize, req.wrap_up_cue_len, req.think_close_len) catch return error.CapacityOverflow
    else
        0;
    const force_capacity = std.math.add(usize, req.existing_force_len, forced_stage) catch {
        return error.CapacityOverflow;
    };
    const after_batch = std.math.add(usize, req.emitted_len, req.batch_len) catch {
        return error.CapacityOverflow;
    };
    const total_context_capacity = std.math.add(usize, after_batch, forced_stage) catch {
        return error.CapacityOverflow;
    };

    var long_loop_prev_capacity: usize = req.long_loop_upto;
    var long_loop_new_entries: u32 = 0;
    var answer_loop_prev_capacity: usize = req.answer_long_loop_upto;
    var answer_loop_new_entries: u32 = 0;

    if (req.loop_guard_active) {
        if (think_possible) {
            const target = @max(req.long_loop_upto, total_context_capacity);
            if (target > std.math.maxInt(u32)) return error.CapacityOverflow;
            long_loop_prev_capacity = target;
            const first = @max(req.long_loop_upto, req.long_loop_gram - 1);
            if (target > first) {
                const delta = target - first;
                if (delta > std.math.maxInt(u32)) return error.CapacityOverflow;
                long_loop_new_entries = @intCast(delta);
            }
        }
        const ans_target = std.math.add(usize, req.answer_long_loop_upto, req.batch_len) catch {
            return error.CapacityOverflow;
        };
        if (ans_target > std.math.maxInt(u32)) return error.CapacityOverflow;
        answer_loop_prev_capacity = ans_target;
        const ans_first = @max(req.answer_long_loop_upto, req.long_loop_gram - 1);
        if (ans_target > ans_first) {
            const delta = ans_target - ans_first;
            if (delta > std.math.maxInt(u32)) return error.CapacityOverflow;
            answer_loop_new_entries = @intCast(delta);
        }
    }

    return .{
        .force_capacity = force_capacity,
        .long_loop_prev_capacity = long_loop_prev_capacity,
        .long_loop_new_entries = long_loop_new_entries,
        .answer_loop_prev_capacity = answer_loop_prev_capacity,
        .answer_loop_new_entries = answer_loop_new_entries,
        .total_context_capacity = total_context_capacity,
    };
}

/// Reserve force and loop-guard capacities before publication so mid-batch activation never panics.
pub fn reserveLandingCapacity(
    gpa: Allocator,
    buffers: *LandingBuffers,
    req: CapacityRequest,
) Error!CapacityPlan {
    const plan = try planLandingCapacity(req);
    if (plan.force_capacity > 0) {
        try buffers.force.ensureTotalCapacity(gpa, plan.force_capacity);
    }
    if (plan.long_loop_prev_capacity > 0) {
        try buffers.long_loop_prev.ensureTotalCapacity(gpa, plan.long_loop_prev_capacity);
    }
    if (plan.long_loop_new_entries > 0) {
        try buffers.long_loop_last.ensureUnusedCapacity(gpa, plan.long_loop_new_entries);
    }
    if (plan.answer_loop_prev_capacity > 0) {
        try buffers.answer_loop_prev.ensureTotalCapacity(gpa, plan.answer_loop_prev_capacity);
    }
    if (plan.answer_loop_new_entries > 0) {
        try buffers.answer_loop_last.ensureUnusedCapacity(gpa, plan.answer_loop_new_entries);
    }
    return plan;
}
