//! Workload-aware adaptive speculative draft-length controller with exact target verification.

const std = @import("std");

pub const scale_bps: u32 = 10_000;

pub const WorkloadShape = enum {
    code_json,
    structured_tool,
    prose,
    unknown,
};

pub const ShapeHint = struct {
    has_tool_schema: bool = false,
    json_grammar_active: bool = false,
    code_symbol_ratio_bps: u32 = 0,
    prose_like: bool = false,
};

pub const Config = struct {
    max_draft_tokens: u16 = 8,
    min_active_draft_tokens: u16 = 1,
    ewma_alpha_bps: u32 = 2_500,
    ramp_up_threshold_bps: u32 = 7_500,
    ramp_down_threshold_bps: u32 = 4_000,
    disable_threshold_bps: u32 = 1_500,
    ramp_up_streak: u16 = 2,
    backoff_initial_rounds: u16 = 1,
    backoff_max_rounds: u16 = 8,
    probe_after_cooldown: u16 = 1,

    pub fn validate(self: Config) Error!void {
        if (self.ewma_alpha_bps == 0 or self.ewma_alpha_bps > scale_bps) return error.InvalidConfig;
        if (self.ramp_up_threshold_bps > scale_bps) return error.InvalidConfig;
        if (self.ramp_down_threshold_bps > self.ramp_up_threshold_bps) return error.InvalidConfig;
        if (self.disable_threshold_bps > self.ramp_down_threshold_bps) return error.InvalidConfig;
        if (self.ramp_up_streak == 0) return error.InvalidConfig;
        if (self.backoff_initial_rounds == 0 or self.backoff_initial_rounds > self.backoff_max_rounds) {
            return error.InvalidConfig;
        }
    }
};

pub const VerifyOutcome = struct {
    proposed: u16,
    accepted: u16,
};

/// Draft decision that strictly preserves full-vocab exact target verification on every round.
pub const DraftDecision = struct {
    draft_tokens: u16,
    exact_target_verify: bool = true,
    preserve_full_target_vocab: bool = true,
    strict_acceptance_criterion: bool = true,
    cooldown_remaining: u16,
    ewma_accept_bps: u32,
    shape: WorkloadShape,
};

pub const Error = error{
    InvalidConfig,
    AcceptedExceedsProposed,
    PoolFull,
    UnknownRequest,
    OutOfMemory,
};

const ShapeProfile = struct {
    initial_k: u16,
    initial_ewma_bps: u32,
};

fn profileFor(shape: WorkloadShape) ShapeProfile {
    return switch (shape) {
        .structured_tool => .{ .initial_k = 8, .initial_ewma_bps = 7_500 },
        .code_json => .{ .initial_k = 6, .initial_ewma_bps = 7_000 },
        .prose => .{ .initial_k = 4, .initial_ewma_bps = 5_500 },
        .unknown => .{ .initial_k = 3, .initial_ewma_bps = 5_000 },
    };
}

/// Deterministically classifies a request shape from grammar, tool-schema, and symbol hints.
pub fn classifyShape(hint: ShapeHint) WorkloadShape {
    if (hint.has_tool_schema) return .structured_tool;
    if (hint.json_grammar_active or hint.code_symbol_ratio_bps >= 1_200) return .code_json;
    if (hint.prose_like) return .prose;
    return .unknown;
}

/// Pure fixed-point speculative draft-length controller for a single inference stream.
pub const Controller = struct {
    config: Config,
    shape: WorkloadShape,
    current_k: u16,
    ewma_bps: u32,
    ramp_streak: u16 = 0,
    consecutive_zero_accepts: u16 = 0,
    backoff_rounds: u16 = 0,
    cooldown_remaining: u16 = 0,
    total_rounds: u64 = 0,
    total_proposed: u64 = 0,
    total_accepted: u64 = 0,

    pub fn init(config: Config, shape: WorkloadShape) Error!Controller {
        try config.validate();
        const profile = profileFor(shape);
        const min_active = effectiveMinActive(config);
        const initial_k: u16 = if (config.max_draft_tokens == 0)
            0
        else
            @max(min_active, @min(config.max_draft_tokens, profile.initial_k));
        return .{
            .config = config,
            .shape = shape,
            .current_k = initial_k,
            .ewma_bps = profile.initial_ewma_bps,
        };
    }

    pub fn nextDraft(self: *const Controller) DraftDecision {
        return .{
            .draft_tokens = @min(self.current_k, self.config.max_draft_tokens),
            .exact_target_verify = true,
            .preserve_full_target_vocab = true,
            .strict_acceptance_criterion = true,
            .cooldown_remaining = self.cooldown_remaining,
            .ewma_accept_bps = self.ewma_bps,
            .shape = self.shape,
        };
    }

    /// Updates EWMA acceptance and backoff/ramp state from one exact target verification round.
    pub fn observeVerify(self: *Controller, outcome: VerifyOutcome) Error!DraftDecision {
        if (outcome.accepted > outcome.proposed) return error.AcceptedExceedsProposed;
        self.total_rounds +|= 1;
        self.total_proposed +|= outcome.proposed;
        self.total_accepted +|= outcome.accepted;

        if (self.config.max_draft_tokens == 0) {
            self.current_k = 0;
            self.cooldown_remaining = 0;
            return self.nextDraft();
        }

        const min_active = effectiveMinActive(self.config);
        if (outcome.proposed == 0) {
            if (self.cooldown_remaining > 0) {
                self.cooldown_remaining -= 1;
                if (self.cooldown_remaining == 0) {
                    const probe = @max(@as(u16, 1), self.config.probe_after_cooldown);
                    self.current_k = @min(self.config.max_draft_tokens, probe);
                }
            }
            return self.nextDraft();
        }

        const round_bps: u32 = @intCast((@as(u64, outcome.accepted) * scale_bps) / outcome.proposed);
        const alpha: u64 = self.config.ewma_alpha_bps;
        const blended = alpha * round_bps + (scale_bps - alpha) * self.ewma_bps;
        self.ewma_bps = @intCast(blended / scale_bps);

        if (outcome.accepted == 0) {
            self.ramp_streak = 0;
            self.consecutive_zero_accepts +|= 1;
            const halved = self.current_k / 2;
            if (halved == 0 or
                self.consecutive_zero_accepts >= 2 or
                self.ewma_bps < self.config.disable_threshold_bps)
            {
                self.backoff_rounds = if (self.backoff_rounds == 0)
                    self.config.backoff_initial_rounds
                else
                    @min(self.config.backoff_max_rounds, self.backoff_rounds *| 2);
                self.cooldown_remaining = self.backoff_rounds;
                self.current_k = 0;
            } else {
                self.current_k = @max(min_active, halved);
            }
            return self.nextDraft();
        }

        self.consecutive_zero_accepts = 0;
        self.backoff_rounds = 0;
        self.cooldown_remaining = 0;

        if (outcome.accepted == outcome.proposed or round_bps >= self.config.ramp_up_threshold_bps) {
            self.ramp_streak +|= 1;
            if (self.current_k == 0) self.current_k = min_active;
            if (self.ewma_bps >= self.config.ramp_up_threshold_bps and
                self.ramp_streak >= self.config.ramp_up_streak)
            {
                const fast_shape = self.shape == .structured_tool or self.shape == .code_json;
                const step: u16 = if (fast_shape and outcome.accepted == outcome.proposed and self.ewma_bps >= 9_000)
                    2
                else
                    1;
                self.current_k = @min(self.config.max_draft_tokens, self.current_k +| step);
                self.ramp_streak = 0;
            }
        } else if (self.ewma_bps < self.config.ramp_down_threshold_bps or
            round_bps < self.config.ramp_down_threshold_bps)
        {
            self.ramp_streak = 0;
            self.current_k = @max(min_active, self.current_k -| 1);
        } else if (self.current_k == 0) {
            self.current_k = min_active;
        }

        return self.nextDraft();
    }

    fn effectiveMinActive(config: Config) u16 {
        if (config.max_draft_tokens == 0) return 0;
        return @min(config.max_draft_tokens, @max(@as(u16, 1), config.min_active_draft_tokens));
    }
};

/// Bounded per-request registry of adaptive draft controllers with leak-free teardown.
pub const ControllerPool = struct {
    gpa: std.mem.Allocator,
    config: Config,
    max_entries: usize,
    entries: std.AutoHashMapUnmanaged(u64, Controller) = .empty,

    pub fn init(gpa: std.mem.Allocator, config: Config, max_entries: usize) Error!ControllerPool {
        try config.validate();
        if (max_entries == 0) return error.InvalidConfig;
        return .{
            .gpa = gpa,
            .config = config,
            .max_entries = max_entries,
        };
    }

    pub fn deinit(self: *ControllerPool) void {
        self.entries.deinit(self.gpa);
    }

    pub fn count(self: *const ControllerPool) usize {
        return self.entries.count();
    }

    pub fn getOrCreate(self: *ControllerPool, request_id: u64, shape: WorkloadShape) Error!*Controller {
        if (self.entries.getPtr(request_id)) |existing| return existing;
        if (self.entries.count() >= self.max_entries) return error.PoolFull;
        const ctrl = try Controller.init(self.config, shape);
        try self.entries.putNoClobber(self.gpa, request_id, ctrl);
        return self.entries.getPtr(request_id) orelse unreachable;
    }

    pub fn observe(self: *ControllerPool, request_id: u64, outcome: VerifyOutcome) Error!DraftDecision {
        const ctrl = self.entries.getPtr(request_id) orelse return error.UnknownRequest;
        return ctrl.observeVerify(outcome);
    }

    pub fn remove(self: *ControllerPool, request_id: u64) bool {
        return self.entries.remove(request_id);
    }
};
