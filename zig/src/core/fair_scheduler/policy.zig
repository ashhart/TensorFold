const std = @import("std");

pub const PriorityClass = enum(u8) {
    interactive = 0,
    agent_turn = 1,
    batch_prefill = 2,

    pub const count: usize = std.enums.values(PriorityClass).len;

    pub fn index(self: PriorityClass) usize {
        return @backingInt(self);
    }

    pub fn rank(self: PriorityClass) u8 {
        return switch (self) {
            .interactive => 2,
            .agent_turn => 1,
            .batch_prefill => 0,
        };
    }
};

pub const PolicyError = error{
    InvalidCapacity,
    InvalidParallel,
    InvalidTokenBudget,
    InvalidFairScale,
    InvalidVtimeLead,
    InvalidClassWeight,
    InvalidStarvationAge,
    InvalidChunkCap,
    InvalidLocalityUnit,
    InvalidInteractiveReserve,
};

/// CLI flag name for reserving a hard interactive (P0) slot floor.
pub const reserve_interactive_slots_flag = "--reserve-interactive-slots";

/// Parses a non-negative integer value for `--reserve-interactive-slots`.
pub fn parseReserveInteractiveSlots(value: []const u8) PolicyError!usize {
    if (value.len == 0) return error.InvalidInteractiveReserve;
    return std.fmt.parseInt(usize, value, 10) catch error.InvalidInteractiveReserve;
}

/// Parses `--reserve-interactive-slots=N` if the argument carries that prefix, else returns null.
pub fn parseReserveInteractiveSlotsArg(arg: []const u8) PolicyError!?usize {
    const prefix = reserve_interactive_slots_flag ++ "=";
    if (!std.mem.startsWith(u8, arg, prefix)) return null;
    return try parseReserveInteractiveSlots(arg[prefix.len..]);
}

pub const ClassPolicy = struct {
    weight: u64,
    priority_bias: u64,
    starvation_age_ticks: u64,
    max_chunk_tokens: u64,
};

pub const LocalityPolicy = struct {
    max_credit: u64 = 128,
    tokens_per_credit: u64 = 64,
    hot_prefix_bonus: u64 = 32,
};

pub const default_classes = [_]ClassPolicy{
    .{ .weight = 8, .priority_bias = 512, .starvation_age_ticks = 4, .max_chunk_tokens = 4096 },
    .{ .weight = 4, .priority_bias = 256, .starvation_age_ticks = 12, .max_chunk_tokens = 2048 },
    .{ .weight = 1, .priority_bias = 0, .starvation_age_ticks = 24, .max_chunk_tokens = 1024 },
};

// Pure-integer admission, fair-share, starvation-rescue and prefix-locality configuration.
pub const Config = struct {
    max_queued: usize = 256,
    max_running: usize = 8,
    step_token_budget: u64 = 8192,
    fair_scale: u64 = 8,
    max_vtime_lead: u64 = 32768,
    age_weight: u64 = 16,
    classes: [PriorityClass.count]ClassPolicy = default_classes,
    locality: LocalityPolicy = .{},
    reserve_interactive_slots: usize = 0,
    interactive_idle_loan_ticks: u64 = 0,

    pub fn validate(self: Config) PolicyError!void {
        if (self.max_queued == 0) return error.InvalidCapacity;
        if (self.max_running == 0 or self.max_running > self.max_queued) return error.InvalidParallel;
        if (self.reserve_interactive_slots > self.max_running) return error.InvalidInteractiveReserve;
        if (self.step_token_budget == 0) return error.InvalidTokenBudget;
        if (self.fair_scale == 0) return error.InvalidFairScale;
        if (self.max_vtime_lead == 0) return error.InvalidVtimeLead;
        if (self.locality.tokens_per_credit == 0) return error.InvalidLocalityUnit;
        for (self.classes) |cp| {
            if (cp.weight == 0) return error.InvalidClassWeight;
            if (cp.starvation_age_ticks == 0) return error.InvalidStarvationAge;
            if (cp.max_chunk_tokens == 0) return error.InvalidChunkCap;
        }
    }

    pub fn classPolicy(self: Config, class: PriorityClass) ClassPolicy {
        return self.classes[class.index()];
    }

    // Bounded integer credit from warm prefix overlap and hot-prefix affinity; never overflows.
    pub fn localityCredit(self: Config, warm_prefix_tokens: u64, hot_prefix_match: bool) u64 {
        if (self.locality.max_credit == 0) return 0;
        const token_credit: u128 = @as(u128, warm_prefix_tokens) / @as(u128, self.locality.tokens_per_credit);
        const match_bonus: u128 = if (hot_prefix_match) @as(u128, self.locality.hot_prefix_bonus) else 0;
        const raw: u128 = token_credit + match_bonus;
        return @intCast(@min(raw, @as(u128, self.locality.max_credit)));
    }

    // Exact ceiling integer virtual cost, clamped to twice max_vtime_lead to prevent accumulation wrap.
    pub fn virtualCost(self: Config, tokens: u64, class: PriorityClass) u128 {
        if (tokens == 0) return 0;
        const weight: u128 = self.classPolicy(class).weight;
        const scaled: u128 = @as(u128, tokens) * @as(u128, self.fair_scale);
        const exact: u128 = (scaled + weight - 1) / weight;
        const cap: u128 = @as(u128, self.max_vtime_lead) * 2;
        return @min(exact, cap);
    }
};
