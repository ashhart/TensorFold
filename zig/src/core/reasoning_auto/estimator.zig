const std = @import("std");

pub const Error = error{
    InvalidEffort,
    InvalidPolicy,
    InvalidConvergenceConfig,
    PromptExceedsContext,
    InsufficientAnswerReserve,
};

pub const EffortMode = enum {
    unset,
    off,
    none,
    minimal,
    low,
    medium,
    high,
    xhigh,
    max,
    auto,

    pub fn parse(raw: ?[]const u8) Error!EffortMode {
        const text = std.mem.trim(u8, raw orelse return .unset, " \t\r\n");
        if (text.len == 0) return .unset;
        if (std.ascii.eqlIgnoreCase(text, "auto")) return .auto;
        if (std.ascii.eqlIgnoreCase(text, "off")) return .off;
        if (std.ascii.eqlIgnoreCase(text, "none")) return .none;
        if (std.ascii.eqlIgnoreCase(text, "minimal")) return .minimal;
        if (std.ascii.eqlIgnoreCase(text, "low")) return .low;
        if (std.ascii.eqlIgnoreCase(text, "medium")) return .medium;
        if (std.ascii.eqlIgnoreCase(text, "high")) return .high;
        if (std.ascii.eqlIgnoreCase(text, "xhigh")) return .xhigh;
        if (std.ascii.eqlIgnoreCase(text, "max")) return .max;
        return error.InvalidEffort;
    }

    pub fn isAuto(self: EffortMode) bool {
        return self == .auto;
    }

    pub fn isExplicitStatic(self: EffortMode) bool {
        return self != .unset and self != .auto;
    }
};

pub const ComplexityBand = enum(u8) {
    trivial = 0,
    routine = 1,
    moderate = 2,
    deep = 3,
    exhaustive = 4,
};

pub const PromptProfile = struct {
    prompt_tokens: u32 = 0,
    byte_len: u32 = 0,
    line_count: u32 = 0,
    code_fences: u16 = 0,
    math_symbols: u16 = 0,
    reasoning_cues: u16 = 0,
    tool_count: u16 = 0,
    turn_depth: u16 = 0,
    structured_output: bool = false,
};

pub const BudgetPolicy = struct {
    auto_enabled: bool = false,
    min_think_tokens: u32 = 64,
    max_think_tokens: u32 = 4096,
    answer_reserve_tokens: u32 = 128,
    context_limit: u32 = 8192,
    band_budgets: [5]u32 = .{ 64, 256, 768, 2048, 4096 },
    band_thresholds_bps: [4]u16 = .{ 1500, 3500, 6200, 8200 },

    pub fn validate(self: BudgetPolicy) Error!void {
        if (self.min_think_tokens == 0) return error.InvalidPolicy;
        if (self.min_think_tokens > self.max_think_tokens) return error.InvalidPolicy;
        if (self.context_limit == 0) return error.InvalidPolicy;
        if (self.answer_reserve_tokens >= self.context_limit) return error.InvalidPolicy;
        for (0..4) |i| {
            if (self.band_budgets[i] == 0) return error.InvalidPolicy;
            if (self.band_budgets[i] > self.band_budgets[i + 1]) return error.InvalidPolicy;
            if (self.band_thresholds_bps[i] == 0 or self.band_thresholds_bps[i] >= 10000) {
                return error.InvalidPolicy;
            }
            if (i > 0 and self.band_thresholds_bps[i - 1] >= self.band_thresholds_bps[i]) {
                return error.InvalidPolicy;
            }
        }
        if (self.band_budgets[4] == 0) return error.InvalidPolicy;
    }
};

pub const BudgetDecision = struct {
    active: bool,
    pass_through: bool,
    mode: EffortMode,
    band: ComplexityBand,
    score_bps: u16,
    think_budget: u32,
    available_headroom: u32,
    clamped_by_headroom: bool,
};

const cue_words = [_][]const u8{
    "algorithm",
    "analyze",
    "architecture",
    "benchmark",
    "constraint",
    "counterexample",
    "deadlock",
    "debug",
    "derive",
    "invariant",
    "optimize",
    "proof",
    "prove",
    "race",
    "refactor",
    "schedule",
    "theorem",
    "tradeoff",
    "verify",
};

fn isAsciiWordChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

fn countCueWords(text: []const u8) u16 {
    var hits: u16 = 0;
    var i: usize = 0;
    while (i < text.len) {
        while (i < text.len and !isAsciiWordChar(text[i])) : (i += 1) {}
        const start = i;
        while (i < text.len and isAsciiWordChar(text[i])) : (i += 1) {}
        if (i <= start) continue;
        const word = text[start..i];
        for (cue_words) |cue| {
            if (word.len == cue.len and std.ascii.eqlIgnoreCase(word, cue)) {
                hits = hits +| 1;
                break;
            }
        }
    }
    return hits;
}

pub fn extractPromptProfile(
    prompt: []const u8,
    prompt_tokens: u32,
    tool_count: u16,
    turn_depth: u16,
    structured_output: bool,
) PromptProfile {
    var lines: u32 = if (prompt.len > 0) 1 else 0;
    var fences: u16 = 0;
    var math: u16 = 0;
    var i: usize = 0;
    while (i < prompt.len) : (i += 1) {
        const c = prompt[i];
        if (c == '\n') {
            lines = lines +| 1;
        } else if (c == '`' and i + 2 < prompt.len and prompt[i + 1] == '`' and prompt[i + 2] == '`') {
            fences = fences +| 1;
            i += 2;
        } else if (c == '=' or c == '+' or c == '*' or c == '^' or c == '<' or c == '>' or c == '\\') {
            math = math +| 1;
        }
    }
    return .{
        .prompt_tokens = prompt_tokens,
        .byte_len = @intCast(@min(prompt.len, std.math.maxInt(u32))),
        .line_count = lines,
        .code_fences = fences,
        .math_symbols = math,
        .reasoning_cues = countCueWords(prompt),
        .tool_count = tool_count,
        .turn_depth = turn_depth,
        .structured_output = structured_output,
    };
}

// Pure-integer complexity score in basis points (0..10000), zero floats and zero RNG.
pub fn scoreComplexityBps(profile: PromptProfile) u16 {
    var score: u64 = 0;
    const tok_pts: u64 = @min(@as(u64, profile.prompt_tokens) * 3, 2400);
    const line_pts: u64 = @min(@as(u64, profile.line_count) * 40, 1200);
    const fence_pts: u64 = @min(@as(u64, profile.code_fences) * 550, 2200);
    const math_pts: u64 = @min(@as(u64, profile.math_symbols) * 65, 1300);
    const cue_pts: u64 = @min(@as(u64, profile.reasoning_cues) * 520, 2600);
    const tool_pts: u64 = @min(@as(u64, profile.tool_count) * 300, 1200);
    const turn_pts: u64 = @min(@as(u64, profile.turn_depth) * 140, 840);
    const struct_pts: u64 = if (profile.structured_output) 450 else 0;
    score = tok_pts + line_pts + fence_pts + math_pts + cue_pts + tool_pts + turn_pts + struct_pts;
    return @intCast(@min(score, 10000));
}

pub fn classifyBand(score_bps: u16, policy: BudgetPolicy) ComplexityBand {
    if (score_bps < policy.band_thresholds_bps[0]) return .trivial;
    if (score_bps < policy.band_thresholds_bps[1]) return .routine;
    if (score_bps < policy.band_thresholds_bps[2]) return .moderate;
    if (score_bps < policy.band_thresholds_bps[3]) return .deep;
    return .exhaustive;
}

pub fn decideBudget(
    mode: EffortMode,
    explicit_budget: ?u32,
    profile: PromptProfile,
    max_new_tokens: u32,
    policy: BudgetPolicy,
) Error!BudgetDecision {
    // Non-auto modes, disabled policy, or caller-supplied budgets pass through untouched.
    if (mode != .auto or !policy.auto_enabled or explicit_budget != null) {
        return .{
            .active = false,
            .pass_through = true,
            .mode = mode,
            .band = .trivial,
            .score_bps = 0,
            .think_budget = explicit_budget orelse 0,
            .available_headroom = max_new_tokens,
            .clamped_by_headroom = false,
        };
    }
    try policy.validate();
    if (profile.prompt_tokens >= policy.context_limit) return error.PromptExceedsContext;
    const ctx_room = policy.context_limit - profile.prompt_tokens;
    const gen_room = @min(ctx_room, max_new_tokens);
    if (gen_room <= policy.answer_reserve_tokens) return error.InsufficientAnswerReserve;
    const headroom = gen_room - policy.answer_reserve_tokens;
    const score = scoreComplexityBps(profile);
    const band = classifyBand(score, policy);
    const raw_budget = policy.band_budgets[@backingInt(band)];
    const bounded = std.math.clamp(raw_budget, policy.min_think_tokens, policy.max_think_tokens);
    const final_budget = @min(bounded, headroom);
    return .{
        .active = true,
        .pass_through = false,
        .mode = mode,
        .band = band,
        .score_bps = score,
        .think_budget = final_budget,
        .available_headroom = headroom,
        .clamped_by_headroom = final_budget < bounded,
    };
}

pub const ConvergenceConfig = struct {
    enabled: bool = true,
    min_tokens_before_check: u32 = 32,
    ema_alpha_bps: u16 = 1250,
    settle_nll_mnats: u32 = 350,
    settle_streak_required: u32 = 16,
    hard_nll_mnats: u32 = 1500,
    max_nll_clamp_mnats: u32 = 20000,

    pub fn validate(self: ConvergenceConfig) Error!void {
        if (self.ema_alpha_bps == 0 or self.ema_alpha_bps > 10000) {
            return error.InvalidConvergenceConfig;
        }
        if (self.settle_streak_required == 0) return error.InvalidConvergenceConfig;
        if (self.max_nll_clamp_mnats == 0) return error.InvalidConvergenceConfig;
        if (self.settle_nll_mnats > self.hard_nll_mnats) return error.InvalidConvergenceConfig;
        if (self.hard_nll_mnats > self.max_nll_clamp_mnats) {
            return error.InvalidConvergenceConfig;
        }
    }
};

pub const ConvergenceSnapshot = struct {
    tokens_seen: u32,
    ema_mnats: u32,
    settle_streak: u32,
    hard_spikes: u32,
    converged: bool,
};

// Pure-integer milli-nat NLL EMA monitor (scale 1000 = 1.0 nat), zero float platform drift.
pub const ConvergenceMonitor = struct {
    cfg: ConvergenceConfig,
    tokens_seen: u32 = 0,
    ema_mnats: u32 = 0,
    settle_streak: u32 = 0,
    hard_spikes: u32 = 0,
    converged: bool = false,

    pub fn init(cfg: ConvergenceConfig) Error!ConvergenceMonitor {
        try cfg.validate();
        return .{ .cfg = cfg };
    }

    pub fn observeMilliNats(self: *ConvergenceMonitor, raw_nll_mnats: u32) bool {
        if (!self.cfg.enabled) return false;
        const clamped = @min(raw_nll_mnats, self.cfg.max_nll_clamp_mnats);
        if (self.tokens_seen == 0) {
            self.ema_mnats = clamped;
        } else {
            const alpha: u64 = self.cfg.ema_alpha_bps;
            const keep: u64 = 10000 - alpha;
            const numer: u64 = alpha * @as(u64, clamped) + keep * @as(u64, self.ema_mnats) + 5000;
            self.ema_mnats = @intCast(numer / 10000);
        }
        self.tokens_seen = self.tokens_seen +| 1;
        if (clamped >= self.cfg.hard_nll_mnats) {
            self.hard_spikes = self.hard_spikes +| 1;
            self.settle_streak = 0;
            return self.converged;
        }
        if (self.tokens_seen >= self.cfg.min_tokens_before_check and
            self.ema_mnats <= self.cfg.settle_nll_mnats and
            clamped <= self.cfg.settle_nll_mnats)
        {
            self.settle_streak = self.settle_streak +| 1;
            if (self.settle_streak >= self.cfg.settle_streak_required) {
                self.converged = true;
            }
        } else {
            self.settle_streak = 0;
        }
        return self.converged;
    }

    pub fn checkpoint(self: *const ConvergenceMonitor) ConvergenceSnapshot {
        return .{
            .tokens_seen = self.tokens_seen,
            .ema_mnats = self.ema_mnats,
            .settle_streak = self.settle_streak,
            .hard_spikes = self.hard_spikes,
            .converged = self.converged,
        };
    }

    pub fn restore(self: *ConvergenceMonitor, snap: ConvergenceSnapshot) void {
        self.tokens_seen = snap.tokens_seen;
        self.ema_mnats = snap.ema_mnats;
        self.settle_streak = snap.settle_streak;
        self.hard_spikes = snap.hard_spikes;
        self.converged = snap.converged;
    }

    pub fn reset(self: *ConvergenceMonitor) void {
        self.tokens_seen = 0;
        self.ema_mnats = 0;
        self.settle_streak = 0;
        self.hard_spikes = 0;
        self.converged = false;
    }
};
