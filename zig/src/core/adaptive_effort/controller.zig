//! Deterministic integer-only reasoning_effort="auto" budget controller with static pass-through.
const std = @import("std");

pub const Error = error{
    InvalidEffortMode,
    InvalidBudgetBounds,
    InvalidBasisPoints,
    InvalidContextWindow,
    InsufficientContext,
};

/// Request reasoning effort setting; only `.auto` with opt-in activates adaptive budgeting.
pub const EffortMode = enum {
    off,
    minimal,
    low,
    medium,
    high,
    xhigh,
    max,
    auto,

    /// Parse exact lowercase effort names, accepting both "off" and "none" for disabled effort.
    pub fn parse(raw: []const u8) Error!EffortMode {
        if (std.mem.eql(u8, raw, "off") or std.mem.eql(u8, raw, "none")) return .off;
        if (std.mem.eql(u8, raw, "minimal")) return .minimal;
        if (std.mem.eql(u8, raw, "low")) return .low;
        if (std.mem.eql(u8, raw, "medium")) return .medium;
        if (std.mem.eql(u8, raw, "high")) return .high;
        if (std.mem.eql(u8, raw, "xhigh")) return .xhigh;
        if (std.mem.eql(u8, raw, "max")) return .max;
        if (std.mem.eql(u8, raw, "auto")) return .auto;
        return error.InvalidEffortMode;
    }

    pub fn isAuto(self: EffortMode) bool {
        return self == .auto;
    }
};

/// Static or opt-in auto request inputs; static modes and explicit budgets pass through untouched.
pub const RequestEffort = struct {
    mode: EffortMode = .off,
    explicit_budget: ?u32 = null,
    auto_enabled: bool = false,

    pub fn usesAuto(self: RequestEffort) bool {
        return self.auto_enabled and self.mode == .auto and self.explicit_budget == null;
    }
};

/// Integer-only bounds and tier weights (basis points, 0..=10000) for automatic thinking budgets.
pub const BudgetPolicy = struct {
    min_budget: u32 = 64,
    max_budget: u32 = 4096,
    answer_reserve: u32 = 256,
    headroom_cap_bps: u16 = 5000,
    low_tier_bps: u16 = 1500,
    medium_tier_bps: u16 = 5000,
    high_tier_bps: u16 = 10000,

    pub fn validate(self: BudgetPolicy) Error!void {
        if (self.min_budget == 0 or self.min_budget > self.max_budget) {
            return error.InvalidBudgetBounds;
        }
        if (self.headroom_cap_bps == 0 or self.headroom_cap_bps > 10_000) {
            return error.InvalidBasisPoints;
        }
        if (self.low_tier_bps > self.medium_tier_bps or
            self.medium_tier_bps > self.high_tier_bps or
            self.high_tier_bps > 10_000)
        {
            return error.InvalidBasisPoints;
        }
    }
};

/// Discrete prompt complexity tier derived solely from deterministic integer signals.
pub const ComplexityTier = enum {
    trivial,
    medium,
    complex,
};

/// Integer prompt and context telemetry fed into deterministic auto-budget classification.
pub const PromptSignals = struct {
    prompt_tokens: u32,
    context_window: u32,
    context_remaining: u32,
    code_blocks: u16 = 0,
    math_markers: u16 = 0,
    question_marks: u16 = 0,
    clause_breaks: u16 = 0,
    reasoning_keywords: u16 = 0,
    tool_definitions: u16 = 0,
    turn_count: u16 = 1,

    pub fn validate(self: PromptSignals) Error!void {
        if (self.context_window > 0 and self.context_remaining > self.context_window) {
            return error.InvalidContextWindow;
        }
    }
};

/// Deterministic complexity assessment expressed in integer basis points (0..=10000).
pub const ComplexityAssessment = struct {
    tier: ComplexityTier,
    score_bps: u16,
    length_bps: u16,
    structure_bps: u16,
    task_bps: u16,
};

/// Result of resolving a request: either unchanged static pass-through or bounded auto budget.
pub const Decision = struct {
    kind: enum { passthrough, auto },
    budget: ?u32,
    complexity: ?ComplexityAssessment = null,
    headroom_bps: ?u16 = null,
    clamped_by_context: bool = false,
};

const reasoning_terms = [_][]const u8{
    "algorithm",
    "analyze",
    "architecture",
    "compare",
    "complexity",
    "debug",
    "derive",
    "design",
    "implement",
    "optimize",
    "prove",
    "refactor",
    "theorem",
    "verify",
};

/// Extract deterministic integer prompt signals from UTF-8 text without allocation or floats.
pub fn extractSignals(
    prompt_text: []const u8,
    prompt_tokens: u32,
    context_window: u32,
    context_remaining: u32,
) PromptSignals {
    var sig: PromptSignals = .{
        .prompt_tokens = prompt_tokens,
        .context_window = context_window,
        .context_remaining = context_remaining,
    };
    var fence_run: u8 = 0;
    var i: usize = 0;
    while (i < prompt_text.len) : (i += 1) {
        const ch = prompt_text[i];
        if (ch == '`') {
            fence_run +|= 1;
            if (fence_run == 3) {
                sig.code_blocks +|= 1;
                fence_run = 0;
            }
        } else {
            fence_run = 0;
        }
        if (ch == '?') sig.question_marks +|= 1;
        if (ch == '\n' or ch == ';') sig.clause_breaks +|= 1;
        if (ch == '$' or ch == '^' or ch == '=') sig.math_markers +|= 1;
    }
    var word_start: ?usize = null;
    for (prompt_text, 0..) |ch, idx| {
        const is_word = std.ascii.isAlphabetic(ch);
        if (is_word) {
            if (word_start == null) word_start = idx;
        } else if (word_start) |start| {
            if (matchesReasoningTerm(prompt_text[start..idx])) {
                sig.reasoning_keywords +|= 1;
            }
            word_start = null;
        }
    }
    if (word_start) |start| {
        if (matchesReasoningTerm(prompt_text[start..])) {
            sig.reasoning_keywords +|= 1;
        }
    }
    return sig;
}

fn matchesReasoningTerm(word: []const u8) bool {
    if (word.len < 5 or word.len > 12) return false;
    for (reasoning_terms) |term| {
        if (std.ascii.eqlIgnoreCase(word, term)) return true;
    }
    return false;
}

/// Classify prompt complexity strictly in integer basis points (0..=10000).
pub fn classifyComplexity(signals: PromptSignals) ComplexityAssessment {
    const length_bps = scoreLengthBps(signals.prompt_tokens);
    const code_pts: u64 = @min(@as(u64, 2200), @as(u64, signals.code_blocks) * 900);
    const math_pts: u64 = @min(@as(u64, 1800), @as(u64, signals.math_markers) * 350);
    const clause_pts: u64 = @min(@as(u64, 1000), @as(u64, signals.clause_breaks) * 80);
    const question_pts: u64 = @min(@as(u64, 1000), @as(u64, signals.question_marks) * 250);
    const structure_bps: u16 = @intCast(@min(@as(u64, 4000), code_pts + math_pts + clause_pts + question_pts));

    const keyword_pts: u64 = @min(@as(u64, 2100), @as(u64, signals.reasoning_keywords) * 700);
    const tool_pts: u64 = @min(@as(u64, 1000), @as(u64, signals.tool_definitions) * 250);
    const turn_pts: u64 = @min(@as(u64, 900), @as(u64, signals.turn_count -| 1) * 150);
    const task_bps: u16 = @intCast(@min(@as(u64, 3000), keyword_pts + tool_pts + turn_pts));

    const total_bps: u16 = @intCast(@min(@as(u64, 10_000), @as(u64, length_bps) + structure_bps + task_bps));
    const tier: ComplexityTier = if (total_bps < 2500)
        .trivial
    else if (total_bps < 6500)
        .medium
    else
        .complex;

    return .{
        .tier = tier,
        .score_bps = total_bps,
        .length_bps = length_bps,
        .structure_bps = structure_bps,
        .task_bps = task_bps,
    };
}

fn scoreLengthBps(prompt_tokens: u32) u16 {
    const tok: u64 = prompt_tokens;
    if (tok <= 32) {
        return @intCast((tok * 400) / 32);
    }
    if (tok <= 256) {
        return @intCast(400 + ((tok - 32) * 1100) / 224);
    }
    if (tok <= 2048) {
        return @intCast(1500 + ((tok - 256) * 1000) / 1792);
    }
    const extra: u64 = @min(tok - 2048, @as(u64, 2048));
    return @intCast(2500 + (extra * 500) / 2048);
}

fn targetTierBps(policy: BudgetPolicy, score_bps: u16) u64 {
    const score: u64 = score_bps;
    const low: u64 = policy.low_tier_bps;
    const med: u64 = policy.medium_tier_bps;
    const high: u64 = policy.high_tier_bps;
    if (score <= 2500) {
        return (low * score) / 2500;
    }
    if (score <= 6500) {
        return low + ((med - low) * (score - 2500)) / 4000;
    }
    return med + ((high - med) * (score - 6500)) / 3500;
}

/// Resolve static pass-through or deterministic auto budget bounded by [min, max] and headroom.
pub fn resolve(
    req: RequestEffort,
    policy: BudgetPolicy,
    signals: PromptSignals,
) Error!Decision {
    if (!req.usesAuto()) {
        return .{
            .kind = .passthrough,
            .budget = req.explicit_budget,
        };
    }
    try policy.validate();
    try signals.validate();
    const usable: u64 = signals.context_remaining -| policy.answer_reserve;
    const headroom_cap: u64 = (usable * policy.headroom_cap_bps) / 10_000;
    const context_upper: u64 = @min(@as(u64, policy.max_budget), headroom_cap);
    if (context_upper < policy.min_budget) return error.InsufficientContext;

    const assessment = classifyComplexity(signals);
    const tier_bps = targetTierBps(policy, assessment.score_bps);
    const span: u64 = @as(u64, policy.max_budget) - @as(u64, policy.min_budget);
    const raw_budget: u64 = @as(u64, policy.min_budget) + (span * tier_bps) / 10_000;

    const selected: u32 = @intCast(@min(raw_budget, context_upper));
    const clamped = selected < @as(u32, @intCast(raw_budget));

    const headroom_bps: u16 = if (signals.context_window == 0)
        10_000
    else
        @intCast((@as(u64, signals.context_remaining) * 10_000) / signals.context_window);

    return .{
        .kind = .auto,
        .budget = selected,
        .complexity = assessment,
        .headroom_bps = headroom_bps,
        .clamped_by_context = clamped,
    };
}
