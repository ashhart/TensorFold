//! Opt-in reasoning_effort "auto" and a two-stage thinking landing: the contract a backend arms, wired to nothing yet.
const std = @import("std");

pub const Error = error{
    EffortAutoNoBudget,
    EffortAutoNoLanding,
    LandingCue,
    LandingLead,
    LandingBudget,
    AutoSignal,
};

/// What a request's reasoning_effort asks of this contract: `static` leaves the value to today's checks untouched.
pub const Kind = enum { static, auto };

/// "auto", exactly, where the server opted in; with the opt-in off every value stays static, "auto" included.
pub fn classify(value: []const u8, auto_on: bool) Kind {
    return if (auto_on and std.mem.eql(u8, value, "auto")) .auto else .static;
}

/// The soft landing's shape: a `cue_len`-token wrap-up cue forced `lead` tokens before the hard close.
pub const Landing = struct { cue_len: u32, lead: u32 };

/// Emitted-token indices: the cue fills [warn_at, warn_at + cue_len), the close starts at close_at.
pub const Plan = struct {
    warn_at: u32,
    cue_len: u32,
    close_at: u32,

    pub fn lead(p: Plan) u32 {
        return p.close_at - p.warn_at;
    }
};

/// A landing under `budget` (today's think_budget): null without one; refusals run cue, lead, then budget.
pub fn plan(budget: u32, landing: ?Landing) Error!?Plan {
    const l = landing orelse return null;
    if (budget == 0) return null;
    if (l.cue_len == 0) return error.LandingCue;
    if (l.lead <= l.cue_len) return error.LandingLead;
    if (@as(u64, l.lead) + 2 > budget) return error.LandingBudget;
    const close_at = budget - 1;
    return .{ .warn_at = close_at - l.lead, .cue_len = l.cue_len, .close_at = close_at };
}

/// A request's plan: static efforts keep today's hard close (or a landing, if asked); auto needs both.
pub fn admit(kind: Kind, budget: u32, landing: ?Landing) Error!?Plan {
    if (kind == .auto) {
        if (budget == 0) return error.EffortAutoNoBudget;
        if (landing == null) return error.EffortAutoNoLanding;
    }
    return plan(budget, landing);
}

/// The thinking block as the stream sees it: Stream.budgetActive() is `open and budget > 0 and close_len > 0`.
pub const Think = struct {
    budget: u32,
    open: bool,
    close_len: usize,

    fn active(t: Think) bool {
        return t.open and t.budget > 0 and t.close_len > 0;
    }
};

pub const Step = enum { free, cue, close };

/// The emitted index the close starts at: the stream's own last budget token, or a settled plan's earlier close.
fn closeAt(t: Think, p: ?Plan) usize {
    const own: usize = t.budget - 1;
    const q = p orelse return own;
    return @min(own, q.close_at);
}

/// What the token at emitted index `n` gets; with no plan this is exactly Stream.cutsNext().
pub fn step(t: Think, p: ?Plan, n: usize, cued: bool) Step {
    if (!t.active()) return .free;
    if (n >= closeAt(t, p)) return .close;
    const q = p orelse return .free;
    return if (!cued and n >= q.warn_at) .cue else .free;
}

/// Tokens a round may commit from emitted index `n`, the next stage's token included; with no plan, the stream's own.
pub fn room(t: Think, p: ?Plan, n: usize, cued: bool) ?i64 {
    if (!t.active()) return null;
    const at: i64 = @intCast(n);
    var r = @as(i64, @intCast(closeAt(t, p))) + 1 - at;
    if (p) |q| if (!cued) {
        r = @min(r, @as(i64, q.warn_at) + 1 - at);
    };
    return r;
}

/// Forced tokens the stream must hold before its first token, so a cue or close armed mid-batch never allocates.
pub fn forceReserve(p: ?Plan, close_len: usize) usize {
    const close = close_len -| 1;
    const q = p orelse return close;
    return @max(close, q.cue_len - 1);
}

/// The landing moved to start now, at emitted index `n`, keeping its lead; never later than the plan.
pub fn settle(p: Plan, n: usize) Plan {
    if (n >= p.warn_at) return p;
    const at: u32 = @intCast(n);
    return .{ .warn_at = at, .cue_len = p.cue_len, .close_at = at + p.lead() };
}

/// "auto"'s signal: an EMA of each thinking token's chosen-token NLL that settles once it stays low long enough.
pub const Auto = struct {
    alpha: f32 = 0.125,
    settle_nll: f32 = 0.35,
    min_think: u32 = 64,
    settle_run: u32 = 32,
    ema: f32 = 0,
    seen: u32 = 0,
    run: u32 = 0,

    pub fn check(a: Auto) Error!void {
        const alpha_ok = std.math.isFinite(a.alpha) and a.alpha > 0 and a.alpha <= 1;
        const nll_ok = std.math.isFinite(a.settle_nll) and a.settle_nll > 0;
        if (!alpha_ok or !nll_ok or a.min_think == 0 or a.settle_run == 0) return error.AutoSignal;
    }

    /// One thinking token's NLL; true from the token the run of settled ones reaches `settle_run`.
    pub fn observe(a: *Auto, nll: f32) bool {
        if (!std.math.isFinite(nll) or nll < 0) {
            a.run = 0;
            return false;
        }
        a.ema = if (a.seen == 0) nll else a.ema + a.alpha * (nll - a.ema);
        a.seen +|= 1;
        a.run = if (a.seen >= a.min_think and a.ema <= a.settle_nll) a.run +| 1 else 0;
        return a.run >= a.settle_run;
    }
};

/// The refusal a server would send for each contract error.
pub fn problem(err: Error) []const u8 {
    return switch (err) {
        error.EffortAutoNoBudget => "reasoning_effort auto needs a thinking budget",
        error.EffortAutoNoLanding => "reasoning_effort auto needs a soft landing",
        error.LandingCue => "the thinking landing's cue must have at least one token",
        error.LandingLead => "the thinking landing's lead must be longer than its cue",
        error.LandingBudget => "the thinking budget leaves no room for the landing's lead",
        error.AutoSignal => "reasoning_effort auto's settle signal is out of range",
    };
}
