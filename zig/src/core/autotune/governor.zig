//! The idle tuning governor: yields before every step, proves exactness per trial, then promotes or blacklists.

const std = @import("std");
const Allocator = std.mem.Allocator;
const knobs = @import("knobs.zig");
const gate = @import("verify_gate.zig");
const profile_mod = @import("profile.zig");
const Backend = @import("fingerprint.zig").Backend;
const CandidateConfig = knobs.CandidateConfig;

pub const Scheduler = @import("idle_scheduler.zig").Scheduler;
pub const Budget = @import("idle_scheduler.zig").Budget;
pub const Signals = @import("idle_scheduler.zig").Signals;
pub const Clock = @import("idle_scheduler.zig").Clock;

/// One measured run: its wall time and the exact outputs, borrowed from the runner until its next call.
pub const Trial = struct {
    latency_ns: u64,
    tokens: []const u32,
    logits: gate.Logits,
};

pub const TrialError = error{TrialFailed};

pub const callback_budget_ns: u64 = 250_000;
pub const Work = enum { warmup, measure };
pub const Step = union(enum) { pending, warmed, measured: Trial };

/// Start/poll/cancel and should_yield must each return within 250 us, without blocking or allocating.
pub const TrialRunner = struct {
    ptr: *anyopaque,
    vtable: *const VTable,

    /// Device work must use isolated scratch and slices <=250 us; cancel returns quiescent, with no later writes.
    pub const VTable = struct {
        should_yield: *const fn (ptr: *anyopaque) bool,
        start: *const fn (ptr: *anyopaque, cfg: CandidateConfig, work: Work, budget_ns: u64) TrialError!void,
        poll: *const fn (ptr: *anyopaque, budget_ns: u64) TrialError!Step,
        /// Scheduler admission may cancel on its own thread; ownership excludes every other runner call.
        cancel: *const fn (ptr: *anyopaque) void,
    };

    pub fn shouldYield(self: TrialRunner) bool {
        return self.vtable.should_yield(self.ptr);
    }

    fn interrupt(self: TrialRunner) gate.Interrupt {
        return .{ .ptr = self.ptr, .requested = self.vtable.should_yield };
    }
};

pub const max_candidates: usize = 256;
pub const max_measured: usize = 64;

pub const Policy = struct {
    warmup_steps: u8 = 2,
    measured_steps: u8 = 5,
    min_gain_bps: u32 = 150,

    pub fn validate(self: Policy) error{BadPolicy}!void {
        if (self.measured_steps == 0 or self.measured_steps > max_measured) return error.BadPolicy;
        if (self.min_gain_bps == 0 or self.min_gain_bps > 10_000) return error.BadPolicy;
    }
};

/// How far a run got before a live request took the device back.
pub const Progress = struct {
    reference_done: bool = false,
    candidates_done: usize = 0,
    steps_run: usize = 0,
};

pub const Summary = struct {
    reference_median_ns: u64,
    measured: usize = 0,
    skipped: usize = 0,
    blacklisted: usize = 0,
    promoted: ?profile_mod.Winner = null,
};

pub const Outcome = union(enum) {
    completed: Summary,
    yielded: Progress,
};

pub const RunError = TrialError || Allocator.Error || error{
    BadPolicy,
    Unprepared,
    ReferenceNonFinite,
    ReferenceUnstable,
    Unverified,
    Blacklisted,
    BadCandidateId,
};

/// Latency drop from `reference` to `candidate` in basis points, rounded down; zero when not faster.
pub fn gainBps(reference: u64, candidate: u64) u32 {
    if (reference == 0 or candidate >= reference) return 0;
    const drop: u128 = reference - candidate;
    return @intCast(drop * 10_000 / reference);
}

/// Middle value of a sorted copy; an even count averages the two middle values, rounded down.
pub fn median(values: []const u64) u64 {
    std.debug.assert(values.len > 0 and values.len <= max_measured);
    var buf: [max_measured]u64 = undefined;
    const sorted = buf[0..values.len];
    @memcpy(sorted, values);
    std.mem.sort(u64, sorted, {}, std.sort.asc(u64));
    const mid = sorted.len / 2;
    if (sorted.len % 2 == 1) return sorted[mid];
    return @intCast((@as(u128, sorted[mid - 1]) + sorted[mid]) / 2);
}

const Timed = struct {
    median_ns: u64,
    receipt: gate.ExactnessReceipt,
};

const Measured = union(enum) {
    yielded,
    drift: gate.ExactnessVerdict,
    timed: Timed,
};

const CompletedStep = union(enum) { yielded, warmed, measured: TimedTrial };
const TimedTrial = struct { latency_ns: u64, receipt: gate.ExactnessReceipt };

fn trialStep(runner: TrialRunner, cfg: CandidateConfig, work: Work, reference: bool) RunError!CompletedStep {
    if (runner.shouldYield()) return .yielded;
    defer runner.vtable.cancel(runner.ptr);
    try runner.vtable.start(runner.ptr, cfg, work, callback_budget_ns);
    while (true) {
        if (runner.shouldYield()) return .yielded;
        switch (try runner.vtable.poll(runner.ptr, callback_budget_ns)) {
            .pending => continue,
            .warmed => return if (work == .warmup) .warmed else error.TrialFailed,
            .measured => |trial| {
                if (work != .measure) return error.TrialFailed;
                const receipt = gate.sealInterruptible(trial.tokens, trial.logits, runner.interrupt()) catch |e|
                    return switch (e) {
                        error.Cancelled => .yielded,
                        error.NonFinite => if (reference) error.ReferenceNonFinite else error.ReferenceUnstable,
                    };
                return .{ .measured = .{ .latency_ns = trial.latency_ns, .receipt = receipt } };
            },
        }
    }
}

/// Poll bounded device slices and verification chunks, including while a single measured trial is in progress.
fn measureConfig(
    runner: TrialRunner,
    cfg: CandidateConfig,
    policy: Policy,
    reference: ?gate.ExactnessReceipt,
    progress: *Progress,
) RunError!Measured {
    for (0..policy.warmup_steps) |_| {
        switch (try trialStep(runner, cfg, .warmup, reference == null)) {
            .yielded => return .yielded,
            .warmed => progress.steps_run += 1,
            .measured => return error.TrialFailed,
        }
    }
    var latencies: [max_measured]u64 = undefined;
    var first: ?gate.ExactnessReceipt = null;
    for (0..policy.measured_steps) |i| {
        const measured = trialStep(runner, cfg, .measure, reference == null and first == null) catch |e| {
            if (e == error.ReferenceUnstable) return if (reference == null) e else .{ .drift = .non_finite };
            return e;
        };
        const trial = switch (measured) {
            .yielded => return .yielded,
            .warmed => return error.TrialFailed,
            .measured => |t| t,
        };
        progress.steps_run += 1;
        if (reference orelse first) |want| {
            const verdict = gate.receiptVerdict(want, trial.receipt);
            if (verdict != .exact) return if (reference == null) error.ReferenceUnstable else .{ .drift = verdict };
        }
        if (trial.latency_ns == 0) return error.TrialFailed;
        if (first == null) first = trial.receipt;
        latencies[i] = trial.latency_ns;
    }
    return .{ .timed = .{ .median_ns = median(latencies[0..policy.measured_steps]), .receipt = first.? } };
}

/// Why a listed candidate was not measured, or null when it is eligible.
pub fn skipReason(
    profile: *const profile_mod.Profile,
    backend: Backend,
    reference: CandidateConfig,
    cfg: CandidateConfig,
) ?enum { invalid, other_domain, wrong_backend, is_reference, blacklisted } {
    const id = cfg.id() catch return .invalid;
    if (cfg.domain != reference.domain) return .other_domain;
    if (!cfg.dispatch.runsOn(backend)) return .wrong_backend;
    if (cfg.backend_knobs) |b| if (!b.kernel.runsOn(backend)) return .wrong_backend;
    if (id.sameAssignment(reference.id() catch return .invalid)) return .is_reference;
    if (profile.isBlacklisted(id)) return .blacklisted;
    return null;
}

/// Reserve outside the idle execution window; no runner owns a device while the allocator is called.
pub fn prepare(a: Allocator, profile: *profile_mod.Profile, candidate_count: usize) !void {
    if (candidate_count > max_candidates or profile.blacklisted.items.len > profile_mod.max_entries or
        profile.winners.items.len > profile_mod.max_entries) return error.BadPolicy;
    if (candidate_count > profile_mod.max_entries - profile.blacklisted.items.len) return error.BadPolicy;
    try profile.blacklisted.ensureUnusedCapacity(a, candidate_count);
    try profile.winners.ensureUnusedCapacity(a, 1);
}

/// Tune a prepared profile without allocating; yield preserves winners except for proven drift rejection.
pub fn run(
    a: Allocator,
    runner: TrialRunner,
    profile: *profile_mod.Profile,
    backend: Backend,
    domain: knobs.TrafficDomain,
    candidates: []const CandidateConfig,
    policy: Policy,
) RunError!Outcome {
    try policy.validate();
    if (candidates.len > max_candidates or profile.blacklisted.items.len > profile_mod.max_entries or
        profile.winners.items.len > profile_mod.max_entries) return error.BadPolicy;
    if (candidates.len > profile_mod.max_entries - profile.blacklisted.items.len) return error.BadPolicy;
    if (runner.shouldYield()) return .{ .yielded = .{} };
    if (profile.blacklisted.capacity - profile.blacklisted.items.len < candidates.len or
        profile.winners.capacity - profile.winners.items.len < 1) return error.Unprepared;
    const reference = CandidateConfig.canonical.withDomain(domain);
    var progress: Progress = .{};
    const ref = switch (try measureConfig(runner, reference, policy, null, &progress)) {
        .yielded => return .{ .yielded = progress },
        .drift => unreachable,
        .timed => |t| t,
    };
    progress.reference_done = true;
    var summary: Summary = .{ .reference_median_ns = ref.median_ns };
    var pending: [max_candidates]profile_mod.Winner = undefined;
    var pending_len: usize = 0;
    for (candidates) |cfg| {
        defer progress.candidates_done += 1;
        if (runner.shouldYield()) return .{ .yielded = progress };
        if (skipReason(profile, backend, reference, cfg) != null) {
            summary.skipped += 1;
            continue;
        }
        const id = cfg.id() catch unreachable;
        switch (try measureConfig(runner, cfg, policy, ref.receipt, &progress)) {
            .yielded => return .{ .yielded = progress },
            .drift => |verdict| {
                profile.blacklist(a, gate.markerFor(id, verdict).?) catch |e| switch (e) {
                    error.OutOfMemory => return error.OutOfMemory,
                    error.ExactVerdict => unreachable,
                };
                summary.blacklisted += 1;
            },
            .timed => |t| {
                summary.measured += 1;
                const gain = gainBps(ref.median_ns, t.median_ns);
                if (gain < policy.min_gain_bps) continue;
                pending[pending_len] = .{
                    .id = id,
                    .gain_bps = gain,
                    .verified = true,
                    .reference = ref.receipt.seal(),
                    .candidate = t.receipt.seal(),
                };
                pending_len += 1;
            },
        }
    }
    var best: ?profile_mod.Winner = null;
    for (pending[0..pending_len]) |w| {
        if (runner.shouldYield()) return .{ .yielded = progress };
        if (profile.isBlacklisted(w.id)) continue;
        if (best) |b| if (b.gain_bps >= w.gain_bps) continue;
        best = w;
    }
    if (runner.shouldYield()) return .{ .yielded = progress };
    if (best) |w| {
        profile.promote(a, w) catch |e| switch (e) {
            error.OutOfMemory => return error.OutOfMemory,
            error.Blacklisted => return .{ .completed = summary },
            else => return e,
        };
        summary.promoted = w;
    }
    return .{ .completed = summary };
}
