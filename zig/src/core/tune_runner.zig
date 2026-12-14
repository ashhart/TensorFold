//! Bit-exactness-gated coordinate-descent A-B-B-A autotuner runner over runtime TF_* performance knobs.

const std = @import("std");
const sys = @import("sys");
const tune_catalog = sys.tune_catalog;
const tune_profile = @import("tune_profile.zig");
const Allocator = std.mem.Allocator;

pub const Override = tune_profile.Override;
pub const Knob = tune_catalog.Knob;
pub const BackendScope = tune_catalog.BackendScope;

pub const ProbeResult = struct {
    tokens_sha256: [32]u8,
    logits_sha256: [32]u8,
    median_tok_s: f64,
    p95_ms: f64,
    /// Mean time to first token over the measured prompts; 0 where a probe does not time it.
    ttft_ms: f64 = 0,
};

pub const Probe = struct {
    ctx: *anyopaque,
    measureFn: *const fn (ctx: *anyopaque, overrides: []const Override) anyerror!ProbeResult,

    pub fn measure(self: Probe, overrides: []const Override) anyerror!ProbeResult {
        return self.measureFn(self.ctx, overrides);
    }
};

pub const RejectionReason = enum {
    none,
    token_mismatch,
    logit_hash_mismatch,
    insufficient_gain,
    abba_noise,
    order_affecting_blocked,
    invalid_metric,
    budget_exhausted,
};

pub const TrialRecord = struct {
    knob_name: []const u8,
    candidate_value: []const u8,
    accepted: bool,
    reason: RejectionReason,
    gain_pct: f64,
    a1_tok_s: f64,
    b1_tok_s: f64,
    b2_tok_s: f64,
    a2_tok_s: f64,
};

pub const Config = struct {
    backend: BackendScope = .all,
    budget_seconds: f64 = 60.0,
    min_gain_pct: f64 = 2.0,
    allow_order_affecting: bool = false,
    knobs: ?[]const Knob = null,
    now_ns_ctx: ?*anyopaque = null,
    nowNsFn: ?*const fn (ctx: *anyopaque) i128 = null,
};

pub const SweepResult = struct {
    baseline: ProbeResult,
    final_tok_s: f64,
    median_gain_pct: f64,
    exact_verified: bool,
    budget_exhausted: bool,
    overrides: []Override,
    trials: []TrialRecord,

    pub fn deinit(self: *SweepResult, a: Allocator) void {
        a.free(self.overrides);
        a.free(self.trials);
        self.* = undefined;
    }

    pub fn toProfile(
        self: *const SweepResult,
        a: Allocator,
        io: std.Io,
        device_fingerprint: []const u8,
        checkpoint_id: []const u8,
        binary_version: []const u8,
    ) !tune_profile.Profile {
        const fp = try a.dupe(u8, device_fingerprint);
        errdefer a.free(fp);
        const ckpt = try a.dupe(u8, checkpoint_id);
        errdefer a.free(ckpt);
        const bin = try a.dupe(u8, binary_version);
        errdefer a.free(bin);
        const sha_arr = tune_profile.formatSha256Hex(self.baseline.logits_sha256);
        const sha = try a.dupe(u8, &sha_arr);
        errdefer a.free(sha);
        const ts_arr = tune_profile.formatUtcTimestamp(io);
        const ts = try a.dupe(u8, &ts_arr);
        errdefer a.free(ts);
        const ovs = try a.alloc(Override, self.overrides.len);
        var built: usize = 0;
        errdefer {
            for (ovs[0..built]) |ov| {
                a.free(ov.name);
                a.free(ov.value);
            }
            a.free(ovs);
        }
        for (self.overrides) |ov| {
            const name_dup = try a.dupe(u8, ov.name);
            errdefer a.free(name_dup);
            ovs[built] = .{ .name = name_dup, .value = try a.dupe(u8, ov.value) };
            built += 1;
        }
        return .{
            .schema_version = tune_profile.current_schema_version,
            .device_fingerprint = fp,
            .checkpoint_id = ckpt,
            .binary_version = bin,
            .baseline_logit_sha256 = sha,
            .exact_verified = self.exact_verified,
            .overrides = ovs,
            .median_gain_pct = self.median_gain_pct,
            .measured_at_utc = ts,
        };
    }
};

const CandidateEval = struct {
    passed: bool,
    reason: RejectionReason,
    mean_gain_pct: f64,
    mean_b_tok_s: f64,
    a1_tok_s: f64,
    b1_tok_s: f64,
    b2_tok_s: f64,
    a2_tok_s: f64,
    /// A1 or A2 (the settings already kept) failed a token or logit hash check: the sweep keeps nothing.
    current_mismatch: bool = false,
};

fn isValidResult(res: ProbeResult) bool {
    return std.math.isFinite(res.median_tok_s) and res.median_tok_s > 0.0 and
        std.math.isFinite(res.p95_ms) and res.p95_ms >= 0.0;
}

fn checkExact(baseline: ProbeResult, sample: ProbeResult) RejectionReason {
    if (!std.mem.eql(u8, &sample.tokens_sha256, &baseline.tokens_sha256)) return .token_mismatch;
    if (!std.mem.eql(u8, &sample.logits_sha256, &baseline.logits_sha256)) return .logit_hash_mismatch;
    return .none;
}

fn nowNs(io: std.Io, config: Config) i128 {
    if (config.nowNsFn) |f| return f(config.now_ns_ctx.?);
    return std.Io.Clock.awake.now(io).toNanoseconds();
}

fn budgetExceeded(io: std.Io, config: Config, start_ns: i128) bool {
    const elapsed_ns = nowNs(io, config) - start_ns;
    if (elapsed_ns <= 0) return false;
    const elapsed_s = @as(f64, @floatFromInt(elapsed_ns)) / @as(f64, std.time.ns_per_s);
    return elapsed_s >= config.budget_seconds;
}

/// Evaluates one candidate using an A-B-B-A sandwich with hard token/logit exactness gates.
fn evaluateAbba(
    probe: Probe,
    baseline: ProbeResult,
    current_overrides: []const Override,
    trial_overrides: []const Override,
    min_gain_pct: f64,
) !CandidateEval {
    const a1 = try probe.measure(current_overrides);
    // Hashes first: a kept-settings hash failure invalidates the sweep even when its rate is unusable.
    const a1_exact = checkExact(baseline, a1);
    if (a1_exact != .none) {
        return .{ .passed = false, .reason = a1_exact, .mean_gain_pct = 0, .mean_b_tok_s = 0, .a1_tok_s = a1.median_tok_s, .b1_tok_s = 0, .b2_tok_s = 0, .a2_tok_s = 0, .current_mismatch = true };
    }
    if (!isValidResult(a1)) {
        return .{ .passed = false, .reason = .invalid_metric, .mean_gain_pct = 0, .mean_b_tok_s = 0, .a1_tok_s = a1.median_tok_s, .b1_tok_s = 0, .b2_tok_s = 0, .a2_tok_s = 0 };
    }
    const b1 = try probe.measure(trial_overrides);
    const b1_exact = checkExact(baseline, b1);
    if (b1_exact != .none) {
        return .{ .passed = false, .reason = b1_exact, .mean_gain_pct = 0, .mean_b_tok_s = b1.median_tok_s, .a1_tok_s = a1.median_tok_s, .b1_tok_s = b1.median_tok_s, .b2_tok_s = 0, .a2_tok_s = 0 };
    }
    if (!isValidResult(b1)) {
        return .{ .passed = false, .reason = .invalid_metric, .mean_gain_pct = 0, .mean_b_tok_s = 0, .a1_tok_s = a1.median_tok_s, .b1_tok_s = b1.median_tok_s, .b2_tok_s = 0, .a2_tok_s = 0 };
    }
    const b2 = try probe.measure(trial_overrides);
    const b2_exact = checkExact(baseline, b2);
    if (b2_exact != .none) {
        return .{ .passed = false, .reason = b2_exact, .mean_gain_pct = 0, .mean_b_tok_s = b2.median_tok_s, .a1_tok_s = a1.median_tok_s, .b1_tok_s = b1.median_tok_s, .b2_tok_s = b2.median_tok_s, .a2_tok_s = 0 };
    }
    if (!isValidResult(b2)) {
        return .{ .passed = false, .reason = .invalid_metric, .mean_gain_pct = 0, .mean_b_tok_s = 0, .a1_tok_s = a1.median_tok_s, .b1_tok_s = b1.median_tok_s, .b2_tok_s = b2.median_tok_s, .a2_tok_s = 0 };
    }
    const a2 = try probe.measure(current_overrides);
    const a2_exact = checkExact(baseline, a2);
    if (a2_exact != .none) {
        return .{ .passed = false, .reason = a2_exact, .mean_gain_pct = 0, .mean_b_tok_s = 0, .a1_tok_s = a1.median_tok_s, .b1_tok_s = b1.median_tok_s, .b2_tok_s = b2.median_tok_s, .a2_tok_s = a2.median_tok_s, .current_mismatch = true };
    }
    if (!isValidResult(a2)) {
        return .{ .passed = false, .reason = .invalid_metric, .mean_gain_pct = 0, .mean_b_tok_s = 0, .a1_tok_s = a1.median_tok_s, .b1_tok_s = b1.median_tok_s, .b2_tok_s = b2.median_tok_s, .a2_tok_s = a2.median_tok_s };
    }
    const max_a = @max(a1.median_tok_s, a2.median_tok_s);
    const min_b = @min(b1.median_tok_s, b2.median_tok_s);
    const mean_a = 0.5 * (a1.median_tok_s + a2.median_tok_s);
    const mean_b = 0.5 * (b1.median_tok_s + b2.median_tok_s);
    const mean_gain_pct = ((mean_b - mean_a) / mean_a) * 100.0;
    const threshold = max_a * (1.0 + min_gain_pct / 100.0);
    if (min_b >= threshold) {
        return .{ .passed = true, .reason = .none, .mean_gain_pct = mean_gain_pct, .mean_b_tok_s = mean_b, .a1_tok_s = a1.median_tok_s, .b1_tok_s = b1.median_tok_s, .b2_tok_s = b2.median_tok_s, .a2_tok_s = a2.median_tok_s };
    }
    const why: RejectionReason = if (mean_gain_pct >= min_gain_pct) .abba_noise else .insufficient_gain;
    return .{ .passed = false, .reason = why, .mean_gain_pct = mean_gain_pct, .mean_b_tok_s = mean_b, .a1_tok_s = a1.median_tok_s, .b1_tok_s = b1.median_tok_s, .b2_tok_s = b2.median_tok_s, .a2_tok_s = a2.median_tok_s };
}

/// Runs coordinate-descent A-B-B-A sweep across cataloged knobs within budget and exactness constraints.
pub fn runSweep(a: Allocator, io: std.Io, probe: Probe, config: Config) !SweepResult {
    if (!std.math.isFinite(config.min_gain_pct) or config.min_gain_pct < 0.0) return error.InvalidConfig;
    if (!std.math.isFinite(config.budget_seconds) or config.budget_seconds < 0.0) return error.InvalidConfig;
    const start_ns = nowNs(io, config);
    const baseline = try probe.measure(&.{});
    if (!isValidResult(baseline)) return error.InvalidBaseline;
    var overrides: std.ArrayList(Override) = .empty;
    errdefer overrides.deinit(a);
    var trials: std.ArrayList(TrialRecord) = .empty;
    errdefer trials.deinit(a);
    var trial_buf: std.ArrayList(Override) = .empty;
    defer trial_buf.deinit(a);
    const knob_list = config.knobs orelse &tune_catalog.knobs;
    var current_tok_s = baseline.median_tok_s;
    var exact_verified = true;
    var budget_exhausted = false;
    var invalidated = false;
    outer: for (knob_list) |knob| {
        if (!tune_catalog.matchesBackend(knob, config.backend)) continue;
        if (knob.exactness == .order_affecting and !config.allow_order_affecting) {
            try trials.append(a, .{
                .knob_name = knob.name,
                .candidate_value = if (knob.candidates.len > 0) knob.candidates[0] else "",
                .accepted = false,
                .reason = .order_affecting_blocked,
                .gain_pct = 0,
                .a1_tok_s = 0,
                .b1_tok_s = 0,
                .b2_tok_s = 0,
                .a2_tok_s = 0,
            });
            continue;
        }
        var best_idx: ?usize = null;
        var best_value: []const u8 = "";
        var best_gain: f64 = -std.math.inf(f64);
        var best_tok_s: f64 = current_tok_s;
        for (knob.candidates) |cand| {
            if (budgetExceeded(io, config, start_ns)) {
                budget_exhausted = true;
                break :outer;
            }
            trial_buf.clearRetainingCapacity();
            try trial_buf.appendSlice(a, overrides.items);
            try trial_buf.append(a, .{ .name = knob.name, .value = cand });
            const eval = try evaluateAbba(probe, baseline, overrides.items, trial_buf.items, config.min_gain_pct);
            const idx = trials.items.len;
            try trials.append(a, .{
                .knob_name = knob.name,
                .candidate_value = cand,
                .accepted = false,
                .reason = eval.reason,
                .gain_pct = eval.mean_gain_pct,
                .a1_tok_s = eval.a1_tok_s,
                .b1_tok_s = eval.b1_tok_s,
                .b2_tok_s = eval.b2_tok_s,
                .a2_tok_s = eval.a2_tok_s,
            });
            if (eval.current_mismatch) {
                invalidated = true;
                break :outer;
            }
            if (eval.passed and eval.mean_gain_pct > best_gain) {
                best_idx = idx;
                best_value = cand;
                best_gain = eval.mean_gain_pct;
                best_tok_s = eval.mean_b_tok_s;
            }
        }
        if (best_idx) |win| {
            trials.items[win].accepted = true;
            try overrides.append(a, .{ .name = knob.name, .value = best_value });
            current_tok_s = best_tok_s;
            if (knob.exactness == .order_affecting) exact_verified = false;
        }
    }
    if (invalidated) {
        // The kept settings stopped reproducing the baseline hashes: no setting of this sweep is kept or verified.
        overrides.clearRetainingCapacity();
        for (trials.items) |*tr| tr.accepted = false;
        current_tok_s = baseline.median_tok_s;
        exact_verified = false;
    }
    const overall_gain = if (overrides.items.len == 0) 0.0 else ((current_tok_s - baseline.median_tok_s) / baseline.median_tok_s) * 100.0;
    return .{
        .baseline = baseline,
        .final_tok_s = current_tok_s,
        .median_gain_pct = overall_gain,
        .exact_verified = exact_verified,
        .budget_exhausted = budget_exhausted,
        .overrides = try overrides.toOwnedSlice(a),
        .trials = try trials.toOwnedSlice(a),
    };
}
