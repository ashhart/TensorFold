const std = @import("std");
const prof = @import("profile.zig");

pub const Error = prof.Error || error{
    InvalidRails,
    InvalidTelemetry,
};

pub const TelemetryWindow = struct {
    window_id: u64 = 0,
    prefill_tok_per_s: u32 = 0,
    decode_tok_per_s: u32 = 0,
    p95_ttft_ms: u32 = 0,
    p95_tpot_ms: u32 = 0,
    queue_wait_ms: u32 = 0,
    vram_used_bytes: u64 = 0,
    vram_pressure_bps: u16 = 0,
    spec_accept_bps: u16 = 0,
    active_streams: u32 = 1,
    mixed_traffic: bool = false,
    prefill_cap_used: bool = false,
    thermal_throttled: bool = false,

    pub fn validate(self: TelemetryWindow) Error!void {
        if (self.vram_pressure_bps > 10000 or self.spec_accept_bps > 10000) {
            return error.InvalidTelemetry;
        }
    }
};

pub const SloRails = struct {
    max_p95_ttft_ms: u32 = 1500,
    max_p95_tpot_ms: u32 = 45,
    max_vram_pressure_bps: u16 = 8500,
    min_gain_bps: u16 = 250,
    max_regress_bps: u16 = 150,
    cooldown_windows: u16 = 4,
    emergency_cooldown_windows: u16 = 6,
    knob_lockout_windows: u16 = 12,

    pub fn validate(self: SloRails) Error!void {
        if (self.max_p95_ttft_ms == 0 or self.max_p95_tpot_ms == 0) return error.InvalidRails;
        if (self.max_vram_pressure_bps < 5000 or self.max_vram_pressure_bps > 9800) {
            return error.InvalidRails;
        }
        if (self.min_gain_bps < 50 or self.min_gain_bps > 5000) return error.InvalidRails;
        if (self.max_regress_bps == 0 or self.max_regress_bps > 5000) return error.InvalidRails;
        if (self.knob_lockout_windows == 0) return error.InvalidRails;
    }
};

pub const KnobKind = enum(u8) {
    prefill_chunk = 0,
    max_streams = 1,
    prompt_cache = 2,
    spec_depth = 3,
    interleave_budget = 4,
};

pub const Direction = enum(u8) {
    up = 0,
    down = 1,
};

pub const TrialStage = enum(u8) {
    steady = 0,
    probe_b1 = 1,
    probe_b2 = 2,
    confirm_a2 = 3,
};

pub const ActionKind = enum(u8) {
    steady = 0,
    probe_started = 1,
    trial_in_progress = 2,
    committed = 3,
    rolled_back = 4,
    slo_shrink = 5,
    emergency_backoff = 6,
};

pub const StepDecision = struct {
    action: ActionKind,
    stage: TrialStage,
    active_knobs: prof.ServeKnobs,
    score: u64,
    revision: u64,
    probed_knob: ?KnobKind = null,
    probed_dir: ?Direction = null,
};

// Pure-integer serving utility score (decode weighted 4x, prefill 1x, penalized on SLO breach).
pub fn scoreWindow(w: TelemetryWindow, rails: SloRails) u64 {
    const raw: u64 = @as(u64, w.decode_tok_per_s) * 4 + @as(u64, w.prefill_tok_per_s);
    if (raw == 0) return 0;
    var penalty_bps: u64 = 0;
    if (w.p95_tpot_ms > rails.max_p95_tpot_ms) {
        const d: u64 = rails.max_p95_tpot_ms;
        penalty_bps += if (d == 0) 6000 else @min((@as(u64, w.p95_tpot_ms) - d) * 4000 / d, 6000);
    }
    if (w.p95_ttft_ms > rails.max_p95_ttft_ms) {
        const d: u64 = rails.max_p95_ttft_ms;
        penalty_bps += if (d == 0) 4000 else @min((@as(u64, w.p95_ttft_ms) - d) * 2500 / d, 4000);
    }
    if (w.queue_wait_ms > 100) {
        penalty_bps += @min(@as(u64, w.queue_wait_ms - 100) * 2, 2000);
    }
    const clamped_pen: u64 = @min(penalty_bps, 9500);
    return (raw * (10000 - clamped_pen)) / 10000;
}

pub const ControllerSnapshot = struct {
    baseline: prof.ServeKnobs,
    active: prof.ServeKnobs,
    best_knobs: prof.ServeKnobs,
    candidate: prof.ServeKnobs,
    stage: TrialStage,
    trial_knob: KnobKind,
    trial_dir: Direction,
    a1_score: u64,
    b1_score: u64,
    b2_score: u64,
    a1_tpot_ms: u32,
    a1_ttft_ms: u32,
    best_score: u64,
    step_index: u64,
    revision: u64,
    cooldown: u16,
    global_up_lockout_until: u64,
    lockout_until: [5][2]u64,
    probes_started: u64,
    commits: u64,
    rollbacks: u64,
    emergency_backoffs: u64,
};

pub const AutoServeController = struct {
    hw: prof.HardwareProfile,
    rails: SloRails,
    baseline: prof.ServeKnobs,
    active: prof.ServeKnobs,
    best_knobs: prof.ServeKnobs,
    candidate: prof.ServeKnobs,
    stage: TrialStage = .steady,
    trial_knob: KnobKind = .prefill_chunk,
    trial_dir: Direction = .up,
    a1_score: u64 = 0,
    b1_score: u64 = 0,
    b2_score: u64 = 0,
    a1_tpot_ms: u32 = 0,
    a1_ttft_ms: u32 = 0,
    best_score: u64 = 0,
    step_index: u64 = 0,
    revision: u64 = 0,
    cooldown: u16 = 0,
    global_up_lockout_until: u64 = 0,
    lockout_until: [5][2]u64 = std.mem.zeroes([5][2]u64),
    probes_started: u64 = 0,
    commits: u64 = 0,
    rollbacks: u64 = 0,
    emergency_backoffs: u64 = 0,
    prefill_only: bool = false,

    pub fn init(hw: prof.HardwareProfile, rails: SloRails) Error!AutoServeController {
        try rails.validate();
        const initial = try prof.computeInitialKnobs(hw);
        return .{
            .hw = hw,
            .rails = rails,
            .baseline = initial,
            .active = initial,
            .best_knobs = initial,
            .candidate = initial,
        };
    }

    fn isLocked(self: *const AutoServeController, knob: KnobKind, dir: Direction) bool {
        if (dir == .up and self.step_index < self.global_up_lockout_until) return true;
        return self.step_index < self.lockout_until[@backingInt(knob)][@backingInt(dir)];
    }

    fn lock(self: *AutoServeController, knob: KnobKind, dir: Direction) void {
        self.lockout_until[@backingInt(knob)][@backingInt(dir)] =
            self.step_index +| self.rails.knob_lockout_windows;
    }

    fn isEmergency(self: *const AutoServeController, w: TelemetryWindow) bool {
        if (w.thermal_throttled) return true;
        if (w.vram_pressure_bps > self.rails.max_vram_pressure_bps) return true;
        const projected = std.math.add(u64, w.vram_used_bytes, self.hw.vram_headroom_bytes) catch return true;
        return projected > self.hw.free_memory_bytes;
    }

    fn applyEmergencyBackoff(self: *AutoServeController, w: TelemetryWindow, score: u64) StepDecision {
        var next = self.baseline;
        next.prompt_cache_bytes = @intCast((@as(u128, next.prompt_cache_bytes) * 3) / 4);
        next.prompt_cache_bytes = (next.prompt_cache_bytes / (1024 * 1024)) * (1024 * 1024);
        if (next.max_concurrent_streams > 1) {
            next.max_concurrent_streams -= 1;
        }
        if ((w.thermal_throttled or w.vram_pressure_bps > 9200) and
            next.prefill_chunk_tokens > prof.min_chunk_tokens)
        {
            next.prefill_chunk_tokens >>= 1;
            next.prefill_interleave_budget = @min(
                next.prefill_interleave_budget,
                next.prefill_chunk_tokens,
            );
        }
        if (!prof.rebalanceForMemory(self.hw, &next)) {
            next = self.baseline;
            next.prompt_cache_bytes = 0;
            _ = prof.rebalanceForMemory(self.hw, &next);
        }
        self.baseline = next;
        self.active = next;
        self.best_knobs = next;
        self.best_score = 0;
        self.candidate = next;
        self.stage = .steady;
        self.cooldown = self.rails.emergency_cooldown_windows;
        self.global_up_lockout_until = self.step_index +| self.rails.knob_lockout_windows;
        self.emergency_backoffs +|= 1;
        self.revision +|= 1;
        return .{
            .action = .emergency_backoff,
            .stage = .steady,
            .active_knobs = self.active,
            .score = score,
            .revision = self.revision,
        };
    }

    fn buildCandidate(self: *const AutoServeController, knob: KnobKind, dir: Direction) ?prof.ServeKnobs {
        if ((self.prefill_only and knob != .prefill_chunk) or self.isLocked(knob, dir)) return null;
        var c = self.baseline;
        switch (knob) {
            .prefill_chunk => switch (dir) {
                .up => {
                    if (c.prefill_chunk_tokens >= prof.max_chunk_tokens) return null;
                    c.prefill_chunk_tokens <<= 1;
                },
                .down => {
                    if (c.prefill_chunk_tokens <= prof.min_chunk_tokens) return null;
                    c.prefill_chunk_tokens >>= 1;
                    c.prefill_interleave_budget = @min(c.prefill_interleave_budget, c.prefill_chunk_tokens);
                },
            },
            .max_streams => switch (dir) {
                .up => {
                    if (c.max_concurrent_streams >= prof.max_streams_cap) return null;
                    const max_by_kv = c.kv_budget_tokens / self.hw.min_context_tokens;
                    if (c.max_concurrent_streams >= max_by_kv) return null;
                    c.max_concurrent_streams += 1;
                },
                .down => {
                    if (c.max_concurrent_streams <= 1) return null;
                    c.max_concurrent_streams -= 1;
                },
            },
            .prompt_cache => switch (dir) {
                .up => c.prompt_cache_bytes +|= 64 * 1024 * 1024,
                .down => {
                    if (c.prompt_cache_bytes == 0) return null;
                    c.prompt_cache_bytes = @intCast((@as(u128, c.prompt_cache_bytes) * 3) / 4);
                },
            },
            .spec_depth => {
                if (!self.hw.supports_speculative) return null;
                switch (dir) {
                    .up => {
                        if (c.spec_draft_depth >= prof.max_spec_depth) return null;
                        c.spec_draft_depth += 1;
                    },
                    .down => {
                        if (c.spec_draft_depth <= 1) return null;
                        c.spec_draft_depth -= 1;
                    },
                }
            },
            .interleave_budget => switch (dir) {
                .up => {
                    if (c.prefill_interleave_budget >= c.prefill_chunk_tokens) return null;
                    c.prefill_interleave_budget = @min(c.prefill_chunk_tokens, c.prefill_interleave_budget + 128);
                },
                .down => {
                    if (c.prefill_interleave_budget <= 64) return null;
                    c.prefill_interleave_budget = @max(@as(u32, 64), c.prefill_interleave_budget >> 1);
                },
            },
        }
        if (!prof.rebalanceForMemory(self.hw, &c)) return null;
        if (std.meta.eql(c, self.baseline)) return null;
        return c;
    }

    fn probeRegressed(self: *const AutoServeController, w: TelemetryWindow, score: u64) bool {
        if (self.trial_dir == .up) {
            if (w.p95_tpot_ms > self.rails.max_p95_tpot_ms and w.p95_tpot_ms > self.a1_tpot_ms) return true;
            if (w.p95_ttft_ms > self.rails.max_p95_ttft_ms and w.p95_ttft_ms > self.a1_ttft_ms) return true;
        }
        const lhs: u128 = @as(u128, score) * 10000;
        const rhs: u128 = @as(u128, self.a1_score) * @as(u128, 10000 - self.rails.max_regress_bps);
        return lhs < rhs;
    }

    fn rollbackTrial(self: *AutoServeController, score: u64) StepDecision {
        const knob = self.trial_knob;
        const dir = self.trial_dir;
        self.active = self.baseline;
        self.candidate = self.baseline;
        self.stage = .steady;
        self.lock(knob, dir);
        self.cooldown = self.rails.cooldown_windows;
        self.rollbacks +|= 1;
        return .{
            .action = .rolled_back,
            .stage = .steady,
            .active_knobs = self.active,
            .score = score,
            .revision = self.revision,
            .probed_knob = knob,
            .probed_dir = dir,
        };
    }

    fn selectProbe(self: *const AutoServeController, w: TelemetryWindow) ?struct {
        knob: KnobKind,
        dir: Direction,
        cand: prof.ServeKnobs,
    } {
        if (self.prefill_only and !w.prefill_cap_used) return null;
        if (w.mixed_traffic and w.p95_tpot_ms > self.rails.max_p95_tpot_ms) {
            if (self.buildCandidate(.prefill_chunk, .down)) |c| {
                return .{ .knob = .prefill_chunk, .dir = .down, .cand = c };
            }
            if (self.buildCandidate(.interleave_budget, .down)) |c| {
                return .{ .knob = .interleave_budget, .dir = .down, .cand = c };
            }
        }
        if (self.hw.supports_speculative and w.spec_accept_bps > 0 and w.spec_accept_bps < 4500) {
            if (self.buildCandidate(.spec_depth, .down)) |c| {
                return .{ .knob = .spec_depth, .dir = .down, .cand = c };
            }
        }
        const healthy_mem = w.vram_pressure_bps + 1000 <= self.rails.max_vram_pressure_bps;
        const healthy_lat = w.p95_tpot_ms <= self.rails.max_p95_tpot_ms and
            w.p95_ttft_ms <= self.rails.max_p95_ttft_ms;
        if (healthy_lat and self.hw.supports_speculative and w.spec_accept_bps >= 8000) {
            if (self.buildCandidate(.spec_depth, .up)) |c| {
                return .{ .knob = .spec_depth, .dir = .up, .cand = c };
            }
        }
        if (healthy_mem and w.queue_wait_ms > 20) {
            if (self.buildCandidate(.max_streams, .up)) |c| {
                return .{ .knob = .max_streams, .dir = .up, .cand = c };
            }
        }
        if (healthy_mem and healthy_lat and w.prefill_tok_per_s > 0) {
            if (self.buildCandidate(.prefill_chunk, .up)) |c| {
                return .{ .knob = .prefill_chunk, .dir = .up, .cand = c };
            }
        }
        return null;
    }

    pub fn ingest(self: *AutoServeController, w: TelemetryWindow) Error!StepDecision {
        try w.validate();
        self.step_index +|= 1;
        const score = scoreWindow(w, self.rails);
        if (self.isEmergency(w)) {
            return self.applyEmergencyBackoff(w, score);
        }
        if (self.prefill_only and self.stage != .steady and !w.prefill_cap_used) return self.rollbackTrial(score);
        switch (self.stage) {
            .steady => {
                if (score > self.best_score) {
                    self.best_score = score;
                    self.best_knobs = self.baseline;
                }
                const severe_tpot = w.mixed_traffic and (!self.prefill_only or w.prefill_cap_used) and
                    @as(u64, w.p95_tpot_ms) * 2 > @as(u64, self.rails.max_p95_tpot_ms) * 3;
                if (severe_tpot and self.baseline.prefill_chunk_tokens > prof.min_chunk_tokens) {
                    var shrunk = self.baseline;
                    shrunk.prefill_chunk_tokens >>= 1;
                    shrunk.prefill_interleave_budget = @min(
                        shrunk.prefill_interleave_budget,
                        shrunk.prefill_chunk_tokens,
                    );
                    if (prof.rebalanceForMemory(self.hw, &shrunk)) {
                        self.baseline = shrunk;
                        self.active = shrunk;
                        self.best_knobs = shrunk;
                        self.best_score = 0;
                        self.candidate = shrunk;
                        self.lock(.prefill_chunk, .up);
                        self.cooldown = self.rails.cooldown_windows;
                        self.revision +|= 1;
                        return .{
                            .action = .slo_shrink,
                            .stage = .steady,
                            .active_knobs = self.active,
                            .score = score,
                            .revision = self.revision,
                            .probed_knob = .prefill_chunk,
                            .probed_dir = .down,
                        };
                    }
                }
                if (self.cooldown > 0) {
                    self.cooldown -= 1;
                    return .{
                        .action = .steady,
                        .stage = .steady,
                        .active_knobs = self.active,
                        .score = score,
                        .revision = self.revision,
                    };
                }
                if (self.selectProbe(w)) |p| {
                    self.a1_score = score;
                    self.a1_tpot_ms = w.p95_tpot_ms;
                    self.a1_ttft_ms = w.p95_ttft_ms;
                    self.trial_knob = p.knob;
                    self.trial_dir = p.dir;
                    self.candidate = p.cand;
                    self.active = p.cand;
                    self.stage = .probe_b1;
                    self.probes_started +|= 1;
                    return .{
                        .action = .probe_started,
                        .stage = .probe_b1,
                        .active_knobs = self.active,
                        .score = score,
                        .revision = self.revision,
                        .probed_knob = p.knob,
                        .probed_dir = p.dir,
                    };
                }
                return .{
                    .action = .steady,
                    .stage = .steady,
                    .active_knobs = self.active,
                    .score = score,
                    .revision = self.revision,
                };
            },
            .probe_b1 => {
                if (self.probeRegressed(w, score)) return self.rollbackTrial(score);
                self.b1_score = score;
                self.stage = .probe_b2;
                return .{
                    .action = .trial_in_progress,
                    .stage = .probe_b2,
                    .active_knobs = self.active,
                    .score = score,
                    .revision = self.revision,
                    .probed_knob = self.trial_knob,
                    .probed_dir = self.trial_dir,
                };
            },
            .probe_b2 => {
                if (self.probeRegressed(w, score)) return self.rollbackTrial(score);
                self.b2_score = score;
                self.active = self.baseline;
                self.stage = .confirm_a2;
                return .{
                    .action = .trial_in_progress,
                    .stage = .confirm_a2,
                    .active_knobs = self.active,
                    .score = score,
                    .revision = self.revision,
                    .probed_knob = self.trial_knob,
                    .probed_dir = self.trial_dir,
                };
            },
            .confirm_a2 => {
                // Confirm strict A-B-B-A gain against both baseline samples to defeat linear drift.
                const sum_a: u128 = @as(u128, self.a1_score) + @as(u128, score);
                const sum_b: u128 = @as(u128, self.b1_score) + @as(u128, self.b2_score);
                const need_b: u128 = sum_a * @as(u128, 10000 + self.rails.min_gain_bps);
                const won = self.b1_score >= self.a1_score and
                    self.b2_score >= score and
                    sum_b * 10000 >= need_b and
                    sum_b > 0;
                if (!won) return self.rollbackTrial(score);
                const knob = self.trial_knob;
                const dir = self.trial_dir;
                self.baseline = self.candidate;
                self.active = self.candidate;
                self.stage = .steady;
                self.commits +|= 1;
                self.revision +|= 1;
                self.cooldown = self.rails.cooldown_windows;
                self.lockout_until[@backingInt(knob)] = .{ 0, 0 };
                const avg_b: u64 = @intCast(sum_b / 2);
                if (avg_b >= self.best_score) {
                    self.best_score = avg_b;
                    self.best_knobs = self.baseline;
                }
                return .{
                    .action = .committed,
                    .stage = .steady,
                    .active_knobs = self.active,
                    .score = score,
                    .revision = self.revision,
                    .probed_knob = knob,
                    .probed_dir = dir,
                };
            },
        }
    }

    pub fn snapshot(self: *const AutoServeController) ControllerSnapshot {
        return .{
            .baseline = self.baseline,
            .active = self.active,
            .best_knobs = self.best_knobs,
            .candidate = self.candidate,
            .stage = self.stage,
            .trial_knob = self.trial_knob,
            .trial_dir = self.trial_dir,
            .a1_score = self.a1_score,
            .b1_score = self.b1_score,
            .b2_score = self.b2_score,
            .a1_tpot_ms = self.a1_tpot_ms,
            .a1_ttft_ms = self.a1_ttft_ms,
            .best_score = self.best_score,
            .step_index = self.step_index,
            .revision = self.revision,
            .cooldown = self.cooldown,
            .global_up_lockout_until = self.global_up_lockout_until,
            .lockout_until = self.lockout_until,
            .probes_started = self.probes_started,
            .commits = self.commits,
            .rollbacks = self.rollbacks,
            .emergency_backoffs = self.emergency_backoffs,
        };
    }

    pub fn restore(self: *AutoServeController, snap: ControllerSnapshot) Error!void {
        try snap.baseline.validateFor(self.hw);
        try snap.active.validateFor(self.hw);
        try snap.best_knobs.validateFor(self.hw);
        try snap.candidate.validateFor(self.hw);
        self.baseline = snap.baseline;
        self.active = snap.active;
        self.best_knobs = snap.best_knobs;
        self.candidate = snap.candidate;
        self.stage = snap.stage;
        self.trial_knob = snap.trial_knob;
        self.trial_dir = snap.trial_dir;
        self.a1_score = snap.a1_score;
        self.b1_score = snap.b1_score;
        self.b2_score = snap.b2_score;
        self.a1_tpot_ms = snap.a1_tpot_ms;
        self.a1_ttft_ms = snap.a1_ttft_ms;
        self.best_score = snap.best_score;
        self.step_index = snap.step_index;
        self.revision = snap.revision;
        self.cooldown = snap.cooldown;
        self.global_up_lockout_until = snap.global_up_lockout_until;
        self.lockout_until = snap.lockout_until;
        self.probes_started = snap.probes_started;
        self.commits = snap.commits;
        self.rollbacks = snap.rollbacks;
        self.emergency_backoffs = snap.emergency_backoffs;
    }

    pub fn exportPersisted(self: *const AutoServeController) prof.PersistedProfile {
        var p = prof.PersistedProfile{
            .hardware_digest = self.hw.hardwareDigest(),
            .revision = self.revision,
            .best_score = self.best_score,
            .knobs = self.best_knobs,
            .checksum = 0,
        };
        p.checksum = p.computeChecksum();
        return p;
    }

    // Applies persisted knobs only if hardware digest matches and revision is strictly newer.
    pub fn importPersisted(self: *AutoServeController, p: prof.PersistedProfile) Error!bool {
        try p.verifyIntegrity();
        if (p.hardware_digest != self.hw.hardwareDigest()) return error.ProfileKeyMismatch;
        try p.knobs.validateFor(self.hw);
        if (p.revision <= self.revision) return false;
        self.baseline = p.knobs;
        self.active = p.knobs;
        self.best_knobs = p.knobs;
        self.candidate = p.knobs;
        self.best_score = p.best_score;
        self.revision = p.revision;
        self.stage = .steady;
        self.cooldown = self.rails.cooldown_windows;
        return true;
    }
};
