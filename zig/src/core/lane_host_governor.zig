//! Closed-loop `core/autotune` (#10584) governor bridge for LaneHost: shadow -> single-knob canary -> rollback.
const std = @import("std");
const builtin = @import("builtin");
const api = @import("engine_api.zig");
const fill = @import("lane_host_fill.zig");
const host = @import("lane_host.zig");
const autotune = @import("autotune/root.zig");

const LaneHost = host.LaneHost;
const knobs = autotune.knobs;
const gov = autotune.governor;
const prof = autotune.profile;
const gate = autotune.verify_gate;

pub const KnobChoice = enum(u8) { prefill_chunk, draft_depth };

/// Whether a window's replies were checked: live serving has no token check yet, so it reports `unknown`.
pub const Evidence = enum(u8) { unknown, ok, failed };

/// One window's health for a canary; absent evidence stays `null`/`unknown` and never counts as healthy.
pub const CanaryMetrics = struct {
    p95_latency_ms: u32 = 0,
    error_count: ?u32 = null,
    exact: Evidence = .unknown,
    vram_pressure_bps: u16 = 0,

    /// Errors were counted and replies checked exact: the only window that may start or commit a canary.
    pub fn verified(m: CanaryMetrics) bool {
        return m.exact == .ok and m.error_count != null;
    }
};

pub const ActiveCanary = struct {
    id: knobs.CandidateId,
    knob: KnobChoice,
    applied_value: u32,
    baseline_latency_ms: u32,
    clean_windows: u8 = 0,
};

pub const StepAction = enum(u8) {
    inactive,
    shadow_logged,
    canary_started,
    canary_observing,
    canary_committed,
    canary_rolled_back,
    refused_unverified,
};

pub const StepReport = struct {
    action: StepAction = .inactive,
    knob: ?KnobChoice = null,
    proposed_value: u32 = 0,
    candidate_id: ?knobs.CandidateId = null,
};

/// Move-safe value-backed closed-loop governor state (zero interior pointers, zero heap leaks on teardown).
pub const State = struct {
    mode: api.AutoServeMode = .off,
    backend: autotune.fingerprint.Backend = if (builtin.os.tag == .macos) .metal else .cuda,
    baseline_prefill: u32 = fill.Share.default_tokens,
    baseline_drafts: u32 = 0,
    max_drafts_cap: u32 = 0,
    store_key: prof.StoreKey = .{ .hw = @splat('a'), .model = @splat('b'), .binary = @splat('c') },
    poisoned: bool = false,
    winners_buf: [32]prof.Winner = undefined,
    winners_len: usize = 0,
    blacklisted_buf: [64]gate.BlacklistMarker = undefined,
    blacklisted_len: usize = 0,
    canary: ?ActiveCanary = null,
    rejected_ids: [32]knobs.CandidateId = undefined,
    rejected_len: usize = 0,
    shadow_observations: u64 = 0,
    governor_promotions: u64 = 0,
    canary_starts: u64 = 0,
    canary_commits: u64 = 0,
    canary_rollbacks: u64 = 0,
    exactness_blacklists: u64 = 0,
    unverified_refusals: u64 = 0,
    last_shadow_prefill: u32 = 0,
    last_shadow_drafts: u32 = 0,

    pub fn enable(self: *State, mode: api.AutoServeMode, baseline_prefill: u32, baseline_drafts: u32, max_drafts_cap: u32) !void {
        self.mode = mode;
        self.baseline_prefill = clampPrefill(baseline_prefill);
        self.baseline_drafts = @min(baseline_drafts, max_drafts_cap);
        self.max_drafts_cap = max_drafts_cap;
        self.poisoned = false;
        self.winners_len = 0;
        self.blacklisted_len = 0;
        self.canary = null;
        self.rejected_len = 0;
        self.shadow_observations = 0;
        self.governor_promotions = 0;
        self.canary_starts = 0;
        self.canary_commits = 0;
        self.canary_rollbacks = 0;
        self.exactness_blacklists = 0;
        self.unverified_refusals = 0;
        self.last_shadow_prefill = self.baseline_prefill;
        self.last_shadow_drafts = self.baseline_drafts;
    }

    /// Runs one exactness-gated `core/autotune` governor pass against a TrialRunner using stack-local scratch.
    pub fn runGovernor(
        self: *State,
        runner: gov.TrialRunner,
        domain: knobs.TrafficDomain,
        candidates: []const knobs.CandidateConfig,
        policy: gov.Policy,
    ) !?gov.Outcome {
        if (self.mode == .off) return null;
        var scratch: [16384]u8 = undefined;
        var fba = std.heap.FixedBufferAllocator.init(&scratch);
        const a = fba.allocator();
        var p = prof.Profile.init(self.store_key);
        p.poisoned = self.poisoned;
        try gov.prepare(a, &p, 32);
        try p.winners.appendSlice(a, self.winners_buf[0..self.winners_len]);
        try p.blacklisted.appendSlice(a, self.blacklisted_buf[0..self.blacklisted_len]);

        const outcome = try gov.run(a, runner, &p, self.backend, domain, candidates, policy);
        self.poisoned = p.poisoned;
        const w_copy = @min(p.winners.items.len, self.winners_buf.len);
        @memcpy(self.winners_buf[0..w_copy], p.winners.items[0..w_copy]);
        self.winners_len = w_copy;
        const b_copy = @min(p.blacklisted.items.len, self.blacklisted_buf.len);
        @memcpy(self.blacklisted_buf[0..b_copy], p.blacklisted.items[0..b_copy]);
        self.blacklisted_len = b_copy;
        switch (outcome) {
            .completed => |sum| {
                self.exactness_blacklists += sum.blacklisted;
                if (sum.promoted != null) self.governor_promotions += 1;
            },
            .yielded => {},
        }
        return outcome;
    }

    fn winnerForDomain(self: *const State, domain: knobs.TrafficDomain) ?prof.Winner {
        if (self.poisoned) return null;
        for (self.winners_buf[0..self.winners_len]) |w| {
            const cfg = w.id.decode() catch continue;
            if (cfg.domain == domain and cfg.concurrency == 1) return w;
        }
        return null;
    }

    /// True when the governor has an active canary or an unrejected sealed winner that changes `prefill_chunk`.
    pub fn ownsPrefillKnob(self: *const State, domain: knobs.TrafficDomain) bool {
        if (self.mode != .canary) return false;
        if (self.canary) |c| if (c.knob == .prefill_chunk) return true;
        const win = self.winnerForDomain(domain) orelse return false;
        if (!win.sealed() or self.isRejected(win.id)) return false;
        const cfg = win.id.decode() catch return false;
        return clampPrefill(cfg.prefill_chunk.tokens()) != self.baseline_prefill;
    }

    fn isRejected(self: *const State, id: knobs.CandidateId) bool {
        if (self.poisoned) return true;
        for (self.blacklisted_buf[0..self.blacklisted_len]) |m| if (m.id.sameAssignment(id)) return true;
        for (self.rejected_ids[0..self.rejected_len]) |r| if (r.sameAssignment(id)) return true;
        return false;
    }

    fn recordRejected(self: *State, id: knobs.CandidateId, exact_failed: bool) void {
        if (exact_failed) {
            if (gate.markerFor(id, .token_mismatch)) |m| {
                if (self.blacklisted_len < self.blacklisted_buf.len) {
                    self.blacklisted_buf[self.blacklisted_len] = m;
                    self.blacklisted_len += 1;
                }
                self.exactness_blacklists += 1;
            }
        }
        if (self.rejected_len < self.rejected_ids.len) {
            self.rejected_ids[self.rejected_len] = id;
            self.rejected_len += 1;
        }
    }

    /// Applies at most one promoted knob at a time (prefill_chunk or draft_depth) in canary, or logs in shadow.
    pub fn stepCanary(
        self: *State,
        h: *LaneHost,
        domain: knobs.TrafficDomain,
        metrics: CanaryMetrics,
    ) StepReport {
        if (self.mode == .off) return .{ .action = .inactive };

        // 1. Monitor the active single-knob canary and roll back on latency, error, VRAM, or exactness faults.
        if (self.canary) |*c| {
            const latency_ceiling = c.baseline_latency_ms + @max(@as(u32, 15), (c.baseline_latency_ms * 15) / 100);
            const failed = metrics.exact == .failed;
            const regressed = failed or (metrics.error_count orelse 0) > 0 or metrics.vram_pressure_bps >= 9000 or
                (c.baseline_latency_ms > 0 and metrics.p95_latency_ms > latency_ceiling);
            // An unchecked window cannot confirm the canary: the baseline returns, the candidate is not blamed.
            if (regressed or !metrics.verified()) {
                h.share.tokens = self.baseline_prefill;
                if (self.max_drafts_cap > 0) h.core.rule.most_drafts = self.baseline_drafts;
                const bad_id = c.id;
                const bad_knob = c.knob;
                self.canary = null;
                if (regressed) self.recordRejected(bad_id, failed) else self.unverified_refusals += 1;
                self.canary_rollbacks += 1;
                return .{ .action = .canary_rolled_back, .knob = bad_knob, .proposed_value = self.baseline_prefill, .candidate_id = bad_id };
            }
            c.clean_windows += 1;
            if (c.clean_windows >= 2) {
                switch (c.knob) {
                    .prefill_chunk => self.baseline_prefill = c.applied_value,
                    .draft_depth => self.baseline_drafts = c.applied_value,
                }
                const done = c.*;
                self.canary = null;
                self.canary_commits += 1;
                return .{ .action = .canary_committed, .knob = done.knob, .proposed_value = done.applied_value, .candidate_id = done.id };
            }
            return .{ .action = .canary_observing, .knob = c.knob, .proposed_value = c.applied_value, .candidate_id = c.id };
        }

        // 2. Inspect verified winner for `domain`; shadow records proposal only without mutating live knobs.
        const win = self.winnerForDomain(domain) orelse return .{ .action = .inactive };
        if (!win.sealed() or self.isRejected(win.id)) return .{ .action = .inactive };
        const cfg = win.id.decode() catch return .{ .action = .inactive };
        const cand_prefill = clampPrefill(cfg.prefill_chunk.tokens());
        const cand_drafts: u32 = @min(@as(u32, cfg.draft_depth.value), self.max_drafts_cap);

        const prefill_diff = cand_prefill != self.baseline_prefill;
        const drafts_diff = self.max_drafts_cap > 0 and cand_drafts > 0 and cand_drafts != self.baseline_drafts;
        if (!prefill_diff and !drafts_diff) return .{ .action = .inactive };

        // Single-knob canary discipline: change one knob per window (prefill first, then draft depth).
        const knob: KnobChoice = if (prefill_diff) .prefill_chunk else .draft_depth;
        const next_val: u32 = if (knob == .prefill_chunk) cand_prefill else cand_drafts;

        if (self.mode == .shadow) {
            self.shadow_observations += 1;
            if (knob == .prefill_chunk) self.last_shadow_prefill = next_val else self.last_shadow_drafts = next_val;
            return .{ .action = .shadow_logged, .knob = knob, .proposed_value = next_val, .candidate_id = win.id };
        }

        if (!metrics.verified()) {
            self.unverified_refusals += 1;
            return .{ .action = .refused_unverified, .knob = knob, .proposed_value = next_val, .candidate_id = win.id };
        }
        switch (knob) {
            .prefill_chunk => h.share.tokens = next_val,
            .draft_depth => h.core.rule.most_drafts = next_val,
        }
        self.canary = .{
            .id = win.id,
            .knob = knob,
            .applied_value = next_val,
            .baseline_latency_ms = @max(@as(u32, 1), metrics.p95_latency_ms),
        };
        self.canary_starts += 1;
        return .{ .action = .canary_started, .knob = knob, .proposed_value = next_val, .candidate_id = win.id };
    }
};

fn clampPrefill(tokens: u32) u32 {
    return std.math.clamp(tokens, fill.Share.min_tokens, fill.Share.max_tokens);
}
