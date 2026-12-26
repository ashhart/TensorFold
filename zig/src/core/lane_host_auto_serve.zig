//! Opt-in shadow/canary live integration of auto_serve_tuner into LaneHost (default: off).
const std = @import("std");
const builtin = @import("builtin");
const api = @import("engine_api.zig");
const fill = @import("lane_host_fill.zig");
const host = @import("lane_host.zig");
const tuner = @import("auto_serve_tuner/root.zig");
const governor = @import("lane_host_governor.zig");

const LaneHost = host.LaneHost;

pub const State = struct {
    mode: api.AutoServeMode = .off,
    controller: ?tuner.AutoServeController = null,
    gov: governor.State = .{},
    baseline_tokens: u32 = fill.Share.default_tokens,
    sample_interval_ns: i96 = 2 * std.time.ns_per_s,
    last_sample_ns: i96 = 0,
    last_decision: ?tuner.StepDecision = null,
    observations: u64 = 0,
    applied_changes: u64 = 0,
    rollbacks_applied: u64 = 0,
    cap_at_ns: ?i96 = null,

    /// Initialize controller in shadow or canary mode using explicit hardware profile and SLO rails.
    pub fn enable(self: *State, mode: api.AutoServeMode, hw: tuner.HardwareProfile, rails: tuner.SloRails, baseline_tokens: u32) !void {
        if (mode == .off) {
            self.mode = .off;
            self.controller = null;
            try self.gov.enable(.off, baseline_tokens, 0, 0);
            return;
        }
        const clamped = clampChunk(baseline_tokens);
        // A1 observes the live setting. A2 can only repeat it inside the tuner's supported range.
        if (mode == .canary and (clamped != baseline_tokens or !tuner.ServeKnobs.isValidChunk(clamped))) {
            return error.UnsupportedCanaryPrefillChunk;
        }
        var ctrl = try tuner.AutoServeController.init(hw, rails);
        ctrl.baseline.prefill_chunk_tokens = clamped;
        ctrl.prefill_only = mode == .canary;
        if (ctrl.prefill_only) ctrl.baseline.prefill_interleave_budget = @min(ctrl.baseline.prefill_interleave_budget, clamped);
        ctrl.active = ctrl.baseline;
        ctrl.best_knobs = ctrl.baseline;
        ctrl.candidate = ctrl.baseline;
        self.mode = mode;
        self.controller = ctrl;
        self.baseline_tokens = clamped;
        try self.gov.enable(mode, clamped, 0, if (hw.supports_speculative) 8 else 0);
        self.last_sample_ns = 0;
        self.last_decision = null;
        self.observations = 0;
        self.applied_changes = 0;
        self.rollbacks_applied = 0;
        self.cap_at_ns = null;
    }

    /// Feed one window: shadow logs proposals only; canary enforces single-owner control over `h.share.tokens`.
    pub fn observe(self: *State, h: *LaneHost, w: tuner.TelemetryWindow) !?tuner.StepDecision {
        return self.observeWithHealth(h, w, 0, true);
    }

    /// Feed one window with explicit error count and exactness health for the closed-loop governor.
    pub fn observeWithHealth(
        self: *State,
        h: *LaneHost,
        w: tuner.TelemetryWindow,
        error_count: u32,
        exact_ok: bool,
    ) !?tuner.StepDecision {
        if (self.mode == .off) return null;
        const ctrl = if (self.controller) |*controller| controller else return null;
        const decision = try ctrl.ingest(w);
        self.last_decision = decision;
        self.observations += 1;
        if (self.mode == .shadow) return decision;

        const gov_owns_prefill = self.gov.ownsPrefillKnob(.mixed);
        if (!gov_owns_prefill) {
            const target = clampChunk(decision.active_knobs.prefill_chunk_tokens);
            switch (decision.action) {
                // The B2 decision ends the probe and serves the baseline for the A2 observation.
                .probe_started, .trial_in_progress, .committed => {
                    if (decision.probed_knob == null or decision.probed_knob.? == .prefill_chunk) {
                        if (h.share.tokens != target) {
                            h.share.tokens = target;
                            self.applied_changes += 1;
                        }
                    }
                },
                .rolled_back, .slo_shrink, .emergency_backoff => {
                    const safe = if (decision.action == .emergency_backoff) @min(target, self.baseline_tokens) else target;
                    if (h.share.tokens != safe) {
                        h.share.tokens = safe;
                        self.rollbacks_applied += 1;
                    }
                },
                .steady => {},
            }
            if (decision.action != .steady) {
                std.log.info("auto-serve canary: {s} ({s}), cap {d}, cap observed {}", .{
                    @tagName(decision.action), @tagName(decision.stage), h.share.tokens, w.prefill_cap_used,
                });
            }
        }
        const effective_errors = error_count + @as(u32, if (decision.action == .emergency_backoff) 1 else 0);
        const rep = self.gov.stepCanary(h, .mixed, .{
            .p95_latency_ms = w.p95_ttft_ms + w.p95_tpot_ms,
            .error_count = effective_errors,
            .exact_ok = exact_ok,
            .vram_pressure_bps = w.vram_pressure_bps,
        });
        if (rep.action == .canary_rolled_back) self.rollbacks_applied += 1;
        return decision;
    }

    /// Sample live LaneHost telemetry once per interval on the engine thread; no-op when mode == .off.
    pub fn tick(self: *State, h: *LaneHost) void {
        if (self.mode == .off or self.controller == null) return;
        const now = std.Io.Clock.awake.now(h.io).toNanoseconds();
        if (self.last_sample_ns != 0 and now - self.last_sample_ns < self.sample_interval_ns) return;
        self.last_sample_ns = now;
        const w = sampleWindow(h, now);
        self.cap_at_ns = null;
        _ = self.observe(h, w) catch {};
    }

    pub fn noteCap(self: *State, io: std.Io, cap: u32, remaining: u64, advanced: u64) void {
        if (cap > 0 and remaining > cap and advanced == cap) self.cap_at_ns = std.Io.Clock.awake.now(io).toNanoseconds();
    }

    pub fn capUsedAt(self: State, now: i96, window_ns: i96) bool {
        const at = self.cap_at_ns orelse return false;
        return at >= now - window_ns and at <= now;
    }
};

fn clampChunk(tokens: u32) u32 {
    const lo = @max(fill.Share.min_tokens, tuner.profile.min_chunk_tokens);
    const hi = @min(fill.Share.max_tokens, tuner.profile.max_chunk_tokens);
    return std.math.clamp(tokens, lo, hi);
}

fn sampleWindow(h: *LaneHost, now: i96) tuner.TelemetryWindow {
    const window_ns: i96 = 2 * std.time.ns_per_s;
    var dec_toks: u64 = 0;
    for (h.decoded.items) |m| if (m.at >= now - window_ns) {
        dec_toks += m.tokens;
    };
    const dec_tps: u32 = @intCast(@min(dec_toks / 2, std.math.maxInt(u32)));
    const prefill_tps: u32 = if (now - h.st.prefill_at <= window_ns and h.st.prefill_rate > 0)
        @intFromFloat(@min(h.st.prefill_rate, 1e9))
    else
        0;
    const active: u32 = @intCast(@max(1, h.admitted.items.len));
    const p95_tpot_ms: u32 = if (dec_tps > 0) @max(1, 1000 / dec_tps) else 25;
    const p95_ttft_ms: u32 = if (prefill_tps > 0) @max(10, (h.share.tokens * 1000) / prefill_tps) else 100;
    var vram_used: u64 = 0;
    var pressure_bps: u16 = 0;
    if (h.memory) |src| if (src.read(src.ctx, false)) |mem| {
        vram_used = mem.active;
        if (mem.limit) |lim| if (lim > 0) {
            const pct = (@as(u128, mem.active) * 10000) / @as(u128, lim);
            pressure_bps = @intCast(@min(pct, 10000));
        };
    };
    return .{
        .decode_tok_per_s = dec_tps,
        .prefill_tok_per_s = prefill_tps,
        .p95_ttft_ms = p95_ttft_ms,
        .p95_tpot_ms = p95_tpot_ms,
        .queue_wait_ms = @intCast(@min(h.queued.items.len * 20, 5000)),
        .vram_used_bytes = vram_used,
        .vram_pressure_bps = pressure_bps,
        .active_streams = active,
        .mixed_traffic = h.filling.items.len > 0 and h.core.activeCount() > 0,
        .prefill_cap_used = h.auto_serve.capUsedAt(now, window_ns),
    };
}

fn defaultProfile(h: *const LaneHost) tuner.HardwareProfile {
    const gib: u64 = 1024 * 1024 * 1024;
    const backend: tuner.BackendKind = if (builtin.os.tag == .macos) .metal else .cuda;
    var free_bytes: u64 = 16 * gib;
    var weights_bytes: u64 = 4 * gib;
    if (h.memory) |src| if (src.read(src.ctx, false)) |mem| {
        if (mem.limit) |lim| if (lim >= 4 * gib) {
            free_bytes = lim;
        };
        if (mem.active > 0 and mem.active + 2 * gib < free_bytes) weights_bytes = mem.active;
    };
    const max_ctx: u32 = @max(2048, if (h.info_.context_window > 0) h.info_.context_window else 16384);
    return .{
        .backend = backend,
        .free_memory_bytes = free_bytes,
        .bandwidth_gbps = if (backend == .metal) 400 else 800,
        .compute_tflops = if (backend == .metal) 30 else 100,
        .model_weight_bytes = weights_bytes,
        .kv_bytes_per_token = 65536,
        .vram_headroom_bytes = @min(2 * gib, free_bytes / 8),
        .min_context_tokens = 2048,
        .max_model_context = max_ctx,
        .supports_speculative = h.core.cfg.family_width > 1,
        .unified_memory = (backend == .metal),
    };
}

/// Engine.configure_auto_serve for LaneHost: called after open when auto-serve tuning is enabled.
pub fn configure(ctx: *anyopaque, mode: api.AutoServeMode) !void {
    const h: *LaneHost = @ptrCast(@alignCast(ctx));
    if (mode == .canary and (h.share.policy != .fcfs or h.rounds != null or !h.core.fills() or
        !h.core.backend.chunk_invariant or !h.core.backend.vtable.reports_fill))
    {
        std.log.warn("auto-serve canary needs TENSORFOLD_PREFILL_POLICY=fcfs and a chunk-invariant backend with fill progress", .{});
        return error.UnsupportedCanaryPrefillPath;
    }
    const hw = defaultProfile(h);
    try h.auto_serve.enable(mode, hw, .{}, h.share.tokens);
    const cap: u32 = if (h.core.cfg.family_width > 1) h.core.cfg.family_width - 1 else 0;
    try h.auto_serve.gov.enable(mode, h.share.tokens, h.core.rule.most_drafts, cap);
}
