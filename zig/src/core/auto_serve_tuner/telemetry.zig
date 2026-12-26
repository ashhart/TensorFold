//! The auto-serve tuner's telemetry window, SLO rails, decision types and serving score.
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
    /// Per-stream inter-token samples behind `p95_tpot_ms`; below `SloRails.min_tpot_samples` it is unknown.
    tpot_samples: u32 = 0,
    /// Decoding streams with no delivery for a stall interval: the window is not steady enough to promote.
    stalled_streams: u32 = 0,
    /// Failed requests and engine stalls the host counted in the window.
    error_count: u32 = 0,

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
    /// Inter-token samples a window needs before its p95 TPOT may move a knob: fewer prove nothing.
    min_tpot_samples: u16 = 8,

    pub fn validate(self: SloRails) Error!void {
        if (self.max_p95_ttft_ms == 0 or self.max_p95_tpot_ms == 0) return error.InvalidRails;
        if (self.max_vram_pressure_bps < 5000 or self.max_vram_pressure_bps > 9800) {
            return error.InvalidRails;
        }
        if (self.min_gain_bps < 50 or self.min_gain_bps > 5000) return error.InvalidRails;
        if (self.max_regress_bps == 0 or self.max_regress_bps > 5000) return error.InvalidRails;
        if (self.knob_lockout_windows == 0 or self.min_tpot_samples == 0) return error.InvalidRails;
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

/// Enough inter-token samples to trust `p95_tpot_ms`, as a breach or as headroom.
pub fn latencyKnown(w: TelemetryWindow, rails: SloRails) bool {
    return w.tpot_samples >= rails.min_tpot_samples;
}

/// A window may start or confirm a trial only with known latency, no stalled stream and no counted error.
pub fn promotable(w: TelemetryWindow, rails: SloRails) bool {
    return latencyKnown(w, rails) and w.stalled_streams == 0 and w.error_count == 0;
}
