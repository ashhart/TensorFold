//! Deterministic 4-stage memory pressure state machine with configurable hysteresis and dwell damping.
const std = @import("std");

pub const bps_scale: u16 = 10_000;

/// Ordered memory pressure stages from healthy operation to pre-OOM critical protection.
pub const PressureStage = enum(u8) {
    normal = 0,
    warn = 1,
    shed = 2,
    critical = 3,

    pub fn name(self: PressureStage) []const u8 {
        return switch (self) {
            .normal => "normal",
            .warn => "warn",
            .shed => "shed",
            .critical => "critical",
        };
    }

    pub fn severity(self: PressureStage) u8 {
        return @backingInt(self);
    }

    pub fn isAtLeast(self: PressureStage, other: PressureStage) bool {
        return @backingInt(self) >= @backingInt(other);
    }
};

/// Exact measured byte telemetry driving every pressure transition and admission projection.
pub const MemoryTelemetry = struct {
    total_budget_bytes: u64 = 0,
    active_kv_bytes: u64 = 0,
    prefix_cache_bytes: u64 = 0,
    inflight_prefill_bytes: u64 = 0,
    other_reserved_bytes: u64 = 0,

    pub fn usedBytes(self: MemoryTelemetry) u64 {
        var total = self.active_kv_bytes;
        total = total +| self.prefix_cache_bytes;
        total = total +| self.inflight_prefill_bytes;
        total = total +| self.other_reserved_bytes;
        return total;
    }

    pub fn freeBytes(self: MemoryTelemetry) u64 {
        const used = self.usedBytes();
        return if (used >= self.total_budget_bytes) 0 else self.total_budget_bytes - used;
    }

    pub fn pressureBps(self: MemoryTelemetry) u16 {
        return ratioBps(self.usedBytes(), self.total_budget_bytes);
    }

    pub fn projectedPressureBps(self: MemoryTelemetry, additional_bytes: u64) u16 {
        return ratioBps(self.usedBytes() +| additional_bytes, self.total_budget_bytes);
    }

    pub fn withAdditionalBytes(self: MemoryTelemetry, additional_bytes: u64) MemoryTelemetry {
        var copy = self;
        copy.inflight_prefill_bytes = copy.inflight_prefill_bytes +| additional_bytes;
        return copy;
    }
};

/// Exact clamped basis points (0..10000) in u128 arithmetic; a zero budget has no room and reads as full.
pub fn ratioBps(used_bytes: u64, total_budget_bytes: u64) u16 {
    if (used_bytes >= total_budget_bytes) return bps_scale;
    const numer: u128 = @as(u128, used_bytes) * @as(u128, bps_scale);
    const denom: u128 = @as(u128, total_budget_bytes);
    const bps: u128 = numer / denom;
    return @intCast(@min(bps, @as(u128, bps_scale)));
}

pub const ConfigError = error{
    InvalidThresholdOrder,
    ThresholdOutOfRange,
    ZeroHysteresisGap,
    InvalidDwellTicks,
};

/// Hysteresis thresholds in basis points (100 bps = 1%); escalation is immediate, recovery is damped.
pub const HysteresisConfig = struct {
    warn_enter_bps: u16 = 7_500,
    warn_exit_bps: u16 = 7_000,
    shed_enter_bps: u16 = 8_500,
    shed_exit_bps: u16 = 8_000,
    critical_enter_bps: u16 = 9_200,
    critical_exit_bps: u16 = 8_700,
    oom_guard_bps: u16 = 9_600,
    min_dwell_ticks: u32 = 2,

    pub fn validate(self: HysteresisConfig) ConfigError!void {
        if (self.warn_enter_bps > bps_scale or self.shed_enter_bps > bps_scale or
            self.critical_enter_bps > bps_scale or self.oom_guard_bps > bps_scale)
        {
            return error.ThresholdOutOfRange;
        }
        if (self.warn_exit_bps == 0 or self.warn_enter_bps == 0) return error.InvalidThresholdOrder;
        if (self.warn_exit_bps >= self.warn_enter_bps) return error.ZeroHysteresisGap;
        if (self.shed_exit_bps >= self.shed_enter_bps) return error.ZeroHysteresisGap;
        if (self.critical_exit_bps >= self.critical_enter_bps) return error.ZeroHysteresisGap;
        if (self.warn_enter_bps >= self.shed_enter_bps or self.shed_enter_bps >= self.critical_enter_bps) {
            return error.InvalidThresholdOrder;
        }
        if (self.warn_exit_bps >= self.shed_exit_bps or self.shed_exit_bps >= self.critical_exit_bps) {
            return error.InvalidThresholdOrder;
        }
        if (self.oom_guard_bps < self.critical_enter_bps) return error.InvalidThresholdOrder;
        if (self.min_dwell_ticks == 0) return error.InvalidDwellTicks;
    }

    pub fn enterThreshold(self: HysteresisConfig, stage: PressureStage) u16 {
        return switch (stage) {
            .normal => 0,
            .warn => self.warn_enter_bps,
            .shed => self.shed_enter_bps,
            .critical => self.critical_enter_bps,
        };
    }

    pub fn exitThreshold(self: HysteresisConfig, stage: PressureStage) u16 {
        return switch (stage) {
            .normal => 0,
            .warn => self.warn_exit_bps,
            .shed => self.shed_exit_bps,
            .critical => self.critical_exit_bps,
        };
    }
};

/// Structured output returned on every telemetry sample evaluated by PressureMachine.
pub const SampleOutcome = struct {
    prev_stage: PressureStage,
    stage: PressureStage,
    pressure_bps: u16,
    used_bytes: u64,
    free_bytes: u64,
    transitioned: bool,
    sample_seq: u64,
};

/// Cumulative transition and residency statistics across the lifetime of a PressureMachine.
pub const StateStats = struct {
    samples: u64 = 0,
    escalations: u64 = 0,
    deescalations: u64 = 0,
    peak_pressure_bps: u16 = 0,
    peak_used_bytes: u64 = 0,
    stage_samples: [4]u64 = .{ 0, 0, 0, 0 },
};

/// Deterministic 4-stage pressure state machine with zero dynamic allocation.
pub const PressureMachine = struct {
    config: HysteresisConfig,
    stage: PressureStage = .normal,
    below_exit_streak: u32 = 0,
    sample_seq: u64 = 0,
    last_telemetry: MemoryTelemetry = .{},
    stats: StateStats = .{},

    pub fn init(config: HysteresisConfig) ConfigError!PressureMachine {
        try config.validate();
        return .{ .config = config };
    }

    pub fn currentStage(self: *const PressureMachine) PressureStage {
        return self.stage;
    }

    pub fn reset(self: *PressureMachine) void {
        self.stage = .normal;
        self.below_exit_streak = 0;
        self.sample_seq = 0;
        self.last_telemetry = .{};
        self.stats = .{};
    }

    /// Evaluates one telemetry measurement: escalates immediately on spikes, de-escalates only past exit + dwell.
    pub fn sample(self: *PressureMachine, telemetry: MemoryTelemetry) SampleOutcome {
        const prev = self.stage;
        const used = telemetry.usedBytes();
        const free = telemetry.freeBytes();
        const bps = telemetry.pressureBps();

        self.sample_seq += 1;
        self.last_telemetry = telemetry;
        self.stats.samples += 1;
        if (bps > self.stats.peak_pressure_bps) self.stats.peak_pressure_bps = bps;
        if (used > self.stats.peak_used_bytes) self.stats.peak_used_bytes = used;

        const spike_target = self.escalateTarget(bps);
        if (spike_target.severity() > self.stage.severity()) {
            self.stage = spike_target;
            self.below_exit_streak = 0;
            self.stats.escalations += 1;
        } else if (self.stage != .normal) {
            const exit_bps = self.config.exitThreshold(self.stage);
            if (bps <= exit_bps) {
                self.below_exit_streak +|= 1;
                if (self.below_exit_streak >= self.config.min_dwell_ticks) {
                    self.stage = self.stepDownTarget(bps);
                    self.below_exit_streak = 0;
                    self.stats.deescalations += 1;
                }
            } else {
                self.below_exit_streak = 0;
            }
        }

        self.stats.stage_samples[@backingInt(self.stage)] += 1;
        return .{
            .prev_stage = prev,
            .stage = self.stage,
            .pressure_bps = bps,
            .used_bytes = used,
            .free_bytes = free,
            .transitioned = prev != self.stage,
            .sample_seq = self.sample_seq,
        };
    }

    fn escalateTarget(self: *const PressureMachine, bps: u16) PressureStage {
        if (bps >= self.config.critical_enter_bps) return .critical;
        if (bps >= self.config.shed_enter_bps) return .shed;
        if (bps >= self.config.warn_enter_bps) return .warn;
        return .normal;
    }

    fn stepDownTarget(self: *const PressureMachine, bps: u16) PressureStage {
        var next: PressureStage = switch (self.stage) {
            .critical => .shed,
            .shed => .warn,
            .warn => .normal,
            .normal => .normal,
        };
        while (next != .normal and bps <= self.config.exitThreshold(next)) {
            next = switch (next) {
                .critical => .shed,
                .shed => .warn,
                .warn => .normal,
                .normal => .normal,
            };
        }
        return next;
    }
};
