const landing = @import("landing.zig");

pub const Error = error{
    InvalidSamplingConfig,
};

pub const max_temperature_milli: u32 = 5000;

// Pure-integer sampling tuple (temperature in milli-units, top-p in basis points).
pub const SamplingParams = struct {
    temperature_milli: u32 = 1000,
    top_p_bps: u16 = 10000,
    top_k: u32 = 0,

    pub fn validate(self: SamplingParams) Error!void {
        if (self.temperature_milli > max_temperature_milli) return error.InvalidSamplingConfig;
        if (self.top_p_bps == 0 or self.top_p_bps > 10000) return error.InvalidSamplingConfig;
    }

    pub fn temperatureF32(self: SamplingParams) f32 {
        return @as(f32, @floatFromInt(self.temperature_milli)) / 1000.0;
    }
};

pub const AnswerScheduleConfig = struct {
    enabled: bool = false,
    answer_temperature_milli: ?u32 = null,
    answer_top_p_bps: ?u16 = null,

    pub fn validate(self: AnswerScheduleConfig) Error!void {
        if (self.answer_temperature_milli) |t| {
            if (t > max_temperature_milli) return error.InvalidSamplingConfig;
        }
        if (self.answer_top_p_bps) |p| {
            if (p == 0 or p > 10000) return error.InvalidSamplingConfig;
        }
    }
};

pub const ResolvedSampling = struct {
    params: SamplingParams,
    override_applied: bool,
};

// Returns base sampling unchanged during thinking, static modes, or when opt-in is disabled.
pub fn resolveSampling(
    phase: landing.Phase,
    active_auto: bool,
    base: SamplingParams,
    cfg: AnswerScheduleConfig,
) Error!ResolvedSampling {
    try base.validate();
    try cfg.validate();
    if (!cfg.enabled or !active_auto or !phase.isClosed()) {
        return .{ .params = base, .override_applied = false };
    }
    var next = base;
    var changed = false;
    if (cfg.answer_temperature_milli) |t| {
        if (next.temperature_milli != t) {
            next.temperature_milli = t;
            changed = true;
        }
    }
    if (cfg.answer_top_p_bps) |p| {
        if (next.top_p_bps != p) {
            next.top_p_bps = p;
            changed = true;
        }
    }
    return .{ .params = next, .override_applied = changed };
}
