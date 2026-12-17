const std = @import("std");

pub const ComputeError = error{ InvalidCompute, MissingComputeInput, Overflow };
pub const Regime = enum { memory_bound, compute_bound, balanced };

pub const Ratio = struct {
    numerator: u64,
    denominator: u64,

    pub fn fp64(self: Ratio) f64 {
        return @as(f64, @floatFromInt(self.numerator)) / @as(f64, @floatFromInt(self.denominator));
    }
};

pub const ComputeMetrics = struct {
    peak_flops_per_sec: u64,
    flops_per_token: u64,
    compute_tok_s_milli: u64,
    arithmetic_intensity: Ratio,
    ridge_point: Ratio,
    regime: Regime,

    pub fn peakTflops(self: ComputeMetrics) f64 {
        return @as(f64, @floatFromInt(self.peak_flops_per_sec)) / 1e12;
    }

    pub fn ceilingFp64(self: ComputeMetrics) f64 {
        return @as(f64, @floatFromInt(self.peak_flops_per_sec)) /
            @as(f64, @floatFromInt(self.flops_per_token));
    }
};

/// Converts a finite positive FP64 value only when its scaled value is an integral u64.
pub fn exactCount(value: f64, scale: f64) ComputeError!u64 {
    if (!std.math.isFinite(value) or value <= 0 or !std.math.isFinite(scale) or scale <= 0) return error.InvalidCompute;
    const scaled = value * scale;
    if (!std.math.isFinite(scaled) or scaled >= 18446744073709551616.0) return error.Overflow;
    if (scaled < 1 or @trunc(scaled) != scaled) return error.InvalidCompute;
    return @intFromFloat(scaled);
}

pub fn tflopsToFlops(peak_tflops: f64) ComputeError!u64 {
    return exactCount(peak_tflops, 1e12);
}

pub fn calculate(peak: u64, flops: u64, bytes: u64, bandwidth: u64) ComputeError!ComputeMetrics {
    if (peak == 0 or flops == 0 or bytes == 0 or bandwidth == 0) return error.InvalidCompute;
    const memory_work = @as(u128, flops) * bandwidth;
    const compute_work = @as(u128, peak) * bytes;
    const rate = (@as(u128, peak) * 1000 + flops / 2) / flops;
    return .{
        .peak_flops_per_sec = peak,
        .flops_per_token = flops,
        .compute_tok_s_milli = std.math.cast(u64, rate) orelse return error.Overflow,
        .arithmetic_intensity = .{ .numerator = flops, .denominator = bytes },
        .ridge_point = .{ .numerator = peak, .denominator = bandwidth },
        .regime = if (memory_work < compute_work) .memory_bound else if (memory_work > compute_work)
            .compute_bound
        else
            .balanced,
    };
}
