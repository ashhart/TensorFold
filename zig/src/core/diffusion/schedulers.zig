//! Schedule arithmetic shared by the diffusion samplers: Diffusers' linspace grid, sigma shifts and terminal stretch.
const std = @import("std");

pub const TimeShiftType = enum { exponential, linear };

/// What a schedule builder refuses: values Diffusers would turn into NaN or Infinity.
pub const ScheduleError = error{
    InvalidStepCount,
    InvalidShift,
    InvalidShiftTerminal,
    MissingMu,
    NonFiniteMu,
    EmptySigmas,
    NonFiniteSigma,
};

/// numpy.linspace(start, stop, out.len) in float64: i * step + start, with the last value set to stop exactly.
pub fn linspaceF64(out: []f64, start: f64, stop: f64) void {
    if (out.len == 0) return;
    if (out.len == 1) {
        out[0] = start;
        return;
    }
    const div: f64 = @floatFromInt(out.len - 1);
    const step = (stop - start) / div;
    for (out, 0..) |*v, i| v.* = @as(f64, @floatFromInt(i)) * step + start;
    out[out.len - 1] = stop;
}

/// Diffusers' static flow shift: shift * sigma / (1 + (shift - 1) * sigma).
pub fn staticShiftF64(sigma: f64, shift: f64) f64 {
    return shift * sigma / (1.0 + (shift - 1.0) * sigma);
}

/// The same shift on an FP32 schedule, as Diffusers applies it to custom FP32 sigmas.
pub fn staticShiftF32(sigma: f32, shift: f32) f32 {
    return shift * sigma / (1.0 + (shift - 1.0) * sigma);
}

/// Diffusers' exponential time shift at sigma = 1: exp(mu) / (exp(mu) + (1 / t - 1)); 0 at t = 0.
pub fn timeShiftExponential(mu: f64, t: f64) f64 {
    if (t == 0) return 0;
    const e = @exp(mu);
    return e / (e + (1.0 / t - 1.0));
}

/// Diffusers' linear time shift at sigma = 1: mu / (mu + (1 / t - 1)); 0 at t = 0.
pub fn timeShiftLinear(mu: f64, t: f64) f64 {
    if (t == 0) return 0;
    return mu / (mu + (1.0 / t - 1.0));
}

/// Diffusers' stretch_shift_to_terminal in float64: the last sigma lands exactly on `terminal`.
pub fn stretchToTerminalF64(values: []f64, terminal: f64) ScheduleError!void {
    if (values.len == 0) return error.InvalidShiftTerminal;
    const scale = (1.0 - values[values.len - 1]) / (1.0 - terminal);
    if (scale == 0 or !std.math.isFinite(scale)) return error.InvalidShiftTerminal;
    for (values) |*v| v.* = 1.0 - ((1.0 - v.*) / scale);
}

/// The same stretch on an FP32 schedule, as Diffusers applies it to custom FP32 sigmas.
pub fn stretchToTerminalF32(values: []f32, terminal: f32) ScheduleError!void {
    if (values.len == 0) return error.InvalidShiftTerminal;
    const scale = (1.0 - values[values.len - 1]) / (1.0 - terminal);
    if (scale == 0 or !std.math.isFinite(scale)) return error.InvalidShiftTerminal;
    for (values) |*v| v.* = 1.0 - ((1.0 - v.*) / scale);
}

/// The resolution-dependent mu Flux, Wan and MOSS-Image pipelines pass to a dynamic shift.
pub fn calculateShift(image_seq_len: f64, base_seq_len: f64, max_seq_len: f64, base_shift: f64, max_shift: f64) f64 {
    const m = (max_shift - base_shift) / (max_seq_len - base_seq_len);
    const b = base_shift - m * base_seq_len;
    return image_seq_len * m + b;
}

/// Whether every value is finite: NaN and both infinities are refused.
pub fn allFinite(values: []const f32) bool {
    for (values) |v| if (!std.math.isFinite(v)) return false;
    return true;
}

/// The same check on the float64 schedule being built.
pub fn allFiniteF64(values: []const f64) bool {
    for (values) |v| if (!std.math.isFinite(v)) return false;
    return true;
}

/// A configured shift must be finite and positive; a terminal must lie strictly inside (0, 1).
pub fn checkShift(shift: f64) ScheduleError!void {
    if (!std.math.isFinite(shift) or !(shift > 0)) return error.InvalidShift;
}

pub fn checkShiftTerminal(terminal: ?f64) ScheduleError!void {
    const value = terminal orelse return;
    if (!std.math.isFinite(value) or !(value > 0) or !(value < 1)) return error.InvalidShiftTerminal;
}

test "the grid matches numpy.linspace: the start, the exact stop and the stepped middle" {
    var values: [5]f64 = undefined;
    linspaceF64(&values, 1000.0, 1.0000000474974513);
    try std.testing.expectEqual(@as(f64, 1000), values[0]);
    try std.testing.expectEqual(@as(f64, 1.0000000474974513), values[4]);
    try std.testing.expectApproxEqRel(@as(f64, 500.5), values[2], 1e-9);
    var one: [1]f64 = undefined;
    linspaceF64(&one, 3.5, 9.0);
    try std.testing.expectEqual(@as(f64, 3.5), one[0]);
}

test "calculateShift interpolates the pipeline's mu and the time shifts pin both ends" {
    const mu = calculateShift(4096, 256, 4096, 0.5, 1.15);
    try std.testing.expectApproxEqAbs(@as(f64, 1.15), mu, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), calculateShift(256, 256, 4096, 0.5, 1.15), 1e-12);
    try std.testing.expectEqual(@as(f64, 0), timeShiftExponential(0.8, 0));
    try std.testing.expectApproxEqAbs(@as(f64, 1), timeShiftExponential(0.8, 1), 1e-15);
    try std.testing.expectEqual(@as(f64, 0), timeShiftLinear(0.8, 0));
    try std.testing.expectApproxEqAbs(@as(f64, 1), timeShiftLinear(0.8, 1), 1e-15);
}

test "a shift refuses zero, negatives and non-finite values; a terminal refuses zero, one and above" {
    try std.testing.expectError(error.InvalidShift, checkShift(0));
    try std.testing.expectError(error.InvalidShift, checkShift(-2));
    try std.testing.expectError(error.InvalidShift, checkShift(std.math.inf(f64)));
    try checkShift(3.0);
    try checkShiftTerminal(null);
    try checkShiftTerminal(0.1);
    try std.testing.expectError(error.InvalidShiftTerminal, checkShiftTerminal(0.0));
    try std.testing.expectError(error.InvalidShiftTerminal, checkShiftTerminal(1.0));
    try std.testing.expectError(error.InvalidShiftTerminal, checkShiftTerminal(-0.1));
    try std.testing.expectError(error.InvalidShiftTerminal, checkShiftTerminal(std.math.nan(f64)));
}
