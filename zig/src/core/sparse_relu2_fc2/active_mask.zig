//! Exact Clamped-ReLU2 activation and fail-closed sparse active-index extraction.
const std = @import("std");

pub const Error = error{
    InvalidCap,
    NonFiniteActivation,
    OutputTooSmall,
    DimensionOverflow,
};

pub const ActiveMaskSummary = struct {
    total_dim: u32,
    active_count: u32,
    sparsity_bps: u32,
    has_nonfinite: bool,
};

fn computeSparsityBps(total_dim: u32, active_count: u32) u32 {
    if (total_dim == 0) return 0;
    const zero_count: u64 = total_dim - active_count;
    return @intCast((zero_count * 10000) / total_dim);
}

/// Evaluates `min(max(x, 0), cap)^2` in IEEE-754 f32 with fail-closed non-finite rejection.
pub fn clampedRelu2(x: f32, cap: f32) Error!f32 {
    if (!std.math.isFinite(cap) or cap < 0.0) return error.InvalidCap;
    if (!std.math.isFinite(x)) return error.NonFiniteActivation;
    if (x <= 0.0) return 0.0;
    const clamped = @min(x, cap);
    const sq = clamped * clamped;
    if (!std.math.isFinite(sq)) return error.NonFiniteActivation;
    return sq;
}

/// Applies `clampedRelu2` element-wise with strong exception safety (`out` untouched on error).
pub fn applyClampedRelu2(input: []const f32, cap: f32, out: []f32) Error!void {
    if (!std.math.isFinite(cap) or cap < 0.0) return error.InvalidCap;
    if (out.len < input.len) return error.OutputTooSmall;
    for (input) |v| {
        _ = try clampedRelu2(v, cap);
    }
    for (input, 0..) |v, i| {
        out[i] = try clampedRelu2(v, cap);
    }
}

/// Scans sparsity telemetry without throwing on non-finite elements (flags `has_nonfinite`).
pub fn scanActiveStats(activations: []const f32) Error!ActiveMaskSummary {
    if (activations.len > std.math.maxInt(u32)) return error.DimensionOverflow;
    const total: u32 = @intCast(activations.len);
    var active: u32 = 0;
    var nonfinite = false;
    for (activations) |v| {
        if (!std.math.isFinite(v)) {
            nonfinite = true;
            active += 1;
        } else if (v != 0.0) {
            active += 1;
        }
    }
    return .{
        .total_dim = total,
        .active_count = active,
        .sparsity_bps = computeSparsityBps(total, active),
        .has_nonfinite = nonfinite,
    };
}

/// Extracts ascending indices (and optional values) of non-zero activations; rejects NaN/Inf.
pub fn extractActiveIndices(
    activations: []const f32,
    out_indices: []u32,
    out_values: ?[]f32,
) Error!ActiveMaskSummary {
    if (activations.len > std.math.maxInt(u32)) return error.DimensionOverflow;
    const total: u32 = @intCast(activations.len);
    var active: u32 = 0;
    for (activations) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteActivation;
        if (v != 0.0) active += 1;
    }
    if (out_indices.len < active) return error.OutputTooSmall;
    if (out_values) |vals| {
        if (vals.len < active) return error.OutputTooSmall;
    }
    var pos: usize = 0;
    for (activations, 0..) |v, k| {
        if (v != 0.0) {
            out_indices[pos] = @intCast(k);
            if (out_values) |vals| vals[pos] = v;
            pos += 1;
        }
    }
    return .{
        .total_dim = total,
        .active_count = active,
        .sparsity_bps = computeSparsityBps(total, active),
        .has_nonfinite = false,
    };
}

/// Fuses `clampedRelu2` and compact active-index/value extraction with atomic error handling.
pub fn extractClampedRelu2Active(
    pre_activations: []const f32,
    cap: f32,
    out_indices: []u32,
    out_values: []f32,
) Error!ActiveMaskSummary {
    if (!std.math.isFinite(cap) or cap < 0.0) return error.InvalidCap;
    if (pre_activations.len > std.math.maxInt(u32)) return error.DimensionOverflow;
    const total: u32 = @intCast(pre_activations.len);
    var active: u32 = 0;
    for (pre_activations) |x| {
        const y = try clampedRelu2(x, cap);
        if (y != 0.0) active += 1;
    }
    if (out_indices.len < active or out_values.len < active) return error.OutputTooSmall;
    var pos: usize = 0;
    for (pre_activations, 0..) |x, k| {
        const y = try clampedRelu2(x, cap);
        if (y != 0.0) {
            out_indices[pos] = @intCast(k);
            out_values[pos] = y;
            pos += 1;
        }
    }
    return .{
        .total_dim = total,
        .active_count = active,
        .sparsity_bps = computeSparsityBps(total, active),
        .has_nonfinite = false,
    };
}
