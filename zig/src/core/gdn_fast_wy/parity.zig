const std = @import("std");
const plan = @import("plan.zig");

pub const Error = plan.Error;

pub const ParityStats = struct {
    count: usize,
    max_abs_err: f64,
    max_rel_err: f64,
    max_ulp: u32,
    mean_abs_err: f64,
    worst_index: usize,
    non_finite_count: usize,
};

pub const ParityTolerance = struct {
    max_abs_err: f64,
    max_rel_err: f64,
    max_ulp: u32,
};

fn orderedF32(x: f32) u32 {
    if (x == 0.0) return 0x80000000;
    const bits: u32 = @bitCast(x);
    return if ((bits & 0x80000000) != 0) 0x80000000 -% (bits & 0x7fffffff) else bits ^ 0x80000000;
}

// Ordered IEEE-754 ULP distance between two finite f32 values (+0.0 and -0.0 have distance 0).
pub fn orderedUlpDiffF32(a: f32, b: f32) u32 {
    if (!std.math.isFinite(a) or !std.math.isFinite(b)) return std.math.maxInt(u32);
    const oa = orderedF32(a);
    const ob = orderedF32(b);
    return if (oa >= ob) oa - ob else ob - oa;
}

pub fn compareF32(actual: []const f32, expected: []const f32) Error!ParityStats {
    if (actual.len != expected.len) return error.LengthMismatch;
    var max_abs: f64 = 0.0;
    var max_rel: f64 = 0.0;
    var max_ulp: u32 = 0;
    var sum_abs: f64 = 0.0;
    var worst_idx: usize = 0;
    var bad_nf: usize = 0;
    for (actual, expected, 0..) |a, b, idx| {
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
            bad_nf += 1;
            max_ulp = std.math.maxInt(u32);
            worst_idx = idx;
            continue;
        }
        const diff: f64 = @abs(@as(f64, a) - @as(f64, b));
        const denom: f64 = @max(@abs(@as(f64, b)), 1e-12);
        const rel: f64 = diff / denom;
        const ulp: u32 = orderedUlpDiffF32(a, b);
        sum_abs += diff;
        if (diff > max_abs) {
            max_abs = diff;
            worst_idx = idx;
        }
        if (rel > max_rel) max_rel = rel;
        if (ulp > max_ulp) max_ulp = ulp;
    }
    const mean_abs = if (actual.len > 0) sum_abs / @as(f64, @floatFromInt(actual.len)) else 0.0;
    return .{
        .count = actual.len,
        .max_abs_err = max_abs,
        .max_rel_err = max_rel,
        .max_ulp = max_ulp,
        .mean_abs_err = mean_abs,
        .worst_index = worst_idx,
        .non_finite_count = bad_nf,
    };
}

pub fn compareF32AgainstF64(actual: []const f32, expected: []const f64) Error!ParityStats {
    if (actual.len != expected.len) return error.LengthMismatch;
    var max_abs: f64 = 0.0;
    var max_rel: f64 = 0.0;
    var max_ulp: u32 = 0;
    var sum_abs: f64 = 0.0;
    var worst_idx: usize = 0;
    var bad_nf: usize = 0;
    for (actual, expected, 0..) |a, b, idx| {
        if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
            bad_nf += 1;
            max_ulp = std.math.maxInt(u32);
            worst_idx = idx;
            continue;
        }
        const diff: f64 = @abs(@as(f64, a) - b);
        const denom: f64 = @max(@abs(b), 1e-12);
        const rel: f64 = diff / denom;
        const b32: f32 = @floatCast(b);
        const ulp: u32 = orderedUlpDiffF32(a, b32);
        sum_abs += diff;
        if (diff > max_abs) {
            max_abs = diff;
            worst_idx = idx;
        }
        if (rel > max_rel) max_rel = rel;
        if (ulp > max_ulp) max_ulp = ulp;
    }
    const mean_abs = if (actual.len > 0) sum_abs / @as(f64, @floatFromInt(actual.len)) else 0.0;
    return .{
        .count = actual.len,
        .max_abs_err = max_abs,
        .max_rel_err = max_rel,
        .max_ulp = max_ulp,
        .mean_abs_err = mean_abs,
        .worst_index = worst_idx,
        .non_finite_count = bad_nf,
    };
}

pub fn compareOutputs(actual: []const f32, expected: []const f32) Error!ParityStats {
    return compareF32(actual, expected);
}

pub fn compareStates(actual: []const f32, expected: []const f32) Error!ParityStats {
    return compareF32(actual, expected);
}

pub fn withinTolerance(stats: ParityStats, tol: ParityTolerance) bool {
    return stats.non_finite_count == 0 and
        stats.max_abs_err <= tol.max_abs_err and
        stats.max_rel_err <= tol.max_rel_err and
        stats.max_ulp <= tol.max_ulp;
}
