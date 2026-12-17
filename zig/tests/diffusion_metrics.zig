//! Checked numerical acceptance metrics for diffusion CUDA parity gates.
const std = @import("std");

pub const Error = error{
    EmptyTensor,
    LengthMismatch,
    NonFinite,
    ZeroNorm,
    GateFailed,
};

/// Verify every element in `xs` is finite (neither NaN nor +/-Inf).
pub fn requireAllFinite(xs: []align(1) const f32) Error!void {
    if (xs.len == 0) return error.EmptyTensor;
    for (xs) |v| {
        if (!std.math.isFinite(v)) return error.NonFinite;
    }
}

/// Checked FP64 cosine similarity rejecting empty, mismatched, non-finite, or zero-norm inputs.
pub fn checkedCosine(a: []align(1) const f32, b: []align(1) const f32) Error!f64 {
    if (a.len == 0 or b.len == 0) return error.EmptyTensor;
    if (a.len != b.len) return error.LengthMismatch;
    var dot: f64 = 0.0;
    var na: f64 = 0.0;
    var nb: f64 = 0.0;
    for (a, b) |av, bv| {
        if (!std.math.isFinite(av) or !std.math.isFinite(bv)) return error.NonFinite;
        const af: f64 = av;
        const bf: f64 = bv;
        dot += af * bf;
        na += af * af;
        nb += bf * bf;
    }
    if (!std.math.isFinite(dot) or !std.math.isFinite(na) or !std.math.isFinite(nb)) return error.NonFinite;
    if (na <= 0.0 or nb <= 0.0) return error.ZeroNorm;
    const score = dot / (@sqrt(na) * @sqrt(nb));
    if (!std.math.isFinite(score)) return error.NonFinite;
    return score;
}

/// Enforce `checkedCosine(a, b) >= threshold` using explicit finiteness checks (never passes on NaN).
pub fn requireCosine(a: []align(1) const f32, b: []align(1) const f32, threshold: f64) Error!f64 {
    const score = try checkedCosine(a, b);
    if (!std.math.isFinite(score) or score < threshold) return error.GateFailed;
    return score;
}

/// Checked RGB PSNR (u8 vs u8 with optional alpha stride) rejecting empty/mismatched/non-finite results.
pub fn checkedPsnrRgb(rgb: []const u8, ref_data: []const u8, ref_channels: usize, width: usize, height: usize) Error!f64 {
    const n_pix = width * height;
    if (n_pix == 0 or ref_channels < 3) return error.EmptyTensor;
    if (rgb.len != n_pix * 3 or ref_data.len != n_pix * ref_channels) return error.LengthMismatch;
    var sum_sq: f64 = 0.0;
    for (0..n_pix) |p| {
        for (0..3) |c| {
            const d: f64 = @as(f64, @floatFromInt(rgb[p * 3 + c])) - @as(f64, @floatFromInt(ref_data[p * ref_channels + c]));
            sum_sq += d * d;
        }
    }
    const mse = sum_sq / @as(f64, @floatFromInt(n_pix * 3));
    if (!std.math.isFinite(mse) or mse < 0.0) return error.NonFinite;
    if (mse == 0.0) return 99.0;
    const psnr = 10.0 * @log10((255.0 * 255.0) / mse);
    if (!std.math.isFinite(psnr)) return error.NonFinite;
    return psnr;
}

/// Enforce `checkedPsnrRgb(...) >= threshold`.
pub fn requirePsnrRgb(rgb: []const u8, ref_data: []const u8, ref_channels: usize, width: usize, height: usize, threshold: f64) Error!f64 {
    const psnr = try checkedPsnrRgb(rgb, ref_data, ref_channels, width, height);
    if (!std.math.isFinite(psnr) or psnr < threshold) return error.GateFailed;
    return psnr;
}

test "diffusion metrics: reject NaN, Inf, zero norm, empty, and below threshold" {
    const ok = [_]f32{ 1.0, 2.0, 3.0 };
    const nan = [_]f32{ 1.0, std.math.nan(f32), 3.0 };
    const inf = [_]f32{ 1.0, std.math.inf(f32), 3.0 };
    const ninf = [_]f32{ 1.0, -std.math.inf(f32), 3.0 };
    const zero = [_]f32{ 0.0, 0.0, 0.0 };
    const opp = [_]f32{ -1.0, -2.0, -3.0 };

    try std.testing.expectApproxEqAbs(@as(f64, 1.0), try requireCosine(&ok, &ok, 0.9995), 1e-12);
    try std.testing.expectError(error.NonFinite, requireCosine(&nan, &ok, 0.0));
    try std.testing.expectError(error.NonFinite, requireCosine(&inf, &ok, 0.0));
    try std.testing.expectError(error.NonFinite, requireCosine(&ninf, &ok, 0.0));
    try std.testing.expectError(error.ZeroNorm, requireCosine(&zero, &ok, 0.0));
    try std.testing.expectError(error.EmptyTensor, requireCosine(&.{}, &.{}, 0.0));
    try std.testing.expectError(error.LengthMismatch, requireCosine(&ok, ok[0..2], 0.0));
    try std.testing.expectError(error.GateFailed, requireCosine(&opp, &ok, 0.5));
    try std.testing.expectError(error.NonFinite, requireAllFinite(&nan));
    try std.testing.expectError(error.NonFinite, requireAllFinite(&inf));
    try requireAllFinite(&ok);

    const px = [_]u8{ 10, 20, 30, 40, 50, 60 };
    const bad_px = [_]u8{ 255, 255, 255, 0, 0, 0 };
    try std.testing.expectApproxEqAbs(@as(f64, 99.0), try requirePsnrRgb(&px, &px, 3, 2, 1, 45.0), 1e-12);
    try std.testing.expectError(error.GateFailed, requirePsnrRgb(&px, &bad_px, 3, 2, 1, 45.0));
    try std.testing.expectError(error.LengthMismatch, requirePsnrRgb(&px, px[0..3], 3, 2, 1, 45.0));
}
