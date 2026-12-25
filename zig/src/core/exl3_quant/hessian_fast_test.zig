//! Host unit tests for fast FP32 block-LDL^T and LDLQ drift variance estimation.
const std = @import("std");
const hf = @import("hessian_fast.zig");

test "computeLdlqDriftFactor matches analytic variance formula and clamps to [1.0, 1.25]" {
    const gpa = std.testing.allocator;
    const k: usize = 128;
    const u = try gpa.alloc(f32, k * k);
    defer gpa.free(u);
    @memset(u, 0.0);
    for (0..k) |r| u[r * k + r] = 1.0;
    // Pure identity U has zero off-diagonal energy -> factor == 1.0.
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), hf.computeLdlqDriftFactor(u, k, .{ .halves = 4 }), 1e-6);

    // Populate off-block-diagonal entries with constant 0.25 -> known exact off_sq.
    var exact_sq: f64 = 0.0;
    for (0..k) |r| {
        const c_start = (r / hf.block_size + 1) * hf.block_size;
        for (c_start..k) |c| {
            u[r * k + c] = 0.25;
            exact_sq += 0.25 * 0.25;
        }
    }
    const off_sq = exact_sq / @as(f64, k);
    const d2 = hf.computeLdlqDriftFactor(u, k, .{ .halves = 4 });
    const d3 = hf.computeLdlqDriftFactor(u, k, .{ .halves = 6 });
    const d4 = hf.computeLdlqDriftFactor(u, k, .{ .halves = 8 });
    const exp_d2: f32 = @floatCast(std.math.clamp(@sqrt(1.0 + (0.35 / 16.0) * off_sq), 1.0, 1.15));
    const exp_d3: f32 = @floatCast(std.math.clamp(@sqrt(1.0 + (0.35 / 64.0) * off_sq), 1.0, 1.15));
    const exp_d4: f32 = @floatCast(std.math.clamp(@sqrt(1.0 + (0.35 / 256.0) * off_sq), 1.0, 1.15));
    try std.testing.expectApproxEqAbs(exp_d2, d2, 1e-5);
    try std.testing.expectApproxEqAbs(exp_d3, d3, 1e-5);
    try std.testing.expectApproxEqAbs(exp_d4, d4, 1e-5);
    try std.testing.expect(d2 > d3 and d3 > d4 and d4 > 1.0);

    // Huge off-diagonal feedback must clamp cleanly at 1.15.
    for (0..k) |r| {
        const c_start = (r / hf.block_size + 1) * hf.block_size;
        for (c_start..k) |c| u[r * k + c] = 2.0;
    }
    try std.testing.expectApproxEqAbs(@as(f32, 1.15), hf.computeLdlqDriftFactor(u, k, .{ .halves = 4 }), 1e-6);
}

test "upper-triangle symmetrizeF32 succeeds with NaN-poisoned work_f32 on Accelerate and portable Cholesky" {
    const gpa = std.testing.allocator;
    const k: usize = 512;
    const h = try gpa.alloc(f32, k * k);
    defer gpa.free(h);
    const work = try gpa.alloc(f32, k * k);
    defer gpa.free(work);
    const u_acc = try gpa.alloc(f32, k * k);
    defer gpa.free(u_acc);
    const u_port = try gpa.alloc(f32, k * k);
    defer gpa.free(u_port);
    const rw = try gpa.alloc(f32, k);
    defer gpa.free(rw);

    var prng = std.Random.DefaultPrng.init(0xA5A5_2026);
    @memset(h, 0.0);
    for (0..k) |r| {
        h[r * k + r] = 2.0 + @as(f32, @floatFromInt(r & 15)) * 0.1;
        if (r + 1 < k) {
            const v: f32 = @floatCast(prng.random().floatNorm(f64) * 0.05);
            h[r * k + (r + 1)] = v;
            h[(r + 1) * k + r] = v;
        }
    }

    // Poison entire scratch buffer with NaN so any accidental lower-triangle read fails immediately.
    @memset(work, std.math.nan(f32));
    try std.testing.expect(hf.trySolveBlockLdlF32DirectWithWeights(h, work, u_acc, rw, k, 0.01));
    for (rw) |w| try std.testing.expect(std.math.isFinite(w) and w >= 0.25 and w <= 4.0);

    // Repeat through portable Cholesky directly with NaN-poisoned scratch.
    @memset(work, std.math.nan(f32));
    const md = hf.symmetrizeF32(h, work, k) orelse return error.TestUnexpectedResult;
    const add: f32 = @floatCast(0.01 * md);
    for (0..k) |i| work[i * k + i] += add;
    try std.testing.expect(hf.choleskyUpperF32Portable(work, k));
    try std.testing.expect(hf.buildFeedbackUF32Into(work, u_port, k));
    for (u_acc, u_port) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);
}
