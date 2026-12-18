//! Unit tests for EXL3 scale optimization, clip guard, Fisher tilt, and Hessian suh refit.
const std = @import("std");
const scale_opt = @import("scale_opt.zig");
const scale_refit = @import("scale_refit.zig");

const exl3_codebook_scale = scale_opt.exl3_codebook_scale;
const computeDoublyBalancedScales = scale_opt.computeDoublyBalancedScales;
const guardRotatedClipGroups = scale_opt.guardRotatedClipGroups;
const refitSuhHessian = scale_refit.refitSuhHessian;
const choleskySolveUpperF32Portable = scale_refit.choleskySolveUpperF32Portable;

test "guardRotatedClipGroups isolates outlier 128-col group without shrinking normal group" {
    const gpa = std.testing.allocator;
    const k: usize = 128;
    const n: usize = 256;
    const w_rot = try gpa.alloc(f32, k * n);
    defer gpa.free(w_rot);
    const svh = try gpa.alloc(f16, n);
    defer gpa.free(svh);
    for (0..n) |c| svh[c] = @floatCast(if ((c & 1) == 0) @as(f32, 1.0) else @as(f32, -1.0));
    for (0..k) |r| {
        for (0..128) |c| w_rot[r * n + c] = 0.8;
        for (128..256) |c| w_rot[r * n + c] = if (r == 0 and c == 128) 10.0 else 0.8;
    }
    try std.testing.expect(guardRotatedClipGroups(w_rot, svh, k, n, .mul1));
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), w_rot[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), @abs(@as(f32, @floatCast(svh[0]))), 1e-6);
    const sv1 = @abs(@as(f32, @floatCast(svh[128])));
    try std.testing.expect(sv1 > 1.5);
    try std.testing.expectApproxEqRel(@as(f32, 10.0), w_rot[128] * sv1, 0.01);
}

test "computeDoublyBalancedScales normalizes both row and column variance to exl3_codebook_scale" {
    const gpa = std.testing.allocator;
    const scales = @import("scales.zig");
    const k: usize = 128;
    const n: usize = 128;
    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    for (0..k) |r| {
        const row_s: f32 = if (r < 32) 4.0 else 0.5;
        for (0..n) |c| {
            const col_s: f32 = if (c < 32) 3.0 else 0.5;
            w[r * n + c] = row_s * col_s * (if (((r + c) & 1) == 0) @as(f32, 0.1) else @as(f32, -0.1));
        }
    }
    const sc = try computeDoublyBalancedScales(gpa, w, k, n, n, .mul1, true, null, 0.0, 42);
    defer {
        gpa.free(sc.suh);
        gpa.free(sc.svh);
    }
    try std.testing.expect(@abs(@as(f64, @floatCast(sc.suh[0]))) > @abs(@as(f64, @floatCast(sc.suh[64]))) * 6.0);
    const w_rot = try gpa.alloc(f32, k * n);
    defer gpa.free(w_rot);
    scales.rotateWeights(w, sc.suh, sc.svh, k, n, w_rot);
    var sq: f64 = 0.0;
    for (w_rot) |v| sq += @as(f64, v) * @as(f64, v);
    const rms = @sqrt(sq / @as(f64, k * n));
    try std.testing.expectApproxEqRel(exl3_codebook_scale, rms, 0.03);

    const sens = try gpa.alloc(f32, n);
    defer gpa.free(sens);
    for (0..n) |c| sens[c] = if (c < 32) 16.0 else 1.0;
    const sc_f = try computeDoublyBalancedScales(gpa, w, k, n, n, .mul1, true, sens, 0.25, 42);
    defer {
        gpa.free(sc_f.suh);
        gpa.free(sc_f.svh);
    }
    // High-Fisher cols (c < 32) must have strictly smaller |svh| relative to normal cols (c >= 32).
    const r0 = @abs(@as(f64, @floatCast(sc.svh[0]))) / @abs(@as(f64, @floatCast(sc.svh[64])));
    const rf = @abs(@as(f64, @floatCast(sc_f.svh[0]))) / @abs(@as(f64, @floatCast(sc_f.svh[64])));
    try std.testing.expect(rf < r0 * 0.6);
}

test "refitSuhHessian strictly lowers Hessian proxy error on misaligned rows and rolls back when optimal" {
    const gpa = std.testing.allocator;
    const k: usize = 128;
    const n: usize = 128;
    var prng = std.Random.DefaultPrng.init(0x504F_2026);
    const rng = prng.random();

    // Build correlated SPD Hessian H = (1/M) X^T X + 0.05 I.
    const m_samp: usize = 32;
    const x_mat = try gpa.alloc(f64, m_samp * k);
    defer gpa.free(x_mat);
    for (x_mat) |*v| v.* = rng.floatNorm(f64) * 0.5;
    const h_f32 = try gpa.alloc(f32, k * k);
    defer gpa.free(h_f32);
    for (0..k) |r| {
        for (r..k) |c| {
            var acc: f64 = if (r == c) 0.05 else 0.0;
            for (0..m_samp) |s| acc += x_mat[s * k + r] * x_mat[s * k + c] / @as(f64, m_samp);
            h_f32[r * k + c] = @floatCast(acc);
            h_f32[c * k + r] = @floatCast(acc);
        }
    }

    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    const w_hat = try gpa.alloc(f32, k * n);
    defer gpa.free(w_hat);
    const suh = try gpa.alloc(f16, k);
    defer gpa.free(suh);
    const eff_mu = try gpa.alloc(f32, k);
    defer gpa.free(eff_mu);
    for (0..k) |r| {
        suh[r] = if ((r & 1) == 0) @as(f16, 1.0) else @as(f16, -1.0);
        const mis: f32 = if (r < 64) 0.82 else 1.22;
        for (0..n) |c| {
            const wv: f32 = @floatCast(rng.floatNorm(f64) * 0.08);
            w[r * n + c] = wv;
            w_hat[r * n + c] = wv * mis + @as(f32, @floatCast(rng.floatNorm(f64) * 0.002));
        }
    }

    // Compute G = W_hat @ W_hat^T, HW = H @ W, rhs[r] = sum_c HW[r,c] * W_hat[r,c].
    const gram = try gpa.alloc(f32, k * k);
    defer gpa.free(gram);
    const hw = try gpa.alloc(f32, k * n);
    defer gpa.free(hw);
    const rhs = try gpa.alloc(f32, k);
    defer gpa.free(rhs);
    for (0..k) |i| {
        for (i..k) |j| {
            var acc: f64 = 0.0;
            for (0..n) |c| acc += @as(f64, w_hat[i * n + c]) * @as(f64, w_hat[j * n + c]);
            gram[i * k + j] = @floatCast(acc);
            gram[j * k + i] = @floatCast(acc);
        }
    }
    for (0..k) |i| {
        var r_acc: f64 = 0.0;
        for (0..n) |c| {
            var acc: f64 = 0.0;
            for (0..k) |j| acc += @as(f64, h_f32[i * k + j]) * @as(f64, w[j * n + c]);
            hw[i * n + c] = @floatCast(acc);
            r_acc += acc * @as(f64, w_hat[i * n + c]);
        }
        rhs[i] = @floatCast(r_acc);
    }

    const proxyErr = struct {
        fn eval(w_a: []const f32, w_b: []const f32, h: []const f32, kk: usize, nn: usize) f64 {
            var err: f64 = 0.0;
            for (0..kk) |i| {
                for (0..kk) |j| {
                    var dot: f64 = 0.0;
                    for (0..nn) |c| {
                        dot += (@as(f64, w_b[i * nn + c]) - @as(f64, w_a[i * nn + c])) *
                            (@as(f64, w_b[j * nn + c]) - @as(f64, w_a[j * nn + c]));
                    }
                    err += @as(f64, h[i * kk + j]) * dot;
                }
            }
            return err;
        }
    }.eval;

    const e_before = proxyErr(w, w_hat, h_f32, k, n);
    const accepted = try refitSuhHessian(gpa, h_f32, gram, rhs, suh, eff_mu, k, k);
    try std.testing.expect(accepted);
    for (0..k) |r| {
        for (0..n) |c| w_hat[r * n + c] *= eff_mu[r];
    }
    const e_after = proxyErr(w, w_hat, h_f32, k, n);
    try std.testing.expect(e_after < e_before * 0.1);

    // Already-optimal matrix (W_hat == W) must cleanly roll back (return false, suh untouched, eff_mu == 1.0).
    for (0..k) |i| {
        for (i..k) |j| {
            var acc: f64 = 0.0;
            for (0..n) |c| acc += @as(f64, w[i * n + c]) * @as(f64, w[j * n + c]);
            gram[i * k + j] = @floatCast(acc);
            gram[j * k + i] = @floatCast(acc);
        }
        var r_acc: f64 = 0.0;
        for (0..n) |c| r_acc += @as(f64, hw[i * n + c]) * @as(f64, w[i * n + c]);
        rhs[i] = @floatCast(r_acc);
    }
    const suh_saved = try gpa.dupe(f16, suh);
    defer gpa.free(suh_saved);
    const opt_changed = try refitSuhHessian(gpa, h_f32, gram, rhs, suh, eff_mu, k, k);
    try std.testing.expect(!opt_changed);
    try std.testing.expectEqualSlices(f16, suh_saved, suh);
    for (eff_mu) |m| try std.testing.expectEqual(@as(f32, 1.0), m);

    // Also verify portable Cholesky solver directly matches a small SPD linear system.
    var a_p = [_]f32{ 4.0, 1.0, 1.0, 1.0, 3.0, 0.5, 1.0, 0.5, 2.0 };
    var b_p = [_]f32{ 6.0, 4.5, 3.5 };
    try std.testing.expect(choleskySolveUpperF32Portable(&a_p, &b_p, 3));
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), b_p[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), b_p[1], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), b_p[2], 1e-5);
}
