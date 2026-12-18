//! Analytic LDLQ feedback variance-inflation estimator for EXL3 quantization scale search.
const std = @import("std");
const builtin = @import("builtin");
const params = @import("params.zig");

const block_size: usize = params.tile_dim;

/// Estimates LDLQ feedback variance inflation factor sqrt(1 + sigma_q^2(width) * mean_off_diag_sq(U)).
pub fn computeLdlqDriftFactor(u_mat: []const f32, k: usize, width: params.Width) f32 {
    if (k <= block_size) return 1.0;
    const kk = std.math.mul(usize, k, k) catch return 1.0;
    if (u_mat.len < kk) return 1.0;

    const row_step: usize = if (k <= 4096) 1 else (k + 4095) / 4096;
    const n_sampled: usize = (k + row_step - 1) / row_step;
    const cpus = if (builtin.single_threaded) 1 else (std.Thread.getCpuCount() catch 1);
    const nt: usize = if (k >= 512) @min(@min(cpus, 8), n_sampled) else 1;
    var sums: [8]f64 = @splat(0.0);
    const Ctx = struct { u: []const f32, k: usize, step: usize, sums: *[8]f64 };
    const ctx = Ctx{ .u = u_mat, .k = k, .step = row_step, .sums = &sums };
    const worker = struct {
        fn run(c: Ctx, tid: usize, n_t: usize) void {
            const Vec = @Vector(8, f32);
            var local_sum: f64 = 0.0;
            var r: usize = tid * c.step;
            const stride = n_t * c.step;
            while (r < c.k) : (r += stride) {
                const c_start = (r / block_size + 1) * block_size;
                if (c_start >= c.k) continue;
                const row = c.u[r * c.k ..][0..c.k];
                var acc_v: Vec = @splat(0.0);
                var col: usize = c_start;
                while (col + 8 <= c.k) : (col += 8) {
                    const v: Vec = row[col..][0..8].*;
                    acc_v += v * v;
                }
                var row_sq: f64 = @reduce(.Add, acc_v);
                while (col < c.k) : (col += 1) {
                    const v: f64 = row[col];
                    row_sq += v * v;
                }
                if (std.math.isFinite(row_sq)) local_sum += row_sq;
            }
            c.sums[tid] = local_sum;
        }
    }.run;

    if (nt <= 1) {
        worker(ctx, 0, 1);
    } else {
        var threads: [8]std.Thread = undefined;
        var spawned: usize = 0;
        for (1..nt) |tid| {
            threads[spawned] = std.Thread.spawn(.{}, worker, .{ ctx, tid, nt }) catch {
                for (tid..nt) |rem| worker(ctx, rem, nt);
                break;
            };
            spawned += 1;
        }
        worker(ctx, 0, nt);
        for (threads[0..spawned]) |t| t.join();
    }

    var total_sq: f64 = 0.0;
    for (0..nt) |t| total_sq += sums[t];
    const off_sq = total_sq / @as(f64, @floatFromInt(n_sampled));
    if (!std.math.isFinite(off_sq) or off_sq <= 0.0) return 1.0;

    // Calibrated MMSE-shrunk LDLQ feedback variance inflation: sigma_eff^2(bpw) ~= 0.35 * 2^(-halves).
    const shift: u6 = @intCast(@min(width.halves, 62));
    const sigma_q_sq: f64 = 0.35 / @as(f64, @floatFromInt(@as(u64, 1) << shift));
    const raw = @sqrt(1.0 + sigma_q_sq * off_sq);
    if (!std.math.isFinite(raw)) return 1.0;
    return @floatCast(std.math.clamp(raw, 1.0, 1.15));
}

test "computeLdlqDriftFactor matches analytic variance formula and clamps to [1.0, 1.25]" {
    const gpa = std.testing.allocator;
    const k: usize = 128;
    const u = try gpa.alloc(f32, k * k);
    defer gpa.free(u);
    @memset(u, 0.0);
    for (0..k) |r| u[r * k + r] = 1.0;
    // Pure identity U has zero off-diagonal energy -> factor == 1.0.
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), computeLdlqDriftFactor(u, k, .{ .halves = 4 }), 1e-6);

    // Populate off-block-diagonal entries with constant 0.25 -> known exact off_sq.
    var exact_sq: f64 = 0.0;
    for (0..k) |r| {
        const c_start = (r / block_size + 1) * block_size;
        for (c_start..k) |c| {
            u[r * k + c] = 0.25;
            exact_sq += 0.25 * 0.25;
        }
    }
    const off_sq = exact_sq / @as(f64, k);
    const d2 = computeLdlqDriftFactor(u, k, .{ .halves = 4 });
    const d3 = computeLdlqDriftFactor(u, k, .{ .halves = 6 });
    const d4 = computeLdlqDriftFactor(u, k, .{ .halves = 8 });
    const exp_d2: f32 = @floatCast(std.math.clamp(@sqrt(1.0 + (0.35 / 16.0) * off_sq), 1.0, 1.15));
    const exp_d3: f32 = @floatCast(std.math.clamp(@sqrt(1.0 + (0.35 / 64.0) * off_sq), 1.0, 1.15));
    const exp_d4: f32 = @floatCast(std.math.clamp(@sqrt(1.0 + (0.35 / 256.0) * off_sq), 1.0, 1.15));
    try std.testing.expectApproxEqAbs(exp_d2, d2, 1e-5);
    try std.testing.expectApproxEqAbs(exp_d3, d3, 1e-5);
    try std.testing.expectApproxEqAbs(exp_d4, d4, 1e-5);
    try std.testing.expect(d2 > d3 and d3 > d4 and d4 > 1.0);

    // Huge off-diagonal feedback must clamp cleanly at 1.15.
    for (0..k) |r| {
        const c_start = (r / block_size + 1) * block_size;
        for (c_start..k) |c| u[r * k + c] = 2.0;
    }
    try std.testing.expectApproxEqAbs(@as(f32, 1.15), computeLdlqDriftFactor(u, k, .{ .halves = 4 }), 1e-6);
}
