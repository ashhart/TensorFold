//! Closed-form Hessian suh refit, Cholesky FP32 solver, and fixed-suh svh optimization.
const std = @import("std");
const builtin = @import("builtin");
const params = @import("params.zig");

extern "c" fn @"spotrf$NEWLAPACK"(
    uplo: *const u8,
    n: *const c_int,
    a: [*]f32,
    lda: *const c_int,
    info: *c_int,
) void;

extern "c" fn @"spotrs$NEWLAPACK"(
    uplo: *const u8,
    n: *const c_int,
    nrhs: *const c_int,
    a: [*]const f32,
    lda: *const c_int,
    b: [*]f32,
    ldb: *const c_int,
    info: *c_int,
) void;

const hadamard_dim: usize = params.hadamard_dim;
const min_f16_scale: f64 = 1.0e-4;
const max_f16_scale: f64 = 65000.0;
/// EXL3 Gaussian trellis operating-point scale matching upstream exllamav3 codebook_scale.
pub const exl3_codebook_scale: f64 = 1.24371088;

fn clampScaleF16(sign: f32, mag: f64) f16 {
    const clamped = std.math.clamp(mag, min_f16_scale, max_f16_scale);
    const val: f64 = if (sign < 0.0) -clamped else clamped;
    return @floatCast(val);
}

fn workerCount(work_items: usize) usize {
    if (builtin.single_threaded or work_items <= 1) return 1;
    const cpus = std.Thread.getCpuCount() catch 1;
    return @min(@min(cpus, 16), work_items);
}

fn runParallel(n_threads: usize, ctx: anytype, comptime func: fn (@TypeOf(ctx), usize, usize) void) void {
    if (n_threads <= 1) {
        func(ctx, 0, 1);
        return;
    }
    var threads: [16]std.Thread = undefined;
    var spawned: usize = 0;
    for (1..n_threads) |tid| {
        threads[spawned] = std.Thread.spawn(.{}, func, .{ ctx, tid, n_threads }) catch {
            for (tid..n_threads) |rem| func(ctx, rem, n_threads);
            break;
        };
        spawned += 1;
    }
    func(ctx, 0, n_threads);
    for (threads[0..spawned]) |t| t.join();
}

pub fn positiveMedian(gpa: std.mem.Allocator, vals: []const f64) !f64 {
    const tmp = try gpa.alloc(f64, vals.len);
    defer gpa.free(tmp);
    var cnt: usize = 0;
    for (vals) |v| {
        if (std.math.isFinite(v) and v > 1.0e-12) {
            tmp[cnt] = v;
            cnt += 1;
        }
    }
    if (cnt == 0) return 1.0;
    std.mem.sort(f64, tmp[0..cnt], {}, std.sort.asc(f64));
    return tmp[cnt / 2];
}

/// Computes per-column svh for a matrix given an already-fixed shared suh (for PreparedHessian reuse).
pub fn computeSvhForFixedSuh(
    gpa: std.mem.Allocator,
    w_kn: []const f32,
    suh: []const f16,
    k: usize,
    n: usize,
    n_orig: usize,
    codebook: params.Codebook,
    out_scales: bool,
    out_sens: ?[]const f32,
    svh_gamma: f32,
    seed: u64,
) ![]f16 {
    const scales = @import("scales.zig");
    if (k == 0 or n == 0 or k % hadamard_dim != 0 or n % hadamard_dim != 0) return error.InvalidShape;
    if (w_kn.len != try std.math.mul(usize, k, n) or suh.len != k) return error.InvalidShape;

    const svh = try gpa.alloc(f16, n);
    errdefer gpa.free(svh);
    const sv_sign = try gpa.alloc(f32, n);
    defer gpa.free(sv_sign);
    scales.rademacherSigns(seed, 2, sv_sign);

    const inv_su_sq = try gpa.alloc(f64, k);
    defer gpa.free(inv_su_sq);
    for (0..k) |r| {
        const s: f64 = @floatCast(suh[r]);
        inv_su_sq[r] = if (@abs(s) > 1.0e-12) (1.0 / (s * s)) else 0.0;
    }

    const col_sq = try gpa.alloc(f64, n);
    defer gpa.free(col_sq);
    var bad = std.atomic.Value(bool).init(false);
    const ColCtx = struct { w: []const f32, isu: []const f64, col_sq: []f64, k: usize, n: usize, bad: *std.atomic.Value(bool) };
    runParallel(if (k * n >= 262144) workerCount(n / 64) else 1, ColCtx{ .w = w_kn, .isu = inv_su_sq, .col_sq = col_sq, .k = k, .n = n, .bad = &bad }, struct {
        fn run(c: ColCtx, tid: usize, n_t: usize) void {
            const c0 = (tid * c.n) / n_t;
            const c1 = ((tid + 1) * c.n) / n_t;
            @memset(c.col_sq[c0..c1], 0.0);
            for (0..c.k) |r| {
                if (c.bad.load(.monotonic)) return;
                const isu = c.isu[r];
                for (c.w[r * c.n + c0 .. r * c.n + c1], c.col_sq[c0..c1]) |v, *acc| {
                    if (!std.math.isFinite(v)) {
                        c.bad.store(true, .monotonic);
                        return;
                    }
                    const d: f64 = v;
                    acc.* += d * d * isu;
                }
            }
        }
    }.run);
    if (bad.load(.monotonic)) return error.NonFiniteWeight;

    const target_scale = if (codebook == .inst3) params.codebookRms(codebook) else exl3_codebook_scale;
    const inv_k = 1.0 / @as(f64, @floatFromInt(k));
    var sum_rms: f64 = 0.0;
    var active: usize = 0;
    const c_rms = try gpa.alloc(f64, n);
    defer gpa.free(c_rms);
    for (0..n) |c| {
        c_rms[c] = @sqrt(col_sq[c] * inv_k);
        if (c_rms[c] > 1.0e-12) {
            sum_rms += c_rms[c];
            active += 1;
        }
    }
    const mean_rms = if (active > 0) sum_rms / @as(f64, @floatFromInt(active)) else 0.0;
    if (!std.math.isFinite(mean_rms) or mean_rms <= 1.0e-15) {
        for (svh, sv_sign) |*d, s| d.* = @floatCast(s);
        return svh;
    }
    const global_sv = mean_rms / target_scale;
    for (0..n) |c| {
        if (!out_scales) {
            svh[c] = clampScaleF16(sv_sign[c], global_sv);
        } else if (c_rms[c] > 1.0e-12) {
            svh[c] = clampScaleF16(sv_sign[c], c_rms[c] / target_scale);
        } else {
            svh[c] = clampScaleF16(sv_sign[c], 0.1 * global_sv);
        }
    }
    if (out_scales and svh_gamma > 0.0) if (out_sens) |sens| {
        if (sens.len != n_orig) return error.InvalidShape;
        const s_f64 = try gpa.alloc(f64, n_orig);
        defer gpa.free(s_f64);
        for (s_f64, sens) |*d, v| {
            if (!std.math.isFinite(v) or v < 0.0) return error.InvalidDamping;
            d.* = v;
        }
        const med_s = try positiveMedian(gpa, s_f64);
        if (med_s > 1.0e-30) {
            const g_f64: f64 = svh_gamma;
            const tilt = try gpa.alloc(f64, n_orig);
            defer gpa.free(tilt);
            var log_sum: f64 = 0.0;
            for (0..n_orig) |c| {
                const tv = std.math.clamp(std.math.pow(f64, @max(s_f64[c], 1.0e-30) / med_s, -g_f64), 0.5, 2.0);
                tilt[c] = tv;
                log_sum += @log(tv);
            }
            const geo_mean = @exp(log_sum / @as(f64, @floatFromInt(n_orig)));
            for (0..n_orig) |c| {
                if (c_rms[c] <= 1.0e-12) continue;
                const cur: f64 = @floatCast(svh[c]);
                svh[c] = clampScaleF16(sv_sign[c], @abs(cur) * (tilt[c] / geo_mean));
            }
        }
    };
    return svh;
}

/// Extracts diagonal entries H[i, i] from an FP64 or FP32 square Hessian [k_orig, k_orig].
pub fn extractDiagF64(gpa: std.mem.Allocator, h_f64: ?[]const f64, h_f32: ?[]const f32, k_orig: usize) ![]f64 {
    const need = try std.math.mul(usize, k_orig, k_orig);
    const diag = try gpa.alloc(f64, k_orig);
    errdefer gpa.free(diag);
    if (h_f64) |s| {
        if (s.len != need) return error.InvalidShape;
        for (0..k_orig) |i| diag[i] = s[i * k_orig + i];
    } else if (h_f32) |s| {
        if (s.len != need) return error.InvalidShape;
        for (0..k_orig) |i| diag[i] = s[i * k_orig + i];
    } else {
        @memset(diag, 1.0);
    }
    return diag;
}

pub fn choleskySolveUpperF32Portable(a_mat: []f32, b: []f32, n: usize) bool {
    const Vec = @Vector(8, f32);
    const panel: usize = 64;
    var p: usize = 0;
    while (p < n) : (p += panel) {
        const bs = @min(panel, n - p);
        const p_end = p + bs;
        for (p..p_end) |i| {
            const d = a_mat[i * n + i];
            if (!std.math.isFinite(d) or d <= 0.0) return false;
            const r_ii = @sqrt(d);
            a_mat[i * n + i] = r_ii;
            const inv: f32 = 1.0 / r_ii;
            for (i + 1..p_end) |j| a_mat[i * n + j] *= inv;
            for (i + 1..p_end) |r| {
                const s = a_mat[i * n + r];
                for (r..p_end) |j| a_mat[r * n + j] -= s * a_mat[i * n + j];
            }
        }
        if (p_end >= n) break;
        for (p..p_end) |i| {
            const inv = 1.0 / a_mat[i * n + i];
            const inv_v: Vec = @splat(inv);
            const row_i = a_mat[i * n ..];
            var j = p_end;
            while (j + 8 <= n) : (j += 8) {
                const v: Vec = row_i[j..][0..8].*;
                row_i[j..][0..8].* = v * inv_v;
            }
            while (j < n) : (j += 1) row_i[j] *= inv;
            for (i + 1..p_end) |r| {
                const s = row_i[r];
                const sv: Vec = @splat(s);
                const row_r = a_mat[r * n ..];
                j = p_end;
                while (j + 8 <= n) : (j += 8) {
                    const vr: Vec = row_r[j..][0..8].*;
                    const vi: Vec = row_i[j..][0..8].*;
                    row_r[j..][0..8].* = vr - sv * vi;
                }
                while (j < n) : (j += 1) row_r[j] -= s * row_i[j];
            }
        }
        const rem = n - p_end;
        const SyrkCtx = struct { a: []f32, n: usize, p: usize, p_end: usize };
        const nt = if (rem >= 128) workerCount(rem / 16) else 1;
        runParallel(nt, SyrkCtx{ .a = a_mat, .n = n, .p = p, .p_end = p_end }, struct {
            fn run(c: SyrkCtx, tid: usize, n_t: usize) void {
                const V = @Vector(8, f32);
                var r = c.p_end + tid;
                while (r < c.n) : (r += n_t) {
                    const row_r = c.a[r * c.n ..];
                    for (c.p..c.p_end) |t| {
                        const row_t = c.a[t * c.n ..];
                        const st = row_t[r];
                        const sv: V = @splat(st);
                        var j = r;
                        while (j + 8 <= c.n) : (j += 8) {
                            const vr: V = row_r[j..][0..8].*;
                            const vt: V = row_t[j..][0..8].*;
                            row_r[j..][0..8].* = vr - sv * vt;
                        }
                        while (j < c.n) : (j += 1) row_r[j] -= st * row_t[j];
                    }
                }
            }
        }.run);
    }

    // Forward solve R^T y = b.
    for (0..n) |i| {
        const diag = a_mat[i * n + i];
        if (!std.math.isFinite(diag) or diag <= 0.0) return false;
        const yi = b[i] / diag;
        b[i] = yi;
        const row_i = a_mat[i * n ..];
        const yv: Vec = @splat(yi);
        var j = i + 1;
        while (j + 8 <= n) : (j += 8) {
            const bv: Vec = b[j..][0..8].*;
            const rv: Vec = row_i[j..][0..8].*;
            b[j..][0..8].* = bv - yv * rv;
        }
        while (j < n) : (j += 1) b[j] -= yi * row_i[j];
    }

    // Backward solve R x = y.
    var i: usize = n;
    while (i > 0) {
        i -= 1;
        const row_i = a_mat[i * n ..];
        var acc_v: Vec = @splat(0.0);
        var j = i + 1;
        while (j + 8 <= n) : (j += 8) {
            acc_v += @as(Vec, row_i[j..][0..8].*) * @as(Vec, b[j..][0..8].*);
        }
        var sum: f32 = @reduce(.Add, acc_v);
        while (j < n) : (j += 1) sum += row_i[j] * b[j];
        b[i] = (b[i] - sum) / row_i[i];
    }
    return true;
}

fn choleskySolveUpperF32(a_mat: []f32, b: []f32, n: usize) bool {
    if (builtin.os.tag == .macos) {
        if (n > std.math.maxInt(c_int)) return false;
        const uplo: u8 = 'L';
        const ni: c_int = @intCast(n);
        const nrhs: c_int = 1;
        var info: c_int = 0;
        @"spotrf$NEWLAPACK"(&uplo, &ni, a_mat.ptr, &ni, &info);
        if (info != 0) return false;
        @"spotrs$NEWLAPACK"(&uplo, &ni, &nrhs, a_mat.ptr, &ni, b.ptr, &ni, &info);
        return info == 0;
    }
    return choleskySolveUpperF32Portable(a_mat, b, n);
}

/// Closed-form monotonic Hessian suh refit solving (H * (W_hat W_hat^T)) m = diag(H W W_hat^T).
pub fn refitSuhHessian(
    gpa: std.mem.Allocator,
    h_f32: []const f32,
    gram_wwt_f32: []const f32,
    rhs_f32: []const f32,
    suh: []f16,
    out_eff_mu: []f32,
    k_pad: usize,
    k_orig: usize,
) !bool {
    if (k_pad == 0 or k_orig == 0 or k_orig > k_pad) return error.InvalidShape;
    const kk = try std.math.mul(usize, k_pad, k_pad);
    if (h_f32.len != kk or gram_wwt_f32.len != kk or rhs_f32.len != k_pad or suh.len != k_pad or out_eff_mu.len != k_pad) {
        return error.InvalidShape;
    }
    @memset(out_eff_mu, 1.0);

    const a_mat = try gpa.alloc(f32, try std.math.mul(usize, k_orig, k_orig));
    defer gpa.free(a_mat);
    const diag_a = try gpa.alloc(f64, k_orig);
    defer gpa.free(diag_a);
    const rhs_adj = try gpa.alloc(f64, k_orig);
    defer gpa.free(rhs_adj);
    const m_sol = try gpa.alloc(f32, k_orig);
    defer gpa.free(m_sol);

    // Form symmetric A = H * G in both triangles; upper Cholesky leaves strict lower intact for rollback.
    var bad = std.atomic.Value(bool).init(false);
    const nb = (k_orig + 31) / 32;
    const BuildCtx = struct {
        h: []const f32,
        g: []const f32,
        rhs: []const f32,
        a: []f32,
        diag_a: []f64,
        rhs_adj: []f64,
        k_pad: usize,
        k_orig: usize,
        nb: usize,
        bad: *std.atomic.Value(bool),
    };
    const bctx = BuildCtx{
        .h = h_f32,
        .g = gram_wwt_f32,
        .rhs = rhs_f32,
        .a = a_mat,
        .diag_a = diag_a,
        .rhs_adj = rhs_adj,
        .k_pad = k_pad,
        .k_orig = k_orig,
        .nb = nb,
        .bad = &bad,
    };
    runParallel(if (k_orig >= 128) workerCount(nb) else 1, bctx, struct {
        fn run(c: BuildCtx, tid: usize, n_t: usize) void {
            var bi: usize = tid;
            while (bi < c.nb) : (bi += n_t) {
                if (c.bad.load(.monotonic)) return;
                const r0 = bi * 32;
                const r1 = @min(r0 + 32, c.k_orig);
                for (r0..r1) |r| {
                    const h_rr = c.h[r * c.k_pad + r];
                    const g_rr = c.g[r * c.k_pad + r];
                    const rhs_r = c.rhs[r];
                    if (!std.math.isFinite(h_rr) or !std.math.isFinite(g_rr) or !std.math.isFinite(rhs_r)) {
                        c.bad.store(true, .monotonic);
                        return;
                    }
                    const d_val = @as(f64, h_rr) * @as(f64, g_rr);
                    c.diag_a[r] = d_val;
                    c.a[r * c.k_orig + r] = @floatCast(d_val);
                    var pad_coup: f64 = 0.0;
                    for (c.k_orig..c.k_pad) |j| {
                        const h_rj = 0.5 * (@as(f64, c.h[r * c.k_pad + j]) + @as(f64, c.h[j * c.k_pad + r]));
                        const g_rj = 0.5 * (@as(f64, c.g[r * c.k_pad + j]) + @as(f64, c.g[j * c.k_pad + r]));
                        if (std.math.isFinite(h_rj) and std.math.isFinite(g_rj)) pad_coup += h_rj * g_rj;
                    }
                    c.rhs_adj[r] = @as(f64, rhs_r) - pad_coup;
                    for (r + 1..r1) |col| {
                        const h_rc = 0.5 * (@as(f64, c.h[r * c.k_pad + col]) + @as(f64, c.h[col * c.k_pad + r]));
                        const g_rc = 0.5 * (@as(f64, c.g[r * c.k_pad + col]) + @as(f64, c.g[col * c.k_pad + r]));
                        if (!std.math.isFinite(h_rc) or !std.math.isFinite(g_rc)) {
                            c.bad.store(true, .monotonic);
                            return;
                        }
                        const v: f32 = @floatCast(h_rc * g_rc);
                        c.a[r * c.k_orig + col] = v;
                        c.a[col * c.k_orig + r] = v;
                    }
                }
                for (bi + 1..c.nb) |bj| {
                    const c0 = bj * 32;
                    const c1 = @min(c0 + 32, c.k_orig);
                    const nr = r1 - r0;
                    const nc = c1 - c0;
                    var blk_ab: [32][32]f32 = undefined;
                    var blk_ba: [32][32]f32 = undefined;
                    for (0..nr) |dr| {
                        const r = r0 + dr;
                        for (0..nc) |dc| {
                            const col = c0 + dc;
                            const h_a = c.h[r * c.k_pad + col];
                            const g_a = c.g[r * c.k_pad + col];
                            if (!std.math.isFinite(h_a) or !std.math.isFinite(g_a)) {
                                c.bad.store(true, .monotonic);
                                return;
                            }
                            blk_ab[dr][dc] = h_a * g_a;
                        }
                    }
                    for (0..nc) |dc| {
                        const col = c0 + dc;
                        for (0..nr) |dr| {
                            const r = r0 + dr;
                            const h_b = c.h[col * c.k_pad + r];
                            const g_b = c.g[col * c.k_pad + r];
                            if (!std.math.isFinite(h_b) or !std.math.isFinite(g_b)) {
                                c.bad.store(true, .monotonic);
                                return;
                            }
                            blk_ba[dc][dr] = h_b * g_b;
                        }
                    }
                    for (0..nr) |dr| {
                        const dst_u = c.a[(r0 + dr) * c.k_orig + c0 ..][0..nc];
                        for (0..nc) |dc| dst_u[dc] = 0.5 * (blk_ab[dr][dc] + blk_ba[dc][dr]);
                    }
                    for (0..nc) |dc| {
                        const dst_l = c.a[(c0 + dc) * c.k_orig + r0 ..][0..nr];
                        for (0..nr) |dr| dst_l[dr] = 0.5 * (blk_ba[dc][dr] + blk_ab[dr][dc]);
                    }
                }
            }
        }
    }.run);
    if (bad.load(.monotonic)) return false;

    var sum_diag: f64 = 0.0;
    for (diag_a) |d| sum_diag += d;
    const mean_diag = sum_diag / @as(f64, @floatFromInt(k_orig));
    if (!std.math.isFinite(mean_diag) or mean_diag <= 1.0e-30) return false;

    const ridges = [_]f64{ 1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1 };
    var solved = false;
    for (ridges, 0..) |rfac, att| {
        if (att > 0) {
            // Restore upper triangle from untouched strict lower triangle before retrying with higher ridge.
            for (0..k_orig) |i| {
                for (i + 1..k_orig) |j| a_mat[i * k_orig + j] = a_mat[j * k_orig + i];
            }
        }
        const ridge = rfac * mean_diag;
        for (0..k_orig) |i| {
            a_mat[i * k_orig + i] = @floatCast(diag_a[i] + ridge);
            m_sol[i] = @floatCast(rhs_adj[i]);
        }
        if (choleskySolveUpperF32(a_mat, m_sol, k_orig)) {
            var all_ok = true;
            for (m_sol) |v| {
                if (!std.math.isFinite(v)) {
                    all_ok = false;
                    break;
                }
            }
            if (all_ok) {
                solved = true;
                break;
            }
        }
    }
    if (!solved) return false;

    const suh_new = try gpa.alloc(f16, k_pad);
    defer gpa.free(suh_new);
    const eff_mu = try gpa.alloc(f32, k_pad);
    defer gpa.free(eff_mu);
    const delta_m = try gpa.alloc(f64, k_orig);
    defer gpa.free(delta_m);

    var any_changed = false;
    for (0..k_orig) |r| {
        const old_f64: f64 = @floatCast(suh[r]);
        if (!std.math.isFinite(old_f64) or old_f64 == 0.0) {
            suh_new[r] = suh[r];
            eff_mu[r] = 1.0;
            delta_m[r] = 0.0;
            continue;
        }
        const mr: f64 = std.math.clamp(@as(f64, m_sol[r]), 0.75, 1.33);
        const sign: f32 = if (old_f64 < 0.0) -1.0 else 1.0;
        const cand = clampScaleF16(sign, @abs(old_f64) * mr);
        suh_new[r] = cand;
        if (cand == suh[r]) {
            eff_mu[r] = 1.0;
            delta_m[r] = 0.0;
        } else {
            const eff = @as(f64, @floatCast(cand)) / old_f64;
            eff_mu[r] = @floatCast(eff);
            delta_m[r] = eff - 1.0;
            any_changed = true;
        }
    }
    for (k_orig..k_pad) |r| {
        suh_new[r] = suh[r];
        eff_mu[r] = 1.0;
    }
    if (!any_changed) return false;

    // Exact quadratic delta q(1+d) - q(1) from untouched strict lower triangle of A_unreg + diag_a.
    var partials: [16]f64 = @splat(0.0);
    const EvalCtx = struct {
        a: []const f32,
        diag_a: []const f64,
        rhs_adj: []const f64,
        d: []const f64,
        n: usize,
        out: *[16]f64,
    };
    const nt_e = if (k_orig >= 128) workerCount(k_orig / 32) else 1;
    runParallel(nt_e, EvalCtx{ .a = a_mat, .diag_a = diag_a, .rhs_adj = rhs_adj, .d = delta_m, .n = k_orig, .out = &partials }, struct {
        fn run(c: EvalCtx, tid: usize, n_t: usize) void {
            var acc: f64 = 0.0;
            var i: usize = tid;
            while (i < c.n) : (i += n_t) {
                const di = c.d[i];
                const aii = c.diag_a[i];
                if (di != 0.0) {
                    acc += di * di * aii + 2.0 * di * (aii - c.rhs_adj[i]);
                }
                const row = c.a[i * c.n ..][0..i];
                var off_acc: f64 = 0.0;
                for (row, c.d[0..i]) |aij_f32, dj| {
                    const coeff = di * dj + di + dj;
                    if (coeff != 0.0) off_acc += @as(f64, aij_f32) * coeff;
                }
                acc += 2.0 * off_acc;
            }
            c.out[tid] = acc;
        }
    }.run);

    var delta_q: f64 = 0.0;
    for (0..nt_e) |t| delta_q += partials[t];
    if (!std.math.isFinite(delta_q) or delta_q >= 0.0) return false;

    @memcpy(suh[0..k_pad], suh_new[0..k_pad]);
    @memcpy(out_eff_mu[0..k_pad], eff_mu[0..k_pad]);
    return true;
}
