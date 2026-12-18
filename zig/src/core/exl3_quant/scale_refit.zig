//! Closed-form Hessian-weighted suh refit, FP32 Cholesky solver, and shared scale-opt helpers.
const std = @import("std");
const builtin = @import("builtin");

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

pub const min_f16_scale: f64 = 1.0e-4;
pub const max_f16_scale: f64 = 65000.0;

pub fn clampScaleF16(sign: f32, mag: f64) f16 {
    const clamped = std.math.clamp(mag, min_f16_scale, max_f16_scale);
    const val: f64 = if (sign < 0.0) -clamped else clamped;
    return @floatCast(val);
}

pub fn workerCount(work_items: usize) usize {
    if (builtin.single_threaded or work_items <= 1) return 1;
    const cpus = std.Thread.getCpuCount() catch 1;
    return @min(@min(cpus, 16), work_items);
}

pub fn runParallel(n_threads: usize, ctx: anytype, comptime func: fn (@TypeOf(ctx), usize, usize) void) void {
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

/// Closed-form Hessian-weighted suh refit; commits FP16 suh only when quadratic objective strictly drops.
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

    // Symmetric A = H * G in both triangles; Cholesky leaves strict lower untouched for rollback check.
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

    // Exact quadratic delta q(1+d)-q(1) using untouched strict lower A_unreg and diag_a (cancellation-free).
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
