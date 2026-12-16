//! Fast FP32 Cholesky (Accelerate on macOS, SIMD blocked on Linux/Windows) + block-LDL^T feedback solver.
const std = @import("std");
const builtin = @import("builtin");
const params = @import("params.zig");
const block_order = @import("block_order.zig");

const block_size: usize = params.tile_dim;

extern "c" fn @"spotrf$NEWLAPACK"(
    uplo: *const u8,
    n: *const c_int,
    a: [*]f32,
    lda: *const c_int,
    info: *c_int,
) void;

fn choleskyUpperF32(wf: []f32, k: usize) bool {
    if (builtin.os.tag == .macos) {
        if (k > std.math.maxInt(c_int)) return false;
        const uplo: u8 = 'L';
        const n: c_int = @intCast(k);
        const lda: c_int = n;
        var info: c_int = 0;
        @"spotrf$NEWLAPACK"(&uplo, &n, wf.ptr, &lda, &info);
        return info == 0;
    }
    return choleskyUpperF32Portable(wf, k);
}

fn choleskyUpperF32Portable(wf: []f32, k: usize) bool {
    const Vec = @Vector(8, f32);
    const panel: usize = 64;
    const cpus = if (builtin.single_threaded) 1 else (std.Thread.getCpuCount() catch 1);
    const max_t = @min(cpus, 16);
    var p: usize = 0;
    while (p < k) : (p += panel) {
        const bs = @min(panel, k - p);
        const p_end = p + bs;
        // 1. Factor diagonal block [p..p_end, p..p_end] in-place.
        for (p..p_end) |i| {
            const d = wf[i * k + i];
            if (!std.math.isFinite(d) or d <= 0.0) return false;
            const r_ii = @sqrt(d);
            wf[i * k + i] = r_ii;
            const inv: f32 = 1.0 / r_ii;
            for (i + 1..p_end) |j| wf[i * k + j] *= inv;
            for (i + 1..p_end) |r| {
                const s = wf[i * k + r];
                for (r..p_end) |j| wf[r * k + j] -= s * wf[i * k + j];
            }
        }
        if (p_end >= k) break;
        // 2. Solve top-right strip R_pp^T * R_p2 = A_p2 with SIMD vectorization.
        for (p..p_end) |i| {
            const inv_v: Vec = @splat(1.0 / wf[i * k + i]);
            const row_i = wf[i * k ..];
            var j = p_end;
            while (j + 8 <= k) : (j += 8) {
                const v: Vec = row_i[j..][0..8].*;
                row_i[j..][0..8].* = v * inv_v;
            }
            while (j < k) : (j += 1) row_i[j] *= 1.0 / wf[i * k + i];
            for (i + 1..p_end) |r| {
                const s = row_i[r];
                const sv: Vec = @splat(s);
                const row_r = wf[r * k ..];
                j = p_end;
                while (j + 8 <= k) : (j += 8) {
                    const vr: Vec = row_r[j..][0..8].*;
                    const vi: Vec = row_i[j..][0..8].*;
                    row_r[j..][0..8].* = vr - sv * vi;
                }
                while (j < k) : (j += 1) row_r[j] -= s * row_i[j];
            }
        }
        // 3. Parallel SIMD trailing SYRK: A_22 -= R_p2^T * R_p2 over upper triangle.
        const rem = k - p_end;
        const nt = if (rem >= 128) @min(max_t, rem / 16) else 1;
        const SyrkCtx = struct { wf: []f32, k: usize, p: usize, p_end: usize };
        const sctx = SyrkCtx{ .wf = wf, .k = k, .p = p, .p_end = p_end };
        const syrkWorker = struct {
            fn run(c: SyrkCtx, tid: usize, n_t: usize) void {
                const V = @Vector(8, f32);
                var r = c.p_end + tid;
                while (r < c.k) : (r += n_t) {
                    const row_r = c.wf[r * c.k ..];
                    var t = c.p;
                    while (t + 4 <= c.p_end) : (t += 4) {
                        const r0 = c.wf[(t + 0) * c.k ..];
                        const r1 = c.wf[(t + 1) * c.k ..];
                        const r2 = c.wf[(t + 2) * c.k ..];
                        const r3 = c.wf[(t + 3) * c.k ..];
                        const s0: V = @splat(r0[r]);
                        const s1: V = @splat(r1[r]);
                        const s2: V = @splat(r2[r]);
                        const s3: V = @splat(r3[r]);
                        var j = r;
                        while (j + 8 <= c.k) : (j += 8) {
                            var acc: V = row_r[j..][0..8].*;
                            acc -= s0 * @as(V, r0[j..][0..8].*);
                            acc -= s1 * @as(V, r1[j..][0..8].*);
                            acc -= s2 * @as(V, r2[j..][0..8].*);
                            acc -= s3 * @as(V, r3[j..][0..8].*);
                            row_r[j..][0..8].* = acc;
                        }
                        while (j < c.k) : (j += 1) {
                            row_r[j] -= r0[r] * r0[j] + r1[r] * r1[j] + r2[r] * r2[j] + r3[r] * r3[j];
                        }
                    }
                    while (t < c.p_end) : (t += 1) {
                        const rt = c.wf[t * c.k ..];
                        const st = rt[r];
                        const sv: V = @splat(st);
                        var j = r;
                        while (j + 8 <= c.k) : (j += 8) {
                            const vr: V = row_r[j..][0..8].*;
                            const vt: V = rt[j..][0..8].*;
                            row_r[j..][0..8].* = vr - sv * vt;
                        }
                        while (j < c.k) : (j += 1) row_r[j] -= st * rt[j];
                    }
                }
            }
        }.run;
        if (nt <= 1) {
            syrkWorker(sctx, 0, 1);
        } else {
            var threads: [16]std.Thread = undefined;
            var spawned: usize = 0;
            for (1..nt) |tid| {
                threads[spawned] = std.Thread.spawn(.{}, syrkWorker, .{ sctx, tid, nt }) catch {
                    syrkWorker(sctx, tid, nt);
                    continue;
                };
                spawned += 1;
            }
            syrkWorker(sctx, 0, nt);
            for (threads[0..spawned]) |th| th.join();
        }
    }
    return true;
}

/// Fast FP32 Accelerate NEWLAPACK Cholesky + block-LDL^T U directly from GPU-rotated FP32 H_rot.
pub fn trySolveBlockLdlF32Direct(
    h_rot_in: []const f32,
    work_f32: []f32,
    u_out: []f32,
    k: usize,
    init_damp: f64,
) bool {
    return trySolveBlockLdlF32DirectWithWeights(h_rot_in, work_f32, u_out, null, k, init_damp);
}

/// Fast FP32 Accelerate NEWLAPACK Cholesky + block-LDL^T U optionally extracting intra-tile row weights.
pub fn trySolveBlockLdlF32DirectWithWeights(
    h_rot_in: []const f32,
    work_f32: []f32,
    u_out: []f32,
    row_weights_opt: ?[]f32,
    k: usize,
    init_damp: f64,
) bool {
    if (k < 512 or (k % 32) != 0) return false;
    const total = k * k;
    if (h_rot_in.len != total or work_f32.len < total or u_out.len < total) return false;
    const wf = work_f32[0..total];
    const mean_diag = symmetrizeF32(h_rot_in, wf, k) orelse return false;
    if (!std.math.isFinite(mean_diag) or mean_diag <= 0.0) return false;
    const diag_add: f32 = @floatCast(init_damp * mean_diag);
    for (0..k) |i| wf[i * k + i] += diag_add;

    if (!choleskyUpperF32(wf, k)) return false;

    const min_piv: f32 = @floatCast(1.0e-4 * @sqrt(mean_diag));
    for (0..k) |i| {
        const d = wf[i * k + i];
        if (!std.math.isFinite(d) or d <= min_piv) return false;
    }
    if (!buildFeedbackUF32Into(wf, u_out[0..total], k)) return false;
    if (row_weights_opt) |rw| block_order.extractIntraTileWeights(f32, wf, rw, k);
    return true;
}

fn symmetrizeF32(src: []const f32, dst: []f32, k: usize) ?f64 {
    const nb = k / 32;
    const cpus = if (builtin.single_threaded) 1 else (std.Thread.getCpuCount() catch 1);
    const nt = @min(@min(cpus, 16), nb);
    var bad = std.atomic.Value(bool).init(false);
    var diag_sums: [16]f64 = @splat(0.0);
    const Ctx = struct { src: []const f32, dst: []f32, k: usize, nb: usize, bad: *std.atomic.Value(bool), ds: *[16]f64 };
    const ctx = Ctx{ .src = src, .dst = dst, .k = k, .nb = nb, .bad = &bad, .ds = &diag_sums };
    const worker = struct {
        fn run(c: Ctx, tid: usize, n_t: usize) void {
            var local_diag: f64 = 0.0;
            var bi: usize = tid;
            while (bi < c.nb) : (bi += n_t) {
                if (c.bad.load(.monotonic)) return;
                const r0 = bi * 32;
                for (0..32) |dr| {
                    const r = r0 + dr;
                    const d = c.src[r * c.k + r];
                    if (!std.math.isFinite(d)) {
                        c.bad.store(true, .monotonic);
                        return;
                    }
                    c.dst[r * c.k + r] = d;
                    local_diag += d;
                    for (dr + 1..32) |dc| {
                        const col = r0 + dc;
                        const a = c.src[r * c.k + col];
                        const b = c.src[col * c.k + r];
                        if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
                            c.bad.store(true, .monotonic);
                            return;
                        }
                        c.dst[r * c.k + col] = 0.5 * (a + b);
                    }
                }
                for (bi + 1..c.nb) |bj| {
                    const c0 = bj * 32;
                    var blk_ab: [32][32]f32 = undefined;
                    var blk_ba: [32][32]f32 = undefined;
                    for (0..32) |dr| {
                        const row_a = c.src[(r0 + dr) * c.k + c0 ..][0..32];
                        const row_b = c.src[(c0 + dr) * c.k + r0 ..][0..32];
                        for (0..32) |dc| {
                            const a = row_a[dc];
                            const b = row_b[dc];
                            if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
                                c.bad.store(true, .monotonic);
                                return;
                            }
                            blk_ab[dr][dc] = a;
                            blk_ba[dr][dc] = b;
                        }
                    }
                    for (0..32) |dr| {
                        const dst_a = c.dst[(r0 + dr) * c.k + c0 ..][0..32];
                        for (0..32) |dc| {
                            dst_a[dc] = 0.5 * (blk_ab[dr][dc] + blk_ba[dc][dr]);
                        }
                    }
                }
            }
            c.ds[tid] = local_diag;
        }
    }.run;
    var threads: [16]std.Thread = undefined;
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
    if (bad.load(.monotonic)) return null;
    var total_diag: f64 = 0.0;
    for (0..nt) |t| total_diag += diag_sums[t];
    return total_diag / @as(f64, @floatFromInt(k));
}

/// Fast FP32 Accelerate NEWLAPACK Cholesky + block-LDL^T U; returns true on a healthy well-conditioned solve.
pub fn trySolveBlockLdlF32Fast(
    h_rot_in: []const f64,
    work_f32: []f32,
    u_out: []f32,
    k: usize,
    init_damp: f64,
) bool {
    return trySolveBlockLdlF32FastWithWeights(h_rot_in, work_f32, u_out, null, k, init_damp);
}

/// Fast FP32 Accelerate NEWLAPACK Cholesky + block-LDL^T U optionally extracting intra-tile row weights.
pub fn trySolveBlockLdlF32FastWithWeights(
    h_rot_in: []const f64,
    work_f32: []f32,
    u_out: []f32,
    row_weights_opt: ?[]f32,
    k: usize,
    init_damp: f64,
) bool {
    if (k < 512 or (k % 32) != 0) return false;
    const total = k * k;
    if (h_rot_in.len != total or work_f32.len < total or u_out.len < total) return false;
    const wf = work_f32[0..total];
    const mean_diag = symmetrizeToF32(h_rot_in, wf, k) orelse return false;
    if (!std.math.isFinite(mean_diag) or mean_diag <= 0.0) return false;
    const diag_add: f32 = @floatCast(init_damp * mean_diag);
    for (0..k) |i| wf[i * k + i] += diag_add;

    if (!choleskyUpperF32(wf, k)) return false;

    const min_piv: f32 = @floatCast(1.0e-4 * @sqrt(mean_diag));
    for (0..k) |i| {
        const d = wf[i * k + i];
        if (!std.math.isFinite(d) or d <= min_piv) return false;
    }
    if (!buildFeedbackUF32Into(wf, u_out[0..total], k)) return false;
    if (row_weights_opt) |rw| block_order.extractIntraTileWeights(f32, wf, rw, k);
    return true;
}

fn symmetrizeToF32(src: []const f64, dst: []f32, k: usize) ?f64 {
    const nb = k / 32;
    const cpus = if (builtin.single_threaded) 1 else (std.Thread.getCpuCount() catch 1);
    const nt = @min(@min(cpus, 16), nb);
    var bad = std.atomic.Value(bool).init(false);
    var diag_sums: [16]f64 = @splat(0.0);
    const Ctx = struct { src: []const f64, dst: []f32, k: usize, nb: usize, bad: *std.atomic.Value(bool), ds: *[16]f64 };
    const ctx = Ctx{ .src = src, .dst = dst, .k = k, .nb = nb, .bad = &bad, .ds = &diag_sums };
    const worker = struct {
        fn run(c: Ctx, tid: usize, n_t: usize) void {
            var local_diag: f64 = 0.0;
            var bi: usize = tid;
            while (bi < c.nb) : (bi += n_t) {
                if (c.bad.load(.monotonic)) return;
                const r0 = bi * 32;
                for (0..32) |dr| {
                    const r = r0 + dr;
                    const d = c.src[r * c.k + r];
                    if (!std.math.isFinite(d)) {
                        c.bad.store(true, .monotonic);
                        return;
                    }
                    c.dst[r * c.k + r] = @floatCast(d);
                    local_diag += d;
                    for (dr + 1..32) |dc| {
                        const col = r0 + dc;
                        const a = c.src[r * c.k + col];
                        const b = c.src[col * c.k + r];
                        if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
                            c.bad.store(true, .monotonic);
                            return;
                        }
                        c.dst[r * c.k + col] = @floatCast(0.5 * (a + b));
                    }
                }
                for (bi + 1..c.nb) |bj| {
                    const c0 = bj * 32;
                    var blk_ab: [32][32]f32 = undefined;
                    var blk_ba: [32][32]f32 = undefined;
                    for (0..32) |dr| {
                        const row_a = c.src[(r0 + dr) * c.k + c0 ..][0..32];
                        const row_b = c.src[(c0 + dr) * c.k + r0 ..][0..32];
                        for (0..32) |dc| {
                            const a = row_a[dc];
                            const b = row_b[dc];
                            if (!std.math.isFinite(a) or !std.math.isFinite(b)) {
                                c.bad.store(true, .monotonic);
                                return;
                            }
                            blk_ab[dr][dc] = @floatCast(a);
                            blk_ba[dr][dc] = @floatCast(b);
                        }
                    }
                    for (0..32) |dr| {
                        const dst_a = c.dst[(r0 + dr) * c.k + c0 ..][0..32];
                        for (0..32) |dc| {
                            dst_a[dc] = 0.5 * (blk_ab[dr][dc] + blk_ba[dc][dr]);
                        }
                    }
                }
            }
            c.ds[tid] = local_diag;
        }
    }.run;
    var threads: [16]std.Thread = undefined;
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
    if (bad.load(.monotonic)) return null;
    var total_diag: f64 = 0.0;
    for (0..nt) |t| total_diag += diag_sums[t];
    return total_diag / @as(f64, @floatFromInt(k));
}

fn buildFeedbackUF32Into(r_mat: []const f32, u_f32: []f32, k: usize) bool {
    const num_blocks = k / block_size;
    const cpus = if (builtin.single_threaded) 1 else (std.Thread.getCpuCount() catch 1);
    const nt = @min(@min(cpus, 16), num_blocks);
    var bad = std.atomic.Value(bool).init(false);
    const Ctx = struct { r_mat: []const f32, u_f32: []f32, k: usize, nb: usize, bad: *std.atomic.Value(bool) };
    const ctx = Ctx{ .r_mat = r_mat, .u_f32 = u_f32, .k = k, .nb = num_blocks, .bad = &bad };
    const worker = struct {
        fn run(c: Ctx, tid: usize, n_t: usize) void {
            const Vec = @Vector(8, f32);
            var b: usize = tid;
            while (b < c.nb) : (b += n_t) {
                if (c.bad.load(.monotonic)) return;
                const r_base = b * block_size;
                const c_start = (b + 1) * block_size;
                for (0..block_size) |row_i| {
                    const r = r_base + row_i;
                    @memset(c.u_f32[r * c.k ..][0..c_start], 0.0);
                    c.u_f32[r * c.k + r] = 1.0;
                }
                if (b + 1 >= c.nb) continue;
                const cols = c.k - c_start;
                var i: usize = block_size;
                while (i > 0) {
                    i -= 1;
                    const r = r_base + i;
                    const inv_diag: f32 = 1.0 / c.r_mat[r * c.k + r];
                    const dst = c.u_f32[r * c.k + c_start ..][0..cols];
                    @memcpy(dst, c.r_mat[r * c.k + c_start ..][0..cols]);
                    for (i + 1..block_size) |m| {
                        const coeff_v: Vec = @splat(c.r_mat[r * c.k + r_base + m]);
                        const below = c.u_f32[(r_base + m) * c.k + c_start ..][0..cols];
                        var col: usize = 0;
                        while (col + 8 <= cols) : (col += 8) {
                            const dv: Vec = dst[col..][0..8].*;
                            const bv: Vec = below[col..][0..8].*;
                            dst[col..][0..8].* = dv - coeff_v * bv;
                        }
                        while (col < cols) : (col += 1) dst[col] -= c.r_mat[r * c.k + r_base + m] * below[col];
                    }
                    const inv_v: Vec = @splat(inv_diag);
                    var col: usize = 0;
                    while (col + 8 <= cols) : (col += 8) {
                        dst[col..][0..8].* = dst[col..][0..8].* * inv_v;
                    }
                    while (col < cols) : (col += 1) dst[col] *= inv_diag;
                    for (dst) |v| {
                        if (!std.math.isFinite(v) or @abs(v) > 16.0) {
                            c.bad.store(true, .monotonic);
                            return;
                        }
                    }
                }
            }
        }
    }.run;
    var threads: [16]std.Thread = undefined;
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
    return !bad.load(.monotonic);
}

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
    try std.testing.expect(trySolveBlockLdlF32DirectWithWeights(h, work, u_acc, rw, k, 0.01));
    for (rw) |w| try std.testing.expect(std.math.isFinite(w) and w >= 0.25 and w <= 4.0);

    // Repeat through portable Cholesky directly with NaN-poisoned scratch.
    @memset(work, std.math.nan(f32));
    const md = symmetrizeF32(h, work, k) orelse return error.TestUnexpectedResult;
    const add: f32 = @floatCast(0.01 * md);
    for (0..k) |i| work[i * k + i] += add;
    try std.testing.expect(choleskyUpperF32Portable(work, k));
    try std.testing.expect(buildFeedbackUF32Into(work, u_port, k));
    for (u_acc, u_port) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-4);
}
