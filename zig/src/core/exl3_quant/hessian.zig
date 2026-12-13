//! FP64 Hessian damping, Cholesky (Accelerate on macOS + pure-Zig fallback), and block-LDL^T U.
const std = @import("std");
const builtin = @import("builtin");
const params = @import("params.zig");
const scales = @import("scales.zig");
const block_order = @import("block_order.zig");

const block_size: usize = params.tile_dim;
const max_damp_retries: usize = 10;
/// Reject LDLQ feedback entries |U_ij| > 16 on non-final retries to prevent feedback runaway.
const max_u_abs: f64 = 16.0;

/// Result of adaptive block-LDL^T factorization of rotated Hessian H_rot.
pub const LdlResult = struct {
    /// Row-major [k, k] f32 block-unit-upper-triangular feedback matrix U (null when data_free).
    u: ?[]f32,
    k: usize,
    damp_used: f64,
    data_free: bool,

    pub fn deinit(self: *LdlResult, gpa: std.mem.Allocator) void {
        if (self.u) |buf| gpa.free(buf);
        self.* = undefined;
    }
};

/// Pads a symmetric [k_orig, k_orig] Hessian to [k_pad, k_pad] (multiple of 128).
pub fn padHessian(gpa: std.mem.Allocator, h_orig: []const f64, k_orig: usize) !struct {
    data: []f64,
    k_pad: usize,
} {
    const k_pad = try params.pad128(k_orig);
    if (h_orig.len != try std.math.mul(usize, k_orig, k_orig)) return error.InvalidShape;
    const total = try std.math.mul(usize, k_pad, k_pad);
    const out = try gpa.alloc(f64, total);
    @memset(out, 0.0);

    var diag_sum: f64 = 0.0;
    for (0..k_orig) |r| {
        @memcpy(out[r * k_pad ..][0..k_orig], h_orig[r * k_orig ..][0..k_orig]);
        diag_sum += h_orig[r * k_orig + r];
    }
    const fill_diag = if (diag_sum > 0.0 and std.math.isFinite(diag_sum))
        diag_sum / @as(f64, @floatFromInt(k_orig))
    else
        1.0;
    for (k_orig..k_pad) |i| {
        out[i * k_pad + i] = fill_diag;
    }
    return .{ .data = out, .k_pad = k_pad };
}

/// Rotates raw Hessian H by suh and Hadamard H_K, then solves for block-LDL^T feedback matrix U.
pub fn solveFromRawHessian(
    gpa: std.mem.Allocator,
    h_raw: []const f64,
    k_orig: usize,
    suh: []const f16,
    k_pad: usize,
    init_damp: f64,
) !LdlResult {
    if (k_pad % params.hadamard_dim != 0 or suh.len != k_pad) return error.InvalidShape;
    const h_pad = if (k_orig == k_pad) blk: {
        if (h_raw.len != try std.math.mul(usize, k_pad, k_pad)) return error.InvalidShape;
        break :blk h_raw;
    } else (try padHessian(gpa, h_raw, k_orig)).data;
    defer if (k_orig != k_pad) gpa.free(h_pad);

    const h_rot = try gpa.alloc(f64, try std.math.mul(usize, k_pad, k_pad));
    defer gpa.free(h_rot);
    scales.rotateHessian(h_pad, suh, k_pad, h_rot);
    return solveBlockLdl(gpa, h_rot, k_pad, init_damp);
}

/// Adaptive damped FP64 Cholesky + 16-row block-unit-upper-triangular feedback solver on H_rot.
pub fn solveBlockLdl(
    gpa: std.mem.Allocator,
    h_rot_in: []const f64,
    k: usize,
    init_damp: f64,
) !LdlResult {
    const total = try std.math.mul(usize, k, k);
    const work = try gpa.alloc(f64, total);
    defer gpa.free(work);
    return solveBlockLdlWithWork(gpa, h_rot_in, work, k, init_damp, null);
}

/// Adaptive damped FP64 Cholesky + block-LDL^T using caller-owned reusable `work` and optional `u_out` buffers.
pub fn solveBlockLdlWithWork(
    gpa: std.mem.Allocator,
    h_rot_in: []const f64,
    work: []f64,
    k: usize,
    init_damp: f64,
    u_out_opt: ?[]f32,
) !LdlResult {
    return solveBlockLdlWithWorkAndWeights(gpa, h_rot_in, work, k, init_damp, u_out_opt, null);
}

/// Adaptive damped FP64 Cholesky + block-LDL^T optionally extracting normalized intra-tile row weights.
pub fn solveBlockLdlWithWorkAndWeights(
    gpa: std.mem.Allocator,
    h_rot_in: []const f64,
    work: []f64,
    k: usize,
    init_damp: f64,
    u_out_opt: ?[]f32,
    row_weights_opt: ?[]f32,
) !LdlResult {
    if (k == 0 or k % params.hadamard_dim != 0) return error.InvalidShape;
    const total = try std.math.mul(usize, k, k);
    if (h_rot_in.len != total or work.len < total) return error.InvalidShape;
    if (!std.math.isFinite(init_damp) or init_damp <= 0.0) return error.InvalidDamping;
    const w_slice = work[0..total];

    const mean_diag = symmetrizeInto(h_rot_in, w_slice, k) orelse {
        return .{ .u = null, .k = k, .damp_used = init_damp, .data_free = true };
    };
    if (!std.math.isFinite(mean_diag) or mean_diag <= 0.0) {
        return .{ .u = null, .k = k, .damp_used = init_damp, .data_free = true };
    }

    var damp_cur = init_damp;
    var ok = false;
    var u_owned: ?[]f32 = null;
    errdefer if (u_owned) |buf| gpa.free(buf);
    if (u_out_opt) |u_dst| {
        if (u_dst.len < total) return error.InvalidShape;
    } else {
        u_owned = try gpa.alloc(f32, total);
    }
    const u_target: []f32 = if (u_out_opt) |u_dst| u_dst[0..total] else u_owned.?;

    var attempt: usize = 0;
    while (attempt <= max_damp_retries) : (attempt += 1) {
        if (attempt > 0) _ = symmetrizeInto(h_rot_in, w_slice, k);
        const diag_add = damp_cur * mean_diag;
        for (0..k) |i| w_slice[i * k + i] += diag_add;

        if (choleskyUpper(w_slice, k) and checkCholeskyDiag(w_slice, k, mean_diag)) {
            const limit: f64 = if (attempt < max_damp_retries) max_u_abs else std.math.inf(f64);
            if (try buildFeedbackUInto(gpa, w_slice, u_target, k, limit)) {
                if (row_weights_opt) |rw| block_order.extractIntraTileWeights(f64, w_slice, rw, k);
                ok = true;
                break;
            }
        }
        if (attempt < max_damp_retries) damp_cur *= 2.0;
    }

    if (!ok) {
        if (u_owned) |buf| gpa.free(buf);
        return .{ .u = null, .k = k, .damp_used = damp_cur, .data_free = true };
    }
    return .{ .u = u_owned, .k = k, .damp_used = damp_cur, .data_free = false };
}

fn symmetrizeInto(src: []const f64, dst: []f64, k: usize) ?f64 {
    if (builtin.single_threaded or k < 512) {
        var diag_sum: f64 = 0.0;
        for (0..k) |r| {
            const d = src[r * k + r];
            if (!std.math.isFinite(d)) return null;
            dst[r * k + r] = d;
            diag_sum += d;
            for (r + 1..k) |c| {
                const a = src[r * k + c];
                const b = src[c * k + r];
                if (!std.math.isFinite(a) or !std.math.isFinite(b)) return null;
                const avg = 0.5 * (a + b);
                dst[r * k + c] = avg;
                dst[c * k + r] = avg;
            }
        }
        return diag_sum / @as(f64, @floatFromInt(k));
    }
    const nb = k / 32;
    const cpus = std.Thread.getCpuCount() catch 1;
    const nt = @min(@min(cpus, 16), nb);
    var bad = std.atomic.Value(bool).init(false);
    var diag_sums: [16]f64 = @splat(0.0);
    const Ctx = struct { src: []const f64, dst: []f64, k: usize, nb: usize, bad: *std.atomic.Value(bool), ds: *[16]f64 };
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
                        const avg = 0.5 * (a + b);
                        c.dst[r * c.k + col] = avg;
                        c.dst[col * c.k + r] = avg;
                    }
                }
                for (bi + 1..c.nb) |bj| {
                    const c0 = bj * 32;
                    var blk_ab: [32][32]f64 = undefined;
                    var blk_ba: [32][32]f64 = undefined;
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
                        const dst_b = c.dst[(c0 + dr) * c.k + r0 ..][0..32];
                        for (0..32) |dc| {
                            const avg_a = 0.5 * (blk_ab[dr][dc] + blk_ba[dc][dr]);
                            dst_a[dc] = avg_a;
                            dst_b[dc] = 0.5 * (blk_ba[dr][dc] + blk_ab[dc][dr]);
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

fn checkCholeskyDiag(r_mat: []const f64, k: usize, mean_diag: f64) bool {
    const min_piv = 1.0e-12 * @sqrt(mean_diag);
    for (0..k) |i| {
        const d = r_mat[i * k + i];
        if (!std.math.isFinite(d) or d <= min_piv) return false;
    }
    return true;
}

/// Computes row-major upper-triangular R (R^T R = A) in-place using Accelerate on macOS or pure Zig.
pub fn choleskyUpper(a: []f64, k: usize) bool {
    if (builtin.os.tag == .macos) {
        return choleskyUpperAccelerate(a, k);
    }
    return choleskyUpperPure(a, k);
}

extern "c" fn @"dpotrf$NEWLAPACK"(
    uplo: *const u8,
    n: *const c_int,
    a: [*]f64,
    lda: *const c_int,
    info: *c_int,
) void;

/// Apple Accelerate NEWLAPACK dpotrf("L", ...) on symmetric row-major A writes row-major upper R.
pub fn choleskyUpperAccelerate(a: []f64, k: usize) bool {
    if (builtin.os.tag != .macos) return choleskyUpperPure(a, k);
    if (k == 0 or k > std.math.maxInt(c_int)) return false;
    const uplo: u8 = 'L';
    const n: c_int = @intCast(k);
    const lda: c_int = n;
    var info: c_int = 0;
    @"dpotrf$NEWLAPACK"(&uplo, &n, a.ptr, &lda, &info);
    return info == 0;
}

/// Pure-Zig FP64 right-looking Cholesky factorization producing row-major upper R (R^T R = A).
pub fn choleskyUpperPure(a: []f64, k: usize) bool {
    std.debug.assert(a.len == k * k);
    const Vec = @Vector(4, f64);
    for (0..k) |p| {
        const p_row = a[p * k ..][0..k];
        const diag = p_row[p];
        if (!std.math.isFinite(diag) or diag <= 0.0) return false;
        const r_pp = @sqrt(diag);
        const inv_r_pp = 1.0 / r_pp;
        p_row[p] = r_pp;
        for (p + 1..k) |j| p_row[j] *= inv_r_pp;

        for (p + 1..k) |i| {
            const r_pi = p_row[i];
            const i_row = a[i * k ..][0..k];
            const scale_v: Vec = @splat(r_pi);
            var j = i;
            while (j + 4 <= k) : (j += 4) {
                const iv: Vec = i_row[j..][0..4].*;
                const pv: Vec = p_row[j..][0..4].*;
                i_row[j..][0..4].* = iv - scale_v * pv;
            }
            while (j < k) : (j += 1) {
                i_row[j] -= r_pi * p_row[j];
            }
        }
    }
    return true;
}

fn buildFeedbackUInto(gpa: std.mem.Allocator, r_mat: []const f64, u_f32: []f32, k: usize, u_limit: f64) !bool {
    const num_blocks = k / block_size;
    if (num_blocks <= 1) {
        @memset(u_f32, 0.0);
        for (0..k) |i| u_f32[i * k + i] = 1.0;
        return true;
    }
    const cpus = if (builtin.single_threaded or k < 512) 1 else (std.Thread.getCpuCount() catch 1);
    const nt = @min(@min(cpus, 16), num_blocks);
    const all_scratch = try gpa.alloc(f64, nt * block_size * k);
    defer gpa.free(all_scratch);

    var bad = std.atomic.Value(bool).init(false);
    const Ctx = struct { r_mat: []const f64, u_f32: []f32, scratch: []f64, k: usize, nb: usize, lim: f64, bad: *std.atomic.Value(bool) };
    const ctx = Ctx{ .r_mat = r_mat, .u_f32 = u_f32, .scratch = all_scratch, .k = k, .nb = num_blocks, .lim = u_limit, .bad = &bad };
    const worker = struct {
        fn run(c: Ctx, tid: usize, n_t: usize) void {
            const Vec = @Vector(4, f64);
            const scratch = c.scratch[tid * block_size * c.k ..][0 .. block_size * c.k];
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
                    const inv_diag = 1.0 / c.r_mat[r * c.k + r];
                    const dst_f64 = scratch[i * cols ..][0..cols];
                    @memcpy(dst_f64, c.r_mat[r * c.k + c_start ..][0..cols]);
                    for (i + 1..block_size) |m| {
                        const coeff_v: Vec = @splat(c.r_mat[r * c.k + r_base + m]);
                        const below = scratch[m * cols ..][0..cols];
                        var col: usize = 0;
                        while (col + 4 <= cols) : (col += 4) {
                            const dv: Vec = dst_f64[col..][0..4].*;
                            const bv: Vec = below[col..][0..4].*;
                            dst_f64[col..][0..4].* = dv - coeff_v * bv;
                        }
                        while (col < cols) : (col += 1) dst_f64[col] -= c.r_mat[r * c.k + r_base + m] * below[col];
                    }
                    const dst_f32 = c.u_f32[r * c.k + c_start ..][0..cols];
                    for (0..cols) |col| {
                        const v = dst_f64[col] * inv_diag;
                        if (!std.math.isFinite(v) or @abs(v) > c.lim) {
                            c.bad.store(true, .monotonic);
                            return;
                        }
                        dst_f64[col] = v;
                        dst_f32[col] = @floatCast(v);
                    }
                }
            }
        }
    }.run;

    if (nt <= 1) {
        worker(ctx, 0, 1);
    } else {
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
    }
    if (bad.load(.monotonic)) {
        return false;
    }
    return true;
}

/// CPU reference for LDLQ strip update: T[0..16*b] += U[0..16*b, 16*b..16*(b+1)] @ (W_orig - W_hat).
pub fn applyLdlqUpdate(
    t_kn: []f32,
    u_kk: []const f32,
    w_orig_kn: []const f32,
    w_hat_strip: []const f32,
    k: usize,
    n: usize,
    block_idx: usize,
) void {
    const block_k = block_idx * block_size;
    std.debug.assert(block_k + block_size <= k);
    std.debug.assert(t_kn.len == k * n and w_orig_kn.len == k * n);
    std.debug.assert(u_kk.len == k * k and w_hat_strip.len == block_size * n);

    for (0..block_k) |r| {
        const t_row = t_kn[r * n ..][0..n];
        const u_slice = u_kk[r * k + block_k ..][0..block_size];
        for (0..block_size) |m| {
            const u_rm = u_slice[m];
            if (u_rm == 0.0) continue;
            const orig_row = w_orig_kn[(block_k + m) * n ..][0..n];
            const hat_row = w_hat_strip[m * n ..][0..n];
            for (0..n) |c| {
                t_row[c] += u_rm * (orig_row[c] - hat_row[c]);
            }
        }
    }
}
