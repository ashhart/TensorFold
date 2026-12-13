//! Fast macOS Accelerate FP32 NEWLAPACK Cholesky + SIMD block-LDL^T feedback solver with strict health checks.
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
    if (builtin.os.tag != .macos or k < 512 or k > std.math.maxInt(c_int)) return false;
    const total = k * k;
    if (h_rot_in.len != total or work_f32.len < total or u_out.len < total) return false;
    const wf = work_f32[0..total];
    const mean_diag = symmetrizeF32(h_rot_in, wf, k) orelse return false;
    if (!std.math.isFinite(mean_diag) or mean_diag <= 0.0) return false;
    const diag_add: f32 = @floatCast(init_damp * mean_diag);
    for (0..k) |i| wf[i * k + i] += diag_add;

    const uplo: u8 = 'L';
    const n: c_int = @intCast(k);
    const lda: c_int = n;
    var info: c_int = 0;
    @"spotrf$NEWLAPACK"(&uplo, &n, wf.ptr, &lda, &info);
    if (info != 0) return false;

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
    const nt = @min(@min(cpus, 8), nb);
    var bad = std.atomic.Value(bool).init(false);
    var diag_sums: [8]f64 = @splat(0.0);
    const Ctx = struct { src: []const f32, dst: []f32, k: usize, nb: usize, bad: *std.atomic.Value(bool), ds: *[8]f64 };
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
                        const dst_b = c.dst[(c0 + dr) * c.k + r0 ..][0..32];
                        for (0..32) |dc| {
                            dst_a[dc] = 0.5 * (blk_ab[dr][dc] + blk_ba[dc][dr]);
                            dst_b[dc] = 0.5 * (blk_ba[dr][dc] + blk_ab[dc][dr]);
                        }
                    }
                }
            }
            c.ds[tid] = local_diag;
        }
    }.run;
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
    if (builtin.os.tag != .macos or k < 512 or k > std.math.maxInt(c_int)) return false;
    const total = k * k;
    if (h_rot_in.len != total or work_f32.len < total or u_out.len < total) return false;
    const wf = work_f32[0..total];
    const mean_diag = symmetrizeToF32(h_rot_in, wf, k) orelse return false;
    if (!std.math.isFinite(mean_diag) or mean_diag <= 0.0) return false;
    const diag_add: f32 = @floatCast(init_damp * mean_diag);
    for (0..k) |i| wf[i * k + i] += diag_add;

    const uplo: u8 = 'L';
    const n: c_int = @intCast(k);
    const lda: c_int = n;
    var info: c_int = 0;
    @"spotrf$NEWLAPACK"(&uplo, &n, wf.ptr, &lda, &info);
    if (info != 0) return false;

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
                        const avg: f32 = @floatCast(0.5 * (a + b));
                        c.dst[r * c.k + col] = avg;
                        c.dst[col * c.k + r] = avg;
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
                        const dst_b = c.dst[(c0 + dr) * c.k + r0 ..][0..32];
                        for (0..32) |dc| {
                            dst_a[dc] = 0.5 * (blk_ab[dr][dc] + blk_ba[dc][dr]);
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
