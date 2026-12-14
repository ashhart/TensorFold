//! Multi-threaded tiled FP64 Hessian FWHT rotation and fused AMX FP32 sgemm refit + error metrics.
const std = @import("std");
const builtin = @import("builtin");
const params = @import("params.zig");
const scales = @import("scales.zig");

const hadamard_dim: usize = params.hadamard_dim;
const inv_sqrt_128_f64: f64 = 1.0 / @sqrt(@as(f64, hadamard_dim));

extern "c" fn @"cblas_sgemm$NEWLAPACK"(
    order: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: [*]const f32,
    lda: c_int,
    b: [*]const f32,
    ldb: c_int,
    beta: f32,
    c: [*]f32,
    ldc: c_int,
) void;

fn sgemmKn(h_kk: []const f32, mat: []const f32, out: []f32, k: usize, n: usize) void {
    const ki: c_int = @intCast(k);
    const ni: c_int = @intCast(n);
    @"cblas_sgemm$NEWLAPACK"(101, 111, 111, ki, ni, ki, 1.0, h_kk.ptr, ki, mat.ptr, ni, 0.0, out.ptr, ni);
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
            // Fall back to executing remaining slices on the calling thread if spawn fails.
            for (tid..n_threads) |rem| func(ctx, rem, n_threads);
            break;
        };
        spawned += 1;
    }
    func(ctx, 0, n_threads);
    for (threads[0..spawned]) |t| t.join();
}

/// Multi-threaded tiled SIMD FP64 H_rot = H_K @ diag(suh) @ H @ diag(suh) @ H_K (exact butterfly order).
pub fn rotateHessianParallel(h_kk: []const f64, suh: []const f16, k: usize, out_h_rot: []f64) void {
    std.debug.assert(k % hadamard_dim == 0);
    std.debug.assert(h_kk.len == k * k and out_h_rot.len == k * k and suh.len == k);
    if (k < 512) {
        scales.rotateHessian(h_kk, suh, k, out_h_rot);
        return;
    }

    var su_f64_stack: [16384]f64 = undefined;
    if (k > su_f64_stack.len) {
        scales.rotateHessian(h_kk, suh, k, out_h_rot);
        return;
    }
    const su_f64 = su_f64_stack[0..k];
    for (su_f64, suh) |*d, s| d.* = @floatCast(s);

    const n_threads = workerCount(k / hadamard_dim);

    // Pass 1: fused scale + row-wise 128-pt FWHT across row partitions.
    const RowCtx = struct { h: []const f64, su: []const f64, out: []f64, k: usize };
    runParallel(n_threads, RowCtx{ .h = h_kk, .su = su_f64, .out = out_h_rot, .k = k }, struct {
        fn run(c: RowCtx, tid: usize, nt: usize) void {
            const r0 = (tid * c.k) / nt;
            const r1 = ((tid + 1) * c.k) / nt;
            const blocks = c.k / hadamard_dim;
            const Vec = @Vector(4, f64);
            for (r0..r1) |r| {
                const sr_v: Vec = @splat(c.su[r]);
                const src_row = c.h[r * c.k ..][0..c.k];
                const dst_row = c.out[r * c.k ..][0..c.k];
                var col: usize = 0;
                while (col + 4 <= c.k) : (col += 4) {
                    const hv: Vec = src_row[col..][0..4].*;
                    const scv: Vec = c.su[col..][0..4].*;
                    dst_row[col..][0..4].* = hv * (sr_v * scv);
                }
                for (0..blocks) |b| {
                    scales.fwht128InPlaceF64(dst_row[b * hadamard_dim ..][0..hadamard_dim]);
                }
            }
        }
    }.run);

    // Pass 2: cache-tiled 128x16 SIMD column-wise FWHT (avoids 64 KiB stride cache-set conflicts).
    const ColCtx = struct { out: []f64, k: usize };
    const col_tiles = k / 16;
    runParallel(workerCount(col_tiles), ColCtx{ .out = out_h_rot, .k = k }, struct {
        fn run(c: ColCtx, tid: usize, nt: usize) void {
            const t0 = (tid * (c.k / 16)) / nt;
            const t1 = ((tid + 1) * (c.k / 16)) / nt;
            const row_blocks = c.k / hadamard_dim;
            const Vec = @Vector(4, f64);
            const scale_v: Vec = @splat(inv_sqrt_128_f64);
            var tile: [hadamard_dim][4]Vec = undefined;

            for (t0..t1) |ct| {
                const c_base = ct * 16;
                for (0..row_blocks) |rb| {
                    const r0 = rb * hadamard_dim;
                    for (0..hadamard_dim) |i| {
                        const row = c.out[(r0 + i) * c.k + c_base ..];
                        inline for (0..4) |v| tile[i][v] = row[v * 4 ..][0..4].*;
                    }
                    var len: usize = 1;
                    while (len < hadamard_dim) : (len <<= 1) {
                        const step = len << 1;
                        var i: usize = 0;
                        while (i < hadamard_dim) : (i += step) {
                            for (0..len) |j| {
                                inline for (0..4) |v| {
                                    const a = tile[i + j][v];
                                    const b = tile[i + j + len][v];
                                    tile[i + j][v] = a + b;
                                    tile[i + j + len][v] = a - b;
                                }
                            }
                        }
                    }
                    for (0..hadamard_dim) |i| {
                        const row = c.out[(r0 + i) * c.k + c_base ..];
                        inline for (0..4) |v| row[v * 4 ..][0..4].* = tile[i][v] * scale_v;
                    }
                }
            }
        }
    }.run);

    // Pass 3: tiled parallel exact symmetrization in 32x32 blocks.
    const sym_blocks = k / 32;
    const SymCtx = struct { out: []f64, k: usize, nb: usize };
    runParallel(workerCount(sym_blocks), SymCtx{ .out = out_h_rot, .k = k, .nb = sym_blocks }, struct {
        fn run(c: SymCtx, tid: usize, nt: usize) void {
            var bi: usize = tid;
            while (bi < c.nb) : (bi += nt) {
                const r0 = bi * 32;
                // Diagonal 32x32 block.
                for (0..32) |dr| {
                    const r = r0 + dr;
                    for (dr + 1..32) |dc| {
                        const col = r0 + dc;
                        const avg = 0.5 * (c.out[r * c.k + col] + c.out[col * c.k + r]);
                        c.out[r * c.k + col] = avg;
                        c.out[col * c.k + r] = avg;
                    }
                }
                // Off-diagonal 32x32 blocks (bi < bj).
                for (bi + 1..c.nb) |bj| {
                    const c0 = bj * 32;
                    for (0..32) |dr| {
                        const r = r0 + dr;
                        for (0..32) |dc| {
                            const col = c0 + dc;
                            const avg = 0.5 * (c.out[r * c.k + col] + c.out[col * c.k + r]);
                            c.out[r * c.k + col] = avg;
                            c.out[col * c.k + r] = avg;
                        }
                    }
                }
            }
        }
    }.run);
}

/// Parallel FP64 -> FP32 conversion for Hessian upload into GPU shared memory.
pub fn convertF64ToF32Parallel(src: []const f64, dst: []f32) void {
    std.debug.assert(src.len == dst.len);
    const CastCtx = struct { src: []const f64, dst: []f32 };
    runParallel(workerCount(src.len / 65536), CastCtx{ .src = src, .dst = dst }, struct {
        fn run(c: CastCtx, tid: usize, nt: usize) void {
            const start = (tid * c.src.len) / nt;
            const end = ((tid + 1) * c.src.len) / nt;
            for (c.dst[start..end], c.src[start..end]) |*d, s| d.* = @floatCast(s);
        }
    }.run);
}

/// Fused AMX FP32 sgemm svh refit + Hessian error metrics (2 sgemms instead of 3 dgemms).
pub fn refitAndMetricsBlas(
    gpa: std.mem.Allocator,
    w_orig: []const f32,
    w_hat: []f32,
    svh: []f16,
    k: usize,
    n: usize,
    k_orig: usize,
    n_orig: usize,
    h_kk: []const f64,
    do_refit: bool,
) !scales.ErrorMetrics {
    const h_f32 = try gpa.alloc(f32, k * k);
    defer gpa.free(h_f32);
    convertF64ToF32Parallel(h_kk, h_f32);

    const hw_hat = try gpa.alloc(f32, k * n);
    defer gpa.free(hw_hat);
    sgemmKn(h_f32, w_hat, hw_hat, k, n);

    const hw = try gpa.alloc(f32, k * n);
    defer gpa.free(hw);
    sgemmKn(h_f32, w_orig, hw, k, n);

    return refitAndMetricsFromHw(gpa, w_orig, w_hat, hw_hat, hw, svh, k, n, k_orig, n_orig, do_refit);
}

/// Fused svh refit + error metrics given precomputed `hw_hat = H @ W_hat` and `hw = H @ W_orig`.
pub fn refitAndMetricsFromHw(
    gpa: std.mem.Allocator,
    w_orig: []const f32,
    w_hat: []f32,
    hw_hat: []f32,
    hw: []const f32,
    svh: []f16,
    k: usize,
    n: usize,
    k_orig: usize,
    n_orig: usize,
    do_refit: bool,
) !scales.ErrorMetrics {
    if (do_refit) {
        const num = try gpa.alloc(f64, n);
        defer gpa.free(num);
        const den = try gpa.alloc(f64, n);
        defer gpa.free(den);
        @memset(num, 0.0);
        @memset(den, 0.0);
        const nt = workerCount(n / 64);
        const DotCtx = struct { w: []const f32, wh: []const f32, hwh: []const f32, num: []f64, den: []f64, k: usize, n: usize };
        runParallel(nt, DotCtx{ .w = w_orig, .wh = w_hat, .hwh = hw_hat, .num = num, .den = den, .k = k, .n = n }, struct {
            fn run(c: DotCtx, tid: usize, n_t: usize) void {
                const c0 = (tid * c.n) / n_t;
                const c1 = ((tid + 1) * c.n) / n_t;
                for (0..c.k) |r| {
                    const row_off = r * c.n;
                    for (c0..c1) |col| {
                        const p: f64 = c.hwh[row_off + col];
                        c.num[col] += @as(f64, c.w[row_off + col]) * p;
                        c.den[col] += @as(f64, c.wh[row_off + col]) * p;
                    }
                }
            }
        }.run);

        const ratios = try gpa.alloc(f32, n);
        defer gpa.free(ratios);
        var any_changed = false;
        for (0..n) |c| {
            ratios[c] = 1.0;
            if (!std.math.isFinite(num[c]) or !std.math.isFinite(den[c]) or den[c] <= 1.0e-18 or num[c] <= 0.0) continue;
            const old_f64: f64 = @floatCast(svh[c]);
            if (old_f64 == 0.0) continue;
            const raw_new = old_f64 * std.math.clamp(num[c] / den[c], 0.25, 4.0);
            const mag = std.math.clamp(@abs(raw_new), 1.0e-4, 65000.0);
            const new_f16: f16 = @floatCast(if (raw_new < 0.0) -mag else mag);
            const ratio: f32 = @floatCast(@as(f64, @floatCast(new_f16)) / old_f64);
            svh[c] = new_f16;
            ratios[c] = ratio;
            if (ratio != 1.0) any_changed = true;
        }
        if (any_changed) {
            const ScaleCtx = struct { wh: []f32, hwh: []f32, ratios: []const f32, k: usize, n: usize };
            runParallel(workerCount(k / 64), ScaleCtx{ .wh = w_hat, .hwh = hw_hat, .ratios = ratios, .k = k, .n = n }, struct {
                fn run(c: ScaleCtx, tid: usize, n_t: usize) void {
                    const r0 = (tid * c.k) / n_t;
                    const r1 = ((tid + 1) * c.k) / n_t;
                    for (r0..r1) |r| {
                        const off = r * c.n;
                        for (0..c.n) |col| {
                            const sc = c.ratios[col];
                            c.wh[off + col] *= sc;
                            c.hwh[off + col] *= sc;
                        }
                    }
                }
            }.run);
        }
    }

    var partials: [16][4]f64 = @splat(.{ 0.0, 0.0, 0.0, 0.0 });
    const nt_m = workerCount(k / 64);
    const MetCtx = struct { w: []const f32, wh: []const f32, hw: []const f32, hwh: []const f32, k: usize, n: usize, ko: usize, no: usize, out: *[16][4]f64 };
    runParallel(nt_m, MetCtx{ .w = w_orig, .wh = w_hat, .hw = hw, .hwh = hw_hat, .k = k, .n = n, .ko = k_orig, .no = n_orig, .out = &partials }, struct {
        fn run(c: MetCtx, tid: usize, n_t: usize) void {
            const r0 = (tid * c.k) / n_t;
            const r1 = ((tid + 1) * c.k) / n_t;
            var sig_sq: f64 = 0.0;
            var err_sq: f64 = 0.0;
            var h_num: f64 = 0.0;
            var h_den: f64 = 0.0;
            for (r0..r1) |r| {
                const off = r * c.n;
                const active_r = r < c.ko;
                for (0..c.no) |col| {
                    const wv: f64 = c.w[off + col];
                    const whv: f64 = c.wh[off + col];
                    const dv = wv - whv;
                    if (active_r) {
                        sig_sq += wv * wv;
                        err_sq += dv * dv;
                    }
                    const hwv: f64 = c.hw[off + col];
                    const hdv: f64 = hwv - @as(f64, c.hwh[off + col]);
                    h_num += dv * hdv;
                    h_den += wv * hwv;
                }
            }
            c.out[tid] = .{ sig_sq, err_sq, h_num, h_den };
        }
    }.run);

    var sig_sq: f64 = 0.0;
    var err_sq: f64 = 0.0;
    var h_num: f64 = 0.0;
    var h_den: f64 = 0.0;
    for (0..nt_m) |t| {
        sig_sq += partials[t][0];
        err_sq += partials[t][1];
        h_num += partials[t][2];
        h_den += partials[t][3];
    }
    const rel_err = if (sig_sq > 0.0) @sqrt(err_sq / sig_sq) else 0.0;
    const snr_db: f64 = if (err_sq > 1.0e-30 and sig_sq > 0.0)
        10.0 * @log10(sig_sq / err_sq)
    else if (sig_sq > 0.0)
        120.0
    else
        0.0;
    const proxy_err = if (h_den > 0.0) @sqrt(@max(h_num, 0.0) / h_den) else rel_err;
    return .{ .rel_err = rel_err, .proxy_err = proxy_err, .snr_db = snr_db };
}

/// Multi-threaded data-free svh refit + error metrics (H = I) avoiding single-threaded full-matrix scans.
pub fn refitAndMetricsDataFreeParallel(
    gpa: std.mem.Allocator,
    w_orig: []const f32,
    w_hat: []f32,
    svh: []f16,
    k: usize,
    n: usize,
    k_orig: usize,
    n_orig: usize,
    do_refit: bool,
) !scales.ErrorMetrics {
    if (do_refit) {
        const num = try gpa.alloc(f64, n);
        defer gpa.free(num);
        const den = try gpa.alloc(f64, n);
        defer gpa.free(den);
        @memset(num, 0.0);
        @memset(den, 0.0);
        const nt = workerCount(n / 64);
        const DotCtx = struct { w: []const f32, wh: []const f32, num: []f64, den: []f64, k: usize, n: usize };
        runParallel(nt, DotCtx{ .w = w_orig, .wh = w_hat, .num = num, .den = den, .k = k, .n = n }, struct {
            fn run(c: DotCtx, tid: usize, n_t: usize) void {
                const c0 = (tid * c.n) / n_t;
                const c1 = ((tid + 1) * c.n) / n_t;
                for (0..c.k) |r| {
                    const row_off = r * c.n;
                    for (c0..c1) |col| {
                        const whv: f64 = c.wh[row_off + col];
                        c.num[col] += @as(f64, c.w[row_off + col]) * whv;
                        c.den[col] += whv * whv;
                    }
                }
            }
        }.run);

        const ratios = try gpa.alloc(f32, n);
        defer gpa.free(ratios);
        var any_changed = false;
        for (0..n) |c| {
            ratios[c] = 1.0;
            if (!std.math.isFinite(num[c]) or !std.math.isFinite(den[c]) or den[c] <= 1.0e-18 or num[c] <= 0.0) continue;
            const old_f64: f64 = @floatCast(svh[c]);
            if (old_f64 == 0.0) continue;
            const raw_new = old_f64 * std.math.clamp(num[c] / den[c], 0.25, 4.0);
            const mag = std.math.clamp(@abs(raw_new), 1.0e-4, 65000.0);
            const new_f16: f16 = @floatCast(if (raw_new < 0.0) -mag else mag);
            const ratio: f32 = @floatCast(@as(f64, @floatCast(new_f16)) / old_f64);
            svh[c] = new_f16;
            ratios[c] = ratio;
            if (ratio != 1.0) any_changed = true;
        }
        if (any_changed) {
            const ScaleCtx = struct { wh: []f32, ratios: []const f32, k: usize, n: usize };
            runParallel(workerCount(k / 64), ScaleCtx{ .wh = w_hat, .ratios = ratios, .k = k, .n = n }, struct {
                fn run(c: ScaleCtx, tid: usize, n_t: usize) void {
                    const r0 = (tid * c.k) / n_t;
                    const r1 = ((tid + 1) * c.k) / n_t;
                    for (r0..r1) |r| {
                        const off = r * c.n;
                        for (0..c.n) |col| c.wh[off + col] *= c.ratios[col];
                    }
                }
            }.run);
        }
    }

    var partials: [16][2]f64 = @splat(.{ 0.0, 0.0 });
    const nt_m = workerCount(k_orig / 64);
    const MetCtx = struct { w: []const f32, wh: []const f32, n: usize, ko: usize, no: usize, out: *[16][2]f64 };
    runParallel(nt_m, MetCtx{ .w = w_orig, .wh = w_hat, .n = n, .ko = k_orig, .no = n_orig, .out = &partials }, struct {
        fn run(c: MetCtx, tid: usize, n_t: usize) void {
            const r0 = (tid * c.ko) / n_t;
            const r1 = ((tid + 1) * c.ko) / n_t;
            var sig_sq: f64 = 0.0;
            var err_sq: f64 = 0.0;
            for (r0..r1) |r| {
                const off = r * c.n;
                for (0..c.no) |col| {
                    const wv: f64 = c.w[off + col];
                    const dv = wv - @as(f64, c.wh[off + col]);
                    sig_sq += wv * wv;
                    err_sq += dv * dv;
                }
            }
            c.out[tid] = .{ sig_sq, err_sq };
        }
    }.run);

    var sig_sq: f64 = 0.0;
    var err_sq: f64 = 0.0;
    for (0..nt_m) |t| {
        sig_sq += partials[t][0];
        err_sq += partials[t][1];
    }
    const rel_err = if (sig_sq > 0.0) @sqrt(err_sq / sig_sq) else 0.0;
    const snr_db: f64 = if (err_sq > 1.0e-30 and sig_sq > 0.0)
        10.0 * @log10(sig_sq / err_sq)
    else if (sig_sq > 0.0)
        120.0
    else
        0.0;
    return .{ .rel_err = rel_err, .proxy_err = rel_err, .snr_db = snr_db };
}

/// Multi-threaded FP32 slice copy for large unified-memory weight and Hessian buffers.
pub fn memcpyF32Parallel(dst: []f32, src: []const f32) void {
    std.debug.assert(dst.len == src.len);
    if (src.len < 262144) {
        @memcpy(dst, src);
        return;
    }
    const Ctx = struct { dst: []f32, src: []const f32 };
    runParallel(workerCount(src.len / 262144), Ctx{ .dst = dst, .src = src }, struct {
        fn run(c: Ctx, tid: usize, n_t: usize) void {
            const s0 = (tid * c.src.len) / n_t;
            const s1 = ((tid + 1) * c.src.len) / n_t;
            @memcpy(c.dst[s0..s1], c.src[s0..s1]);
        }
    }.run);
}

/// Multi-threaded SIMD replacement for scales.computeScales (single pass over w_kn).
pub fn computeScalesParallel(gpa: std.mem.Allocator, w_kn: []const f32, k: usize, n: usize, codebook: params.Codebook, out_scales: bool, seed: u64) !scales.Scales {
    if (k * n < 262144 or !out_scales) return scales.computeScales(gpa, w_kn, k, n, codebook, out_scales, seed);
    if (k == 0 or n == 0 or k % hadamard_dim != 0 or n % hadamard_dim != 0 or w_kn.len != try std.math.mul(usize, k, n)) return error.InvalidShape;

    const suh = try gpa.alloc(f16, k);
    errdefer gpa.free(suh);
    const svh = try gpa.alloc(f16, n);
    errdefer gpa.free(svh);
    const su_sign = try gpa.alloc(f32, k);
    defer gpa.free(su_sign);
    const sv_sign = try gpa.alloc(f32, n);
    defer gpa.free(sv_sign);
    scales.rademacherSigns(seed, 1, su_sign);
    scales.rademacherSigns(seed, 2, sv_sign);

    const col_sq = try gpa.alloc(f64, n);
    defer gpa.free(col_sq);
    var bad = std.atomic.Value(bool).init(false);
    const Ctx = struct { w: []const f32, col_sq: []f64, k: usize, n: usize, bad: *std.atomic.Value(bool) };
    runParallel(workerCount(n / 64), Ctx{ .w = w_kn, .col_sq = col_sq, .k = k, .n = n, .bad = &bad }, struct {
        fn run(c: Ctx, tid: usize, n_t: usize) void {
            const c0 = (tid * c.n) / n_t;
            const c1 = ((tid + 1) * c.n) / n_t;
            @memset(c.col_sq[c0..c1], 0.0);
            for (0..c.k) |r| {
                if (c.bad.load(.monotonic)) return;
                for (c.w[r * c.n + c0 .. r * c.n + c1], c.col_sq[c0..c1]) |v, *acc| {
                    if (!std.math.isFinite(v)) {
                        c.bad.store(true, .monotonic);
                        return;
                    }
                    const d: f64 = v;
                    acc.* += d * d;
                }
            }
        }
    }.run);
    if (bad.load(.monotonic)) return error.NonFiniteWeight;

    var total_sq: f64 = 0.0;
    for (col_sq) |s| total_sq += s;
    const min_f16: f64 = 1.0e-4;
    const max_f16: f64 = 65000.0;
    const target_rms = params.codebookRms(codebook);
    const inv_k = 1.0 / @as(f64, @floatFromInt(k));
    const inv_kn = 1.0 / @as(f64, @floatFromInt(k * n));
    const global_rms = @sqrt(total_sq * inv_kn);
    if (!std.math.isFinite(global_rms) or global_rms <= 1.0e-15) {
        for (suh, su_sign) |*d, s| d.* = @floatCast(s);
        for (svh, sv_sign) |*d, s| d.* = @floatCast(if (s < 0.0) -min_f16 else min_f16);
        return .{ .suh = suh, .svh = svh };
    }
    const raw_global = global_rms / target_rms;
    const u_mag: f64 = if (raw_global < 1.0e-3 or raw_global > 1.0e3) std.math.clamp(@sqrt(raw_global), min_f16, max_f16) else 1.0;
    for (suh, su_sign) |*d, s| d.* = @floatCast(if (s < 0.0) -u_mag else u_mag);
    const actual_u_mag = @abs(@as(f64, @floatCast(suh[0])));
    const sv_mag = try gpa.alloc(f64, n);
    defer gpa.free(sv_mag);
    var active_cols: usize = 0;
    for (0..n) |c| {
        const c_rms = @sqrt(col_sq[c] * inv_k);
        sv_mag[c] = if (c_rms > 1.0e-12) blk: {
            active_cols += 1;
            break :blk (c_rms / target_rms) / actual_u_mag;
        } else min_f16;
    }
    if (active_cols > 0) {
        var scaled_sq: f64 = 0.0;
        for (0..n) |c| {
            const s = std.math.clamp(sv_mag[c], min_f16, max_f16) * actual_u_mag;
            scaled_sq += col_sq[c] / (s * s);
        }
        const cur_rms = @sqrt(scaled_sq * inv_kn);
        if (cur_rms > 1.0e-12 and std.math.isFinite(cur_rms)) {
            const adj = cur_rms / target_rms;
            for (0..n) |c| if (col_sq[c] > 0.0) {
                sv_mag[c] *= adj;
            };
        }
    }
    for (svh, sv_sign, sv_mag) |*d, s, m| d.* = @floatCast(if (s < 0.0) -std.math.clamp(m, min_f16, max_f16) else std.math.clamp(m, min_f16, max_f16));
    return .{ .suh = suh, .svh = svh };
}
