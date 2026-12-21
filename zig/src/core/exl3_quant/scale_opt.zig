//! Stock-EXL3 scale optimization: Sinkhorn doubly-balanced suh/svh, Hessian suh refit, clip guard, salience & Fisher tilts.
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

/// Doubly-balanced (suh, svh) pre-quantization scales returned by Sinkhorn balancing.
pub const BalancedScales = struct { suh: []f16, svh: []f16 };

/// Doubly-balanced pre-quant scales via 3 Sinkhorn row/column RMS balancing iterations.
pub fn computeDoublyBalancedScales(
    gpa: std.mem.Allocator,
    w_kn: []const f32,
    k: usize,
    n: usize,
    n_orig: usize,
    codebook: params.Codebook,
    out_scales: bool,
    out_sens: ?[]const f32,
    svh_gamma: f32,
    seed: u64,
) !BalancedScales {
    return computeDoublyBalancedScalesWeighted(gpa, w_kn, k, n, k, n_orig, codebook, out_scales, null, 0.0, out_sens, svh_gamma, seed);
}

/// Doubly-balanced pre-quant scales via 3 Sinkhorn passes with optional Hessian row & Fisher col tilts.
pub fn computeDoublyBalancedScalesWeighted(
    gpa: std.mem.Allocator,
    w_kn: []const f32,
    k: usize,
    n: usize,
    k_orig: usize,
    n_orig: usize,
    codebook: params.Codebook,
    out_scales: bool,
    h_diag: ?[]const f64,
    suh_alpha: f32,
    out_sens: ?[]const f32,
    svh_gamma: f32,
    seed: u64,
) !BalancedScales {
    const scales = @import("scales.zig");
    if (k == 0 or n == 0 or k % hadamard_dim != 0 or n % hadamard_dim != 0) return error.InvalidShape;
    if (w_kn.len != try std.math.mul(usize, k, n)) return error.InvalidShape;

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
    const ColInitCtx = struct { w: []const f32, col_sq: []f64, k: usize, n: usize, bad: *std.atomic.Value(bool) };
    runParallel(if (k * n >= 262144) workerCount(n / 64) else 1, ColInitCtx{ .w = w_kn, .col_sq = col_sq, .k = k, .n = n, .bad = &bad }, struct {
        fn run(c: ColInitCtx, tid: usize, n_t: usize) void {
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

    const inv_k = 1.0 / @as(f64, @floatFromInt(k));
    const inv_n = 1.0 / @as(f64, @floatFromInt(n));
    var sum_crms: f64 = 0.0;
    const c_rms = try gpa.alloc(f64, n);
    defer gpa.free(c_rms);
    for (0..n) |c| {
        c_rms[c] = @sqrt(col_sq[c] * inv_k);
        sum_crms += c_rms[c];
    }
    const init_mean_crms = sum_crms / @as(f64, @floatFromInt(n));
    if (!std.math.isFinite(init_mean_crms) or init_mean_crms <= 1.0e-15) {
        for (suh, su_sign) |*d, s| d.* = clampScaleF16(s, min_f16_scale);
        for (svh, sv_sign) |*d, s| d.* = @floatCast(s);
        return .{ .suh = suh, .svh = svh };
    }

    // Optional Fisher output-channel sensitivity tilt on svh[0..n_orig] (preserved across Sinkhorn iterations).
    const col_tilt = try gpa.alloc(f64, n);
    defer gpa.free(col_tilt);
    @memset(col_tilt, 1.0);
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
            var log_sum: f64 = 0.0;
            for (0..n_orig) |c| {
                const tv = std.math.clamp(std.math.pow(f64, @max(s_f64[c], 1.0e-30) / med_s, -g_f64), 0.5, 2.0);
                col_tilt[c] = tv;
                log_sum += @log(tv);
            }
            const geo_mean = @exp(log_sum / @as(f64, @floatFromInt(n_orig)));
            for (0..n_orig) |c| col_tilt[c] /= geo_mean;
        }
    };

    // Optional Hessian-salience row tilt on suh[0..k_orig] (preserved across Sinkhorn iterations).
    const row_tilt = try gpa.alloc(f64, k);
    defer gpa.free(row_tilt);
    @memset(row_tilt, 1.0);
    if (suh_alpha > 0.0 and k_orig > 0) if (h_diag) |hd| {
        if (hd.len != k_orig) return error.InvalidShape;
        const med_h = try positiveMedian(gpa, hd);
        if (med_h > 1.0e-12) {
            const a_f64: f64 = suh_alpha;
            var log_sum: f64 = 0.0;
            for (0..k_orig) |r| {
                const tv = std.math.clamp(std.math.pow(f64, @max(hd[r], 1.0e-12) / med_h, -a_f64), 0.5, 2.0);
                row_tilt[r] = tv;
                log_sum += @log(tv);
            }
            const geo_mean = @exp(log_sum / @as(f64, @floatFromInt(k_orig)));
            for (0..k_orig) |r| row_tilt[r] /= geo_mean;
        }
    };

    const sv_mag = try gpa.alloc(f64, n);
    defer gpa.free(sv_mag);
    const inv_sv_sq = try gpa.alloc(f64, n);
    defer gpa.free(inv_sv_sq);
    const row_sq = try gpa.alloc(f64, k);
    defer gpa.free(row_sq);
    const inv_su_sq = try gpa.alloc(f64, k);
    defer gpa.free(inv_su_sq);
    @memset(inv_su_sq, 1.0);

    const n_iters: usize = if (out_scales) 3 else 1;
    var mean_rrms: f64 = init_mean_crms;
    var row_floor: f64 = @max(0.1 * init_mean_crms, 1.0e-12);

    const ColSinkCtx = struct { w: []const f32, isu: []const f64, col_sq: []f64, k: usize, n: usize };
    const RowSinkCtx = struct { w: []const f32, isv: []const f64, row_sq: []f64, k: usize, n: usize };

    for (0..n_iters) |iter| {
        // Column update: column RMS of diag(suh)^-1 @ W, preserving Fisher col_tilt.
        if (iter > 0) {
            runParallel(if (k * n >= 262144) workerCount(n / 64) else 1, ColSinkCtx{ .w = w_kn, .isu = inv_su_sq, .col_sq = col_sq, .k = k, .n = n }, struct {
                fn run(c: ColSinkCtx, tid: usize, n_t: usize) void {
                    const c0 = (tid * c.n) / n_t;
                    const c1 = ((tid + 1) * c.n) / n_t;
                    @memset(c.col_sq[c0..c1], 0.0);
                    for (0..c.k) |r| {
                        const isu = c.isu[r];
                        if (isu == 0.0) continue;
                        for (c.w[r * c.n + c0 .. r * c.n + c1], c.col_sq[c0..c1]) |v, *acc| {
                            const d: f64 = v;
                            acc.* += d * d * isu;
                        }
                    }
                }
            }.run);
        }

        var iter_sum_c: f64 = 0.0;
        var active_c: usize = 0;
        for (0..n) |c| {
            c_rms[c] = @sqrt(col_sq[c] * inv_k);
            if (c_rms[c] > 1.0e-12) {
                iter_sum_c += c_rms[c];
                active_c += 1;
            }
        }
        const mean_c = if (active_c > 0) iter_sum_c / @as(f64, @floatFromInt(active_c)) else init_mean_crms;
        if (!std.math.isFinite(mean_c) or mean_c <= 1.0e-15) break;

        for (0..n) |c| {
            if (!out_scales) {
                sv_mag[c] = 1.0;
                inv_sv_sq[c] = 1.0;
            } else if (c_rms[c] > 1.0e-12) {
                const s = std.math.clamp((c_rms[c] / mean_c) * col_tilt[c], min_f16_scale, max_f16_scale);
                sv_mag[c] = s;
                inv_sv_sq[c] = 1.0 / (s * s);
            } else {
                sv_mag[c] = 0.1;
                inv_sv_sq[c] = 0.0;
            }
        }

        // Row update: row RMS of W @ diag(sv_mag)^-1, keeping |suh| centered near 1.0.
        runParallel(if (k * n >= 262144) workerCount(k / 64) else 1, RowSinkCtx{ .w = w_kn, .isv = inv_sv_sq, .row_sq = row_sq, .k = k, .n = n }, struct {
            fn run(c: RowSinkCtx, tid: usize, n_t: usize) void {
                const r0 = (tid * c.k) / n_t;
                const r1 = ((tid + 1) * c.k) / n_t;
                for (r0..r1) |r| {
                    var acc: f64 = 0.0;
                    const row = c.w[r * c.n ..][0..c.n];
                    for (row, c.isv) |v, isv| {
                        const d: f64 = v;
                        acc += d * d * isv;
                    }
                    c.row_sq[r] = acc;
                }
            }
        }.run);

        var sum_rrms: f64 = 0.0;
        var active_r: usize = 0;
        for (0..k) |r| {
            const rr = @sqrt(row_sq[r] * inv_n);
            if (rr > 1.0e-12) {
                sum_rrms += rr;
                active_r += 1;
            }
        }
        mean_rrms = if (active_r > 0) sum_rrms / @as(f64, @floatFromInt(active_r)) else mean_c;
        row_floor = @max(0.1 * mean_rrms, 1.0e-12);
        const inv_mean_rrms = 1.0 / @max(mean_rrms, 1.0e-12);

        if (iter + 1 < n_iters) {
            for (0..k) |r| {
                const rr = @sqrt(row_sq[r] * inv_n);
                if (rr > 1.0e-12) {
                    const u_norm = std.math.clamp(@max(rr, row_floor) * inv_mean_rrms * row_tilt[r], min_f16_scale, max_f16_scale);
                    inv_su_sq[r] = 1.0 / (u_norm * u_norm);
                } else {
                    inv_su_sq[r] = 0.0;
                }
            }
        }
    }

    // Keep |suh| centered near 1.0 so runtime half(FWHT(x * suh)) never hits FP16 subnormals; put global RMS in svh.
    const target_scale = if (codebook == .inst3) params.codebookRms(codebook) else exl3_codebook_scale;
    const inv_mean_rrms = 1.0 / @max(mean_rrms, 1.0e-12);
    const global_sv = mean_rrms / target_scale;
    for (0..k) |r| {
        const rr = @sqrt(row_sq[r] * inv_n);
        const eff_rr = if (rr > row_floor) rr else row_floor;
        suh[r] = clampScaleF16(su_sign[r], eff_rr * inv_mean_rrms * row_tilt[r]);
    }
    for (0..n) |c| {
        svh[c] = clampScaleF16(sv_sign[c], sv_mag[c] * global_sv);
    }
    return .{ .suh = suh, .svh = svh };
}

/// Fast check on GPU-reduced per-group [max_abs_bits, max_tile_rms_bits] (len >= 2 * n_groups).
/// Returns true iff any 128-col group exceeds the guardRotatedClipGroups threshold (or is non-finite).
pub fn clipStatsNeedGuard(stats_bits: []const u32, n_groups: usize, codebook: params.Codebook) bool {
    const max_peak = 1.65 * params.codebookMax(codebook);
    const max_rms = 1.45 * params.codebookRms(codebook);
    for (0..n_groups) |g| {
        const max_abs: f64 = @as(f32, @bitCast(stats_bits[2 * g]));
        const max_tile_rms: f64 = @as(f32, @bitCast(stats_bits[2 * g + 1]));
        if (!std.math.isFinite(max_abs) or !std.math.isFinite(max_tile_rms)) return true;
        const guard = @max(1.0, @max(max_abs / max_peak, max_tile_rms / max_rms));
        if (guard > 1.05 or !std.math.isFinite(guard)) return true;
    }
    return false;
}

/// Guards rotated weights per 128-column Hadamard group so localized outliers never crush normal columns.
pub fn guardRotatedClipGroups(w_rot: []f32, svh: []f16, k: usize, n: usize, codebook: params.Codebook) bool {
    std.debug.assert(k % hadamard_dim == 0 and n % hadamard_dim == 0);
    std.debug.assert(w_rot.len == k * n and svh.len == n);
    const n_groups = n / hadamard_dim;
    const k_blocks = k / hadamard_dim;
    const cb_rms = params.codebookRms(codebook);
    const cb_max = params.codebookMax(codebook);
    const inv_tile = 1.0 / @as(f64, @floatFromInt(hadamard_dim * hadamard_dim));
    // Allow normal exl3_codebook_scale (~1.25x) operating point without false-triggering clip guard.
    const max_peak = 1.65 * cb_max;
    const max_rms = 1.45 * cb_rms;

    var any_changed = std.atomic.Value(bool).init(false);
    const Ctx = struct { w: []f32, svh: []f16, k: usize, n: usize, kb: usize, ng: usize, mp: f64, mr: f64, it: f64, ch: *std.atomic.Value(bool) };
    const ctx = Ctx{ .w = w_rot, .svh = svh, .k = k, .n = n, .kb = k_blocks, .ng = n_groups, .mp = max_peak, .mr = max_rms, .it = inv_tile, .ch = &any_changed };
    runParallel(if (k * n >= 262144) workerCount(n_groups) else 1, ctx, struct {
        fn run(c: Ctx, tid: usize, n_t: usize) void {
            var g: usize = tid;
            while (g < c.ng) : (g += n_t) {
                const c0 = g * hadamard_dim;
                var max_abs: f64 = 0.0;
                var max_tile_rms: f64 = 0.0;
                for (0..c.kb) |kb| {
                    const r0 = kb * hadamard_dim;
                    var sum_sq: f64 = 0.0;
                    for (0..hadamard_dim) |dr| {
                        for (c.w[(r0 + dr) * c.n + c0 ..][0..hadamard_dim]) |v| {
                            const av: f64 = @abs(v);
                            if (av > max_abs) max_abs = av;
                            sum_sq += av * av;
                        }
                    }
                    const rms = @sqrt(sum_sq * c.it);
                    if (rms > max_tile_rms) max_tile_rms = rms;
                }
                const guard = @max(1.0, @max(max_abs / c.mp, max_tile_rms / c.mr));
                if (guard <= 1.05 or !std.math.isFinite(guard)) continue;
                const sv_grp = c.svh[c0 .. c0 + hadamard_dim];
                var max_svh: f64 = 0.0;
                for (sv_grp) |s| max_svh = @max(max_svh, @abs(@as(f64, @floatCast(s))));
                const eff_g = if (max_svh > 0.0) @min(guard, max_f16_scale / max_svh) else 1.0;
                if (eff_g <= 1.05) continue;
                for (sv_grp) |*s| {
                    const cur: f64 = @floatCast(s.*);
                    s.* = clampScaleF16(if (cur < 0.0) -1.0 else 1.0, @abs(cur) * eff_g);
                }
                const inv_g: f32 = @floatCast(1.0 / eff_g);
                for (0..c.k) |r| {
                    for (c.w[r * c.n + c0 ..][0..hadamard_dim]) |*v| v.* *= inv_g;
                }
                c.ch.store(true, .monotonic);
            }
        }
    }.run);
    return any_changed.load(.monotonic);
}

fn positiveMedian(gpa: std.mem.Allocator, vals: []const f64) !f64 {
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

/// Optional Hessian-salience tilt on suh[0..k_orig]: shrinks |suh[r]| on high-Hessian rows.
pub fn applySuhSalience(gpa: std.mem.Allocator, suh: []f16, k_orig: usize, h_diag: []const f64, alpha: f32) !void {
    if (alpha <= 0.0 or k_orig == 0) return;
    const med_h = try positiveMedian(gpa, h_diag);
    if (med_h <= 1.0e-12) return;
    const a_f64: f64 = alpha;
    const scales_r = try gpa.alloc(f64, k_orig);
    defer gpa.free(scales_r);
    var log_sum: f64 = 0.0;
    for (0..k_orig) |r| {
        const clamped = std.math.clamp(std.math.pow(f64, @max(h_diag[r], 1.0e-12) / med_h, -a_f64), 0.5, 2.0);
        scales_r[r] = clamped;
        log_sum += @log(clamped);
    }
    const geo_mean = @exp(log_sum / @as(f64, @floatFromInt(k_orig)));
    for (0..k_orig) |r| {
        const cur: f64 = @floatCast(suh[r]);
        suh[r] = clampScaleF16(if (cur < 0.0) -1.0 else 1.0, @abs(cur) * (scales_r[r] / geo_mean));
    }
}

/// Scales rotated weights by g_best and applies 1/g_best to svh (leaves suh and H_rot unchanged).
pub fn applyGlobalScale(w_rot: []f32, svh: []f16, svh_f32: []f32, g_best: f32) void {
    if (!std.math.isFinite(g_best) or @abs(g_best - 1.0) <= 0.005) return;
    const inv_g: f64 = 1.0 / @as(f64, g_best);
    const ScaleCtx = struct { w: []f32, g: f32 };
    const nt = if (w_rot.len >= 262144) workerCount(w_rot.len / 65536) else 1;
    runParallel(nt, ScaleCtx{ .w = w_rot, .g = g_best }, struct {
        fn run(c: ScaleCtx, tid: usize, n_t: usize) void {
            const s0 = (tid * c.w.len) / n_t;
            const s1 = ((tid + 1) * c.w.len) / n_t;
            const Vec = @Vector(8, f32);
            const gv: Vec = @splat(c.g);
            var i = s0;
            while (i + 8 <= s1) : (i += 8) {
                const v: Vec = c.w[i..][0..8].*;
                c.w[i..][0..8].* = v * gv;
            }
            while (i < s1) : (i += 1) c.w[i] *= c.g;
        }
    }.run);
    for (svh, svh_f32) |*s, *sf| {
        const cur: f64 = @floatCast(s.*);
        const mag = std.math.clamp(@abs(cur) * inv_g, min_f16_scale, max_f16_scale);
        s.* = @floatCast(if (cur < 0.0) -mag else mag);
        sf.* = @floatCast(s.*);
    }
}

/// Scales rotated weights per 128-column Hadamard group by g_scales[g] and divides svh group by g_scales[g].
pub fn applyGroupScales(w_rot: []f32, svh: []f16, svh_f32: []f32, k: usize, n: usize, g_scales: []const f32) void {
    const n_groups = n / hadamard_dim;
    std.debug.assert(g_scales.len == n_groups and svh.len == n and svh_f32.len == n and w_rot.len == k * n);
    var any = false;
    for (g_scales, 0..) |gb, g| {
        if (!std.math.isFinite(gb) or @abs(gb - 1.0) <= 0.005) continue;
        any = true;
        const c0 = g * hadamard_dim;
        const inv_g: f64 = 1.0 / @as(f64, gb);
        for (0..hadamard_dim) |dc| {
            const c = c0 + dc;
            const cur: f64 = @floatCast(svh[c]);
            const mag = std.math.clamp(@abs(cur) * inv_g, min_f16_scale, max_f16_scale);
            svh[c] = @floatCast(if (cur < 0.0) -mag else mag);
            svh_f32[c] = @floatCast(svh[c]);
        }
    }
    if (!any) return;
    const Ctx = struct { w: []f32, gs: []const f32, k: usize, n: usize, ng: usize };
    runParallel(if (k * n >= 262144) workerCount(k / 64) else 1, Ctx{ .w = w_rot, .gs = g_scales, .k = k, .n = n, .ng = n_groups }, struct {
        fn run(c: Ctx, tid: usize, n_t: usize) void {
            const r0 = (tid * c.k) / n_t;
            const r1 = ((tid + 1) * c.k) / n_t;
            for (r0..r1) |r| {
                const row = c.w[r * c.n ..][0..c.n];
                for (0..c.ng) |g| {
                    const gb = c.gs[g];
                    if (!std.math.isFinite(gb) or @abs(gb - 1.0) <= 0.005) continue;
                    for (row[g * hadamard_dim ..][0..hadamard_dim]) |*v| v.* *= gb;
                }
            }
        }
    }.run);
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

fn choleskySolveUpperF32Portable(a_mat: []f32, b: []f32, n: usize) bool {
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

/// Closed-form Hessian-weighted suh refit solving (H * (W_hat W_hat^T)) m = diag(H W W_hat^T).
/// Monotonically commits FP16-rounded suh only if exact quadratic objective strictly decreases.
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

    // Form symmetric Hadamard product A[i, j] = H[i, j] * G[i, j] in both triangles.
    // Cholesky ('L' col-major = upper row-major) leaves strict lower row-major untouched for exact rollback check.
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

    // Exact cancellation-free quadratic check using untouched strict lower triangle of A_unreg + diag_a:
    // q(1 + d) - q(1) = sum_i (d_i^2 * A_ii + 2 * d_i * (A_ii - rhs_adj_i))
    //                 + 2 * sum_{i=1..k_orig-1} sum_{j=0..i-1} A_ij * (d_i * d_j + d_i + d_j).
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

test "computeDoublyBalancedScalesWeighted keeps Sinkhorn balance under Hessian row salience" {
    const gpa = std.testing.allocator;
    const k: usize = 128;
    const n: usize = 128;
    const w = try gpa.alloc(f32, k * n);
    defer gpa.free(w);
    const h_diag = try gpa.alloc(f64, k);
    defer gpa.free(h_diag);
    var prng = std.Random.DefaultPrng.init(0x51A1_E0CE);
    for (0..k) |r| {
        h_diag[r] = if (r < 32) 100.0 else 1.0;
        for (0..n) |c| {
            const col_scale: f64 = if (c < 32) 4.0 else 0.5;
            w[r * n + c] = @floatCast(prng.random().floatNorm(f64) * 0.04 * col_scale);
        }
    }
    const sc = try computeDoublyBalancedScalesWeighted(gpa, w, k, n, k, n, .mul1, true, h_diag, 0.2, null, 0.0, 42);
    defer gpa.free(sc.suh);
    defer gpa.free(sc.svh);
    var hi_sum: f64 = 0.0;
    var lo_sum: f64 = 0.0;
    for (0..32) |r| hi_sum += @abs(@as(f64, @floatCast(sc.suh[r])));
    for (32..k) |r| lo_sum += @abs(@as(f64, @floatCast(sc.suh[r])));
    try std.testing.expect((hi_sum / 32.0) < (lo_sum / @as(f64, k - 32)) * 0.8);

    // Zero-alpha weighted call must match unweighted computeDoublyBalancedScales bit-for-bit.
    const sc_base = try computeDoublyBalancedScales(gpa, w, k, n, n, .mul1, true, null, 0.0, 42);
    defer gpa.free(sc_base.suh);
    defer gpa.free(sc_base.svh);
    const sc_zero = try computeDoublyBalancedScalesWeighted(gpa, w, k, n, k, n, .mul1, true, h_diag, 0.0, null, 0.0, 42);
    defer gpa.free(sc_zero.suh);
    defer gpa.free(sc_zero.svh);
    try std.testing.expectEqualSlices(f16, sc_base.suh, sc_zero.suh);
    try std.testing.expectEqualSlices(f16, sc_base.svh, sc_zero.svh);

    // clipStatsNeedGuard must cleanly accept safe stats and flag peak/RMS/non-finite violations.
    var safe_bits = [_]u32{ @bitCast(@as(f32, 1.0)), @bitCast(@as(f32, 0.5)), @bitCast(@as(f32, 2.0)), @bitCast(@as(f32, 1.0)) };
    try std.testing.expect(!clipStatsNeedGuard(&safe_bits, 2, .mul1));
    safe_bits[2] = @bitCast(@as(f32, 100.0));
    try std.testing.expect(clipStatsNeedGuard(&safe_bits, 2, .mul1));
    safe_bits[2] = @bitCast(@as(f32, 1.0));
    safe_bits[3] = @bitCast(std.math.inf(f32));
    try std.testing.expect(clipStatsNeedGuard(&safe_bits, 2, .mul1));
}
