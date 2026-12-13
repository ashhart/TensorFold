//! Stock-EXL3 scale optimization: doubly-balanced suh/svh, per-128-col clip guard, salience & Fisher tilts.
const std = @import("std");
const builtin = @import("builtin");
const params = @import("params.zig");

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

/// Doubly-balanced pre-quant scales: column RMS into svh (unit mean), then post-svh row RMS into suh.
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
) !struct { suh: []f16, svh: []f16 } {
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
    const ColCtx = struct { w: []const f32, col_sq: []f64, k: usize, n: usize, bad: *std.atomic.Value(bool) };
    runParallel(if (k * n >= 262144) workerCount(n / 64) else 1, ColCtx{ .w = w_kn, .col_sq = col_sq, .k = k, .n = n, .bad = &bad }, struct {
        fn run(c: ColCtx, tid: usize, n_t: usize) void {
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
    var sum_crms: f64 = 0.0;
    const c_rms = try gpa.alloc(f64, n);
    defer gpa.free(c_rms);
    for (0..n) |c| {
        c_rms[c] = @sqrt(col_sq[c] * inv_k);
        sum_crms += c_rms[c];
    }
    const mean_crms = sum_crms / @as(f64, @floatFromInt(n));
    if (!std.math.isFinite(mean_crms) or mean_crms <= 1.0e-15) {
        for (suh, su_sign) |*d, s| d.* = clampScaleF16(s, min_f16_scale);
        for (svh, sv_sign) |*d, s| d.* = @floatCast(s);
        return .{ .suh = suh, .svh = svh };
    }

    // Step 1: Normalized output column scales in svh (mean ~ 1.0, or +/-1 if !out_scales).
    const inv_sv_sq = try gpa.alloc(f64, n);
    defer gpa.free(inv_sv_sq);
    for (0..n) |c| {
        if (!out_scales) {
            svh[c] = @floatCast(sv_sign[c]);
            inv_sv_sq[c] = 1.0;
        } else if (c_rms[c] > 1.0e-12) {
            const norm_s = c_rms[c] / mean_crms;
            svh[c] = clampScaleF16(sv_sign[c], norm_s);
            const actual: f64 = @floatCast(svh[c]);
            inv_sv_sq[c] = 1.0 / (actual * actual);
        } else {
            svh[c] = clampScaleF16(sv_sign[c], 0.1);
            inv_sv_sq[c] = 0.0;
        }
    }

    // Optional Fisher output-channel sensitivity tilt on svh[0..n_orig]: shrinks |svh[c]| on high-Fisher cols.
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
                const actual: f64 = @floatCast(svh[c]);
                inv_sv_sq[c] = 1.0 / (actual * actual);
            }
        }
    };

    // Step 2: Row RMS of W @ diag(svh)^-1 folded into suh / target_scale (doubly-balanced!).
    const row_sq = try gpa.alloc(f64, k);
    defer gpa.free(row_sq);
    const RowCtx = struct { w: []const f32, inv_sv_sq: []const f64, row_sq: []f64, k: usize, n: usize };
    runParallel(if (k * n >= 262144) workerCount(k / 64) else 1, RowCtx{ .w = w_kn, .inv_sv_sq = inv_sv_sq, .row_sq = row_sq, .k = k, .n = n }, struct {
        fn run(c: RowCtx, tid: usize, n_t: usize) void {
            const r0 = (tid * c.k) / n_t;
            const r1 = ((tid + 1) * c.k) / n_t;
            for (r0..r1) |r| {
                var acc: f64 = 0.0;
                const row = c.w[r * c.n ..][0..c.n];
                for (row, c.inv_sv_sq) |v, isv| {
                    const d: f64 = v;
                    acc += d * d * isv;
                }
                c.row_sq[r] = acc;
            }
        }
    }.run);

    const inv_n = 1.0 / @as(f64, @floatFromInt(n));
    const target_scale = if (codebook == .inst3) params.codebookRms(codebook) else exl3_codebook_scale;
    var sum_rrms: f64 = 0.0;
    var active_r: usize = 0;
    for (0..k) |r| {
        const rr = @sqrt(row_sq[r] * inv_n);
        if (rr > 1.0e-12) {
            sum_rrms += rr;
            active_r += 1;
        }
    }
    const mean_rrms = if (active_r > 0) sum_rrms / @as(f64, @floatFromInt(active_r)) else mean_crms;
    // Keep |suh| centered near 1.0 so runtime half(FWHT(x * suh)) never hits FP16 subnormals; put global RMS in svh.
    const row_floor = @max(0.1 * mean_rrms, 1.0e-12);
    const inv_mean_rrms = 1.0 / @max(mean_rrms, 1.0e-12);
    const global_sv = mean_rrms / target_scale;
    for (0..k) |r| {
        const rr = @sqrt(row_sq[r] * inv_n);
        const eff_rr = if (rr > row_floor) rr else row_floor;
        suh[r] = clampScaleF16(su_sign[r], eff_rr * inv_mean_rrms);
    }
    for (0..n) |c| {
        const cur: f64 = @floatCast(svh[c]);
        svh[c] = clampScaleF16(sv_sign[c], @abs(cur) * global_sv);
    }
    return .{ .suh = suh, .svh = svh };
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
    if (@abs(g_best - 1.0) <= 0.005) return;
    const inv_g: f64 = 1.0 / @as(f64, g_best);
    for (w_rot) |*v| v.* *= g_best;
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
