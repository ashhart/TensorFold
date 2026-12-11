//! Rademacher signs, pre-quant suh/svh balancing, CPU 128-pt FWHT, svh refit, and error metrics.
const std = @import("std");
const params = @import("params.zig");

const hadamard_dim: usize = params.hadamard_dim;
const inv_sqrt_128_f64: f64 = 1.0 / @sqrt(@as(f64, hadamard_dim));
const inv_sqrt_128_f32: f32 = @floatCast(inv_sqrt_128_f64);

/// Minimum and maximum magnitudes representable as finite normal fp16 scales.
const min_f16_scale: f64 = 1.0e-4;
const max_f16_scale: f64 = 65000.0;

/// Owned fp16 input (suh) and output (svh) Hadamard scaling vectors.
pub const Scales = struct {
    suh: []f16,
    svh: []f16,

    pub fn deinit(self: *Scales, gpa: std.mem.Allocator) void {
        gpa.free(self.suh);
        gpa.free(self.svh);
        self.* = undefined;
    }
};

/// Weight-space and Hessian-weighted quantization quality metrics.
pub const ErrorMetrics = struct {
    rel_err: f64,
    proxy_err: f64,
    snr_db: f64,
};

/// Fills `out` with deterministic Rademacher signs in {-1.0, +1.0} derived from (seed, stream_id).
pub fn rademacherSigns(seed: u64, stream_id: u64, out: []f32) void {
    var prng = std.Random.SplitMix64.init(seed ^ (stream_id *% 0x9E37_79B9_7F4A_7C15));
    var bits: u64 = 0;
    var rem: u7 = 0;
    for (out) |*dst| {
        if (rem == 0) {
            bits = prng.next();
            rem = 64;
        }
        dst.* = if ((bits & 1) != 0) -1.0 else 1.0;
        bits >>= 1;
        rem -= 1;
    }
}

fn clampScaleF16(sign: f32, mag: f64) f16 {
    const clamped = std.math.clamp(mag, min_f16_scale, max_f16_scale);
    const val: f64 = if (sign < 0.0) -clamped else clamped;
    return @floatCast(val);
}

/// Computes pre-quant fp16 suh[k] and svh[n] so W_rot RMS matches codebookRms(codebook).
pub fn computeScales(
    gpa: std.mem.Allocator,
    w_kn: []const f32,
    k: usize,
    n: usize,
    codebook: params.Codebook,
    out_scales: bool,
    seed: u64,
) !Scales {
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
    rademacherSigns(seed, 1, su_sign);
    rademacherSigns(seed, 2, sv_sign);

    const target_rms = params.codebookRms(codebook);
    const inv_k = 1.0 / @as(f64, @floatFromInt(k));
    const inv_kn = 1.0 / @as(f64, @floatFromInt(k * n));

    var total_sq: f64 = 0.0;
    for (w_kn) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteWeight;
        const d: f64 = v;
        total_sq += d * d;
    }
    const global_rms = @sqrt(total_sq * inv_kn);
    if (!std.math.isFinite(global_rms) or global_rms <= 1.0e-15) {
        for (suh, su_sign) |*d, s| d.* = @floatCast(s);
        for (svh, sv_sign) |*d, s| d.* = clampScaleF16(s, min_f16_scale);
        return .{ .suh = suh, .svh = svh };
    }

    const raw_global = global_rms / target_rms;
    // Keep suh unit magnitude unless extreme global scale risks fp16 underflow or overflow.
    const u_mag: f64 = if (raw_global < 1.0e-3 or raw_global > 1.0e3)
        std.math.clamp(@sqrt(raw_global), min_f16_scale, max_f16_scale)
    else
        1.0;
    for (suh, su_sign) |*d, s| d.* = clampScaleF16(s, u_mag);
    const actual_u_mag = @abs(@as(f64, @floatCast(suh[0])));

    if (!out_scales) {
        const v_mag = raw_global / actual_u_mag;
        for (svh, sv_sign) |*d, s| d.* = clampScaleF16(s, v_mag);
        return .{ .suh = suh, .svh = svh };
    }

    const col_sq = try gpa.alloc(f64, n);
    defer gpa.free(col_sq);
    @memset(col_sq, 0.0);
    for (0..k) |r| {
        const row = w_kn[r * n ..][0..n];
        for (0..n) |c| {
            const d: f64 = row[c];
            col_sq[c] += d * d;
        }
    }

    const sv_mag = try gpa.alloc(f64, n);
    defer gpa.free(sv_mag);
    var active_cols: usize = 0;
    for (0..n) |c| {
        const c_rms = @sqrt(col_sq[c] * inv_k);
        if (c_rms > 1.0e-12) {
            sv_mag[c] = (c_rms / target_rms) / actual_u_mag;
            active_cols += 1;
        } else {
            sv_mag[c] = min_f16_scale;
        }
    }

    // Re-normalize active svh scales so rotated W_rot RMS matches target_rms across the padded matrix.
    if (active_cols > 0) {
        var scaled_sq: f64 = 0.0;
        for (0..n) |c| {
            const s = std.math.clamp(sv_mag[c], min_f16_scale, max_f16_scale) * actual_u_mag;
            scaled_sq += col_sq[c] / (s * s);
        }
        const cur_rms = @sqrt(scaled_sq * inv_kn);
        if (cur_rms > 1.0e-12 and std.math.isFinite(cur_rms)) {
            const adjust = cur_rms / target_rms;
            for (0..n) |c| {
                if (col_sq[c] > 0.0) sv_mag[c] *= adjust;
            }
        }
    }

    for (svh, sv_sign, sv_mag) |*d, s, m| d.* = clampScaleF16(s, m);
    return .{ .suh = suh, .svh = svh };
}

/// Scales W_rot down and svh up when block RMS or peak exceeds codebook range (prevents LDLQ clipping).
pub fn guardRotatedClip(w_rot: []f32, svh: []f16, k: usize, n: usize, codebook: params.Codebook) f32 {
    std.debug.assert(k % hadamard_dim == 0 and w_rot.len == k * n and svh.len == n);
    const cb_rms = params.codebookRms(codebook);
    const cb_max = params.codebookMax(codebook);
    const blocks = k / hadamard_dim;
    const block_elems = hadamard_dim * n;
    const inv_block = 1.0 / @as(f64, @floatFromInt(block_elems));
    var max_abs: f64 = 0.0;
    var max_block_rms: f64 = 0.0;
    for (0..blocks) |b| {
        const slice = w_rot[b * block_elems ..][0..block_elems];
        var sum_sq: f64 = 0.0;
        for (slice) |v| {
            const av: f64 = @abs(v);
            if (av > max_abs) max_abs = av;
            sum_sq += av * av;
        }
        const b_rms = @sqrt(sum_sq * inv_block);
        if (b_rms > max_block_rms) max_block_rms = b_rms;
    }
    const guard = @max(1.0, @max(max_abs / (1.5 * cb_max), max_block_rms / (1.10 * cb_rms)));
    if (guard <= 1.05 or !std.math.isFinite(guard)) return 1.0;
    // Clamp guard so no svh entry overflows fp16.
    var max_svh: f64 = 0.0;
    for (svh) |s| max_svh = @max(max_svh, @abs(@as(f64, @floatCast(s))));
    const eff_guard = if (max_svh > 0.0) @min(guard, max_f16_scale / max_svh) else 1.0;
    if (eff_guard <= 1.05) return 1.0;
    for (svh) |*s| {
        const cur: f64 = @floatCast(s.*);
        const sign: f32 = if (cur < 0.0) -1.0 else 1.0;
        s.* = clampScaleF16(sign, @abs(cur) * eff_guard);
    }
    const inv_g: f32 = @floatCast(1.0 / eff_guard);
    for (w_rot) |*v| v.* *= inv_g;
    return @floatCast(eff_guard);
}

/// 128-point normalized Sylvester Hadamard transform in-place (fp32, factor 1/sqrt(128)).
pub fn fwht128InPlace(x: *[hadamard_dim]f32) void {
    var len: usize = 1;
    while (len < hadamard_dim) : (len <<= 1) {
        const step = len << 1;
        var i: usize = 0;
        while (i < hadamard_dim) : (i += step) {
            for (0..len) |j| {
                const a = x[i + j];
                const b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    for (x) |*v| v.* *= inv_sqrt_128_f32;
}

/// 128-point normalized Sylvester Hadamard transform in-place (fp64, factor 1/sqrt(128)).
pub fn fwht128InPlaceF64(x: *[hadamard_dim]f64) void {
    var len: usize = 1;
    while (len < hadamard_dim) : (len <<= 1) {
        const step = len << 1;
        var i: usize = 0;
        while (i < hadamard_dim) : (i += step) {
            for (0..len) |j| {
                const a = x[i + j];
                const b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    for (x) |*v| v.* *= inv_sqrt_128_f64;
}

/// Applies 128-point FWHT along rows (axis 1, stride 1) of a row-major [rows, cols] fp32 matrix.
pub fn fwht2dRows(x: []f32, rows: usize, cols: usize) void {
    std.debug.assert(cols % hadamard_dim == 0);
    std.debug.assert(x.len == rows * cols);
    const blocks = cols / hadamard_dim;
    for (0..rows) |r| {
        const row = x[r * cols ..][0..cols];
        for (0..blocks) |b| {
            fwht128InPlace(row[b * hadamard_dim ..][0..hadamard_dim]);
        }
    }
}

/// Applies 128-point FWHT along columns (axis 0, stride cols) of a row-major [rows, cols] fp32 matrix.
pub fn fwht2dCols(x: []f32, rows: usize, cols: usize) void {
    std.debug.assert(rows % hadamard_dim == 0);
    std.debug.assert(x.len == rows * cols);
    const blocks = rows / hadamard_dim;
    var buf: [hadamard_dim]f32 = undefined;
    for (0..blocks) |b| {
        const r0 = b * hadamard_dim;
        for (0..cols) |c| {
            for (0..hadamard_dim) |i| buf[i] = x[(r0 + i) * cols + c];
            fwht128InPlace(&buf);
            for (0..hadamard_dim) |i| x[(r0 + i) * cols + c] = buf[i];
        }
    }
}

/// Applies 128-point FWHT along rows (axis 1, stride 1) of a row-major [rows, cols] fp64 matrix.
pub fn fwht2dRowsF64(x: []f64, rows: usize, cols: usize) void {
    std.debug.assert(cols % hadamard_dim == 0);
    std.debug.assert(x.len == rows * cols);
    const blocks = cols / hadamard_dim;
    for (0..rows) |r| {
        const row = x[r * cols ..][0..cols];
        for (0..blocks) |b| {
            fwht128InPlaceF64(row[b * hadamard_dim ..][0..hadamard_dim]);
        }
    }
}

/// Applies 128-point FWHT along columns (axis 0, stride cols) of a row-major [rows, cols] fp64 matrix.
pub fn fwht2dColsF64(x: []f64, rows: usize, cols: usize) void {
    std.debug.assert(rows % hadamard_dim == 0);
    std.debug.assert(x.len == rows * cols);
    const blocks = rows / hadamard_dim;
    var buf: [hadamard_dim]f64 = undefined;
    for (0..blocks) |b| {
        const r0 = b * hadamard_dim;
        for (0..cols) |c| {
            for (0..hadamard_dim) |i| buf[i] = x[(r0 + i) * cols + c];
            fwht128InPlaceF64(&buf);
            for (0..hadamard_dim) |i| x[(r0 + i) * cols + c] = buf[i];
        }
    }
}

/// Rotates W into trellis domain: W_rot = H_K @ diag(suh)^-1 @ W @ diag(svh)^-1 @ H_N.
pub fn rotateWeights(
    w_kn: []const f32,
    suh: []const f16,
    svh: []const f16,
    k: usize,
    n: usize,
    out_rot: []f32,
) void {
    std.debug.assert(k % hadamard_dim == 0 and n % hadamard_dim == 0);
    std.debug.assert(w_kn.len == k * n and out_rot.len == k * n);
    std.debug.assert(suh.len == k and svh.len == n);
    for (0..k) |r| {
        const su: f32 = @floatCast(suh[r]);
        const inv_su: f32 = if (su != 0.0) 1.0 / su else 0.0;
        const src_row = w_kn[r * n ..][0..n];
        const dst_row = out_rot[r * n ..][0..n];
        for (0..n) |c| {
            const sv: f32 = @floatCast(svh[c]);
            const inv_sv: f32 = if (sv != 0.0) 1.0 / sv else 0.0;
            dst_row[c] = src_row[c] * (inv_su * inv_sv);
        }
    }
    fwht2dRows(out_rot, k, n);
    fwht2dCols(out_rot, k, n);
}

/// Reconstructs W_hat = diag(suh) @ H_K @ W_rot @ H_N @ diag(svh), matching exl3_format.dequantize.
pub fn unrotateWeights(
    w_rot: []const f32,
    suh: []const f16,
    svh: []const f16,
    k: usize,
    n: usize,
    out_w: []f32,
) void {
    std.debug.assert(k % hadamard_dim == 0 and n % hadamard_dim == 0);
    std.debug.assert(w_rot.len == k * n and out_w.len == k * n);
    std.debug.assert(suh.len == k and svh.len == n);
    @memcpy(out_w, w_rot);
    fwht2dCols(out_w, k, n);
    fwht2dRows(out_w, k, n);
    for (0..k) |r| {
        const su: f32 = @floatCast(suh[r]);
        const dst_row = out_w[r * n ..][0..n];
        for (0..n) |c| {
            const sv: f32 = @floatCast(svh[c]);
            dst_row[c] *= su * sv;
        }
    }
}

/// Computes symmetric H_rot = H_K @ diag(suh) @ H @ diag(suh) @ H_K in FP64.
pub fn rotateHessian(h_kk: []const f64, suh: []const f16, k: usize, out_h_rot: []f64) void {
    std.debug.assert(k % hadamard_dim == 0);
    std.debug.assert(h_kk.len == k * k and out_h_rot.len == k * k and suh.len == k);
    for (0..k) |r| {
        const sr: f64 = @floatCast(suh[r]);
        const src_row = h_kk[r * k ..][0..k];
        const dst_row = out_h_rot[r * k ..][0..k];
        for (0..k) |c| {
            const sc: f64 = @floatCast(suh[c]);
            dst_row[c] = src_row[c] * (sr * sc);
        }
    }
    fwht2dRowsF64(out_h_rot, k, k);
    fwht2dColsF64(out_h_rot, k, k);
    // Explicitly enforce exact symmetry after two-axis butterfly rounding.
    for (0..k) |r| {
        for (r + 1..k) |c| {
            const avg = 0.5 * (out_h_rot[r * k + c] + out_h_rot[c * k + r]);
            out_h_rot[r * k + c] = avg;
            out_h_rot[c * k + r] = avg;
        }
    }
}

/// Post-quant closed-form least-squares svh refit; updates both svh and w_hat in-place.
pub fn refitSvh(
    w_orig: []const f32,
    w_hat: []f32,
    svh: []f16,
    k: usize,
    n: usize,
    h_kk: ?[]const f64,
) void {
    std.debug.assert(w_orig.len == k * n and w_hat.len == k * n and svh.len == n);
    if (h_kk) |h| {
        std.debug.assert(h.len == k * k);
        refitSvhHessian(w_orig, w_hat, svh, k, n, h);
    } else {
        refitSvhIdentity(w_orig, w_hat, svh, k, n);
    }
}

fn applySvhFactor(w_hat: []f32, svh: []f16, k: usize, n: usize, c: usize, numer: f64, denom: f64) void {
    if (!std.math.isFinite(numer) or !std.math.isFinite(denom) or denom <= 1.0e-18 or numer <= 0.0) return;
    const alpha = std.math.clamp(numer / denom, 0.25, 4.0);
    const old_f64: f64 = @floatCast(svh[c]);
    if (old_f64 == 0.0) return;
    const raw_new = old_f64 * alpha;
    const clamped_mag = std.math.clamp(@abs(raw_new), min_f16_scale, max_f16_scale);
    const new_f16: f16 = @floatCast(if (raw_new < 0.0) -clamped_mag else clamped_mag);
    const actual_ratio: f32 = @floatCast(@as(f64, @floatCast(new_f16)) / old_f64);
    svh[c] = new_f16;
    for (0..k) |r| w_hat[r * n + c] *= actual_ratio;
}

fn refitSvhIdentity(w_orig: []const f32, w_hat: []f32, svh: []f16, k: usize, n: usize) void {
    const blk = 32;
    var c0: usize = 0;
    while (c0 < n) : (c0 += blk) {
        const cnt = @min(blk, n - c0);
        var num: [blk]f64 = @splat(0.0);
        var den: [blk]f64 = @splat(0.0);
        for (0..k) |r| {
            const orig_row = w_orig[r * n + c0 ..][0..cnt];
            const hat_row = w_hat[r * n + c0 ..][0..cnt];
            for (0..cnt) |j| {
                const wo: f64 = orig_row[j];
                const wh: f64 = hat_row[j];
                num[j] += wo * wh;
                den[j] += wh * wh;
            }
        }
        for (0..cnt) |j| applySvhFactor(w_hat, svh, k, n, c0 + j, num[j], den[j]);
    }
}

fn refitSvhHessian(w_orig: []const f32, w_hat: []f32, svh: []f16, k: usize, n: usize, h_kk: []const f64) void {
    const blk = 32;
    var c0: usize = 0;
    while (c0 < n) : (c0 += blk) {
        const cnt = @min(blk, n - c0);
        var num: [blk]f64 = @splat(0.0);
        var den: [blk]f64 = @splat(0.0);
        for (0..k) |r| {
            var hv: [blk]f64 = @splat(0.0);
            const h_row = h_kk[r * k ..][0..k];
            for (0..k) |t| {
                const h_rt = h_row[t];
                const hat_row = w_hat[t * n + c0 ..][0..cnt];
                for (0..cnt) |j| hv[j] += h_rt * @as(f64, hat_row[j]);
            }
            const orig_r = w_orig[r * n + c0 ..][0..cnt];
            const hat_r = w_hat[r * n + c0 ..][0..cnt];
            for (0..cnt) |j| {
                num[j] += @as(f64, orig_r[j]) * hv[j];
                den[j] += @as(f64, hat_r[j]) * hv[j];
            }
        }
        for (0..cnt) |j| applySvhFactor(w_hat, svh, k, n, c0 + j, num[j], den[j]);
    }
}

/// Computes Frobenius relative error, SNR (dB), and Hessian proxy error over active [k_orig, n_orig].
pub fn computeErrorMetrics(
    w_orig: []const f32,
    w_hat: []const f32,
    k: usize,
    n: usize,
    k_orig: usize,
    n_orig: usize,
    h_kk: ?[]const f64,
) ErrorMetrics {
    std.debug.assert(w_orig.len == k * n and w_hat.len == k * n);
    std.debug.assert(k_orig <= k and n_orig <= n);

    var sig_sq: f64 = 0.0;
    var err_sq: f64 = 0.0;
    for (0..k_orig) |r| {
        const orig_row = w_orig[r * n ..][0..n_orig];
        const hat_row = w_hat[r * n ..][0..n_orig];
        for (0..n_orig) |c| {
            const wo: f64 = orig_row[c];
            const d = wo - @as(f64, hat_row[c]);
            sig_sq += wo * wo;
            err_sq += d * d;
        }
    }

    const rel_err: f64 = if (sig_sq > 0.0) @sqrt(err_sq / sig_sq) else 0.0;
    const snr_db: f64 = if (sig_sq > 0.0 and err_sq > 0.0)
        -20.0 * @log10(rel_err)
    else if (sig_sq > 0.0)
        120.0
    else
        0.0;

    const proxy_err: f64 = if (h_kk) |h| blk: {
        std.debug.assert(h.len == k * k);
        const q = hessianProxyQuad(w_orig, w_hat, k, n, n_orig, h);
        break :blk if (q.den > 0.0) @sqrt(@max(q.num, 0.0) / q.den) else rel_err;
    } else rel_err;

    return .{ .rel_err = rel_err, .proxy_err = proxy_err, .snr_db = snr_db };
}

fn hessianProxyQuad(
    w_orig: []const f32,
    w_hat: []const f32,
    k: usize,
    n: usize,
    n_active: usize,
    h_kk: []const f64,
) struct { num: f64, den: f64 } {
    const blk = 32;
    var num_sum: f64 = 0.0;
    var den_sum: f64 = 0.0;
    var c0: usize = 0;
    while (c0 < n_active) : (c0 += blk) {
        const cnt = @min(blk, n_active - c0);
        for (0..k) |r| {
            var hd: [blk]f64 = @splat(0.0);
            var hw: [blk]f64 = @splat(0.0);
            const h_row = h_kk[r * k ..][0..k];
            for (0..k) |t| {
                const h_rt = h_row[t];
                const o_row = w_orig[t * n + c0 ..][0..cnt];
                const q_row = w_hat[t * n + c0 ..][0..cnt];
                for (0..cnt) |j| {
                    const wo: f64 = o_row[j];
                    const d = wo - @as(f64, q_row[j]);
                    hd[j] += h_rt * d;
                    hw[j] += h_rt * wo;
                }
            }
            const o_r = w_orig[r * n + c0 ..][0..cnt];
            const q_r = w_hat[r * n + c0 ..][0..cnt];
            for (0..cnt) |j| {
                const wo: f64 = o_r[j];
                const d = wo - @as(f64, q_r[j]);
                num_sum += d * hd[j];
                den_sum += wo * hw[j];
            }
        }
    }
    return .{ .num = num_sum, .den = den_sum };
}
