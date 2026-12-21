//! SiOQ v0.9.8 STEPQuant + LeapQuant DAMP GDN recurrent-state quantization (TF_QWEN4_GDN_STEPQUANT).
const std = @import("std");

pub const clip_grid = [_]f32{ 0.80, 0.85, 0.90, 0.95, 1.00 };
pub const kurtosis_threshold: f32 = 12.0;
pub const leap_sigma_clamp: f32 = 4.5;
pub const col_scale_min: f32 = 0.125;
pub const col_scale_max: f32 = 8.0;

pub const Stats = struct {
    kurtosis: f32,
    effective_bits: u8,
    clamped: bool,
    rmse: f32,
};

/// Apply STEPQuant + LeapQuant DAMP quantize-dequantize round-trip to a single [dv, dk] GDN head state.
pub fn quantizeDequantizeHead(
    state: []f32,
    dv: usize,
    dk: usize,
    base_bits: u8,
) Stats {
    std.debug.assert(dv > 0 and dk > 0 and dv <= 256 and dk <= 256 and state.len == dv * dk);
    const n_elems: f64 = @floatFromInt(dv * dk);

    var col_rms: [256]f32 = @splat(0.0);
    var log_sum: f64 = 0.0;
    var nz_cols: usize = 0;
    for (0..dk) |j| {
        var ss: f64 = 0.0;
        for (0..dv) |i| {
            const v: f64 = state[i * dk + j];
            ss += v * v;
        }
        const rms: f32 = @floatCast(@sqrt(ss / @as(f64, @floatFromInt(dv))));
        col_rms[j] = rms;
        if (rms > 1e-12) {
            log_sum += @log(@as(f64, rms));
            nz_cols += 1;
        }
    }
    if (nz_cols == 0) {
        return .{ .kurtosis = 3.0, .effective_bits = base_bits, .clamped = false, .rmse = 0.0 };
    }
    const geo_mean: f32 = @floatCast(@exp(log_sum / @as(f64, @floatFromInt(nz_cols))));
    var col_scale: [256]f32 = @splat(1.0);
    var inv_col: [256]f32 = @splat(1.0);
    for (0..dk) |j| {
        const c = if (col_rms[j] > 1e-12)
            std.math.clamp(@sqrt(col_rms[j] / geo_mean), col_scale_min, col_scale_max)
        else
            @as(f32, 1.0);
        col_scale[j] = c;
        inv_col[j] = 1.0 / c;
    }

    var mean_acc: f64 = 0.0;
    for (state) |v| mean_acc += v;
    const mean: f64 = mean_acc / n_elems;
    var sum2: f64 = 0.0;
    var sum4: f64 = 0.0;
    for (state) |v| {
        const d: f64 = @as(f64, v) - mean;
        const d2 = d * d;
        sum2 += d2;
        sum4 += d2 * d2;
    }
    const m2: f64 = sum2 / n_elems;
    const m4: f64 = sum4 / n_elems;
    const kurtosis: f32 = if (m2 > 1e-24) @floatCast(m4 / (m2 * m2) - 3.0) else 0.0;
    const trigger_leap = kurtosis > kurtosis_threshold;
    const eff_bits: u8 = if (trigger_leap) @min(@as(u8, 8), base_bits + 2) else @min(@as(u8, 8), @max(@as(u8, 4), base_bits));
    const qmax: f32 = @floatFromInt((@as(u32, 1) << @intCast(eff_bits - 1)) - 1);

    var err_ss: f64 = 0.0;
    var eq_row: [256]f32 = undefined;
    var any_clamped = false;
    for (0..dv) |i| {
        const row = state[i * dk .. (i + 1) * dk];
        var rmax: f32 = 0.0;
        var rss: f64 = 0.0;
        for (0..dk) |j| {
            const v = row[j] * inv_col[j];
            eq_row[j] = v;
            rmax = @max(rmax, @abs(v));
            rss += @as(f64, v) * @as(f64, v);
        }
        if (rmax <= 1e-20) continue;
        const row_rms: f32 = @floatCast(@sqrt(rss / @as(f64, @floatFromInt(dk))));
        const leap_cap: f32 = if (row_rms > 1e-12 and rmax > leap_sigma_clamp * row_rms) blk: {
            any_clamped = true;
            break :blk leap_sigma_clamp * row_rms;
        } else rmax;

        var best_scale: f32 = rmax / qmax;
        var best_mse: f64 = std.math.inf(f64);
        const candidates = [_]f32{
            clip_grid[0] * leap_cap,
            clip_grid[1] * leap_cap,
            clip_grid[2] * leap_cap,
            clip_grid[3] * leap_cap,
            clip_grid[4] * leap_cap,
            rmax,
        };
        for (candidates) |cap_val| {
            const sc = cap_val / qmax;
            if (sc <= 1e-20) continue;
            const inv = 1.0 / sc;
            var mse: f64 = 0.0;
            for (0..dk) |j| {
                const q = std.math.clamp(@round(eq_row[j] * inv), -qmax, qmax);
                const diff: f64 = @as(f64, row[j]) - @as(f64, q) * @as(f64, sc) * @as(f64, col_scale[j]);
                mse += diff * diff;
            }
            if (mse < best_mse) {
                best_mse = mse;
                best_scale = sc;
            }
        }
        const inv_best = 1.0 / best_scale;
        for (0..dk) |j| {
            const orig = row[j];
            const q = std.math.clamp(@round(eq_row[j] * inv_best), -qmax, qmax);
            const recon = (q * best_scale) * col_scale[j];
            const d: f64 = @as(f64, recon) - @as(f64, orig);
            err_ss += d * d;
            row[j] = recon;
        }
    }

    return .{
        .kurtosis = kurtosis,
        .effective_bits = eff_bits,
        .clamped = trigger_leap or any_clamped,
        .rmse = @floatCast(@sqrt(err_ss / n_elems)),
    };
}

/// Iso-bit row-scalar DAMP baseline (no STEPQuant column equalization, no LeapQuant elevation).
pub fn quantizeDequantizeRowScalar(state: []f32, dv: usize, dk: usize, bits: u8) f32 {
    const qmax: f32 = @floatFromInt((@as(u32, 1) << @intCast(bits - 1)) - 1);
    var err_ss: f64 = 0.0;
    for (0..dv) |i| {
        const row = state[i * dk .. (i + 1) * dk];
        var rmax: f32 = 0.0;
        for (row) |v| rmax = @max(rmax, @abs(v));
        if (rmax <= 1e-12) continue;
        const sc = rmax / qmax;
        const inv = 1.0 / sc;
        for (row) |*p| {
            const orig = p.*;
            const q = std.math.clamp(@round(orig * inv), -qmax, qmax);
            const recon = q * sc;
            const d: f64 = @as(f64, recon) - @as(f64, orig);
            err_ss += d * d;
            p.* = recon;
        }
    }
    return @floatCast(@sqrt(err_ss / @as(f64, @floatFromInt(dv * dk))));
}

test "sioq gdn stepquant: zero state is exact zero" {
    var s: [128 * 128]f32 = @splat(0.0);
    const st = quantizeDequantizeHead(&s, 128, 128, 6);
    try std.testing.expectEqual(@as(f32, 0.0), st.rmse);
    for (s) |v| try std.testing.expectEqual(@as(f32, 0.0), v);
}

test "sioq gdn stepquant: cuts RMSE >30% vs iso-bit row-scalar on heteroscedastic 128x128 GDN state" {
    var prng = std.Random.DefaultPrng.init(0x510C0980);
    const rng = prng.random();
    var s_step: [128 * 128]f32 = undefined;
    var s_row: [128 * 128]f32 = undefined;
    for (0..128) |i| {
        for (0..128) |j| {
            const col_gain: f32 = if (j == 0 or j == 1) 12.0 else 0.5;
            const val = rng.floatNorm(f32) * col_gain;
            s_step[i * 128 + j] = val;
            s_row[i * 128 + j] = val;
        }
    }
    const st_step = quantizeDequantizeHead(&s_step, 128, 128, 6);
    const rmse_row = quantizeDequantizeRowScalar(&s_row, 128, 128, 6);
    try std.testing.expect(st_step.rmse < rmse_row * 0.70);
}

test "sioq gdn stepquant: LeapQuant detects heavy-tailed spike (kurtosis > 12) and elevates bits" {
    var prng = std.Random.DefaultPrng.init(0x510C0981);
    const rng = prng.random();
    var s: [128 * 128]f32 = undefined;
    for (&s) |*p| p.* = rng.floatNorm(f32) * 0.5;
    s[17 * 128 + 42] = 28.0;
    const st = quantizeDequantizeHead(&s, 128, 128, 6);
    try std.testing.expect(st.kurtosis > kurtosis_threshold);
    try std.testing.expect(st.clamped);
    try std.testing.expectEqual(@as(u8, 8), st.effective_bits);
}
