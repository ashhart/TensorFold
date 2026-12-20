//! Host FP32 reference models matching `vision.cu` op-for-op and FP64 oracles for Muse-Glimmer vision.
const std = @import("std");
const cfg_mod = @import("cuda_config.zig");
const ref = @import("cuda_ref.zig");
const vis_mod = @import("cuda_vision.zig");

pub const Dtype = cfg_mod.Dtype;
pub const load16 = ref.load16;
pub const store16 = ref.store16;

/// Abramowitz & Stegun 7.1.26 erf matching `mg_vis::mg_erf` in `vision.cu`.
pub fn mgErf(x: f32) f32 {
    const a: f32 = @abs(x);
    const t: f32 = 1.0 / (1.0 + 0.3275911 * a);
    var poly: f32 = 1.061405429;
    poly = @mulAdd(f32, poly, t, -1.453152027);
    poly = @mulAdd(f32, poly, t, 1.421413741);
    poly = @mulAdd(f32, poly, t, -0.284496736);
    poly = @mulAdd(f32, poly, t, 0.254829592);
    poly *= t;
    const e: f32 = 1.0 - poly * @exp(-(a * a));
    return if (x < 0.0) -e else e;
}

pub fn mgGeluErf(x: f32) f32 {
    return (0.5 * x) * (1.0 + mgErf(x * 0.70710678118654752));
}

pub fn oracle64GeluErf(x: f64) f64 {
    const a: f64 = @abs(x * 0.7071067811865475244);
    const t: f64 = 1.0 / (1.0 + 0.3275911 * a);
    const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    const e = 1.0 - poly * @exp(-(a * a));
    const erf_val = if (x < 0.0) -e else e;
    return 0.5 * x * (1.0 + erf_val);
}

pub fn patchEmbed(
    pixels: []const f32,
    weight: []const u16,
    pos_emb: []const u16,
    out: []u16,
    n_patches: usize,
    k_dim: usize,
    d_dim: usize,
    gh: usize,
    gw: usize,
    pos_h: usize,
    pos_w: usize,
    use_ij: bool,
    dt: Dtype,
) void {
    const gh_eff: usize = if (use_ij) gh else gw;
    const gw_eff: usize = if (use_ij) gw else gh;
    const ph_i: isize = @intCast(pos_h);
    const pw_i: isize = @intCast(pos_w);
    for (0..n_patches) |r| {
        const py = r / gw_eff;
        const px = r % gw_eff;
        const h_pos: f32 = (@as(f32, @floatFromInt(py)) + 0.5) * (@as(f32, @floatFromInt(pos_h)) / @as(f32, @floatFromInt(gh_eff))) - 0.5;
        const w_pos: f32 = (@as(f32, @floatFromInt(px)) + 0.5) * (@as(f32, @floatFromInt(pos_w)) / @as(f32, @floatFromInt(gw_eff))) - 0.5;
        const hf: isize = @intFromFloat(@floor(h_pos));
        const wf: isize = @intFromFloat(@floor(w_pos));
        const hc = hf + 1;
        const wc = wf + 1;
        const h_frac: f32 = h_pos - @as(f32, @floatFromInt(hf));
        const w_frac: f32 = w_pos - @as(f32, @floatFromInt(wf));

        const hf_ok = hf >= 0 and hf < ph_i;
        const hc_ok = hc >= 0 and hc < ph_i;
        const wf_ok = wf >= 0 and wf < pw_i;
        const wc_ok = wc >= 0 and wc < pw_i;

        const hf_c: usize = @intCast(std.math.clamp(hf, 0, ph_i - 1));
        const hc_c: usize = @intCast(std.math.clamp(hc, 0, ph_i - 1));
        const wf_c: usize = @intCast(std.math.clamp(wf, 0, pw_i - 1));
        const wc_c: usize = @intCast(std.math.clamp(wc, 0, pw_i - 1));

        const w00: f32 = if (hf_ok and wf_ok) (1.0 - h_frac) * (1.0 - w_frac) else 0.0;
        const w01: f32 = if (hf_ok and wc_ok) (1.0 - h_frac) * w_frac else 0.0;
        const w10: f32 = if (hc_ok and wf_ok) h_frac * (1.0 - w_frac) else 0.0;
        const w11: f32 = if (hc_ok and wc_ok) h_frac * w_frac else 0.0;

        for (0..d_dim) |d| {
            var acc: f32 = 0.0;
            for (0..k_dim) |k| {
                acc = @mulAdd(f32, pixels[r * k_dim + k], load16(weight[d * k_dim + k], dt), acc);
            }
            var pval: f32 = w00 * load16(pos_emb[(hf_c * pos_w + wf_c) * d_dim + d], dt);
            pval = @mulAdd(f32, w01, load16(pos_emb[(hf_c * pos_w + wc_c) * d_dim + d], dt), pval);
            pval = @mulAdd(f32, w10, load16(pos_emb[(hc_c * pos_w + wf_c) * d_dim + d], dt), pval);
            pval = @mulAdd(f32, w11, load16(pos_emb[(hc_c * pos_w + wc_c) * d_dim + d], dt), pval);
            out[r * d_dim + d] = store16(acc + pval, dt);
        }
    }
}

pub fn layerNorm(
    x: []const u16,
    w: []const u16,
    b: []const u16,
    y: []u16,
    rows: usize,
    d_dim: usize,
    eps: f32,
    dt: Dtype,
) void {
    for (0..rows) |r| {
        const base = r * d_dim;
        var sum: f32 = 0.0;
        for (0..d_dim) |d| sum += load16(x[base + d], dt);
        const mean: f32 = sum / @as(f32, @floatFromInt(d_dim));
        var vsum: f32 = 0.0;
        for (0..d_dim) |d| {
            const diff = load16(x[base + d], dt) - mean;
            vsum = @mulAdd(f32, diff, diff, vsum);
        }
        const inv: f32 = 1.0 / @sqrt(vsum / @as(f32, @floatFromInt(d_dim)) + eps);
        for (0..d_dim) |d| {
            const n = (load16(x[base + d], dt) - mean) * inv;
            y[base + d] = store16(@mulAdd(f32, n, load16(w[d], dt), load16(b[d], dt)), dt);
        }
    }
}

pub fn oracle64LayerNorm(
    x: []const u16,
    w: []const u16,
    b: []const u16,
    y: []f64,
    eps: f64,
    dt: Dtype,
) void {
    const d_dim = x.len;
    var sum: f64 = 0.0;
    for (x) |v| sum += @as(f64, load16(v, dt));
    const mean = sum / @as(f64, @floatFromInt(d_dim));
    var vsum: f64 = 0.0;
    for (x) |v| {
        const diff = @as(f64, load16(v, dt)) - mean;
        vsum += diff * diff;
    }
    const inv = 1.0 / @sqrt(vsum / @as(f64, @floatFromInt(d_dim)) + eps);
    for (0..d_dim) |d| {
        const n = (@as(f64, load16(x[d], dt)) - mean) * inv;
        y[d] = n * @as(f64, load16(w[d], dt)) + @as(f64, load16(b[d], dt));
    }
}

pub fn rmsNormWeightless(x: []const u16, y: []u16, rows: usize, d_dim: usize, eps: f32, dt: Dtype) void {
    for (0..rows) |r| {
        const base = r * d_dim;
        var ss: f32 = 0.0;
        for (0..d_dim) |d| {
            const v = load16(x[base + d], dt);
            ss = @mulAdd(f32, v, v, ss);
        }
        const inv: f32 = 1.0 / @sqrt(ss / @as(f32, @floatFromInt(d_dim)) + eps);
        for (0..d_dim) |d| y[base + d] = store16(load16(x[base + d], dt) * inv, dt);
    }
}

pub fn addBias(y: []u16, b: []const u16, rows: usize, d_dim: usize, dt: Dtype) void {
    for (0..rows) |r| {
        for (0..d_dim) |d| {
            const i = r * d_dim + d;
            y[i] = store16(load16(y[i], dt) + load16(b[d], dt), dt);
        }
    }
}

pub fn biasGelu(y: []u16, b: []const u16, rows: usize, d_dim: usize, dt: Dtype) void {
    for (0..rows) |r| {
        for (0..d_dim) |d| {
            const i = r * d_dim + d;
            y[i] = store16(mgGeluErf(load16(y[i], dt) + load16(b[d], dt)), dt);
        }
    }
}

pub fn gelu(y: []u16, dt: Dtype) void {
    for (y) |*v| v.* = store16(mgGeluErf(load16(v.*, dt)), dt);
}

pub fn biasResAdd(res: []u16, upd: []const u16, b: []const u16, rows: usize, d_dim: usize, dt: Dtype) void {
    for (0..rows) |r| {
        for (0..d_dim) |d| {
            const i = r * d_dim + d;
            res[i] = store16(load16(res[i], dt) + load16(upd[i], dt) + load16(b[d], dt), dt);
        }
    }
}

pub fn permute(src: []const u16, dst: []u16, perm: []const u32, rows: usize, d_dim: usize) void {
    for (0..rows) |r| {
        const sr: usize = perm[r];
        @memcpy(dst[r * d_dim ..][0..d_dim], src[sr * d_dim ..][0..d_dim]);
    }
}

pub fn rope2d(
    q: []u16,
    k: []u16,
    cos_tbl: []const f32,
    sin_tbl: []const f32,
    rows: usize,
    n_heads: usize,
    head_dim: usize,
    dt: Dtype,
) void {
    const half_dim = head_dim / 2;
    for (0..rows) |r| {
        for (0..n_heads) |h| {
            const base = (r * n_heads + h) * head_dim;
            for (0..half_dim) |d| {
                const c = cos_tbl[r * half_dim + d];
                const s = sin_tbl[r * half_dim + d];
                const q0 = load16(q[base + d], dt);
                const q1 = load16(q[base + d + half_dim], dt);
                q[base + d] = store16(q0 * c - q1 * s, dt);
                q[base + d + half_dim] = store16(q1 * c + q0 * s, dt);

                const k0 = load16(k[base + d], dt);
                const k1 = load16(k[base + d + half_dim], dt);
                k[base + d] = store16(k0 * c - k1 * s, dt);
                k[base + d + half_dim] = store16(k1 * c + k0 * s, dt);
            }
        }
    }
}

pub fn visAttn(
    q: []const u16,
    k: []const u16,
    v: []const u16,
    out: []u16,
    seg_bounds: []const [2]u32,
    rows: usize,
    n_heads: usize,
    head_dim: usize,
    full_attn: bool,
    sm_scale: f32,
    dt: Dtype,
) void {
    const row_stride = n_heads * head_dim;
    var acc: [128]f32 = undefined;
    for (0..rows) |r| {
        const s0: usize = if (full_attn) 0 else seg_bounds[r][0];
        const s1: usize = if (full_attn) rows else seg_bounds[r][1];
        for (0..n_heads) |h| {
            const q_base = r * row_stride + h * head_dim;
            @memset(acc[0..head_dim], 0.0);
            var m: f32 = -std.math.inf(f32);
            var l: f32 = 0.0;
            for (s0..s1) |ki| {
                const k_base = ki * row_stride + h * head_dim;
                var dot: f32 = 0.0;
                for (0..head_dim) |d| {
                    dot = @mulAdd(f32, load16(q[q_base + d], dt) * sm_scale, load16(k[k_base + d], dt), dot);
                }
                const m_new = @max(m, dot);
                const alpha: f32 = if (l > 0.0) @exp(m - m_new) else 0.0;
                const p: f32 = @exp(dot - m_new);
                l = @mulAdd(f32, l, alpha, p);
                m = m_new;
                for (0..head_dim) |d| {
                    acc[d] = @mulAdd(f32, acc[d], alpha, p * load16(v[k_base + d], dt));
                }
            }
            const inv_l: f32 = if (l > 0.0) 1.0 / l else 0.0;
            for (0..head_dim) |d| {
                out[q_base + d] = store16(acc[d] * inv_l, dt);
            }
        }
    }
}

pub fn videoPool(src: []const u16, dst: []u16, gh: usize, gw: usize, d_dim: usize, dt: Dtype) void {
    const oh = gh / 2;
    const ow = gw / 2;
    for (0..oh) |ry| {
        for (0..ow) |rx| {
            const out_row = ry * ow + rx;
            for (0..d_dim) |c| {
                const v00 = load16(src[((ry * 2) * gw + (rx * 2)) * d_dim + c], dt);
                const v01 = load16(src[((ry * 2) * gw + (rx * 2 + 1)) * d_dim + c], dt);
                const v10 = load16(src[((ry * 2 + 1) * gw + (rx * 2)) * d_dim + c], dt);
                const v11 = load16(src[((ry * 2 + 1) * gw + (rx * 2 + 1)) * d_dim + c], dt);
                dst[out_row * d_dim + c] = store16(0.25 * ((v00 + v01) + (v10 + v11)), dt);
            }
        }
    }
}

pub fn pixelShuffle(src: []const u16, dst: []u16, gh: usize, gw: usize, d_dim: usize) void {
    const oh = gh / 2;
    const ow = gw / 2;
    for (0..oh) |ty| {
        for (0..ow) |tx| {
            const out_row = ty * ow + tx;
            for (0..d_dim) |c| {
                const ob = out_row * (d_dim * 4) + c * 4;
                dst[ob + 0] = src[((ty * 2) * gw + (tx * 2)) * d_dim + c];
                dst[ob + 1] = src[((ty * 2) * gw + (tx * 2 + 1)) * d_dim + c];
                dst[ob + 2] = src[((ty * 2 + 1) * gw + (tx * 2)) * d_dim + c];
                dst[ob + 3] = src[((ty * 2 + 1) * gw + (tx * 2 + 1)) * d_dim + c];
            }
        }
    }
}

pub fn embedOverrideF32(
    src: []const u16,
    dst_residual: []f32,
    count: usize,
    d_dim: usize,
    src_row: usize,
    dst_row: usize,
    dt: Dtype,
) void {
    for (0..count) |r| {
        for (0..d_dim) |d| {
            dst_residual[(dst_row + r) * d_dim + d] = load16(src[(src_row + r) * d_dim + d], dt);
        }
    }
}

pub fn buildWindowPermutationRef(
    gh: u32,
    gw: u32,
    win_h: u32,
    win_w: u32,
    perm: []u32,
    inv_perm: []u32,
    bounds: [][2]u32,
) void {
    vis_mod.buildWindowPermutation(gh, gw, win_h, win_w, perm, inv_perm, bounds);
}
