//! Independent FP64 references and Gate 4 sum simulators for Muse-Glimmer CUDA vision and DFlash-2 kernels.
const std = @import("std");
const core = @import("core");
const contract = core.contract;
const c = contract.spec;
const rows_ = contract.rows;

extern fn erfc(x: f64) f64;

pub fn bf(bits: u16) f64 {
    return c.fromBf16(bits);
}

pub fn gelu64(x: f64) f64 {
    return 0.5 * x * erfc(-x / std.math.sqrt2);
}

fn sumOpt(acc: ?c.Accum, order: rows_.Order, terms: []const f64) f64 {
    if (acc) |a| return rows_.sumIn(a, order, terms);
    var s: f64 = 0.0;
    for (terms) |t| s += t;
    return s;
}

pub fn patchEmbed(
    a: std.mem.Allocator,
    pixels: []const f32,
    w: []const u16,
    pos_emb: []const u16,
    n_rows: usize,
    k: usize,
    d: usize,
    gh: usize,
    gw: usize,
    pos_h: usize,
    pos_w: usize,
    use_ij: bool,
    acc: ?c.Accum,
    order: rows_.Order,
    want: []f64,
    mag: ?[]f64,
) !void {
    const terms = try a.alloc(f64, k);
    defer a.free(terms);
    const gh_eff: f64 = @floatFromInt(if (use_ij) gh else gw);
    const gw_eff: usize = if (use_ij) gw else gh;
    const gw_f: f64 = @floatFromInt(gw_eff);
    const ph_f: f64 = @floatFromInt(pos_h);
    const pw_f: f64 = @floatFromInt(pos_w);
    for (0..n_rows) |r| {
        const py: f64 = @floatFromInt(r / gw_eff);
        const px: f64 = @floatFromInt(r % gw_eff);
        const h_pos = (py + 0.5) * (ph_f / gh_eff) - 0.5;
        const w_pos = (px + 0.5) * (pw_f / gw_f) - 0.5;
        const hf: i64 = @intFromFloat(@floor(h_pos));
        const wf: i64 = @intFromFloat(@floor(w_pos));
        const hc = hf + 1;
        const wc = wf + 1;
        const h_frac = h_pos - @as(f64, @floatFromInt(hf));
        const w_frac = w_pos - @as(f64, @floatFromInt(wf));
        const ph_i: i64 = @intCast(pos_h);
        const pw_i: i64 = @intCast(pos_w);
        const hf_ok = hf >= 0 and hf < ph_i;
        const hc_ok = hc >= 0 and hc < ph_i;
        const wf_ok = wf >= 0 and wf < pw_i;
        const wc_ok = wc >= 0 and wc < pw_i;
        const hf_c: usize = @intCast(std.math.clamp(hf, 0, ph_i - 1));
        const hc_c: usize = @intCast(std.math.clamp(hc, 0, ph_i - 1));
        const wf_c: usize = @intCast(std.math.clamp(wf, 0, pw_i - 1));
        const wc_c: usize = @intCast(std.math.clamp(wc, 0, pw_i - 1));
        const w00 = if (hf_ok and wf_ok) (1.0 - h_frac) * (1.0 - w_frac) else 0.0;
        const w01 = if (hf_ok and wc_ok) (1.0 - h_frac) * w_frac else 0.0;
        const w10 = if (hc_ok and wf_ok) h_frac * (1.0 - w_frac) else 0.0;
        const w11 = if (hc_ok and wc_ok) h_frac * w_frac else 0.0;
        for (0..d) |col| {
            var m_sum: f64 = 0.0;
            for (0..k) |ki| {
                terms[ki] = @as(f64, pixels[r * k + ki]) * bf(w[col * k + ki]);
                m_sum += @abs(terms[ki]);
            }
            const dot = sumOpt(acc, order, terms);
            const p00 = bf(pos_emb[(hf_c * pos_w + wf_c) * d + col]);
            const p01 = bf(pos_emb[(hf_c * pos_w + wc_c) * d + col]);
            const p10 = bf(pos_emb[(hc_c * pos_w + wf_c) * d + col]);
            const p11 = bf(pos_emb[(hc_c * pos_w + wc_c) * d + col]);
            const pval = w00 * p00 + w01 * p01 + w10 * p10 + w11 * p11;
            want[r * d + col] = dot + pval;
            if (mag) |mg| mg[r * d + col] = m_sum + @abs(w00 * p00) + @abs(w01 * p01) + @abs(w10 * p10) + @abs(w11 * p11);
        }
    }
}

pub fn layerNorm(
    a: std.mem.Allocator,
    x: []const u16,
    w: []const u16,
    b: []const u16,
    n_rows: usize,
    d: usize,
    eps: f64,
    acc: ?c.Accum,
    order: rows_.Order,
    want: []f64,
    mag: ?[]f64,
) !void {
    const terms = try a.alloc(f64, d);
    defer a.free(terms);
    const df: f64 = @floatFromInt(d);
    for (0..n_rows) |r| {
        for (0..d) |i| terms[i] = bf(x[r * d + i]);
        const mean = sumOpt(acc, order, terms) / df;
        var sq_mag: f64 = 0.0;
        for (0..d) |i| {
            const diff = bf(x[r * d + i]) - mean;
            terms[i] = diff * diff;
            sq_mag += @abs(terms[i]);
        }
        const vsum = sumOpt(acc, order, terms);
        const inv = 1.0 / @sqrt(vsum / df + eps);
        for (0..d) |i| {
            const norm = (bf(x[r * d + i]) - mean) * inv;
            want[r * d + i] = norm * bf(w[i]) + bf(b[i]);
            if (mag) |mg| mg[r * d + i] = @abs(norm * bf(w[i])) + @abs(bf(b[i])) + @abs(bf(w[i])) * (@sqrt(sq_mag / df) * inv);
        }
    }
}

pub fn rmsNormWeightless(
    a: std.mem.Allocator,
    x: []const u16,
    n_rows: usize,
    d: usize,
    eps: f64,
    acc: ?c.Accum,
    order: rows_.Order,
    want: []f64,
    mag: ?[]f64,
) !void {
    const terms = try a.alloc(f64, d);
    defer a.free(terms);
    const df: f64 = @floatFromInt(d);
    for (0..n_rows) |r| {
        for (0..d) |i| {
            const v = bf(x[r * d + i]);
            terms[i] = v * v;
        }
        const inv = 1.0 / @sqrt(sumOpt(acc, order, terms) / df + eps);
        for (0..d) |i| {
            const val = bf(x[r * d + i]) * inv;
            want[r * d + i] = val;
            if (mag) |mg| mg[r * d + i] = @abs(val);
        }
    }
}

pub fn rope2d(
    qk: []const u16,
    cos_tbl: []const f32,
    sin_tbl: []const f32,
    n_rows: usize,
    n_heads: usize,
    head_dim: usize,
    acc: ?c.Accum,
    order: rows_.Order,
    want: []f64,
    mag: ?[]f64,
) void {
    const hd = head_dim;
    const half = hd / 2;
    const stride = n_heads * hd;
    const half_elems = n_rows * stride;
    for (0..2) |side| {
        const base_off = side * half_elems;
        for (0..n_rows) |r| for (0..n_heads) |h| for (0..half) |d| {
            const idx0 = base_off + r * stride + h * hd + d;
            const idx1 = idx0 + half;
            const x0 = bf(qk[idx0]);
            const x1 = bf(qk[idx1]);
            const cs: f64 = cos_tbl[r * half + d];
            const sn: f64 = sin_tbl[r * half + d];
            want[idx0] = sumOpt(acc, order, &.{ x0 * cs, -(x1 * sn) });
            want[idx1] = sumOpt(acc, order, &.{ x1 * cs, x0 * sn });
            if (mag) |mg| {
                mg[idx0] = @abs(x0 * cs) + @abs(x1 * sn);
                mg[idx1] = @abs(x1 * cs) + @abs(x0 * sn);
            }
        };
    }
}

pub fn visAttn(
    a: std.mem.Allocator,
    q: []const u16,
    k: []const u16,
    v: []const u16,
    bounds: []const [2]u32,
    n_rows: usize,
    n_heads: usize,
    full_attn: bool,
    sm_scale: f64,
    acc: ?c.Accum,
    order: rows_.Order,
    want: []f64,
    mag: ?[]f64,
) !void {
    const hd: usize = 96;
    const stride = n_heads * hd;
    const scores = try a.alloc(f64, n_rows);
    defer a.free(scores);
    const probs = try a.alloc(f64, n_rows);
    defer a.free(probs);
    var dot_terms: [hd]f64 = undefined;
    const v_terms = try a.alloc(f64, n_rows);
    defer a.free(v_terms);
    for (0..n_rows) |r| {
        const s0: usize = if (full_attn) 0 else bounds[r][0];
        const s1: usize = if (full_attn) n_rows else bounds[r][1];
        const len = s1 - s0;
        for (0..n_heads) |h| {
            var mx: f64 = -std.math.inf(f64);
            for (s0..s1, 0..) |ki, idx| {
                for (0..hd) |d| dot_terms[d] = (bf(q[r * stride + h * hd + d]) * sm_scale) * bf(k[ki * stride + h * hd + d]);
                const sc = sumOpt(acc, order, &dot_terms);
                scores[idx] = sc;
                if (std.math.isNan(mx) or std.math.isNan(sc)) mx = std.math.nan(f64) else if (sc > mx) mx = sc;
            }
            for (0..len) |idx| probs[idx] = @exp(scores[idx] - mx);
            const l = sumOpt(acc, order, probs[0..len]);
            const inv_l = if (std.math.isNan(l)) std.math.nan(f64) else if (l > 0.0) 1.0 / l else 0.0;
            for (0..hd) |d| {
                var v_mag: f64 = 0.0;
                for (s0..s1, 0..) |ki, idx| {
                    v_terms[idx] = probs[idx] * bf(v[ki * stride + h * hd + d]);
                    v_mag += @abs(v_terms[idx]);
                }
                const out_idx = r * stride + h * hd + d;
                want[out_idx] = sumOpt(acc, order, v_terms[0..len]) * inv_l;
                if (mag) |mg| mg[out_idx] = v_mag * @abs(inv_l) + @abs(want[out_idx]);
            }
        }
    }
}

pub fn videoPool(
    src: []const u16,
    gh: usize,
    gw: usize,
    d: usize,
    acc: ?c.Accum,
    order: rows_.Order,
    want: []f64,
    mag: ?[]f64,
) void {
    const oh = gh / 2;
    const ow = gw / 2;
    for (0..oh) |ry| for (0..ow) |rx| {
        const y = ry * ow + rx;
        for (0..d) |col| {
            const v00 = bf(src[((ry * 2) * gw + rx * 2) * d + col]);
            const v01 = bf(src[((ry * 2) * gw + rx * 2 + 1) * d + col]);
            const v10 = bf(src[((ry * 2 + 1) * gw + rx * 2) * d + col]);
            const v11 = bf(src[((ry * 2 + 1) * gw + rx * 2 + 1) * d + col]);
            want[y * d + col] = 0.25 * sumOpt(acc, order, &.{ v00, v01, v10, v11 });
            if (mag) |mg| mg[y * d + col] = 0.25 * (@abs(v00) + @abs(v01) + @abs(v10) + @abs(v11));
        }
    };
}
