//! Float64 reference evaluators for Muse Glimmer 1.5 Tree-DFlash2 Metal contract probes.
const std = @import("std");
const contract = @import("contract");

const c = contract.spec;
const g = contract.gates;

const inv_sqrt128: f64 = 1.0 / @sqrt(@as(f64, 128.0));

pub const TreeRowMeta = extern struct {
    slot: u32,
    rope_pos: u32,
    cache_pos: u32,
    anc_mask: u32,
};

pub fn bfToF64(u: u16) f64 {
    return c.fromBf16(u);
}

pub fn bfRound(x: f64) f64 {
    if (!std.math.isFinite(x)) return x;
    return c.fromBf16(c.toBf16(@floatCast(x)));
}

pub fn f64ToBf(x: f64) u16 {
    return c.toBf16(@floatCast(x));
}

fn sumSlice(vals: []const f64, acc: ?c.Accum, order: g.Order) f64 {
    if (acc) |a| return contract.rows.sumIn(a, order, vals);
    var s: f64 = 0.0;
    for (vals) |v| s += v;
    return s;
}

fn hadamard128(in_vals: []const f64, out_vals: []f64, acc: ?c.Accum, order: g.Order) void {
    var terms: [128]f64 = undefined;
    for (0..128) |i| {
        for (0..128) |j| {
            const sgn: f64 = if ((@popCount(i & j) & 1) == 1) -1.0 else 1.0;
            terms[j] = sgn * in_vals[j];
        }
        out_vals[i] = sumSlice(&terms, acc, order) * inv_sqrt128;
    }
}

fn ropeApply(vec: *[128]f64, pos: u32, theta: f32) void {
    if (theta <= 0.0) return;
    const p: f64 = @floatFromInt(pos);
    for (0..64) |t| {
        const ang = p * std.math.pow(f64, @as(f64, theta), -@as(f64, @floatFromInt(2 * t)) / 128.0);
        const cs = @cos(ang);
        const sn = @sin(ang);
        const r0 = vec[t] * cs - vec[t + 64] * sn;
        const r1 = vec[t + 64] * cs + vec[t] * sn;
        vec[t] = r0;
        vec[t + 64] = r1;
    }
}

pub fn evalQkRope(
    a: std.mem.Allocator,
    rows: usize,
    n_heads: usize,
    n_kv: usize,
    ring_size: usize,
    q_in: []const u16,
    k_in: []const u16,
    tm: []const TreeRowMeta,
    eps: f32,
    qk_scale: f32,
    theta: f32,
    acc: ?c.Accum,
    order: g.Order,
    want: []f64,
    mag: ?[]f64,
) !void {
    const q_n = rows * n_heads * 128;
    const kc_n = ring_size * n_kv * 128;
    const kc = try a.alloc(f64, kc_n);
    defer a.free(kc);
    const kc_m = try a.alloc(f64, kc_n);
    defer a.free(kc_m);
    @memset(kc, 0.0);
    @memset(kc_m, 0.0);

    var sq: [128]f64 = undefined;
    var tmp: [128]f64 = undefined;
    for (0..rows) |r| {
        const m = tm[r];
        for (0..n_heads) |h| {
            const bi = (r * n_heads + h) * 128;
            for (0..128) |d| {
                const x = bfToF64(q_in[bi + d]);
                sq[d] = x * x;
            }
            const sc = (1.0 / @sqrt(sumSlice(&sq, acc, order) / 128.0 + @as(f64, eps))) * @as(f64, qk_scale);
            for (0..128) |d| tmp[d] = bfRound(bfToF64(q_in[bi + d]) * sc);
            ropeApply(&tmp, m.rope_pos, theta);
            for (0..128) |d| {
                want[bi + d] = bfRound(tmp[d]);
                if (mag) |mb| mb[bi + d] = @abs(tmp[d]) + 1.0;
            }
        }
        const cpos = m.cache_pos & (ring_size - 1);
        for (0..n_kv) |kvh| {
            const bi = (r * n_kv + kvh) * 128;
            for (0..128) |d| {
                const x = bfToF64(k_in[bi + d]);
                sq[d] = x * x;
            }
            const sc = 1.0 / @sqrt(sumSlice(&sq, acc, order) / 128.0 + @as(f64, eps));
            for (0..128) |d| tmp[d] = bfRound(bfToF64(k_in[bi + d]) * sc);
            ropeApply(&tmp, m.rope_pos, theta);
            const dst = (cpos * n_kv + kvh) * 128;
            for (0..128) |d| {
                kc[dst + d] = bfRound(tmp[d]);
                kc_m[dst + d] = @abs(tmp[d]) + 1.0;
            }
        }
    }
    @memcpy(want[q_n .. q_n + kc_n], kc);
    if (mag) |mb| @memcpy(mb[q_n .. q_n + kc_n], kc_m);
}

pub fn evalExl3Qkvg(
    a: std.mem.Allocator,
    rows: usize,
    n_heads: usize,
    n_kv: usize,
    ring_size: usize,
    q_sum: []const f32,
    k_sum: []const f32,
    sv_q: []const f16,
    sv_k: []const f16,
    tm: []const TreeRowMeta,
    eps: f32,
    qk_scale: f32,
    theta: f32,
    acc: ?c.Accum,
    order: g.Order,
    want: []f64,
    mag: ?[]f64,
) !void {
    const q_n = rows * n_heads * 128;
    const kc_n = ring_size * n_kv * 128;
    const kc = try a.alloc(f64, kc_n);
    defer a.free(kc);
    const kc_m = try a.alloc(f64, kc_n);
    defer a.free(kc_m);
    @memset(kc, 0.0);
    @memset(kc_m, 0.0);

    var h_in: [128]f64 = undefined;
    var h_out: [128]f64 = undefined;
    var xh: [128]f64 = undefined;
    var sq: [128]f64 = undefined;
    for (0..rows) |r| {
        const m = tm[r];
        for (0..n_heads) |h| {
            const bi = (r * n_heads + h) * 128;
            var l1: f64 = 0.0;
            for (0..128) |d| {
                h_in[d] = q_sum[bi + d];
                l1 += @abs(h_in[d]);
            }
            hadamard128(&h_in, &h_out, acc, order);
            for (0..128) |d| {
                xh[d] = bfRound(h_out[d] * @as(f64, sv_q[h * 128 + d]));
                sq[d] = xh[d] * xh[d];
            }
            const sc = (1.0 / @sqrt(sumSlice(&sq, acc, order) / 128.0 + @as(f64, eps))) * @as(f64, qk_scale);
            for (0..128) |d| xh[d] = bfRound(xh[d] * sc);
            ropeApply(&xh, m.rope_pos, theta);
            for (0..128) |d| {
                want[bi + d] = bfRound(xh[d]);
                if (mag) |mb| mb[bi + d] = @abs(xh[d]) + l1 * inv_sqrt128 + 1.0;
            }
        }
        const cpos = m.cache_pos & (ring_size - 1);
        for (0..n_kv) |kvh| {
            const bi = (r * n_kv + kvh) * 128;
            var l1: f64 = 0.0;
            for (0..128) |d| {
                h_in[d] = k_sum[bi + d];
                l1 += @abs(h_in[d]);
            }
            hadamard128(&h_in, &h_out, acc, order);
            for (0..128) |d| {
                xh[d] = bfRound(h_out[d] * @as(f64, sv_k[kvh * 128 + d]));
                sq[d] = xh[d] * xh[d];
            }
            const sc = 1.0 / @sqrt(sumSlice(&sq, acc, order) / 128.0 + @as(f64, eps));
            for (0..128) |d| xh[d] = bfRound(xh[d] * sc);
            ropeApply(&xh, m.rope_pos, theta);
            const dst = (cpos * n_kv + kvh) * 128;
            for (0..128) |d| {
                kc[dst + d] = bfRound(xh[d]);
                kc_m[dst + d] = @abs(xh[d]) + l1 * inv_sqrt128 + 1.0;
            }
        }
    }
    @memcpy(want[q_n .. q_n + kc_n], kc);
    if (mag) |mb| @memcpy(mb[q_n .. q_n + kc_n], kc_m);
}

pub fn evalAttnSplit(
    rows: usize,
    n_heads: usize,
    ring_size: usize,
    base_pos: u32,
    window: u32,
    q_in: []const u16,
    kc_in: []const u16,
    vc_in: []const u16,
    g_in: []const u16,
    tm: []const TreeRowMeta,
    acc: ?c.Accum,
    order: g.Order,
    want: []f64,
    mag: ?[]f64,
) void {
    const sm = 1.0 / @sqrt(128.0);
    var terms: [128]f64 = undefined;
    for (0..rows) |r| {
        const m = tm[r];
        var anc: [16]u32 = undefined;
        var na: usize = 0;
        for (0..rows) |j| if (((m.anc_mask >> @intCast(j)) & 1) != 0) {
            anc[na] = @intCast(j);
            na += 1;
        };
        const k_min: u32 = if (m.rope_pos + 1 > window) m.rope_pos + 1 - window else 0;
        const k_len: u32 = (m.rope_pos + 1) - k_min;
        for (0..n_heads) |h| {
            const qb = (r * n_heads + h) * 128;
            var scores: [16]f64 = undefined;
            var m_max: f64 = -std.math.inf(f64);
            for (0..k_len) |t| {
                const lp = k_min + @as(u32, @intCast(t));
                const kp = if (lp < base_pos) lp else base_pos + anc[lp - base_pos];
                const cp = kp & (ring_size - 1);
                for (0..128) |d| terms[d] = bfToF64(q_in[qb + d]) * bfToF64(kc_in[cp * 128 + d]);
                scores[t] = sumSlice(&terms, acc, order) * sm;
                if (scores[t] > m_max) m_max = scores[t];
            }
            var lsum: f64 = 0.0;
            var acc_v: [128]f64 = @splat(0.0);
            var mag_v: [128]f64 = @splat(0.0);
            for (0..k_len) |t| {
                const w = @exp(scores[t] - m_max);
                lsum += w;
                const lp = k_min + @as(u32, @intCast(t));
                const kp = if (lp < base_pos) lp else base_pos + anc[lp - base_pos];
                const cp = kp & (ring_size - 1);
                for (0..128) |d| {
                    const prod = w * bfToF64(vc_in[cp * 128 + d]);
                    acc_v[d] += prod;
                    mag_v[d] += @abs(prod);
                }
            }
            for (0..128) |d| {
                const av = bfRound(acc_v[d] / lsum);
                const gv = bfToF64(g_in[qb + d]);
                const sig = 1.0 / (1.0 + @exp(-gv));
                want[qb + d] = sig * av;
                if (mag) |mb| mb[qb + d] = @abs(want[qb + d]) + (mag_v[d] / @max(lsum, 1e-12)) + 1.0;
            }
        }
    }
}

pub fn evalDfQkRope(
    rows: usize,
    ring_size: usize,
    k_in: []const u16,
    kn_in: []const u16,
    tm: []const TreeRowMeta,
    eps: f32,
    theta: f32,
    acc: ?c.Accum,
    order: g.Order,
    want: []f64,
    mag: ?[]f64,
) void {
    @memset(want, 0.0);
    if (mag) |mb| @memset(mb, 0.0);
    var sq: [128]f64 = undefined;
    var tmp: [128]f64 = undefined;
    for (0..rows) |r| {
        const m = tm[r];
        const cpos = m.cache_pos & (ring_size - 1);
        const bi = r * 128;
        for (0..128) |d| {
            const x = bfToF64(k_in[bi + d]);
            sq[d] = x * x;
        }
        const sc = 1.0 / @sqrt(sumSlice(&sq, acc, order) / 128.0 + @as(f64, eps));
        for (0..128) |d| tmp[d] = bfRound(bfToF64(kn_in[d]) * bfRound(bfToF64(k_in[bi + d]) * sc));
        ropeApply(&tmp, m.rope_pos, theta);
        for (0..128) |d| {
            want[cpos * 128 + d] = bfRound(tmp[d]);
            if (mag) |mb| mb[cpos * 128 + d] = @abs(tmp[d]) + 1.0;
        }
    }
}

pub fn evalDfEdges(
    slots: usize,
    anchor_tok: u32,
    uv: []const f32,
    ui: []const u32,
    sg_h: []const u16,
    pred_cb: []const u16,
    succ_cb: []const u16,
    acc: ?c.Accum,
    order: g.Order,
    want: []f64,
    mag: ?[]f64,
) void {
    const top: usize = 16;
    var terms: [256]f64 = undefined;
    for (0..slots) |e| {
        for (0..top) |pr| {
            const out_base = (e * top + pr) * top;
            if (e == 0 and pr > 0) {
                for (0..top) |ci| {
                    want[out_base + ci] = 0.0;
                    if (mag) |mb| mb[out_base + ci] = 1.0;
                }
                continue;
            }
            const prev = if (e == 0) anchor_tok else ui[(e - 1) * top + pr];
            var sc: [16]f64 = undefined;
            var mx: f64 = -std.math.inf(f64);
            var l1_max: f64 = 1.0;
            for (0..top) |ci| {
                const cand = ui[e * top + ci];
                var l1: f64 = @abs(@as(f64, uv[e * top + ci]));
                for (0..256) |d| {
                    const ah = bfRound(bfToF64(pred_cb[prev * 256 + d]) * bfToF64(sg_h[e * 256 + d]));
                    terms[d] = ah * bfToF64(succ_cb[cand * 256 + d]);
                    l1 += @abs(terms[d]);
                }
                if (l1 > l1_max) l1_max = l1;
                sc[ci] = @as(f64, uv[e * top + ci]) + sumSlice(&terms, acc, order);
                if (sc[ci] > mx) mx = sc[ci];
            }
            var tot: f64 = 0.0;
            var ex: [16]f64 = undefined;
            for (0..top) |ci| {
                ex[ci] = if (std.math.isFinite(mx) and std.math.isFinite(sc[ci])) @exp(sc[ci] - mx) else 0.0;
                tot += ex[ci];
            }
            for (0..top) |ci| {
                want[out_base + ci] = if (tot > 0.0) ex[ci] / tot else 0.0;
                if (mag) |mb| mb[out_base + ci] = l1_max;
            }
        }
    }
}
