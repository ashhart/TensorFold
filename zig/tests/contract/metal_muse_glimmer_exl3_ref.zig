//! Float64 reference and accumulator-simulation evaluators for Muse Glimmer EXL3 Metal contract probes.
const std = @import("std");
const contract = @import("contract");

const c = contract.spec;
const g = contract.gates;

const inv_sqrt128: f64 = 1.0 / @sqrt(@as(f64, 128.0));

pub const RowMeta = extern struct { slot: u32, pos: u32 };

pub fn bfRound(x: f64) f64 {
    if (!std.math.isFinite(x)) return x;
    return c.fromBf16(c.toBf16(@floatCast(x)));
}

fn siluF64(x: f64) f64 {
    return x / (1.0 + @exp(-x));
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

fn l1Sum(vals: []const f64) f64 {
    var s: f64 = 0.0;
    for (vals) |v| s += @abs(v);
    return s;
}

fn ropeHead128(
    sums: []const f32,
    sv: []const f16,
    pos: f64,
    eps: f32,
    scale_mult: f64,
    theta: f32,
    acc: ?c.Accum,
    order: g.Order,
    want_out: []f64,
    mag_out: ?[]f64,
) void {
    var h_in: [128]f64 = undefined;
    var h_out: [128]f64 = undefined;
    var xh: [128]f64 = undefined;
    var yh: [128]f64 = undefined;
    var sq: [128]f64 = undefined;
    for (0..128) |j| h_in[j] = sums[j];
    hadamard128(&h_in, &h_out, acc, order);
    for (0..128) |j| xh[j] = bfRound(h_out[j] * @as(f64, sv[j]));
    for (0..128) |j| sq[j] = xh[j] * xh[j];
    const tot = sumSlice(&sq, acc, order);
    const sc = (1.0 / @sqrt(tot / 128.0 + @as(f64, eps))) * scale_mult;
    for (0..128) |j| yh[j] = bfRound(xh[j] * sc);
    for (0..64) |tid| {
        var y0 = yh[tid];
        var y1 = yh[tid + 64];
        if (theta > 0.0) {
            const ang = pos * std.math.pow(f64, @as(f64, theta), -@as(f64, @floatFromInt(2 * tid)) / 128.0);
            const cs = @cos(ang);
            const sn = @sin(ang);
            const r0 = y0 * cs - y1 * sn;
            const r1 = y1 * cs + y0 * sn;
            y0 = r0;
            y1 = r1;
        }
        want_out[tid] = y0;
        want_out[tid + 64] = y1;
        if (mag_out) |mp| {
            const m = @max(@abs(y0) + @abs(y1), 1.0);
            mp[tid] = m;
            mp[tid + 64] = m;
        }
    }
}

pub fn evalSwiglu(
    rows: usize,
    D: usize,
    g_sums: []const f32,
    u_sums: []const f32,
    g_sv: []const f16,
    u_sv: []const f16,
    d_su: []const f16,
    acc: ?c.Accum,
    order: g.Order,
    want: []f64,
    mag: ?[]f64,
) void {
    var h_in: [128]f64 = undefined;
    var h_g: [128]f64 = undefined;
    var h_u: [128]f64 = undefined;
    var h_out: [128]f64 = undefined;
    for (0..rows) |r| for (0..D / 128) |blk| {
        const bi = blk * 128;
        for (0..128) |j| h_in[j] = g_sums[r * D + bi + j];
        hadamard128(&h_in, &h_g, acc, order);
        for (0..128) |j| h_in[j] = u_sums[r * D + bi + j];
        hadamard128(&h_in, &h_u, acc, order);
        for (0..128) |j| {
            const gv = bfRound(h_g[j] * @as(f64, g_sv[bi + j]));
            const uv = bfRound(h_u[j] * @as(f64, u_sv[bi + j]));
            h_in[j] = bfRound(siluF64(gv) * uv) * @as(f64, d_su[bi + j]);
        }
        hadamard128(&h_in, &h_out, acc, order);
        const m_blk = l1Sum(&h_in) * inv_sqrt128;
        for (0..128) |j| {
            want[r * D + bi + j] = h_out[j];
            if (mag) |mp| mp[r * D + bi + j] = @max(m_blk, @abs(h_out[j]));
        }
    };
}

pub fn evalQkvgRope(
    rows: usize,
    n_heads: u32,
    n_kv: u32,
    q_sums: []const f32,
    k_sums: []const f32,
    v_sums: []const f32,
    g_sums: []const f32,
    sv: [4][]const f16,
    mrows: []const RowMeta,
    eps: f32,
    qk_scale: f32,
    theta: f32,
    acc: ?c.Accum,
    order: g.Order,
    want: []f64,
    mag: ?[]f64,
) void {
    const q_dim: usize = @as(usize, n_heads) * 128;
    const kv_dim: usize = @as(usize, n_kv) * 128;
    const off_g = rows * q_dim;
    const off_k = 2 * rows * q_dim;
    const off_v = off_k + rows * kv_dim;
    var h_in: [128]f64 = undefined;
    var h_out: [128]f64 = undefined;
    for (0..rows) |r| {
        const pos: f64 = @floatFromInt(mrows[r].pos);
        for (0..n_heads) |h| {
            const bi = h * 128;
            const q_off = r * q_dim + bi;
            ropeHead128(q_sums[q_off..][0..128], sv[0][bi..][0..128], pos, eps, qk_scale, theta, acc, order, want[q_off..][0..128], if (mag) |mp| mp[q_off..][0..128] else null);
            for (0..128) |j| h_in[j] = g_sums[q_off + j];
            hadamard128(&h_in, &h_out, acc, order);
            const mg_l1 = l1Sum(&h_in) * inv_sqrt128;
            for (0..128) |j| {
                const gv = h_out[j] * @as(f64, sv[3][bi + j]);
                want[off_g + q_off + j] = gv;
                if (mag) |mp| mp[off_g + q_off + j] = @max(mg_l1 * @abs(@as(f64, sv[3][bi + j])), 1.0);
            }
        }
        for (0..n_kv) |h| {
            const bi = h * 128;
            const k_off = r * kv_dim + bi;
            ropeHead128(k_sums[k_off..][0..128], sv[1][bi..][0..128], pos, eps, 1.0, theta, acc, order, want[off_k + k_off ..][0..128], if (mag) |mp| mp[off_k + k_off ..][0..128] else null);
            for (0..128) |j| h_in[j] = v_sums[k_off + j];
            hadamard128(&h_in, &h_out, acc, order);
            const mv_l1 = l1Sum(&h_in) * inv_sqrt128;
            for (0..128) |j| {
                const vv = h_out[j] * @as(f64, sv[2][bi + j]);
                want[off_v + k_off + j] = vv;
                if (mag) |mp| mp[off_v + k_off + j] = @max(mv_l1 * @abs(@as(f64, sv[2][bi + j])), 1.0);
            }
        }
    }
}

pub fn evalPostRstd(
    a: std.mem.Allocator,
    rows: usize,
    D: usize,
    res_bf: []const u16,
    upd_bf: []const u16,
    w_bf: []const u16,
    post_eps: f32,
    next_eps: f32,
    acc: ?c.Accum,
    order: g.Order,
    want: []f64,
    mag: ?[]f64,
) !void {
    const sq = try a.alloc(f64, D);
    defer a.free(sq);
    for (0..rows) |r| {
        for (0..D) |k| {
            const uv = c.fromBf16(upd_bf[r * D + k]);
            sq[k] = uv * uv;
        }
        const rstd_p = 1.0 / @sqrt(sumSlice(sq, acc, order) / @as(f64, @floatFromInt(D)) + @as(f64, post_eps));
        for (0..D) |k| {
            const uv = c.fromBf16(upd_bf[r * D + k]);
            const wv = c.fromBf16(w_bf[k]);
            const rv = c.fromBf16(res_bf[r * D + k]);
            const nr = bfRound(rv + bfRound((uv * rstd_p) * (1.0 + wv)));
            sq[k] = nr * nr;
        }
        const rstd_n = 1.0 / @sqrt(sumSlice(sq, acc, order) / @as(f64, @floatFromInt(D)) + @as(f64, next_eps));
        want[r] = rstd_n;
        if (mag) |mp| mp[r] = @max(@abs(rstd_n), 1.0);
    }
}

pub fn evalNormRot(
    a: std.mem.Allocator,
    rows: usize,
    D: usize,
    x_bf: []const u16,
    w_bf: []const u16,
    rstd_in: []const f32,
    su: [4][]const f16,
    n_out: u32,
    add_one: bool,
    acc: ?c.Accum,
    order: g.Order,
    want: []f64,
    mag: ?[]f64,
) !void {
    const buf = try a.alloc(f64, D);
    defer a.free(buf);
    var h_in: [128]f64 = undefined;
    var h_out: [128]f64 = undefined;
    for (0..rows) |r| {
        const rstd: f64 = rstd_in[r];
        for (0..D) |k| {
            const xv = c.fromBf16(x_bf[r * D + k]);
            const wv = c.fromBf16(w_bf[k]);
            buf[k] = bfRound((xv * rstd) * (if (add_one) 1.0 + wv else wv));
        }
        for (0..n_out) |oi| {
            const out_off = oi * rows * D + r * D;
            for (0..D / 128) |blk| {
                const bi = blk * 128;
                for (0..128) |j| h_in[j] = buf[bi + j] * @as(f64, su[oi][bi + j]);
                hadamard128(&h_in, &h_out, acc, order);
                const m_blk = l1Sum(&h_in) * inv_sqrt128;
                for (0..128) |j| {
                    want[out_off + bi + j] = h_out[j];
                    if (mag) |mp| mp[out_off + bi + j] = @max(m_blk, @abs(h_out[j]));
                }
            }
        }
    }
}

pub fn evalEmbedRms(
    a: std.mem.Allocator,
    rows: usize,
    D: usize,
    table_bf: []const u16,
    ids: []const u32,
    eps: f32,
    acc: ?c.Accum,
    order: g.Order,
    want: []f64,
    mag: ?[]f64,
) !void {
    const sq = try a.alloc(f64, D);
    defer a.free(sq);
    for (0..rows) |r| {
        const tok = ids[r];
        for (0..D) |k| {
            const xv = c.fromBf16(table_bf[@as(usize, tok) * D + k]);
            sq[k] = xv * xv;
        }
        const rstd = 1.0 / @sqrt(sumSlice(sq, acc, order) / @as(f64, @floatFromInt(D)) + @as(f64, eps));
        for (0..D) |k| {
            const xv = c.fromBf16(table_bf[@as(usize, tok) * D + k]);
            want[r * D + k] = xv * rstd;
            if (mag) |mp| mp[r * D + k] = @max(@abs(xv * rstd), 1.0);
        }
    }
}

pub fn evalDfEmbed(rows: usize, D: usize, table_bf: []const u16, anchor_tok: u32, mask_tok: u32, want: []f64, mag: ?[]f64) void {
    for (0..rows) |r| {
        const tok = if (r == 0) anchor_tok else mask_tok;
        for (0..D) |k| {
            const xv = c.fromBf16(table_bf[@as(usize, tok) * D + k]);
            want[r * D + k] = xv;
            if (mag) |mp| mp[r * D + k] = @abs(xv);
        }
    }
}
