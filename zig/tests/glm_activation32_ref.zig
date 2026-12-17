//! Independent float64 reference oracle for GLM-5.3-Flash float32 activations on the exact stored weights.
const std = @import("std");
const tf = @import("tensorfold");
const cfg = tf.glm.config;
const wts = tf.glm.weights;

pub fn fromBf16(h: u16) f64 {
    return @as(f32, @bitCast(@as(u32, h) << 16));
}

pub fn toBf16F64(v: f64) f64 {
    const f: f32 = @floatCast(v);
    const u: u32 = @bitCast(f);
    if ((u & 0x7fff_ffff) > 0x7f80_0000) return std.math.nan(f64);
    return fromBf16(@truncate((u +% 0x7fff +% ((u >> 16) & 1)) >> 16));
}

fn maybeRound(v: f64, round_bf16: bool) f64 {
    return if (round_bf16) toBf16F64(v) else v;
}

fn roundSlice(xs: []f64, round_bf16: bool) void {
    if (round_bf16) for (xs) |*v| {
        v.* = toBf16F64(v.*);
    };
}

fn sliceOf(comptime T: type, r: wts.Ref, n: usize) []const T {
    return @as([*]const T, @ptrCast(@alignCast(r.addr())))[0..n];
}

const QView = struct {
    w: []const u32,
    s: []const u16,
    b: []const u16,
    k: usize,
    bits: u8,
    group: u16,

    fn init(q: wts.Affine, rows: usize) QView {
        const k: usize = q.k;
        return .{
            .w = sliceOf(u32, q.w, rows * k * q.bits / 32),
            .s = sliceOf(u16, q.s, rows * (k / q.group)),
            .b = sliceOf(u16, q.b, rows * (k / q.group)),
            .k = k,
            .bits = q.bits,
            .group = q.group,
        };
    }

    fn at(v: QView, row: usize, col: usize) f64 {
        return dequantElem(v.w, v.s, v.b, row, col, v.k, v.bits, v.group);
    }
};

/// Independent bit extraction directly from packed MLX u32 words, without sharing GPU shader code.
pub fn dequantElem(w_words: []const u32, s_bf16: []const u16, b_bf16: []const u16, row: usize, col: usize, k: usize, bits: u8, group: u16) f64 {
    const rw = k * bits / 32;
    const rg = k / group;
    const bit = col * bits;
    const at = row * rw + (bit >> 5);
    const sh: u6 = @intCast(bit & 31);
    const lo: u64 = w_words[at];
    const hi: u64 = if (@as(usize, sh) + bits > 32) w_words[at + 1] else 0;
    const mask: u64 = (@as(u64, 1) << @intCast(bits)) - 1;
    const code: f64 = @floatFromInt(((lo | (hi << 32)) >> sh) & mask);
    const g = row * rg + col / group;
    return code * fromBf16(s_bf16[g]) + fromBf16(b_bf16[g]);
}

pub fn affineMatVec(q: wts.Affine, x: []const f64, out: []f64, limit_n: usize) void {
    const k: usize = q.k;
    for (0..@as(usize, q.more) + 1) |ri| {
        const r = q.run(ri);
        if (r.row >= limit_n or r.n == 0) continue;
        const take = @min(r.n, limit_n - r.row);
        const w = sliceOf(u32, r.w, @as(usize, r.n) * k * r.bits / 32);
        const s = sliceOf(u16, r.s, @as(usize, r.n) * (k / r.group));
        const b = sliceOf(u16, r.b, @as(usize, r.n) * (k / r.group));
        for (0..take) |row| {
            var acc: f64 = 0;
            for (0..k) |col| acc += x[col] * dequantElem(w, s, b, row, col, k, r.bits, r.group);
            out[r.row + row] = acc;
        }
    }
}

pub fn bf16MatVec(w_ref: wts.Ref, n: usize, k: usize, x: []const f64, out: []f64) void {
    const w = sliceOf(u16, w_ref, n * k);
    for (0..n) |row| {
        var acc: f64 = 0;
        for (0..k) |col| acc += x[col] * fromBf16(w[row * k + col]);
        out[row] = acc;
    }
}

pub fn packedRouterMatVec(rp_ref: wts.Ref, e_out: usize, k: usize, x: []const f64, out: []f64) void {
    const rp = sliceOf(u16, rp_ref, e_out * k);
    const iters = k / 32;
    for (0..e_out) |e| {
        const q = e / 4;
        const tn = e % 4;
        var acc: f64 = 0;
        for (0..iters) |i| for (0..8) |thr| for (0..4) |tm| {
            const idx = ((q * 8 + thr) * iters + i) * 16 + tm * 4 + tn;
            acc += x[32 * i + 4 * thr + tm] * fromBf16(rp[idx]);
        };
        out[e] = acc;
    }
}

pub fn embedRow(q: wts.Affine, token: u32, out: []f64) void {
    const v = QView.init(q, q.n);
    for (0..v.k) |col| out[col] = v.at(token, col);
}

pub fn rmsNorm(x: []const f64, w_ref: wts.Ref, out: []f64, eps: f64) void {
    const w = sliceOf(u16, w_ref, x.len);
    var sq: f64 = 0;
    for (x) |v| sq += v * v;
    const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(x.len)) + eps);
    for (x, 0..) |v, i| out[i] = (v * inv) * fromBf16(w[i]);
}

pub fn layerNorm(x: []const f64, w_ref: wts.Ref, b_ref: wts.Ref, out: []f64, eps: f64) void {
    const w = sliceOf(u16, w_ref, x.len);
    const b = sliceOf(u16, b_ref, x.len);
    var mean: f64 = 0;
    for (x) |v| mean += v;
    mean /= @as(f64, @floatFromInt(x.len));
    var sq: f64 = 0;
    for (x) |v| {
        const d = v - mean;
        sq += d * d;
    }
    const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(x.len)) + eps);
    for (x, 0..) |v, i| out[i] = ((v - mean) * inv) * fromBf16(w[i]) + fromBf16(b[i]);
}

pub fn sigmoid(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

pub fn swiglu(g: f64, u: f64, lim: f64) f64 {
    const gt = @min(g, lim);
    const up = @min(@max(u, -lim), lim);
    return (gt * sigmoid(gt)) * up;
}

fn softmax(xs: []const f64, out: []f64) f64 {
    var top: f64 = -std.math.inf(f64);
    for (xs) |v| top = @max(top, v);
    var sum: f64 = 0;
    for (xs, 0..) |v, i| {
        out[i] = @exp(v - top);
        sum += out[i];
    }
    return sum;
}

pub fn hcBoundary(c: *const cfg.Config, x: []f64, branch: []const f64, pending: bool, post: *[4]f64, comb: *[16]f64, hc_opt: ?wts.Hc, norm_w: ?wts.Ref, normed: []f64, round_bf16: bool) void {
    const D: usize = c.hidden;
    if (pending) {
        var next_x: [4 * 256]f64 = undefined;
        for (0..4) |s| for (0..D) |d| {
            var mm: f64 = 0;
            for (0..4) |k| mm += comb[k * 4 + s] * x[k * D + d];
            next_x[s * D + d] = maybeRound(post[s] * branch[d] + mm, round_bf16);
        };
        @memcpy(x[0 .. 4 * D], next_x[0 .. 4 * D]);
    }
    const h = hc_opt orelse return;
    const F = 4 * D;
    const slices = F / 1024;
    const fnp = sliceOf(u16, h.fnp, 24 * F);
    const scale = sliceOf(f32, h.scale, 3);
    const basev = sliceOf(f32, h.base, 24);
    var sq: f64 = 0;
    for (x[0..F]) |v| sq += v * v;
    const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(F)) + c.eps);
    var mix: [24]f64 = @splat(0);
    for (0..6) |og| for (0..8) |sgn| for (0..32) |lane| for (0..slices) |j| for (0..4) |tm| for (0..4) |tn| {
        const w_idx = ((((og * 8 + sgn) * 32 + lane) * slices + j) * 4 + tm) * 4 + tn;
        mix[og * 4 + tm] += fromBf16(fnp[w_idx]) * x[j * 1024 + sgn * 128 + lane * 4 + tn];
    };
    for (&mix) |*m| m.* *= inv;
    var pre: [4]f64 = undefined;
    for (0..4) |s| {
        pre[s] = sigmoid(mix[s] * scale[0] + basev[s]) + c.hc_eps;
        post[s] = 2.0 * sigmoid(mix[4 + s] * scale[1] + basev[4 + s]);
    }
    var rr: [4][4]f64 = undefined;
    for (0..4) |r| {
        var vs: [4]f64 = undefined;
        for (0..4) |k| vs[k] = mix[8 + r * 4 + k] * scale[2] + basev[8 + r * 4 + k];
        const sum = softmax(&vs, &rr[r]) + c.hc_eps;
        for (0..4) |k| rr[r][k] = rr[r][k] / sum + c.hc_eps;
    }
    for (0..c.sinkhorn) |iter| {
        if (iter > 0) for (0..4) |r| {
            const rs = rr[r][0] + rr[r][1] + rr[r][2] + rr[r][3] + c.hc_eps;
            for (0..4) |k| rr[r][k] /= rs;
        };
        for (0..4) |k| {
            const cs = rr[0][k] + rr[1][k] + rr[2][k] + rr[3][k] + c.hc_eps;
            for (0..4) |r| rr[r][k] /= cs;
        }
    }
    for (0..4) |r| @memcpy(comb[r * 4 ..][0..4], &rr[r]);
    var xc: [256]f64 = undefined;
    for (0..D) |d| {
        var v: f64 = 0;
        for (0..4) |s| v += pre[s] * x[s * D + d];
        xc[d] = maybeRound(v, round_bf16);
    }
    rmsNorm(xc[0..D], norm_w.?, normed[0..D], c.eps);
    roundSlice(normed[0..D], round_bf16);
}

const MlaCache = struct {
    keys: []f64,
    ik: []f64,
    ig: []f64,
    pool: []f64,

    fn init(a: std.mem.Allocator, c: *const cfg.Config, cap: usize) !MlaCache {
        return .{ .keys = try a.alloc(f64, cap * c.kv_lora), .ik = try a.alloc(f64, cap * c.i_dim), .ig = try a.alloc(f64, cap * c.i_dim), .pool = try a.alloc(f64, (cap / c.kpool + 1) * c.i_dim) };
    }
    fn reset(m: MlaCache) void {
        for ([_][]f64{ m.keys, m.ik, m.ig, m.pool }) |b| @memset(b, 0);
    }
    fn deinit(m: MlaCache, a: std.mem.Allocator) void {
        for ([_][]f64{ m.keys, m.ik, m.ig, m.pool }) |b| a.free(b);
    }
};

pub const RefState = struct {
    a: std.mem.Allocator,
    kda_st: []f64,
    kda_cs: []f64,
    mla: MlaCache,
    mtp: MlaCache,
    pos: usize = 0,
    mtp_pos: usize = 0,

    pub fn init(a: std.mem.Allocator, c: *const cfg.Config, cap: usize) !RefState {
        const s = RefState{ .a = a, .kda_st = try a.alloc(f64, @as(usize, c.kda_heads) * c.kda_dim * c.kda_dim), .kda_cs = try a.alloc(f64, @as(usize, c.conv - 1) * 3 * c.kdaWidth()), .mla = try MlaCache.init(a, c, cap), .mtp = try MlaCache.init(a, c, cap) };
        s.reset();
        return s;
    }
    pub fn reset(s: RefState) void {
        @memset(s.kda_st, 0);
        @memset(s.kda_cs, 0);
        s.mla.reset();
        s.mtp.reset();
    }
    pub fn deinit(s: *RefState) void {
        s.a.free(s.kda_st);
        s.a.free(s.kda_cs);
        s.mla.deinit(s.a);
        s.mtp.deinit(s.a);
    }
};

fn kdaOneRow(c: *const cfg.Config, w: *const wts.Kda, s: *RefState, x_in: []const f64, branch: []f64, round_bf16: bool) void {
    const W: usize = c.kdaWidth();
    const H: usize = c.kda_heads;
    const dk: usize = c.kda_dim;
    const C3 = 3 * W;
    var proj: [2048]f64 = undefined;
    affineMatVec(w.in_proj, x_in, proj[0..c.kdaProj()], c.kdaProj());
    roundSlice(proj[0..c.kdaProj()], round_bf16);
    var fb: [512]f64 = undefined;
    var gb: [512]f64 = undefined;
    affineMatVec(w.f_b, proj[C3 .. C3 + dk], fb[0..W], W);
    affineMatVec(w.g_b, proj[C3 + dk .. C3 + 2 * dk], gb[0..W], W);
    roundSlice(fb[0..W], round_bf16);
    roundSlice(gb[0..W], round_bf16);
    const cw = sliceOf(f32, w.conv_w, c.conv * C3);
    const a_exp = sliceOf(f32, w.a, H);
    const dtb = sliceOf(f32, w.dt_bias, W);
    const onw = sliceOf(f32, w.o_norm, dk);
    var y: [512]f64 = undefined;
    for (0..H) |h| {
        var q: [128]f64 = undefined;
        var k: [128]f64 = undefined;
        var v: [128]f64 = undefined;
        var g: [128]f64 = undefined;
        for (0..3) |part| for (0..dk) |d| {
            const ch = part * W + h * dk + d;
            var acc: f64 = 0;
            for (0..c.conv) |j| {
                const xv = if (j < c.conv - 1) s.kda_cs[j * C3 + ch] else proj[ch];
                acc += xv * cw[j * C3 + ch];
            }
            acc = maybeRound(acc, round_bf16);
            const sv = maybeRound(acc * sigmoid(acc), round_bf16);
            if (part == 0) q[d] = sv else if (part == 1) k[d] = sv else v[d] = sv;
        };
        var pq: f64 = 0;
        var pk: f64 = 0;
        for (0..dk) |d| {
            pq += q[d] * q[d];
            pk += k[d] * k[d];
            g[d] = @exp(c.lower_bound * sigmoid(a_exp[h] * (fb[h * dk + d] + dtb[h * dk + d])));
        }
        const rq = 1.0 / @sqrt(pq + 1e-6);
        const rk = 1.0 / @sqrt(pk + 1e-6);
        const qscale = 1.0 / @sqrt(@as(f64, @floatFromInt(dk)));
        for (0..dk) |d| {
            q[d] = maybeRound((q[d] * rq) * qscale, round_bf16);
            k[d] = maybeRound(k[d] * rk, round_bf16);
        }
        const beta = sigmoid(proj[C3 + 2 * dk + h]);
        var y_h: [128]f64 = undefined;
        for (0..dk) |dv| {
            var kv: f64 = 0;
            for (0..dk) |ds| {
                const si = (h * dk + dv) * dk + ds;
                s.kda_st[si] *= g[ds];
                kv += s.kda_st[si] * k[ds];
            }
            const delta = (v[dv] - kv) * beta;
            var o: f64 = 0;
            for (0..dk) |ds| {
                const si = (h * dk + dv) * dk + ds;
                s.kda_st[si] += k[ds] * delta;
                o += s.kda_st[si] * q[ds];
            }
            y_h[dv] = maybeRound(o, round_bf16);
        }
        var po: f64 = 0;
        for (0..dk) |d| po += y_h[d] * y_h[d];
        const rn = 1.0 / @sqrt(po / @as(f64, @floatFromInt(dk)) + c.eps);
        for (0..dk) |d| y[h * dk + d] = maybeRound((y_h[d] * rn) * onw[d] * sigmoid(gb[h * dk + d]), round_bf16);
    }
    for (0..c.conv - 2) |m| @memcpy(s.kda_cs[m * C3 ..][0..C3], s.kda_cs[(m + 1) * C3 ..][0..C3]);
    @memcpy(s.kda_cs[(c.conv - 2) * C3 ..][0..C3], proj[0..C3]);
    affineMatVec(w.o_proj, y[0..W], branch[0..c.hidden], c.hidden);
    roundSlice(branch[0..c.hidden], round_bf16);
}

fn mlaOneRow(c: *const cfg.Config, w: *const wts.Mla, mc: MlaCache, pos: usize, x_in: []const f64, branch: []f64, round_bf16: bool) void {
    const H: usize = c.mla_heads;
    const R: usize = c.kv_lora;
    const DI: usize = c.i_dim;
    var xp: [2048]f64 = undefined;
    var qr: [512]f64 = undefined;
    var qp: [2048]f64 = undefined;
    var iw: [64]f64 = undefined;
    affineMatVec(w.x_proj, x_in, xp[0..c.xProj()], c.xProj());
    roundSlice(xp[0..c.xProj()], round_bf16);
    rmsNorm(xp[0..c.q_lora], w.q_norm, qr[0..c.q_lora], c.eps);
    rmsNorm(xp[c.q_lora .. c.q_lora + R], w.kv_norm, mc.keys[pos * R ..][0..R], c.eps);
    layerNorm(xp[c.q_lora + R .. c.q_lora + R + DI], w.k_norm_w, w.k_norm_b, mc.ik[pos * DI ..][0..DI], 1e-6);
    for (0..c.i_heads) |i| iw[i] = xp[c.q_lora + R + DI + i] * (1.0 / 64.0);
    packedRouterMatVec(w.igate, DI, c.hidden, x_in, mc.ig[pos * DI ..][0..DI]);
    roundSlice(qr[0..c.q_lora], round_bf16);
    roundSlice(mc.keys[pos * R ..][0..R], round_bf16);
    roundSlice(mc.ik[pos * DI ..][0..DI], round_bf16);
    roundSlice(mc.ig[pos * DI ..][0..DI], round_bf16);
    roundSlice(iw[0..c.i_heads], round_bf16);
    if ((pos + 1) % c.kpool == 0) {
        const blk = pos / c.kpool;
        const ape = sliceOf(u16, w.ape, @as(usize, c.kpool) * DI);
        for (0..DI) |d| {
            var lg: [16]f64 = undefined;
            var ex: [16]f64 = undefined;
            for (0..c.kpool) |j| lg[j] = mc.ig[(blk * c.kpool + j) * DI + d] + fromBf16(ape[j * DI + d]);
            const sum = softmax(lg[0..c.kpool], ex[0..c.kpool]);
            var out: f64 = 0;
            for (0..c.kpool) |j| out += (ex[j] / sum) * mc.ik[(blk * c.kpool + j) * DI + d];
            mc.pool[blk * DI + d] = maybeRound(out, round_bf16);
        }
    }
    affineMatVec(w.qr_proj, qr[0..c.q_lora], qp[0..c.qrProj()], c.qrProj());
    roundSlice(qp[0..c.qrProj()], round_bf16);
    var ql: [1024]f64 = undefined;
    const qq = if (w.absorbed) |pair| QView.init(pair[0], pair[0].n) else QView.init(w.kv_b, w.kv_b.n);
    for (0..H) |h| for (0..R) |n| {
        var acc: f64 = 0;
        for (0..c.nope) |k| acc += qp[h * c.nope + k] * (if (w.absorbed != null) qq.at(h * R + n, k) else qq.at(h * (c.nope + c.v_dim) + k, n));
        ql[h * R + n] = maybeRound(acc, round_bf16);
    };
    var idx_buf: [128]usize = undefined;
    var nkeys: usize = 0;
    if (pos + 1 <= c.i_topk) {
        nkeys = pos + 1;
        for (0..nkeys) |j| idx_buf[j] = j;
    } else {
        const blocks = (pos + 1) / c.kpool;
        var bscores: [64]f64 = undefined;
        for (0..blocks) |blk| {
            var tot: f64 = 0;
            for (0..c.i_heads) |ih| {
                var dot: f64 = 0;
                for (0..DI) |d| dot += qp[H * c.nope + ih * DI + d] * mc.pool[blk * DI + d];
                tot += iw[ih] * @max(dot, 0.0);
            }
            bscores[blk] = tot;
        }
        var chosen: [64]bool = @splat(false);
        const top_b = @min(blocks, c.i_topk / c.kpool);
        for (0..top_b) |_| {
            var best_i: usize = 0;
            var best_s: f64 = -std.math.inf(f64);
            for (0..blocks) |b| if (!chosen[b] and bscores[b] > best_s) {
                best_s = bscores[b];
                best_i = b;
            };
            chosen[best_i] = true;
        }
        for (0..blocks) |b| if (chosen[b]) {
            for (0..c.kpool) |j| {
                idx_buf[nkeys] = b * c.kpool + j;
                nkeys += 1;
            }
        };
        const tail = (pos + 1) % c.kpool;
        for (0..tail) |j| {
            idx_buf[nkeys] = pos + 1 - tail + j;
            nkeys += 1;
        }
    }
    var att: [1024]f64 = undefined;
    for (0..H) |h| {
        var scs: [128]f64 = undefined;
        var pr: [128]f64 = undefined;
        for (0..nkeys) |j| {
            var dot: f64 = 0;
            for (0..R) |d| dot += ql[h * R + d] * mc.keys[idx_buf[j] * R + d];
            scs[j] = dot * (1.0 / 16.0);
        }
        const denom = softmax(scs[0..nkeys], pr[0..nkeys]);
        for (0..R) |d| {
            var acc: f64 = 0;
            for (0..nkeys) |j| acc += pr[j] * mc.keys[idx_buf[j] * R + d];
            att[h * R + d] = maybeRound(acc / denom, round_bf16);
        }
    }
    const v_st = if (w.absorbed != null) c.v_dim else c.nope + c.v_dim;
    const v_b = if (w.absorbed != null) 0 else c.nope;
    const vq = if (w.absorbed) |pair| QView.init(pair[1], pair[1].n) else QView.init(w.kv_b, w.kv_b.n);
    var vals: [1024]f64 = undefined;
    for (0..H) |h| for (0..c.v_dim) |n| {
        var acc: f64 = 0;
        for (0..R) |k| acc += att[h * R + k] * vq.at(h * v_st + v_b + n, k);
        vals[h * c.v_dim + n] = maybeRound(acc, round_bf16);
    };
    affineMatVec(w.o_proj, vals[0 .. H * c.v_dim], branch[0..c.hidden], c.hidden);
    roundSlice(branch[0..c.hidden], round_bf16);
}

fn moeOneRow(c: *const cfg.Config, w: *const wts.Moe, x_in: []const f64, branch: []f64, round_bf16: bool) void {
    const D: usize = c.hidden;
    const N: usize = c.moe_inter;
    var sh_gu: [512]f64 = undefined;
    var sh_act: [256]f64 = undefined;
    var ys: [256]f64 = undefined;
    affineMatVec(w.sh_gate_up, x_in, sh_gu[0 .. 2 * N], 2 * N);
    for (0..N) |i| sh_act[i] = swiglu(sh_gu[i], sh_gu[N + i], c.swiglu_limit);
    affineMatVec(w.sh_down, sh_act[0..N], ys[0..D], D);
    var rlog: [64]f64 = undefined;
    packedRouterMatVec(w.router, c.experts, D, x_in, rlog[0..c.experts]);
    const bias = sliceOf(f32, w.bias, c.experts);
    var sc: [64]f64 = undefined;
    var crit: [64]f64 = undefined;
    for (0..c.experts) |e| {
        sc[e] = sigmoid(rlog[e]);
        crit[e] = sc[e] + bias[e];
    }
    var picks: [16]usize = undefined;
    var pw: [16]f64 = undefined;
    var used: [64]bool = @splat(false);
    var total: f64 = 0;
    for (0..c.topk) |k| {
        var best_e: usize = 0;
        var best_v: f64 = -std.math.inf(f64);
        for (0..c.experts) |e| if (!used[e] and crit[e] > best_v) {
            best_v = crit[e];
            best_e = e;
        };
        used[best_e] = true;
        picks[k] = best_e;
        pw[k] = sc[best_e];
        total += sc[best_e];
    }
    const gq = QView.init(w.gate, @as(usize, c.experts) * N);
    const uq = QView.init(w.up, @as(usize, c.experts) * N);
    const dq = QView.init(w.down, @as(usize, c.experts) * D);
    @memset(branch[0..D], 0);
    for (0..c.topk) |k| {
        const wt = (if (c.norm_topk) pw[k] / total else pw[k]) * c.routed_scale;
        const e = picks[k];
        var eact: [256]f64 = undefined;
        for (0..N) |n| {
            var ga: f64 = 0;
            var ua: f64 = 0;
            for (0..D) |d| {
                ga += x_in[d] * gq.at(e * N + n, d);
                ua += x_in[d] * uq.at(e * N + n, d);
            }
            eact[n] = maybeRound(swiglu(ga, ua, c.swiglu_limit), round_bf16);
        }
        for (0..D) |d| {
            var acc: f64 = 0;
            for (0..N) |n| acc += eact[n] * dq.at(e * D + d, n);
            branch[d] += wt * maybeRound(acc, round_bf16);
        }
    }
    for (0..D) |d| branch[d] = maybeRound(branch[d] + ys[d], round_bf16);
}

/// Run one token through the full synthetic backbone + head in independent f64 (or simulated bf16 rounding).
pub fn stepBackboneAndHead(c: *const cfg.Config, w: *const wts.Weights, s: *RefState, token: u32, hidden_out: []f64, logits_out: []f64, round_bf16: bool) void {
    const D: usize = c.hidden;
    var h: [256]f64 = undefined;
    var x: [4 * 256]f64 = undefined;
    var normed: [256]f64 = undefined;
    var branch: [256]f64 = undefined;
    var post: [4]f64 = @splat(0);
    var comb: [16]f64 = @splat(0);
    embedRow(w.embed, token, h[0..D]);
    roundSlice(h[0..D], round_bf16);
    for (0..4) |si| @memcpy(x[si * D ..][0..D], h[0..D]);
    var pending = false;
    for (0..c.run) |li| {
        const L = &w.layers[li];
        const hcs = L.hc.?;
        hcBoundary(c, x[0 .. 4 * D], branch[0..D], pending, &post, &comb, hcs[0], L.in_norm, normed[0..D], round_bf16);
        switch (L.attn) {
            .kda => |*a| kdaOneRow(c, a, s, normed[0..D], branch[0..D], round_bf16),
            .mla => |*a| mlaOneRow(c, a, s.mla, s.pos, normed[0..D], branch[0..D], round_bf16),
        }
        hcBoundary(c, x[0 .. 4 * D], branch[0..D], true, &post, &comb, hcs[1], L.post_norm, normed[0..D], round_bf16);
        switch (L.mlp) {
            .dense => |*dn| {
                var gu: [1024]f64 = undefined;
                var actd: [512]f64 = undefined;
                affineMatVec(dn.gate_up, normed[0..D], gu[0 .. 2 * c.dense_inter], 2 * c.dense_inter);
                for (0..c.dense_inter) |i| actd[i] = maybeRound(swiglu(gu[i], gu[c.dense_inter + i], c.swiglu_limit), round_bf16);
                affineMatVec(dn.down, actd[0..c.dense_inter], branch[0..D], D);
                roundSlice(branch[0..D], round_bf16);
            },
            .moe => |*m| moeOneRow(c, m, normed[0..D], branch[0..D], round_bf16),
        }
        pending = true;
    }
    hcBoundary(c, x[0 .. 4 * D], branch[0..D], true, &post, &comb, null, null, normed[0..D], round_bf16);
    var raw: [256]f64 = undefined;
    for (0..D) |d| raw[d] = (x[d] + x[D + d] + x[2 * D + d] + x[3 * D + d]) * 0.25;
    roundSlice(raw[0..D], round_bf16);
    rmsNorm(raw[0..D], w.norm, hidden_out[0..D], c.eps);
    roundSlice(hidden_out[0..D], round_bf16);
    affineMatVec(w.head, hidden_out[0..D], logits_out[0..c.vocab], c.vocab);
    roundSlice(logits_out[0..c.vocab], round_bf16);
    s.pos += 1;
}

/// Independent f64 reference for one MTP step (`absorb` + `finish` + `drafts`).
pub fn stepMtp(c: *const cfg.Config, w: *const wts.Weights, s: *RefState, h_in: []const f64, next_tok: u32, draft_vocab: u32, m_x_out: []f64, logits_out: []f64) void {
    const D: usize = c.hidden;
    const m = w.mtp.?;
    const L = &w.layers[c.layers];
    var emb: [256]f64 = undefined;
    var eh: [512]f64 = undefined;
    var mx: [256]f64 = undefined;
    var mxn: [256]f64 = undefined;
    var branch: [256]f64 = undefined;
    var mout: [256]f64 = undefined;
    var mhn: [256]f64 = undefined;
    embedRow(w.embed, next_tok, emb[0..D]);
    rmsNorm(emb[0..D], m.enorm, eh[0..D], c.eps);
    rmsNorm(h_in[0..D], m.hnorm, eh[D .. 2 * D], c.eps);
    if (m.eh_bf16) |eh_w| bf16MatVec(eh_w, D, 2 * D, eh[0 .. 2 * D], mx[0..D]) else affineMatVec(m.eh_proj, eh[0 .. 2 * D], mx[0..D], D);
    rmsNorm(mx[0..D], L.in_norm, mxn[0..D], c.eps);
    mlaOneRow(c, &L.attn.mla, s.mtp, s.mtp_pos, mxn[0..D], branch[0..D], false);
    for (0..D) |d| mout[d] = mx[d] + branch[d];
    rmsNorm(mout[0..D], L.post_norm, mxn[0..D], c.eps);
    moeOneRow(c, &L.mlp.moe, mxn[0..D], branch[0..D], false);
    for (0..D) |d| m_x_out[d] = mout[d] + branch[d];
    rmsNorm(m_x_out[0..D], m.norm, mhn[0..D], c.eps);
    affineMatVec(w.draft_head orelse w.head, mhn[0..D], logits_out[0..draft_vocab], draft_vocab);
    s.mtp_pos += 1;
}
