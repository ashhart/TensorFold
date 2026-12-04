//! Host models of the DSpark prep and attention kernels, with the card's own exp, exp2, cos, sin and rsqrt.
const std = @import("std");
const k_ = @import("contract_inkling2_dspark_case.zig");
const Case = k_.Case;
const Xd = @import("inkling2_xpu").dspark;

const hd = 128;
const rope_k: f32 = 19.931568569324174; // log2(1e6)

/// What dsp_prep is launched with.
pub const Prep = struct {
    nq: u32,
    ring: u32,
    pos0: u32,
    keep_from: u32,
};

/// Expected q rows, K and V caches as float64; the caches come in holding what they started as.
pub fn prep(s: *Case, w: Prep, rows: usize, want_q: []f64, want_k: []f64, want_v: []f64) !void {
    const a = s.rig.a;
    const q = std.mem.bytesAsSlice(u16, s.host[0]);
    const k = std.mem.bytesAsSlice(u16, s.host[1]);
    const v = std.mem.bytesAsSlice(u16, s.host[2]);
    const qw = std.mem.bytesAsSlice(u16, s.host[3]);
    const kw = std.mem.bytesAsSlice(u16, s.host[4]);
    const nq: usize = w.nq;
    const heads = nq + 8;
    // the rope's angles: exp2 of the card's, then pos * it, then the card's cos and sin
    var arg2: [64]f32 = undefined;
    var e2: [64]f32 = undefined;
    for (&arg2, 0..) |*x, t| x.* = -(@as(f32, @floatFromInt(t)) / 64.0) * rope_k;
    try s.card(.exp2, &arg2, &e2);
    const ang = try a.alloc(f32, rows * 64);
    defer a.free(ang);
    const cs = try a.alloc(f32, rows * 64);
    defer a.free(cs);
    const sn = try a.alloc(f32, rows * 64);
    defer a.free(sn);
    for (0..rows) |r| for (0..64) |t| {
        ang[r * 64 + t] = @as(f32, @floatFromInt(w.pos0 + r)) * e2[t];
    };
    try s.card(.cos, ang, cs);
    try s.card(.sin, ang, sn);
    // every head's norm: one sum of squares a work-group, one rsqrt of the card's
    const sums = try a.alloc(f32, rows * heads);
    defer a.free(sums);
    const inv = try a.alloc(f32, rows * heads);
    defer a.free(inv);
    var items: [64]f32 = undefined;
    for (0..rows) |r| for (0..heads) |h| {
        const row = srcRow(q, k, r, h, nq);
        for (&items, 0..) |*it, t| {
            const x = Case.bf32(row[t]);
            const y = Case.bf32(row[t + 64]);
            it.* = x * x + y * y;
        }
        sums[r * heads + h] = k_.wgSum(&items) / @as(f32, hd) + Xd.eps;
    };
    try s.card(.rsqrt, sums, inv);
    for (0..rows) |r| {
        const pos = w.pos0 + r;
        for (0..heads) |h| {
            const is_k = h >= nq;
            if (is_k and pos < w.keep_from) continue;
            const row = srcRow(q, k, r, h, nq);
            const wt = if (is_k) kw else qw;
            const f = inv[r * heads + h];
            const dst = if (is_k) want_k[((h - nq) * w.ring + pos % w.ring) * hd ..][0..hd] else want_q[(r * nq + h) * hd ..][0..hd];
            for (0..64) |t| {
                const x = Case.bfr(Case.bf32(row[t]) * f * Case.bf32(wt[t]));
                const y = Case.bfr(Case.bf32(row[t + 64]) * f * Case.bf32(wt[t + 64]));
                dst[t] = Case.bf(Case.toBf(x * cs[r * 64 + t] - y * sn[r * 64 + t]));
                dst[t + 64] = Case.bf(Case.toBf(y * cs[r * 64 + t] + x * sn[r * 64 + t]));
            }
        }
        if (pos < w.keep_from) continue;
        for (0..8) |h| {
            const dst = want_v[(h * w.ring + pos % w.ring) * hd ..][0..hd];
            for (dst, 0..) |*o, i| o.* = Case.bf(v[r * 1024 + h * hd + i]);
        }
    }
}

fn srcRow(q: []const u16, k: []const u16, r: usize, h: usize, nq: usize) []const u16 {
    return if (h >= nq) k[r * 1024 + (h - nq) * hd ..][0..hd] else q[(r * nq + h) * hd ..][0..hd];
}

pub const Span = struct { ring: u32, lo: u32, hi: u32 };

const scale: f32 = 0.08838834764831845;
const chunk = Xd.key_chunk;

/// A chunk's running state at its end.
const State = struct { m: f32, l: f32, acc: [hd]f32 };

/// The block's attention as dsp_attn and dsp_merge fold it, [8][24][128] as float64.
pub fn attn(s: *Case, w: Span, want: []f64) !void {
    const a = s.rig.a;
    const q = std.mem.bytesAsSlice(u16, s.host[0]);
    const kc = std.mem.bytesAsSlice(u16, s.host[1]);
    const vc = std.mem.bytesAsSlice(u16, s.host[2]);
    const ring: usize = w.ring;
    const ns: usize = (w.hi - w.lo + chunk - 1) / chunk;
    const nstate = 8 * ns * 8 * 3;
    const maxg = chunk / 4;
    const sc = try a.alloc(f32, nstate * maxg * 4);
    defer a.free(sc);
    const args = try a.alloc(f32, nstate * maxg * 5);
    defer a.free(args);
    const kf = try a.alloc(f32, 8 * ring * hd);
    defer a.free(kf);
    const vf = try a.alloc(f32, 8 * ring * hd);
    defer a.free(vf);
    for (kf, kc) |*o, x| o.* = Case.bf32(x);
    for (vf, vc) |*o, x| o.* = Case.bf32(x);
    // phase 1: scores, the running maximum, and every argument of exp in the order the chunk uses them
    var st: usize = 0;
    for (0..8) |kvh| for (0..ns) |sp| for (0..8) |r| for (0..3) |g| {
        const kb = w.lo + sp * chunk;
        const ke = @min(w.hi, kb + chunk);
        var qv: [hd]f32 = undefined;
        for (&qv, 0..) |*o, i| o.* = Case.bf32(q[(r * 24 + kvh * 3 + g) * hd + i]);
        var m: f32 = -std.math.inf(f32);
        var gi: usize = 0;
        var k_i = kb;
        while (k_i < ke) : (k_i += 4) {
            const sb = (st * maxg + gi) * 4;
            for (0..4) |j| {
                if (k_i + j >= ke) {
                    sc[sb + j] = -std.math.inf(f32);
                    continue;
                }
                const key = kf[(kvh * ring + (k_i + j) % ring) * hd ..][0..hd];
                var lane: [16]f32 = undefined;
                for (&lane, 0..) |*d, l| {
                    var x = qv[l * 8] * key[l * 8];
                    for (1..8) |i| x += qv[l * 8 + i] * key[l * 8 + i];
                    d.* = x;
                }
                sc[sb + j] = Case.reduce16(lane) * scale;
            }
            const bm = @max(@max(sc[sb], sc[sb + 1]), @max(sc[sb + 2], sc[sb + 3]));
            const nm = @max(m, bm);
            const ab = (st * maxg + gi) * 5;
            args[ab] = m - nm;
            for (0..4) |j| args[ab + 1 + j] = sc[sb + j] - nm;
            m = nm;
            gi += 1;
        }
        st += 1;
    };
    const ex = try a.alloc(f32, args.len);
    defer a.free(ex);
    try s.card(.exp, args, ex);
    // phase 2: the chunk's accumulators
    const states = try a.alloc(State, nstate);
    defer a.free(states);
    st = 0;
    for (0..8) |kvh| for (0..ns) |sp| for (0..8) |_| for (0..3) |_| {
        const kb = w.lo + sp * chunk;
        const ke = @min(w.hi, kb + chunk);
        var o: [hd]f32 = @splat(0);
        var l: f32 = 0;
        var m: f32 = -std.math.inf(f32);
        var gi: usize = 0;
        var k_i = kb;
        while (k_i < ke) : (k_i += 4) {
            const sb = (st * maxg + gi) * 4;
            const ab = (st * maxg + gi) * 5;
            const bm = @max(@max(sc[sb], sc[sb + 1]), @max(sc[sb + 2], sc[sb + 3]));
            const al = ex[ab];
            for (&o) |*x| x.* = x.* * al;
            var ls = l * al;
            for (0..4) |j| {
                const p = ex[ab + 1 + j];
                ls += p;
                const ok = k_i + j < ke;
                const val = vf[(kvh * ring + (k_i + j) % ring) * hd ..][0..hd];
                for (&o, 0..) |*x, i| x.* = x.* + (if (ok) val[i] else 0) * p;
            }
            l = ls;
            m = @max(m, bm);
            gi += 1;
        }
        states[st] = .{ .m = m, .l = l, .acc = o };
        st += 1;
    };
    // phase 3: the merge: the maximum of the chunks', then each chunk weighed by exp(m - M) in order
    const marg = try a.alloc(f32, 8 * 24 * ns);
    defer a.free(marg);
    const mres = try a.alloc(f32, marg.len);
    defer a.free(mres);
    const big = try a.alloc(f32, 8 * 24);
    defer a.free(big);
    for (0..8) |r| for (0..24) |hq| {
        var mx: f32 = -std.math.inf(f32);
        for (0..ns) |sp| mx = @max(mx, states[stateAt(ns, hq / 3, sp, r, hq % 3)].m);
        big[r * 24 + hq] = mx;
        for (0..ns) |sp| marg[(r * 24 + hq) * ns + sp] = states[stateAt(ns, hq / 3, sp, r, hq % 3)].m - mx;
    };
    try s.card(.exp, marg, mres);
    for (0..8) |r| for (0..24) |hq| {
        for (0..hd) |d| {
            var l: f32 = 0;
            var o: f32 = 0;
            for (0..ns) |sp| {
                const sx = &states[stateAt(ns, hq / 3, sp, r, hq % 3)];
                const e = mres[(r * 24 + hq) * ns + sp];
                l += sx.l * e;
                o += sx.acc[d] * e;
            }
            want[(r * 24 + hq) * hd + d] = Case.bf(Case.toBf(o / l));
        }
    };
}

fn stateAt(ns: usize, kvh: usize, sp: usize, r: usize, g: usize) usize {
    return ((kvh * ns + sp) * 8 + r) * 3 + g;
}
