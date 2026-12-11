//! Host mirrors of fn_dflash2.cl: tap mean, grouped dynamic conv, attention mask, chunked attention, top 16, walk.
const std = @import("std");
const df2 = @import("xpu_dflash2.zig");
const t = std.testing;
const bfVal = df2.bfVal;
const toBf = df2.toBf;
const rbf = df2.rbf;

fn gaussBf16(rng: std.Random, out: []u16, scale: f32) void {
    for (out) |*v| v.* = toBf(rng.floatNorm(f32) * scale);
}

// Host mirrors of fn_dflash2.cl.

const D = df2.hidden;

/// fn_df2_tap_hc_mean: the four streams of a row in order, a quarter, rounded to BF16.
fn tapHcMean(h: []const u16, row: usize, d: usize) u16 {
    const at = row * 4 * D + d;
    const s = ((bfVal(h[at]) + bfVal(h[at + D])) + bfVal(h[at + 2 * D])) + bfVal(h[at + 3 * D]);
    return toBf(0.25 * s);
}

test "dflash2 mirror: the tap is the streams' mean (exact for equal streams, within a BF16 step otherwise)" {
    var prng: std.Random.DefaultPrng = .init(3);
    const rng = prng.random();
    const h = try t.allocator.alloc(u16, 2 * 4 * D);
    defer t.allocator.free(h);
    gaussBf16(rng, h, 1.0);
    for (0..D) |d| for (0..4) |s| {
        h[4 * D + s * D + d] = h[4 * D + d];
    };
    for (0..D) |d| {
        try t.expectEqual(h[4 * D + d], tapHcMean(h, 1, d));
        var m: f64 = 0;
        for (0..4) |s| m += bfVal(h[s * D + d]);
        m *= 0.25;
        try t.expect(@abs(bfVal(tapHcMean(h, 0, d)) - m) <= @abs(m) * (1.0 / 128.0) + 1e-6);
    }
}

/// fn_df2_conv: the rounded base product, then the dynamic weight's addcmul, tap by tap; rows before 0 are zero.
fn conv(x: []const f32, dyn: []const f32, base: []const f32, which: usize, r: usize, c: usize) f32 {
    var o: f32 = 0;
    for (0..2) |tap| if (r >= tap) {
        const v = x[(r - tap) * D + c];
        o = rbf(o + rbf(base[(which * 2 + tap) * D + c] * v));
        o = rbf(@mulAdd(f32, dyn[r * 512 + which * 256 + tap * 128 + c / 16], v, o));
    };
    return o;
}

test "dflash2 mirror: the grouped dynamic conv is causal over the block and equals sum (base + dyn) x" {
    const rows = 8;
    var prng: std.Random.DefaultPrng = .init(5);
    const rng = prng.random();
    const x = try t.allocator.alloc(f32, rows * D);
    defer t.allocator.free(x);
    var dyn: [rows * 512]f32 = undefined;
    var base: [4 * D]f32 = undefined;
    for (x) |*v| v.* = rbf(rng.floatNorm(f32));
    for (&dyn) |*v| v.* = rbf(rng.floatNorm(f32) * 0.1);
    for (&base) |*v| v.* = rbf(rng.floatNorm(f32) * 0.5);
    for (0..2) |which| for (0..rows) |r| for (0..D) |c| {
        var want: f64 = 0;
        var mag: f64 = 0;
        for (0..2) |tap| if (r >= tap) {
            const v: f64 = x[(r - tap) * D + c];
            const bk: f64 = base[(which * 2 + tap) * D + c];
            const dk: f64 = dyn[r * 512 + which * 256 + tap * 128 + c / 16];
            want += (bk + dk) * v;
            // the kernel rounds the base and the dynamic products apart: they may cancel
            mag += (@abs(bk) + @abs(dk)) * @abs(v);
        };
        try t.expect(@abs(conv(x, &dyn, &base, which, r, c) - want) <= mag * (4.0 / 256.0) + 1e-6);
    };
    // row r reads rows r and r - 1 only
    const before = conv(x, &dyn, &base, 0, 3, 17);
    x[4 * D + 17] += 1.0;
    x[5 * D + 17] -= 2.0;
    try t.expectEqual(before, conv(x, &dyn, &base, 0, 3, 17));
    try t.expectEqual(rbf(@mulAdd(f32, dyn[0], x[0], rbf(base[0] * x[0]))), conv(x, &dyn, &base, 0, 0, 0));
}

/// fn_df2_attend's mask: key j of a block row's stream is context position first + j, else block key j - nctx.
fn live(qi: usize, j: usize, nctx: usize, first: usize, committed: usize, window: usize, causal: bool) bool {
    if (j < nctx) return (committed + qi) - (first + j) < window;
    return !causal or j - nctx <= qi;
}

test "dflash2 mirror: the attention mask is the reference's causal sliding mask over positions" {
    const window = 32;
    for ([_]bool{ true, false }) |causal| for ([_]usize{ 0, 5, 31, 32, 33, 90 }) |committed| for (0..committed + 1) |from| {
        const c: df2.Cursor = .{ .from = from, .end = committed };
        const first = c.first(committed, window);
        const nctx = committed - first;
        const block = 8;
        for (0..block) |qi| {
            const qpos = committed + qi;
            // every position the ring holds, live or not by the reference (position masks)
            for (from..committed) |kpos| {
                const want = (!causal or kpos <= qpos) and qpos - kpos < window and (causal or kpos - @min(kpos, qpos) < window);
                const got = kpos >= first and live(qi, kpos - first, nctx, first, committed, window, causal);
                try t.expectEqual(want, got);
            }
            for (0..block) |b| {
                const kpos = committed + b;
                const want = if (causal) kpos <= qpos else (kpos - @min(kpos, qpos) < window and qpos - @min(qpos, kpos) < window);
                try t.expectEqual(want, live(qi, nctx + b, nctx, first, committed, window, causal));
            }
        }
    };
}

/// fn_df2_attend and fn_df2_attend_merge for one (row, head): 16-key tiles, base-2 online softmax, 128-key chunks.
fn attendMirror(q: []const f32, keys: []const []const f32, vals: []const []const f32, mask: []const bool, out: []f32) void {
    const scale: f32 = 0.12751743074;
    var qs: [128]f32 = undefined;
    for (&qs, q) |*a, b| a.* = b * scale;
    const nk = keys.len;
    const chunks = (nk + 127) / 128;
    var pm: [64]f32 = undefined;
    var pl: [64]f32 = undefined;
    var po: [64][128]f32 = undefined;
    for (0..chunks) |ch| {
        var m: f32 = -std.math.inf(f32);
        var l: f32 = 0;
        var o: [128]f32 = @splat(0);
        const start = ch * 128;
        const len = @min(128, nk - start);
        var base: usize = 0;
        while (base < len) : (base += 16) {
            var sc: [16]f32 = @splat(-std.math.inf(f32));
            var tmax: f32 = -std.math.inf(f32);
            for (0..16) |u| {
                const j = start + base + u;
                if (base + u < len and mask[j]) {
                    var acc: [8]f32 = @splat(0);
                    for (0..16) |cc| for (0..8) |e| {
                        acc[e] = @mulAdd(f32, qs[cc * 8 + e], keys[j][cc * 8 + e], acc[e]);
                    };
                    sc[u] = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
                    tmax = @max(tmax, sc[u]);
                }
            }
            if (tmax == -std.math.inf(f32)) continue;
            const nm = @max(m, tmax);
            const alpha: f32 = if (m == -std.math.inf(f32)) 0 else std.math.exp2(m - nm);
            var psum: f32 = 0;
            var p: [16]f32 = undefined;
            for (0..16) |u| {
                p[u] = if (sc[u] == -std.math.inf(f32)) 0 else std.math.exp2(sc[u] - nm);
                psum += p[u];
            }
            l = l * alpha + psum;
            for (&o) |*v| v.* *= alpha;
            m = nm;
            for (0..16) |u| if (p[u] != 0) for (&o, 0..) |*v, dd| {
                v.* = @mulAdd(f32, p[u], vals[start + base + u][dd], v.*);
            };
        }
        pm[ch] = m;
        pl[ch] = l;
        po[ch] = o;
    }
    var mx: f32 = -std.math.inf(f32);
    for (pm[0..chunks]) |m| mx = @max(mx, m);
    var den: f32 = 0;
    var acc: [128]f32 = @splat(0);
    for (0..chunks) |ch| {
        if (pm[ch] == -std.math.inf(f32)) continue;
        const w = std.math.exp2(pm[ch] - mx);
        den = @mulAdd(f32, w, pl[ch], den);
        for (&acc, po[ch]) |*a, v| a.* = @mulAdd(f32, w, v, a.*);
    }
    for (out, acc) |*o, a| o.* = if (den > 0) a / den else 0;
}

test "dflash2 mirror: the chunked base-2 online softmax equals direct attention over the live keys" {
    const nctx = 300;
    const block = 8;
    const nk = nctx + block;
    var prng: std.Random.DefaultPrng = .init(9);
    const rng = prng.random();
    const kbuf = try t.allocator.alloc([128]f32, nk);
    defer t.allocator.free(kbuf);
    const vbuf = try t.allocator.alloc([128]f32, nk);
    defer t.allocator.free(vbuf);
    var keys: [nk][]const f32 = undefined;
    var vals: [nk][]const f32 = undefined;
    for (0..nk) |j| {
        for (&kbuf[j], &vbuf[j]) |*a, *b| {
            a.* = rbf(rng.floatNorm(f32));
            b.* = rbf(rng.floatNorm(f32));
        }
        keys[j] = &kbuf[j];
        vals[j] = &vbuf[j];
    }
    var q: [128]f32 = undefined;
    for (&q) |*v| v.* = rbf(rng.floatNorm(f32));
    const committed = 1000;
    const first = committed - nctx;
    for ([_]usize{ 0, 3, 7 }) |qi| {
        var mask: [nk]bool = undefined;
        for (&mask, 0..) |*m, j| m.* = live(qi, j, nctx, first, committed, 250, true);
        var got: [128]f32 = undefined;
        attendMirror(&q, &keys, &vals, &mask, &got);
        // direct softmax(q k / sqrt(128)) v in f64
        var mx: f64 = -std.math.inf(f64);
        var sc: [nk]f64 = undefined;
        for (0..nk) |j| {
            sc[j] = -std.math.inf(f64);
            if (!mask[j]) continue;
            var s: f64 = 0;
            for (0..128) |dd| s += @as(f64, q[dd]) * keys[j][dd];
            sc[j] = s / @sqrt(128.0);
            mx = @max(mx, sc[j]);
        }
        var den: f64 = 0;
        var want: [128]f64 = @splat(0);
        for (0..nk) |j| if (mask[j]) {
            const p = @exp(sc[j] - mx);
            den += p;
            for (&want, 0..) |*w, dd| w.* += p * vals[j][dd];
        };
        for (got, want) |g, w| try t.expect(@abs(g - w / den) < 2e-4);
    }
}

/// fn_df2_topk16 stages 1 and 2 for one row: the logit transform, 32 slices of 16 picks each, then 16 of those 512.
fn beats(av: f32, ai: i32, bv: f32, bi: i32) bool {
    return av > bv or (av == bv and ai < bi);
}

fn logitOf(x: u16, mult: f32, softcap: f32) f32 {
    var v = bfVal(x);
    if (mult != 1.0) v = rbf(v * mult);
    if (softcap > 0) v = rbf(std.math.tanh(v / softcap) * softcap);
    return if (std.math.isNan(v)) -std.math.inf(f32) else v;
}

fn topk16(logits: []const u16, mult: f32, softcap: f32, tv: *[16]f32, ti: *[16]i32) void {
    const vocab = logits.len;
    const per = (vocab + 31) / 32;
    var pv: [512]f32 = undefined;
    var pi: [512]i32 = undefined;
    for (0..32) |w| {
        const lo = w * per;
        const hi = @min(vocab, lo + per);
        var lv: f32 = std.math.inf(f32);
        var li: i32 = -1;
        for (0..16) |kk| {
            var bv: f32 = -std.math.inf(f32);
            var bi: i32 = std.math.maxInt(i32);
            for (lo..@max(lo, hi)) |id| {
                const v = logitOf(logits[id], mult, softcap);
                const idi: i32 = @intCast(id);
                if (beats(lv, li, v, idi) and beats(v, idi, bv, bi)) {
                    bv = v;
                    bi = idi;
                }
            }
            pv[w * 16 + kk] = bv;
            pi[w * 16 + kk] = bi;
            lv = bv;
            li = bi;
        }
    }
    var lv: f32 = std.math.inf(f32);
    var li: i32 = -1;
    for (0..16) |kk| {
        var bv: f32 = -std.math.inf(f32);
        var bi: i32 = std.math.maxInt(i32);
        for (pv, pi) |v, id| if (beats(lv, li, v, id) and beats(v, id, bv, bi)) {
            bv = v;
            bi = id;
        };
        tv[kk] = bv;
        ti[kk] = bi;
        lv = bv;
        li = bi;
    }
}

test "dflash2 mirror: top 16 is the full sort (value descending, lower id first), NaN as -inf" {
    const vocab = 248320;
    const logits = try t.allocator.alloc(u16, vocab);
    defer t.allocator.free(logits);
    var prng: std.Random.DefaultPrng = .init(13);
    const rng = prng.random();
    // few distinct values so ties cross slices; a NaN and an inf at the top
    for (logits) |*v| v.* = toBf(@as(f32, @floatFromInt(rng.uintLessThan(u32, 64))) * 0.25);
    logits[5] = 0x7fc0;
    logits[vocab - 1] = 0x7fc0;
    logits[123456] = toBf(100.0);
    const Pair = struct { v: f32, i: i32 };
    for ([_][2]f32{ .{ 1.0, 0.0 }, .{ 2.0, 0.0 }, .{ 1.0, 5.0 } }) |ms| {
        const ref = try t.allocator.alloc(Pair, vocab);
        defer t.allocator.free(ref);
        for (ref, 0..) |*p, i| p.* = .{ .v = logitOf(logits[i], ms[0], ms[1]), .i = @intCast(i) };
        std.mem.sort(Pair, ref, {}, struct {
            fn less(_: void, a: Pair, b: Pair) bool {
                return beats(a.v, a.i, b.v, b.i);
            }
        }.less);
        var tv: [16]f32 = undefined;
        var ti: [16]i32 = undefined;
        topk16(logits, ms[0], ms[1], &tv, &ti);
        for (0..16) |kk| {
            try t.expectEqual(ref[kk].v, tv[kk]);
            try t.expectEqual(ref[kk].i, ti[kk]);
        }
        try t.expectEqual(@as(i32, 123456), ti[0]);
    }
}

/// fn_df2_walk: greedy over steps, predecessor chained from the anchor; the first highest score wins.
fn walk(tv: []const f32, ti: []const i32, hid: []const u16, pcb: []const u16, scb: []const u16, anchor: u32, rows: usize, vocab: usize, ids: []i32, ps: []f32) void {
    const rank = 256;
    var pred: usize = anchor;
    for (0..rows) |e| {
        var sc: [16]f32 = undefined;
        for (0..16) |kk| {
            const cand = ti[e * 16 + kk];
            if (cand < 0 or cand >= vocab) {
                sc[kk] = -std.math.inf(f32);
                continue;
            }
            // lane l sums ranks l, l + 16, ... then the sub-group adds the 16 lane sums
            var lanes: [16]f32 = @splat(0);
            for (0..16) |lane| for (0..16) |j| {
                const r = lane + 16 * j;
                const ph = rbf(bfVal(pcb[pred * rank + r]) * bfVal(hid[e * rank + r]));
                lanes[lane] = @mulAdd(f32, ph, bfVal(scb[@as(usize, @intCast(cand)) * rank + r]), lanes[lane]);
            };
            var dot: f32 = 0;
            for (lanes) |v| dot += v;
            sc[kk] = rbf(tv[e * 16 + kk] + rbf(dot));
        }
        var best: f32 = -std.math.inf(f32);
        var bk: ?usize = null;
        for (sc, 0..) |v, kk| if (v > best) {
            best = v;
            bk = kk;
        };
        if (bk) |b| {
            var den: f32 = 0;
            for (sc) |v| if (v != -std.math.inf(f32)) {
                den += @exp(v - best);
            };
            ids[e] = ti[e * 16 + b];
            ps[e] = 1.0 / den;
        } else {
            ids[e] = @intCast(pred);
            ps[e] = 0;
        }
        pred = @intCast(ids[e]);
    }
}

test "dflash2 mirror: the selector walk adds the pair score to the unary, chains the predecessor, keeps the first best" {
    const vocab = 64;
    const rank = 256;
    const rows = 3;
    var prng: std.Random.DefaultPrng = .init(17);
    const rng = prng.random();
    const pcb = try t.allocator.alloc(u16, vocab * rank);
    defer t.allocator.free(pcb);
    const scb = try t.allocator.alloc(u16, vocab * rank);
    defer t.allocator.free(scb);
    var hid: [rows * rank]u16 = undefined;
    gaussBf16(rng, pcb, 0.5);
    gaussBf16(rng, scb, 0.5);
    gaussBf16(rng, &hid, 0.5);
    var tv: [rows * 16]f32 = undefined;
    var ti: [rows * 16]i32 = undefined;
    for (0..rows) |e| for (0..16) |kk| {
        tv[e * 16 + kk] = rbf(10.0 - @as(f32, @floatFromInt(kk)) * 0.5);
        ti[e * 16 + kk] = @intCast((e * 16 + kk * 3 + 1) % vocab);
    };
    ti[1 * 16 + 4] = -1; // an empty pick
    var ids: [rows]i32 = undefined;
    var ps: [rows]f32 = undefined;
    walk(&tv, &ti, &hid, pcb, scb, 9, rows, vocab, &ids, &ps);
    var pred: usize = 9;
    for (0..rows) |e| {
        var best: f64 = -std.math.inf(f64);
        var bk: usize = 0;
        var s64: [16]f64 = undefined;
        for (0..16) |kk| {
            const cand = ti[e * 16 + kk];
            s64[kk] = -std.math.inf(f64);
            if (cand < 0) continue;
            var dot: f64 = 0;
            for (0..rank) |r| dot += @as(f64, bfVal(pcb[pred * rank + r])) * bfVal(hid[e * rank + r]) * bfVal(scb[@as(usize, @intCast(cand)) * rank + r]);
            s64[kk] = tv[e * 16 + kk] + dot;
            if (s64[kk] > best) {
                best = s64[kk];
                bk = kk;
            }
        }
        // the pick: the reference's best, or a near tie the BF16 rounding resolves
        const got_k = for (0..16) |kk| {
            if (ti[e * 16 + kk] == ids[e]) break kk;
        } else unreachable;
        try t.expect(best - s64[got_k] < 0.1);
        var den: f64 = 0;
        for (s64) |v| if (v != -std.math.inf(f64)) {
            den += @exp(v - s64[got_k]);
        };
        try t.expect(@abs(ps[e] - 1.0 / den) < 0.05);
        pred = @intCast(ids[e]);
    }
    // equal scores: the first candidate wins; no candidate: the predecessor repeats with probability 0
    var zero: [16 * rank]u16 = @splat(0);
    var flat_v: [16]f32 = @splat(1.0);
    var flat_i: [16]i32 = undefined;
    for (&flat_i, 0..) |*v, kk| v.* = @intCast(kk + 2);
    walk(&flat_v, &flat_i, zero[0..rank], pcb, scb, 5, 1, vocab, ids[0..1], ps[0..1]);
    try t.expectEqual(@as(i32, 2), ids[0]);
    try t.expectApproxEqAbs(@as(f32, 1.0 / 16.0), ps[0], 1e-6);
    for (&flat_i) |*v| v.* = -1;
    walk(&flat_v, &flat_i, zero[0..rank], pcb, scb, 5, 1, vocab, ids[0..1], ps[0..1]);
    try t.expectEqual(@as(i32, 5), ids[0]);
    try t.expectEqual(@as(f32, 0), ps[0]);
}
