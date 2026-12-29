//! Sub-grid FP32 attention inputs and narrowing controls for the HIP DFlash2 drafter contract.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const kit = @import("contract_kit.zig");

const c = core.contract.spec;
const hd = hip.launches.draft.head;
const heads = 32;
const kv_heads = 8;
const kv_width = kv_heads * hd;

/// Plants FP32 inputs strictly between activation grid points on stream 0 row 1 (Q, KB, and softmax weight heads).
pub fn plant(k: kit.Kind, blk: usize, q: []f64, kb: []f64, vv: []f64, vb: []u8) void {
    if (blk < 2) return;
    const delta: f64 = if (k == .bf16) 3.0 * 0x1p-9 else 3.0 * 0x1p-12;
    const dp: f64 = if (k == .bf16) 15.0 * 0x1p-13 else 15.0 * 0x1p-16;
    plantPair(k, q, kb, vv, vb, 1, 4, 2.0, 5.0, delta, true);
    plantPair(k, q, kb, vv, vb, 2, 8, 5.0, 2.0, delta, false);
    const q3 = (1 * heads + 12) * hd;
    const k30 = (0 * kv_heads + 3) * hd;
    const k31 = (1 * kv_heads + 3) * hd;
    for (0..16) |j| {
        q[q3 + j] = 4.0;
        kb[k30 + j] = 2.5;
        kb[k31 + j] = 2.5;
    }
    const target: f64 = @log(0.5 + dp) * @sqrt(@as(f64, hd));
    const kb1_16: f32 = @as(f32, @floatCast(160.0 + target)) - 160.0;
    q[q3 + 16] = 1.0;
    kb[k30 + 16] = 0.0;
    kb[k31 + 16] = kb1_16;
    for (17..hd) |j| {
        q[q3 + j] = 0.0;
        kb[k30 + j] = 0.0;
        kb[k31 + j] = 0.0;
    }
    fillV(k, vv, vb, 3, 8.0, -16.0);
}

fn plantPair(k: kit.Kind, q: []f64, kb: []f64, vv: []f64, vb: []u8, kvh: usize, h: usize, qa: f64, ka: f64, d: f64, q_sub: bool) void {
    const q0 = (1 * heads + h) * hd;
    const kb0 = (0 * kv_heads + kvh) * hd;
    const kb1 = (1 * kv_heads + kvh) * hd;
    for (0..16) |j| {
        q[q0 + j] = qa;
        kb[kb0 + j] = ka;
        kb[kb1 + j] = ka;
    }
    for (16..hd) |j| {
        const s: f64 = if (j % 2 == 0) 1.0 else -1.0;
        if (q_sub) {
            q[q0 + j] = @as(f32, @floatCast(3.0 + s * d));
            kb[kb0 + j] = 2.0 * s;
            kb[kb1 + j] = -2.0 * s;
        } else {
            q[q0 + j] = 2.0 * s;
            kb[kb0 + j] = @as(f32, @floatCast(3.0 + s * d));
            kb[kb1 + j] = @as(f32, @floatCast(3.0 - s * d));
        }
    }
    fillV(k, vv, vb, kvh, 1.0, -1.0);
}

fn fillV(k: kit.Kind, vv: []f64, vb: []u8, kvh: usize, v0: f64, v1: f64) void {
    const a0 = (0 * kv_heads + kvh) * hd;
    const a1 = (1 * kv_heads + kvh) * hd;
    for (0..hd) |j| {
        vv[a0 + j] = v0;
        vv[a1 + j] = v1;
        kit.put(k, vb, a0 + j, v0);
        kit.put(k, vb, a1 + j, v1);
    }
}

/// Encodes `src` as FP32 bytes after rounding each value to activation `k`, for planted narrowing controls.
pub fn narrowed(a: std.mem.Allocator, k: kit.Kind, src: []const f64) ![]u8 {
    const b = try a.alloc(u8, src.len * 4);
    for (src, 0..) |v, i| kit.put(.f32, b, i, kit.round(k, v));
    return b;
}

const NarrowMode = enum { none, q, kb, prob };

fn attnDepth(_: c.Shape) usize {
    return hd + 2 * (hip.launches.draft.chunk / 4 + 5 + 4 + hip.launches.draft.chunks) + 4;
}

fn runModel(
    a: std.mem.Allocator,
    k: kit.Kind,
    ring_keys: usize,
    blk: usize,
    q: []const f64,
    kb: []const f64,
    vb: []const f64,
    rk: []const f64,
    rv: []const f64,
    mode: NarrowMode,
) !struct { contract_ratio: f64, unit_ratio: f64 } {
    const keys = ring_keys + blk;
    const p64 = try a.alloc(f64, keys);
    defer a.free(p64);
    const sens = try a.alloc(f64, keys);
    defer a.free(sens);
    const p32 = try a.alloc(f32, keys);
    defer a.free(p32);
    const spec: c.Spec = .{
        .name = "host-draft-attn",
        .accum = .f32,
        .depth = attnDepth,
        .ops = 4,
        .out = kit.elem(k),
        .served = &.{.{ .rows = blk, .n = heads, .k = keys }},
    };
    const shape: c.Shape = .{ .rows = blk, .n = heads, .k = keys };
    const scale32: f32 = 1.0 / @sqrt(@as(f32, hd));
    const scale64: f64 = 1.0 / @sqrt(@as(f64, hd));
    const ulp: f64 = if (k == .bf16) 0x1p-8 else 0x1p-11;
    var worst_c: f64 = 0;
    var worst_u: f64 = 0;
    for (0..blk) |m| for (0..heads) |h| {
        const kvh = h / (heads / kv_heads);
        const qv = q[(m * heads + h) * hd ..][0..hd];
        var top64 = -std.math.inf(f64);
        for (0..keys) |i| {
            const ks = if (i < ring_keys) rk[i * kv_width + kvh * hd ..][0..hd] else kb[((i - ring_keys) * kv_heads + kvh) * hd ..][0..hd];
            var dot64: f64 = 0;
            var abs64: f64 = 0;
            var dot32: f32 = 0;
            for (0..hd) |j| {
                dot64 += qv[j] * ks[j];
                abs64 += @abs(qv[j] * ks[j]);
                const q32: f32 = @floatCast(if (mode == .q) kit.round(k, qv[j]) else qv[j]);
                const k32: f32 = @floatCast(if (i >= ring_keys and mode == .kb) kit.round(k, ks[j]) else ks[j]);
                dot32 = @mulAdd(f32, q32, k32, dot32);
            }
            p64[i] = dot64 * scale64;
            sens[i] = 2.0 + abs64 * scale64;
            top64 = @max(top64, p64[i]);
            p32[i] = dot32 * scale32;
        }
        var sum64: f64 = 0;
        for (0..keys) |i| {
            p64[i] = @exp(p64[i] - top64);
            sum64 += p64[i];
        }
        var pm: [hip.launches.draft.chunks]f32 = @splat(-std.math.inf(f32));
        var pl: [hip.launches.draft.chunks]f32 = @splat(0);
        var po: [hip.launches.draft.chunks][hd]f32 = @splat(@splat(0));
        const chunk_sz = hip.launches.draft.chunk;
        for (0..hip.launches.draft.chunks) |ch| {
            const c0 = ch * chunk_sz;
            if (c0 >= keys) continue;
            const c1 = @min(keys, c0 + chunk_sz);
            var mx: f32 = -std.math.inf(f32);
            var sum32: f32 = 0;
            var acc: [hd]f32 = @splat(0);
            var t0: usize = c0;
            while (t0 < c1) : (t0 += 32) {
                const t1 = @min(c1, t0 + 32);
                var tmx: f32 = -std.math.inf(f32);
                for (t0..t1) |i| tmx = @max(tmx, p32[i]);
                const nmx = @max(mx, tmx);
                const alpha: f32 = if (mx > -std.math.inf(f32)) @exp(mx - nmx) else 0;
                for (&acc) |*x| x.* *= alpha;
                var tsum: f32 = 0;
                for (t0..t1) |i| {
                    const w = @exp(p32[i] - nmx);
                    tsum += w;
                    const pw: f32 = if (mode == .prob) @floatCast(kit.round(k, w)) else w;
                    const vs = if (i < ring_keys) rv[i * kv_width + kvh * hd ..][0..hd] else vb[(i - ring_keys) * kv_width + kvh * hd ..][0..hd];
                    for (0..hd) |j| acc[j] = @mulAdd(f32, pw, @floatCast(vs[j]), acc[j]);
                }
                sum32 = @mulAdd(f32, sum32, alpha, tsum);
                mx = nmx;
            }
            pm[ch] = mx;
            pl[ch] = sum32;
            po[ch] = acc;
        }
        var mmx: f32 = -std.math.inf(f32);
        var msum: f32 = 0;
        var mout: [hd]f32 = @splat(0);
        for (0..hip.launches.draft.chunks) |ch| {
            if (pl[ch] == 0) continue;
            const nxt = @max(mmx, pm[ch]);
            const ca = @exp(mmx - nxt);
            const cb = @exp(pm[ch] - nxt);
            msum = msum * ca + pl[ch] * cb;
            for (0..hd) |j| mout[j] = @mulAdd(f32, cb, po[ch][j], mout[j] * ca);
            mmx = nxt;
        }
        for (0..hd) |j| {
            var want: f64 = 0;
            for (0..keys) |i| {
                const v = if (i < ring_keys) rv[i * kv_width + kvh * hd + j] else vb[(i - ring_keys) * kv_width + kvh * hd + j];
                want += p64[i] / sum64 * v;
            }
            var mag: f64 = 0;
            for (0..keys) |i| {
                const v = if (i < ring_keys) rv[i * kv_width + kvh * hd + j] else vb[(i - ring_keys) * kv_width + kvh * hd + j];
                mag += p64[i] / sum64 * (@abs(v) + @abs(want)) * sens[i];
            }
            const got = kit.round(k, @as(f64, mout[j] / msum));
            const lim = c.bound(spec, shape, want, mag);
            worst_c = @max(worst_c, if (got == want) 0 else @abs(got - want) / lim);
            const allow = ulp * @abs(want) + 0x1p-14;
            worst_u = @max(worst_u, if (got == want) 0 else @abs(got - want) / allow);
        }
    };
    return .{ .contract_ratio = worst_c, .unit_ratio = worst_u };
}

test "draft attention sub-grid FP32 inputs pass FP32 arithmetic and catch Q, KB, and softmax weight narrowing" {
    const a = std.testing.allocator;
    const blk: usize = 8;
    for ([_]kit.Kind{ .bf16, .f16 }) |k| {
        for ([_]struct { rk: usize, qhi: f64 }{ .{ .rk = 56, .qhi = 1 }, .{ .rk = 2040, .qhi = 1 }, .{ .rk = 2040, .qhi = 2 } }) |cfg| {
            var prng = std.Random.DefaultPrng.init(0x6b63 ^ cfg.rk ^ @as(usize, @intFromFloat(cfg.qhi * 17)) ^ @as(usize, @intCast(@backingInt(k))));
            const rng = prng.random();
            const q = try kit.floats(a, rng, blk * heads * hd, -cfg.qhi, cfg.qhi);
            defer a.free(q);
            const kb = try kit.floats(a, rng, blk * kv_width, -cfg.qhi, cfg.qhi);
            defer a.free(kb);
            const vv, const vb = try kit.values(a, rng, k, blk * kv_width, -1, 1);
            defer a.free(vv);
            defer a.free(vb);
            const rk, const rkb = try kit.values(a, rng, k, cfg.rk * kv_width, -1, 1);
            defer a.free(rk);
            defer a.free(rkb);
            const rv, const rvb = try kit.values(a, rng, k, cfg.rk * kv_width, -1, 1);
            defer a.free(rv);
            defer a.free(rvb);
            var sub_q: usize = 0;
            for (q) |v| if (v != kit.round(k, v)) {
                sub_q += 1;
            };
            var sub_kb: usize = 0;
            for (kb) |v| if (v != kit.round(k, v)) {
                sub_kb += 1;
            };
            try std.testing.expect(sub_q > q.len / 2);
            try std.testing.expect(sub_kb > kb.len / 2);
            plant(k, blk, q, kb, vv, vb);
            const pass = try runModel(a, k, cfg.rk, blk, q, kb, vv, rk, rv, .none);
            try std.testing.expect(pass.contract_ratio <= 1.0);
            try std.testing.expect(pass.unit_ratio <= 1.0);
            const bad_q = try runModel(a, k, cfg.rk, blk, q, kb, vv, rk, rv, .q);
            try std.testing.expect(bad_q.contract_ratio > 5.0);
            try std.testing.expect(bad_q.unit_ratio > 50.0);
            const bad_kb = try runModel(a, k, cfg.rk, blk, q, kb, vv, rk, rv, .kb);
            try std.testing.expect(bad_kb.contract_ratio > 5.0);
            try std.testing.expect(bad_kb.unit_ratio > 50.0);
            const bad_p = try runModel(a, k, cfg.rk, blk, q, kb, vv, rk, rv, .prob);
            if (k == .bf16) try std.testing.expect(bad_p.contract_ratio > 5.0);
            try std.testing.expect(bad_p.unit_ratio > 20.0);
        }
    }
}
