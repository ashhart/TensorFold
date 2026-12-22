//! Inkling 2's XPU attention inputs: Mini's shapes, the rows' streams, the fills of each gate and the FP64 pool.
const std = @import("std");
const core = @import("core");
const X = @import("inkling2_xpu");

const contract = core;
const ref = contract.inkling2_attn_ref;
const c = contract.spec;
const g = contract.gates;
const D = ref.D;

/// Mini's attention: 24 query heads over 8 key heads (GQA 3:1), n_floor 8,192 (config.json).
pub const heads = 24;
pub const kv = 8;
pub const group = heads / kv;
pub const floor_pos: f64 = 8192;
/// Global keys to 1M wrap a 4,096-slot ring (key p in slot p % ring): no 2 GiB cache needed.
pub const global_ring = 4096;

/// One attention geometry: query and key heads and the layer's bias extent (Mini's, or one of Mini-tiny's two).
pub const Geo = struct {
    heads: usize,
    kv: usize,
    extent: usize,

    pub fn group(geo: Geo) usize {
        return geo.heads / geo.kv;
    }
};
pub const mini: Geo = .{ .heads = heads, .kv = kv, .extent = ref.extent };
pub const tiny_sliding: Geo = .{ .heads = 4, .kv = 2, .extent = 128 };
pub const tiny_global: Geo = .{ .heads = 4, .kv = 2, .extent = 256 };

/// A call's streams: rows of stream i sit at its own positions and its caches `segs[i].off` elements in.
pub const Layout = struct {
    layer: X.Layer,
    rows: usize,
    streams: usize,
    segs: [3]X.Seg,
    geo: Geo = mini,

    /// Stream 0's rows end at the context (k - 1), stream 1's near k / 2, stream 2's near k / 3: far from its end.
    pub fn of(layer: X.Layer, rows: usize, k: usize, streams: usize) Layout {
        return ofGeo(mini, layer, rows, k, streams);
    }

    pub fn ofGeo(geo: Geo, layer: X.Layer, rows: usize, k: usize, streams: usize) Layout {
        var x: Layout = .{ .layer = layer, .rows = rows, .streams = streams, .segs = undefined, .geo = geo };
        const cache: i64 = @intCast(@as(usize, layer.ring) * geo.kv * D);
        var row0: usize = 0;
        for (0..3) |i| {
            const n = if (i >= streams) 0 else if (i > 0) rows / streams else rows - (streams - 1) * (rows / streams);
            const last = if (i == 0) k else @max(n, k / (i + 1));
            x.segs[i] = .{ .row0 = @intCast(row0), .n = @intCast(n), .p0 = @intCast(last - n), .off = cache * @as(i64, @intCast(i)) };
            row0 += n;
        }
        return x;
    }

    pub fn streamOf(x: *const Layout, row: usize) usize {
        var st: usize = 0;
        while (st + 1 < x.streams and row >= @as(usize, @intCast(x.segs[st + 1].row0))) st += 1;
        return st;
    }

    pub fn posOf(x: *const Layout, row: usize) usize {
        const s = x.segs[x.streamOf(row)];
        return @as(usize, @intCast(s.p0)) + row - @as(usize, @intCast(s.row0));
    }
};

/// Gate 4's value at key p of column col: period 1,024, its second half the first's negation a key along, + 1 on 8.
fn periodic(p: usize, col: usize) f64 {
    const i = p % 1024;
    if (i < 512) return @floatFromInt(129 + (i * 73 + col * 31) % 127);
    const j = i - 512;
    return -@as(f64, @floatFromInt(129 + ((j + 1) % 512 * 73 + col * 31) % 127)) + @as(f64, if (j < 8) 1 else 0);
}

/// One call's host inputs, as prep leaves them for the attention launches.
pub const Data = struct {
    q: []u16 = &.{},
    kc: []u16 = &.{},
    vc: []u16 = &.{},
    tab: []u16 = &.{},
    sink: []u16 = &.{},
    gate: []u16 = &.{},
    pos: []usize = &.{},
    stream: []usize = &.{},

    pub const makeExactP = fillExactP;
    const plantTies = fillPlantTies;

    pub fn free(d: *Data, a: std.mem.Allocator) void {
        inline for (.{ "q", "kc", "vc", "tab", "sink", "gate", "pos", "stream" }) |f| a.free(@field(d, f));
        d.* = .{};
    }

    /// Every ring row no row of its stream reads (keys lo..pos of each) set to NaN: a kernel that reads one fails.
    pub fn plantUnread(d: *Data, lay: Layout) usize {
        const ring: usize = lay.layer.ring;
        const window: usize = lay.layer.window;
        var planted: usize = 0;
        for (0..lay.streams) |st| {
            const s = lay.segs[st];
            if (s.n == 0) continue;
            const first: usize = @intCast(s.p0);
            const last = first + @as(usize, @intCast(s.n)) - 1;
            const lo = if (window > 0) (first + 1) -| window else 0;
            if (last - lo + 1 >= ring) continue;
            for (0..ring) |slot| {
                const p = lo + (slot + ring - lo % ring) % ring; // the position in lo.. that slot holds
                if (p <= last) continue;
                for (0..lay.geo.kv) |h| { // the layout's key heads: Mini-tiny's caches hold 2, not Mini's 8
                    const at = ((st * lay.geo.kv + h) * ring + slot) * D;
                    @memset(d.kc[at..][0..D], 0x7fc0);
                    @memset(d.vc[at..][0..D], 0x7fc0);
                    planted += 1;
                }
            }
        }
        return planted;
    }

    /// q, k clipped as prep leaves them, v rms-normed, the table rel . proj rounded once; stress: gate 4's rows.
    pub fn make(d: *Data, a: std.mem.Allocator, lay: Layout, fill: g.Fill, seed: u64) !void {
        const rows = lay.rows;
        const ring: usize = lay.layer.ring;
        const geo = lay.geo;
        d.pos = try a.alloc(usize, rows);
        d.stream = try a.alloc(usize, rows);
        for (0..rows) |r| {
            d.stream[r] = lay.streamOf(r);
            d.pos[r] = lay.posOf(r);
        }
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const stress = fill == .stress;
        d.q = try a.alloc(u16, rows * geo.heads * D);
        d.kc = try a.alloc(u16, lay.streams * geo.kv * ring * D);
        d.vc = try a.alloc(u16, d.kc.len);
        d.tab = try a.alloc(u16, rows * geo.heads * geo.extent);
        d.sink = try a.alloc(u16, rows * geo.heads);
        d.gate = try a.alloc(u16, rows * geo.heads * D);
        const amp: f64 = if (fill == .nonfinite) 0.3 else 3; // non-finite rows: no p underflows, so 0 x inf never meets
        var x: [D]f64 = undefined;
        for (0..rows * geo.heads) |rh| {
            for (&x) |*v| v.* = if (stress) 0 else rng.floatNorm(f64) * amp;
            const f = ref.clipFactor(&x, ref.qk_clip);
            for (d.q[rh * D ..][0..D], x) |*o, v| o.* = ref.bits(v * f); // q/k L2 clip, then one bf16 rounding
        }
        for (0..lay.streams * geo.kv * ring) |slot| {
            for (&x) |*v| v.* = rng.floatNorm(f64) * 2.5;
            const f = ref.clipFactor(&x, ref.qk_clip);
            for (d.kc[slot * D ..][0..D], x) |*o, v| o.* = ref.bits(v * f);
            var ss: f64 = 0;
            for (&x) |*v| {
                v.* = rng.floatNorm(f64);
                ss += v.* * v.*;
            }
            const inv = 1 / @sqrt(ss / D + ref.eps);
            const col0 = (slot / ring % geo.kv) * D;
            for (d.vc[slot * D ..][0..D], x, 0..) |*o, v, dd| o.* = ref.bits(if (stress) periodic(slot % ring, col0 + dd) else v * inv);
        }
        var proj: [ref.d_rel * ref.extent]f64 = undefined;
        for (&proj) |*p| p.* = ref.rn(rng.floatNorm(f64) * 0.5);
        var rel: [ref.d_rel]f64 = undefined;
        for (0..rows * geo.heads) |rh| {
            for (&rel) |*v| v.* = rng.floatNorm(f64);
            const f = ref.clipFactor(&rel, ref.rel_clip);
            for (&rel) |*v| v.* = ref.rn(v.* * f);
            for (d.tab[rh * geo.extent ..][0..geo.extent], 0..) |*o, dd| {
                var acc: f64 = 0;
                for (rel, 0..) |rv, j| acc += rv * proj[j * geo.extent + dd];
                // the bf16 table: rel . proj rounded once (transformers' bf16 matmul)
                o.* = if (stress) 0 else ref.bits(acc);
            }
            d.sink[rh] = if (stress) 0xff80 else ref.bits(8 + 16 * rng.float(f64)); // a raw logit
            // raw, pre-sigmoid
            for (d.gate[rh * D ..][0..D]) |*o| o.* = ref.bits(if (stress) 32 else rng.floatNorm(f64) * 2);
        }
        if (fill == .nonfinite) d.plantNonfinite(ring, geo.heads, geo.kv);
    }

    /// No infinity in the cache: NaN q and key, +inf sink, gate infinities, a non-finite value row as prep leaves it.
    fn plantNonfinite(d: *Data, ring: usize, hn: usize, kvn: usize) void {
        // the heads below are Mini's; on Mini-tiny's 4 query and 2 KV heads each folds onto one it has
        const nan = c.toBf16(std.math.nan(f32));
        const inf = c.toBf16(std.math.inf(f32));
        if (d.pos.len > 3) {
            d.sink[3 * hn + 4 % hn] = nan;
            d.gate[(3 * hn + 5 % hn) * D + 7] = nan;
        }
        const rows = d.pos.len;
        const p0 = d.pos[0];
        const at = struct {
            fn f(kvh: usize, slot: usize, r: usize) usize {
                return (kvh * r + slot) * D;
            }
        }.f;
        d.q[(0 * hn + 1 % hn) * D + 5] = nan;
        if (rows > 1) d.sink[1 * hn + 2 % hn] = inf;
        if (rows > 2) {
            d.gate[(2 * hn + 3 % hn) * D + 0] = inf;
            d.gate[(2 * hn + 3 % hn) * D + 1] = inf | 0x8000;
        }
        const key = d.kc[at(2 % kvn, p0 % ring, ring)..][0..D];
        @memset(key, 0);
        key[7] = nan; // an infinite key head: its infinite value times a zero clip factor
        for ([_]usize{ p0 % ring, (p0 + ring - 1) % ring }, 0..) |slot, i| {
            if (i == 1 and p0 == 0) break;
            @memset(d.kc[at(1 % kvn, slot, ring)..][0..D], nan); // a non-finite value row makes its key NaN
            @memset(d.vc[at(1 % kvn, slot, ring)..][0..D], 0); // and is stored as zeros
        }
    }
};

/// The device's score of a bias with q = 0: (0 scale + bias) log2e, rounded once in fp32 (tile.hpp's score).
fn score(b: u16) f32 {
    const log2e: f32 = 1.4426950408889634;
    return @as(f32, @floatCast(ref.bf(b))) * log2e;
}

/// bf16(exp2f(d)) when certain: the exact power sits over 2^-21 (4 fp32 ulp, past exp2f's error) from a tie.
fn roundedP(d: f32) ?f64 {
    const e = std.math.exp2(@as(f64, d));
    const lo = ref.rn(e * (1 - 0x1p-21));
    return if (lo == ref.rn(e * (1 + 0x1p-21))) lo else null;
}

/// Exact-P rows (one 64-key tile, pos < 64): bias 2 at distance 0 (the max), the rest drawn where bf16 P is certain.
fn fillExactP(d: *Data, a: std.mem.Allocator, lay: Layout, seed: u64) !void {
    try d.make(a, lay, .random, seed);
    var prng = std.Random.DefaultPrng.init(seed ^ 0x9e3779b97f4a7c15);
    const rng = prng.random();
    @memset(d.q, 0); // every score is its bias: q.k = 0
    @memset(d.sink, 0xff80); // no sink, so the merge's rescale is exp2(0) = 1
    @memset(d.gate, ref.bits(32)); // sigmoid(32) is 1 in fp32
    for (d.vc) |*o| o.* = ref.bits(@floatFromInt(rng.intRangeAtMost(i32, -16, 16)));
    const top = ref.bits(2);
    for (0..d.sink.len) |rh| {
        const t = d.tab[rh * lay.geo.extent ..][0..lay.geo.extent];
        t[0] = top;
        for (t[1..]) |*o| { // biases in [-1, 1.75]: every P in [2^-5, 1), its bf16 lsb at least 2^-12
            o.* = ref.bits(-1 + 2.75 * rng.float(f64));
            while (roundedP(score(o.*) - score(top)) == null) o.* = ref.bits(-1 + 2.75 * rng.float(f64));
        }
    }
    d.plantTies(lay);
}

/// Biases of P 0.298828125 and 0.138671875 (l = 1.4375): 240 integer triples (v0, v1, v2) put o / l on a bf16 tie.
const tie_biases = [2]u16{ 0x3f4a, 0x3cab };

/// Rows at position 2 (keys 0 to 2) carry the tie cells: every output of every head is one.
fn fillPlantTies(d: *Data, lay: Layout) void {
    const unit = 1 << 13;
    var w: [2]i64 = undefined;
    for (&w, tie_biases) |*x, b| x.* = @intFromFloat(roundedP(score(b) - score(ref.bits(2))).? * unit);
    const l: i64 = unit + w[0] + w[1];
    var ties: [33 * 33 * 33][3]i8 = undefined;
    var n: usize = 0;
    var v0: i64 = -16;
    while (v0 <= 16) : (v0 += 1) {
        var v1: i64 = -16;
        while (v1 <= 16) : (v1 += 1) {
            var v2: i64 = -16;
            while (v2 <= 16) : (v2 += 1) {
                const o = v0 * unit + w[0] * v1 + w[1] * v2;
                if (o == 0) continue;
                const g1 = std.math.gcd(@abs(o), @as(u64, @intCast(l)));
                if (!std.math.isPowerOfTwo(@as(u64, @intCast(l)) / g1)) continue; // o / l is dyadic
                const q = @abs(o) / g1;
                // nine significant bits: the midpoint of two bf16 values
                if (std.math.log2_int(u64, q >> @intCast(@ctz(q))) != 8) continue;
                ties[n] = .{ @intCast(v0), @intCast(v1), @intCast(v2) };
                n += 1;
            }
        }
    }
    const ring: usize = lay.layer.ring;
    const geo = lay.geo;
    for (0..lay.rows) |r| {
        if (d.pos[r] != 2) continue;
        for (0..geo.heads) |h| {
            const t = d.tab[(r * geo.heads + h) * geo.extent ..][0..geo.extent];
            t[1] = tie_biases[0];
            t[2] = tie_biases[1];
        }
        for (0..geo.kv) |kvh| {
            for (0..D) |dim| {
                const t = ties[(kvh * D + dim) % n];
                const base = (d.stream[r] * geo.kv + kvh) * ring * D;
                for (0..3) |k| d.vc[base + (2 - k) * D + dim] = ref.bits(@floatFromInt(t[k]));
            }
        }
    }
}

/// An exact-P row: o and l are exact in fp32 and the image's `/` is correctly rounded, so out = bf16(fp32(o / l)).
pub fn exactP(call: *const ref.Call, r: usize, h: usize, out: []f64) void {
    const pos = call.pos[r];
    const lo = if (call.window > 0) (pos + 1) -| call.window else 0;
    const t = call.tab[(r * call.heads + h) * call.extent ..][0..call.extent];
    const base = (call.stream[r] * call.kv + h / (call.heads / call.kv)) * call.ring;
    var o: [D]f64 = @splat(0);
    var l: f64 = 0;
    for (lo..pos + 1) |p| {
        const w = roundedP(score(if (pos - p < call.extent) t[pos - p] else 0) - score(t[0])).?; // past table
        l += w;
        for (&o, call.v[(base + p % call.ring) * D ..][0..D]) |*x, v| x.* += w * ref.bf(v);
    }
    for (out, o) |*y, x| y.* = c.fromBf16(c.toBf16(@as(f32, @floatCast(x)) / @as(f32, @floatCast(l))));
}

/// The reference's (row, head) pairs (gate 4: (row, key head) pairs) over up to six threads, each its own buffers.
pub const Pool = struct {
    call: *const ref.Call,
    want: []f64,
    tol: []f64,
    sim: ?struct { acc: c.Accum, order: g.Order } = null,

    const Job = struct {
        pool: *const Pool,
        first: usize,
        step: usize,
        items: usize,
        ks: *ref.Keys,
        p: []f64,
        col: []f64,

        pub fn run(j: *Job) void {
            const pool = j.pool;
            var i = j.first;
            while (i < j.items) : (i += j.step) {
                if (pool.sim) |s| {
                    const cl = pool.call;
                    const r = i / cl.kv;
                    const grp = cl.heads / cl.kv;
                    const h0 = (i % cl.kv) * grp;
                    const o = pool.want[(r * cl.heads + h0) * D ..][0..D];
                    ref.simulate(pool.call, r, h0, s.acc, s.order, j.p, j.col, o);
                    for (1..grp) |e| @memcpy(pool.want[(r * cl.heads + h0 + e) * D ..][0..D], o);
                } else {
                    const at = i * D;
                    ref.row(pool.call, i / pool.call.heads, i % pool.call.heads, j.ks, pool.want[at..][0..D], pool.tol[at..][0..D]);
                }
            }
        }
    };

    pub fn run(a: std.mem.Allocator, pool: Pool, items: usize) !void {
        const n = contract.reference_threads.count(6, items);
        var jobs: [contract.reference_threads.maximum]Job = undefined;
        var keys: usize = 0;
        for (pool.call.pos) |p| keys = @max(keys, p + 1);
        var made: usize = 0;
        defer for (jobs[0..made]) |j| {
            a.destroy(j.ks);
            a.free(j.p);
            a.free(j.col);
        };
        for (jobs[0..n], 0..) |*j, w| {
            const big = if (pool.sim != null) keys else 0;
            j.* = .{ .pool = &pool, .first = w, .step = n, .items = items, .ks = try a.create(ref.Keys), .p = try a.alloc(f64, big), .col = try a.alloc(f64, big) };
            made += 1;
        }
        contract.reference_threads.run(Job, jobs[0..n], .normal);
    }
};
