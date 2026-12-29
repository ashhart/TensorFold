//! Muse Glimmer verbatim BF16 attention contract inputs (pages, rows) and float64 reference, apart from device code.
const std = @import("std");
const core = @import("core");
const mg = @import("hip").mg_attention;

const c = core.contract.spec;
const g = core.contract.gates;

const d = mg.d;
const page = mg.page;
const kv_row = mg.kv_width;
const q_row = mg.q_width;
const nan = std.math.nan(f64);
const inf = std.math.inf(f64);

/// The softmax scale the rows run at: 1 / sqrt(128) in fp32.
pub const scale: f32 = 1.0 / @sqrt(@as(f32, d));
/// Stress inputs: q and k zero, so each visible key weighs one; every row sees all of its sequence's nonzero V.
const stress_v = 255;

/// Stress V `i` keys into the shared span: 255, 253, 251 negated in turn, then 1.
fn stressV(i: usize, len: usize) f64 {
    const n = (len - 1) / 6 * 6;
    if (i >= n) return if (i == n) 1 else 0;
    const cycle: [3]f64 = .{ stress_v, stress_v - 2, stress_v - 4 };
    return if (i < n / 2) cycle[i % 3] else -cycle[(i + 1) % 3];
}

/// Rows of one or more sequences over their BF16 pages, as host values and as the device lays them out.
pub const Fixture = struct {
    window: u32,
    wrap: u32,
    table_ld: u32,
    count: u32,
    fill: g.Fill,
    meta: []mg.RowMeta,
    /// Per sequence: its first held position, its held positions (whole pages) and one past its last row.
    first: []u32,
    held: []u32,
    end: []u32,
    /// Per sequence: [held][2 KV heads][128] bf16 bits by position from `first`.
    k: [][]u16,
    v: [][]u16,
    q: []u16,
    gate: []u16,
    tables: []u32,
    kpool: []u16,
    vpool: []u16,

    /// Element e of key p's K (or V) for KV head h as the kernels read it (verbatim BF16).
    pub fn elem(f: *const Fixture, comptime which: enum { k, v }, s: usize, p: usize, h: usize, e: usize) f64 {
        const i = f.at(s, p, h) + e;
        return val(if (which == .k) f.k[s][i] else f.v[s][i]);
    }

    fn at(f: *const Fixture, s: usize, p: usize, h: usize) usize {
        return ((p - f.first[s]) * mg.kv_heads + h) * d;
    }

    /// The page holding position p of sequence s.
    pub fn pageOf(f: *const Fixture, s: usize, p: usize) u32 {
        const t = p / page;
        return f.tables[s * f.table_ld + if (f.wrap > 0) t % f.wrap else t];
    }
};

/// `rows` rows of up to `per` consecutive positions a sequence, the sequence s ending at last - 37 s.
pub fn decodeRows(a: std.mem.Allocator, rows: usize, per: usize, last: usize) ![]mg.RowMeta {
    const meta = try a.alloc(mg.RowMeta, rows);
    for (meta, 0..) |*m, i| {
        const s = i / per;
        const n = @min(per, rows - s * per);
        m.* = .{ .pos = @intCast(last - 37 * s - (n - 1) + i % per), .seq = @intCast(s) };
    }
    return meta;
}

/// One sequence's rows at positions p0 .. p0 + rows - 1.
pub fn prefillRows(a: std.mem.Allocator, rows: usize, p0: usize) ![]mg.RowMeta {
    const meta = try a.alloc(mg.RowMeta, rows);
    for (meta, 0..) |*m, i| m.* = .{ .pos = @intCast(p0 + i), .seq = 0 };
    return meta;
}

fn bits(v: f64) u16 {
    return c.toBf16(@floatCast(v));
}

fn val(b: u16) f64 {
    return c.fromBf16(b);
}

/// A non-finite value by index: NaN, +inf, -inf in turn.
fn odd(i: usize) f64 {
    return switch (i % 3) {
        0 => nan,
        1 => inf,
        else => -inf,
    };
}

/// The pages, tables and values of `meta`'s sequences: masked keys hold non-finite values when fill is nonfinite.
pub fn build(a: std.mem.Allocator, meta: []mg.RowMeta, window: u32, gated: bool, fill: g.Fill, seed: u64) !Fixture {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var nseq: usize = 0;
    for (meta) |m| nseq = @max(nseq, @as(usize, @intCast(m.seq)) + 1);
    var f: Fixture = .{ .window = window, .wrap = 0, .table_ld = 0, .count = 0, .fill = fill, .meta = meta, .first = try a.alloc(u32, nseq), .held = try a.alloc(u32, nseq), .end = try a.alloc(u32, nseq), .k = try a.alloc([]u16, nseq), .v = try a.alloc([]u16, nseq), .q = &.{}, .gate = &.{}, .tables = &.{}, .kpool = &.{}, .vpool = &.{} };
    var span: u32 = 1;
    @memset(f.end, 0);
    for (meta) |m| {
        const s: usize = @intCast(m.seq);
        f.end[s] = @max(f.end[s], @as(u32, @intCast(m.pos)) + 1);
    }
    for (0..nseq) |s| {
        var lo: u32 = f.end[s];
        for (meta) |m| if (m.seq == s) {
            lo = @min(lo, @as(u32, @intCast(m.pos)));
        };
        span = @max(span, f.end[s] - lo);
    }
    if (window > 0) f.wrap = mg.ringPages(window, span) + 1;
    for (0..nseq) |s| {
        const stop = std.mem.alignForward(u32, f.end[s], page);
        f.first[s] = if (f.wrap > 0) stop -| f.wrap * page else 0;
        f.held[s] = stop - f.first[s];
        f.table_ld = @max(f.table_ld, if (f.wrap > 0) f.wrap else stop / page);
    }
    f.count = f.table_ld * @as(u32, @intCast(nseq));
    f.tables = try a.alloc(u32, f.count);
    var stride: u32 = 7919;
    while (std.math.gcd(stride, f.count) != 1) stride += 2;
    for (f.tables, 0..) |*t, i| t.* = @intCast((@as(u64, i) * stride + 13) % f.count);
    for (0..nseq) |s| {
        f.k[s] = try a.alloc(u16, f.held[s] * kv_row);
        f.v[s] = try a.alloc(u16, f.held[s] * kv_row);
        var lo: u32 = f.end[s];
        var shared_lo: u32 = 0;
        var shared_hi: u32 = f.end[s];
        for (meta) |m| if (m.seq == s) {
            lo = @min(lo, mg.rowLo(@intCast(m.pos), window));
            shared_lo = @max(shared_lo, mg.rowLo(@intCast(m.pos), window));
            shared_hi = @min(shared_hi, @as(u32, @intCast(m.pos)));
        };
        for (0..f.held[s]) |i| {
            const p = f.first[s] + i;
            for (0..kv_row) |e| {
                const j = i * kv_row + e;
                if (fill == .stress) {
                    f.k[s][j] = 0;
                    const inside = p >= shared_lo and p < shared_hi;
                    f.v[s][j] = bits(if (inside) stressV(p - shared_lo, shared_hi - shared_lo) else 0);
                    continue;
                }
                const masked = p >= f.end[s] or (p < lo and p >= lo / page * page);
                const bad = fill == .nonfinite and masked;
                f.k[s][j] = bits(if (bad) odd(p + e) else rng.floatNorm(f64));
                f.v[s][j] = bits(if (bad) odd(p + e + 1) else rng.floatNorm(f64));
            }
        }
    }
    if (fill == .nonfinite) f.v[0][f.at(0, f.end[0] - 1, 0) + 5] = bits(nan); // the last row's own key, one dim: seen
    f.q = try a.alloc(u16, meta.len * q_row);
    for (f.q) |*x| x.* = if (fill == .stress) 0 else bits(rng.floatNorm(f64) * 3.88);
    if (gated) {
        f.gate = try a.alloc(u16, meta.len * q_row);
        for (f.gate) |*x| x.* = if (fill == .stress) 0 else bits(rng.floatNorm(f64));
    }
    const pool = @as(usize, f.count) * mg.kv_heads * mg.page_elems;
    f.kpool = try a.alloc(u16, pool);
    f.vpool = try a.alloc(u16, pool);
    @memset(f.kpool, 0);
    @memset(f.vpool, 0);
    for (0..nseq) |s| for (0..f.held[s]) |i| {
        const p = f.first[s] + i;
        const pg = f.pageOf(s, p);
        for (0..mg.kv_heads) |h| {
            const base = (h * f.count + pg) * mg.page_elems;
            for (0..d) |e| {
                f.kpool[base + mg.kAt(p % page, e)] = f.k[s][f.at(s, p, h) + e];
                f.vpool[base + mg.vAt(p % page, e)] = f.v[s][f.at(s, p, h) + e];
            }
        }
    };
    return f;
}

/// gamma(n) at fp32's unit roundoff.
fn gamma(n: f64) f64 {
    return c.gamma(n, 0x1p-24);
}

/// The longest fp32 chain behind a row's output over `span` keys: a tile's products, each tile's fold, the merges.
fn depth(span: usize) f64 {
    return @floatFromInt(32 + 5 * (span / page + 2) + 2 * (span / 256 + 1));
}

/// One reference worker: the rows r with r mod jobs == part, every output, its magnitude and its allowance.
const Job = struct {
    f: *const Fixture,
    part: usize,
    jobs: usize,
    want: []f64,
    mag: []f64,
    allow: []f64,
    scores: []f64,

    pub fn run(j: *Job) void {
        var r = j.part;
        while (r < j.f.meta.len) : (r += j.jobs) j.row(r);
    }

    fn row(j: *Job, r: usize) void {
        const f = j.f;
        const s: usize = @intCast(f.meta[r].seq);
        const pos: usize = @intCast(f.meta[r].pos);
        const lo: usize = mg.rowLo(@intCast(pos), f.window);
        const span = pos - lo + 1;
        const sc: f64 = scale;
        const q = f.q[r * q_row ..][0..q_row];
        for (0..mg.kv_heads) |h| {
            var qd: [16][d]f64 = undefined;
            for (0..16) |hh| {
                const qh = q[(h * 16 + hh) * d ..][0..d];
                for (&qd[hh], qh) |*x, b| x.* = val(b);
            }
            var m: [16]f64 = @splat(-inf);
            var most: [16]f64 = @splat(0);
            var top: [16]f64 = @splat(0);
            for (0..span) |i| {
                var k: [d]f64 = undefined;
                for (&k, 0..) |*x, e| x.* = f.elem(.k, s, lo + i, h, e);
                for (0..16) |hh| {
                    var dot: f64 = 0;
                    var abs: f64 = 0;
                    for (0..d) |e| {
                        const t = qd[hh][e] * k[e];
                        dot += t;
                        abs += @abs(t);
                    }
                    const x = dot * sc;
                    j.scores[i * 16 + hh] = x;
                    if (std.math.isNan(x) or x > m[hh]) m[hh] = x;
                    most[hh] = @max(most[hh], abs);
                    top[hh] = @max(top[hh], @abs(x));
                }
            }
            var l: [16]f64 = @splat(0);
            var o: [16][d]f64 = @splat(@splat(0));
            var ab: [16][d]f64 = @splat(@splat(0));
            for (0..span) |i| {
                var v: [d]f64 = undefined;
                for (&v, 0..) |*x, e| x.* = f.elem(.v, s, lo + i, h, e);
                for (0..16) |hh| {
                    const w = @exp(j.scores[i * 16 + hh] - m[hh]);
                    l[hh] += w;
                    for (0..d) |e| {
                        o[hh][e] += w * v[e];
                        ab[hh][e] += w * @abs(v[e]);
                    }
                }
            }
            const gm = gamma(depth(span));
            for (0..16) |hh| {
                const e_w = sc * gamma(24) * most[hh] + 0x1p-20 * (1 + top[hh]);
                for (0..d) |e| {
                    const i = r * q_row + (h * 16 + hh) * d + e;
                    const sig = if (f.gate.len > 0) 1 / (1 + @exp(-val(f.gate[i]))) else 1;
                    const want = o[hh][e] / l[hh] * sig;
                    const mag = ab[hh][e] / l[hh] * sig;
                    const work = mag * (4 * e_w + gm + 0x1p-8) + @abs(want) * (gm + 0x1p-20);
                    j.want[i] = want;
                    j.mag[i] = mag;
                    j.allow[i] = work + 0x1p-8 * (@abs(want) + work) + 0x1p-133;
                }
            }
        }
    }
};

/// Every output's float64 value, magnitude and allowance on random or non-finite inputs; the stress sums on stress.
pub fn reference(a: std.mem.Allocator, f: *const Fixture, want: []f64, mag: []f64, allow: []f64) !void {
    if (f.fill == .stress) {
        for (f.meta, 0..) |m, r| {
            const sum = try stressSum(f, r, .f32, .sequential, a);
            const span: f64 = @floatFromInt(@as(u32, @intCast(m.pos)) + 1 - mg.rowLo(@intCast(m.pos), f.window));
            const sig: f64 = if (f.gate.len > 0) 0.5 else 1;
            @memset(want[r * q_row ..][0..q_row], sum / span * sig);
            @memset(mag[r * q_row ..][0..q_row], stress_v * sig);
        }
        return;
    }
    var most: usize = 1;
    for (f.meta) |m| most = @max(most, @as(usize, @intCast(m.pos)) + 1 - mg.rowLo(@intCast(m.pos), f.window));
    const n = core.contract.reference_threads.count(core.contract.reference_threads.maximum, f.meta.len);
    var jobs: [core.contract.reference_threads.maximum]Job = undefined;
    for (jobs[0..n], 0..) |*j, i| j.* = .{ .f = f, .part = i, .jobs = n, .want = want, .mag = mag, .allow = allow, .scores = try a.alloc(f64, most * 16) };
    defer for (jobs[0..n]) |j| a.free(j.scores);
    core.contract.reference_threads.run(Job, jobs[0..n], .normal);
}

/// Row r's stress sum: its visible keys' V (one value a key) in an accumulator and order.
fn stressSum(f: *const Fixture, r: usize, acc: c.Accum, order: g.Order, a: std.mem.Allocator) !f64 {
    const m = f.meta[r];
    const s: usize = @intCast(m.seq);
    const pos: usize = @intCast(m.pos);
    const lo: usize = mg.rowLo(@intCast(pos), f.window);
    const terms = try a.alloc(f64, pos - lo + 1);
    defer a.free(terms);
    for (terms, lo..) |*t, p| t.* = f.elem(.v, s, p, 0, 0);
    return core.contract.rows.sumIn(acc, order, terms);
}

/// Gate 4: every output if its row's value sum ran in `acc` in `order`.
pub fn simulate(a: std.mem.Allocator, f: *const Fixture, acc: c.Accum, order: g.Order, out: []f64) !void {
    if (f.fill != .stress) return error.Invalid;
    for (f.meta, 0..) |m, r| {
        const span: f64 = @floatFromInt(@as(u32, @intCast(m.pos)) + 1 - mg.rowLo(@intCast(m.pos), f.window));
        const sig: f64 = if (f.gate.len > 0) 0.5 else 1;
        @memset(out[r * q_row ..][0..q_row], try stressSum(f, r, acc, order, a) / span * sig);
    }
}
