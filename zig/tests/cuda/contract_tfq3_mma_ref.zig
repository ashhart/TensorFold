//! The TFQ3 MMA MoE contract's host side: weights decoded as the kernels decode them, routed plans and FP64 intervals.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const decode = @import("contract_tfq3_mma_decode.zig");

const c = core.contract.spec;
const rowops = core.contract.rows;

pub const Kind = enum { gate_up, down };
pub const experts = decode.data.mixed_experts;
pub const top: u32 = 10;
/// The shared slot's id: it plans like an expert and the kernels pass it over.
pub const skip: i32 = @intCast(experts);
const unique = decode.data.mixed_unique;
/// Distinct input rows a call cycles through: each row's intervals are computed once a weight set.
pub const pool = 37;
const planted = std.math.maxInt(u16);
pub const Decoder = decode.Decoder;
pub const Weights = decode.Weights;
/// 1/sqrt(128): the FWHT's scale.
const inv: f64 = 0.08838834764831844055;
/// fp32 roundings of a 128-point FWHT: seven butterflies, the scale and its fp32 constant, with one to spare.
const fwht_depth = 10;
/// tfq3_moe builds with --use_fast_math: flushed subnormals are an absolute slack on every interval.
const tiny = 0x1p-100;
const seed_a: u32 = 0x9E3779B9;
const seed_b: u32 = 0x12345678;

/// MMA products and adds of a k-long sum, each counted twice (an MMA may truncate), and a scaled add a 128-block.
fn accDepth(k: usize) usize {
    return 2 * (k + k / 16) + k / 128;
}

/// The longest rounding chain of an output: its sums, then the FWHT.
pub fn depth(s: c.Shape) usize {
    return accDepth(s.k) + fwht_depth;
}

/// tfq3_sgn: the sign the kernels hash for index i.
pub fn sgn(seed: u32, i: usize) f64 {
    const h = (seed ^ @as(u32, @intCast(i))) *% 2654435761;
    return if (h >> 31 != 0) -1 else 1;
}

/// The unscaled natural-order Walsh-Hadamard transform tfq3_fwht128_simd4 computes.
pub fn wht(v: *[128]f64) void {
    var d: usize = 1;
    while (d < 128) : (d <<= 1) {
        for (0..128) |i| if (i & d == 0) {
            const a = v[i];
            const b = v[i + d];
            v[i] = a + b;
            v[i + d] = a - b;
        };
    }
}

/// x rounded to bf16 (to nearest, ties to even), as __float2bfloat16 rounds an fp32 value.
pub fn rb(x: f64) f64 {
    if (!std.math.isFinite(x) or x == 0) return x;
    const lead = @max(std.math.frexp(x).exponent - 1, -126);
    const step = std.math.ldexp(@as(f64, 1), lead - 7);
    const q = x / step;
    const r = if (@abs(q - @trunc(q)) == 0.5) 2 * @round(q / 2) else @round(q);
    const v = r * step;
    return if (@abs(v) >= 0x1p128) std.math.copysign(std.math.inf(f64), x) else v;
}

/// x rounded to fp16 (to nearest, ties to even), as __float2half rounds.
pub fn rh(x: f64) f64 {
    return @as(f16, @floatCast(x));
}

fn silu(x: f64) f64 {
    return x / (1 + @exp(-x));
}

/// Where SiLU takes its least value.
const silu_low = -1.2784645427610738;

/// tfq3_glu (SwiGLU, no clamp) over bf16 inputs in [gl, gh] and [ul, uh]: its least and greatest result.
fn gluRange(gl: f64, gh: f64, ul: f64, uh: f64) [2]f64 {
    var lo = @min(silu(gl), silu(gh));
    const hi = @max(silu(gl), silu(gh));
    if (gl < silu_low and silu_low < gh) lo = @min(lo, silu(silu_low));
    // __expf's error grows with |x|, then an add and a fast division
    const d = (4 + 1.2 * @max(@abs(gl), @abs(gh))) * 0x1p-23 + 0x1p-21;
    const m = @max(@abs(lo), @abs(hi)) * d + tiny;
    const sl = rb(lo - m);
    const sh = rb(hi + m);
    const p = [4]f64{ sl * ul, sl * uh, sh * ul, sh * uh };
    return .{ rb(@min(@min(p[0], p[1]), @min(p[2], p[3])) - tiny), rb(@max(@max(p[0], p[1]), @max(p[2], p[3])) + tiny) };
}

/// tfq3_glu on exact inputs with exact SiLU.
fn glu(g: f64, u: f64) f64 {
    return rb(rb(silu(rb(g))) * rb(u));
}

/// One entry point's call: its picks, FP16 inputs and plan on the host, and each routed pair's FP64 output intervals.
pub const Model = struct {
    a: std.mem.Allocator,
    kind: Kind,
    tile: usize,
    /// A control: the plan omits each full tile's last pair, so those pairs' outputs are never written.
    drop: bool = false,
    w: *Weights,
    fill: rowops.Fill = .random,
    rows: usize = 0,
    stride: u32 = top + 1,
    dims: u32 = 0,
    inter: u32 = 0,
    picks: []i32 = &.{},
    /// gate_up: X_rot [rows, dims]; down: act_rot [rows * stride, inter].
    x: []f16 = &.{},
    /// Each input row's pool row, or `planted` where a non-finite value was written.
    src: []u16 = &.{},
    pool_x: []f16 = &.{},
    items: []i32 = &.{},
    members: []i32 = &.{},
    counts: [2]i32 = .{ 0, 0 },
    max_items: usize = 0,
    memo: [pool * unique]?[]f64 = @splat(null),

    pub fn deinit(m: *Model) void {
        m.clear();
    }

    fn clear(m: *Model) void {
        const a = m.a;
        a.free(m.picks);
        a.free(m.x);
        a.free(m.src);
        a.free(m.pool_x);
        a.free(m.items);
        a.free(m.members);
        m.picks = &.{};
        m.x = &.{};
        m.src = &.{};
        m.pool_x = &.{};
        m.items = &.{};
        m.members = &.{};
        for (&m.memo) |*x| if (x.*) |s| {
            a.free(s);
            x.* = null;
        };
    }

    /// Outputs a pair: inter for gate_up, dims for down.
    pub fn width(m: *const Model) usize {
        return if (m.kind == .gate_up) m.inter else m.dims;
    }

    pub fn sumLen(m: *const Model) usize {
        return if (m.kind == .gate_up) m.dims else m.inter;
    }

    pub fn outputs(m: *const Model) usize {
        return m.rows * m.stride * m.width();
    }

    pub fn outBytes(m: *const Model) usize {
        return m.outputs() * @as(usize, if (m.kind == .gate_up) 2 else 4);
    }

    pub fn inputRow(m: *const Model, p: usize) usize {
        return if (m.kind == .gate_up) p / m.stride else p;
    }

    pub fn routed(m: *const Model, p: usize) bool {
        return m.picks[p] >= 0 and m.picks[p] < skip;
    }

    /// The call at `shape` (token rows, outputs a pair, sum length): false when the kernels cannot take it.
    pub fn prepare(m: *Model, shape: c.Shape, fill: rowops.Fill, seed: u64) !bool {
        const n: u32 = std.math.cast(u32, shape.n) orelse return false;
        const k: u32 = std.math.cast(u32, shape.k) orelse return false;
        if (shape.rows == 0 or n == 0 or k == 0 or n % 128 != 0 or k % 128 != 0) return false;
        m.clear();
        m.fill = fill;
        m.rows = shape.rows;
        m.dims = if (m.kind == .gate_up) k else n;
        m.inter = if (m.kind == .gate_up) n else k;
        // gate 4's sums: every slot routed, so every output has a bound
        m.stride = if (fill == .stress) top else top + 1;
        try m.w.ensure(m.dims, m.inter);
        m.picks = try m.a.alloc(i32, m.rows * m.stride);
        for (0..m.rows) |r| {
            const row = m.picks[r * m.stride ..][0..m.stride];
            row[0] = 0; // expert 0 takes every row: its items meet each tile edge as rows pass it
            row[1] = @intCast(1 + r % 2);
            for (2..top) |s| row[s] = @intCast(3 + (r * 7 + s * 53) % 509);
            if (m.stride > top) row[top] = skip;
            if (fill != .stress and r % 13 == 12) row[top - 1] = -1; // a pick another rank owns
        }
        try m.inputs(seed);
        try m.plan();
        return true;
    }

    /// Pool rows: uniform in [-1, 1), or for gate 4 integers with one +-512 a 128-block (fp32 sums exact, fp16 not).
    fn inputs(m: *Model, seed: u64) !void {
        const k = m.sumLen();
        const in_rows = if (m.kind == .gate_up) m.rows else m.rows * m.stride;
        m.pool_x = try m.a.alloc(f16, pool * k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const big: f16 = 512;
        for (m.pool_x, 0..) |*v, i| {
            if (m.fill != .stress) {
                v.* = @floatCast(rng.float(f32) * 2 - 1);
            } else if (i % 128 == 0) {
                v.* = if (rng.boolean()) big else -big;
            } else {
                v.* = @floatFromInt(rng.intRangeAtMost(i32, -3, 3));
            }
        }
        m.x = try m.a.alloc(f16, in_rows * k);
        m.src = try m.a.alloc(u16, in_rows);
        for (0..in_rows) |i| {
            const p = (i * 7 + 3) % pool;
            m.src[i] = @intCast(p);
            const row = m.x[i * k ..][0..k];
            @memcpy(row, m.pool_x[p * k ..][0..k]);
            if (m.fill == .nonfinite and i % 4 != 0) {
                row[(i * 37 + 11) % k] = switch (i % 4) {
                    1 => std.math.nan(f16),
                    2 => std.math.inf(f16),
                    else => -std.math.inf(f16),
                };
                m.src[i] = planted;
            }
        }
    }

    /// experts.route's grouping: each id's pairs in pair order, in items of at most `tile`; the skip id included.
    fn plan(m: *Model) !void {
        const a = m.a;
        const ne: usize = experts + 1;
        const start = try a.alloc(usize, 2 * ne + 1);
        defer a.free(start);
        @memset(start, 0);
        for (m.picks) |e| if (e >= 0 and e <= skip) {
            start[@as(usize, @intCast(e)) + 1] += 1;
        };
        for (1..ne + 1) |e| start[e] += start[e - 1];
        const next = start[ne + 1 ..];
        @memcpy(next, start[0..ne]);
        const order = try a.alloc(i32, start[ne]);
        defer a.free(order);
        for (m.picks, 0..) |e, p| if (e >= 0 and e <= skip) {
            const at = &next[@intCast(e)];
            order[at.*] = @intCast(p);
            at.* += 1;
        };
        var items: std.ArrayList(i32) = .empty;
        defer items.deinit(a);
        var members: std.ArrayList(i32) = .empty;
        defer members.deinit(a);
        for (0..ne) |e| {
            const run = order[start[e]..start[e + 1]];
            var i: usize = 0;
            while (i < run.len) : (i += m.tile) {
                var nb = @min(m.tile, run.len - i);
                if (m.drop and nb == m.tile) nb -= 1;
                try items.appendSlice(a, &.{ @intCast(e), @intCast(members.items.len), @intCast(nb) });
                try members.appendSlice(a, run[i..][0..nb]);
            }
        }
        m.items = try a.dupe(i32, items.items);
        m.members = try a.dupe(i32, members.items);
        m.counts = .{ @intCast(m.items.len / 3), @intCast(m.members.len) };
        m.max_items = cuda.grouped.maxItems(m.rows * m.stride, ne, m.tile);
    }

    fn accErr(m: *const Model, mag: f64) f64 {
        if (m.fill == .stress) return 0; // gate 4's sums are exact in fp32 in any order
        return c.gamma(@floatFromInt(accDepth(m.sumLen())), c.unit(.f32)) * mag;
    }

    /// Row j of set u's matrix `which` against x: the sum of scaled 128-blocks, and its terms' magnitude.
    fn dot(m: *const Model, wm: []const f16, u: usize, which: usize, j: usize, x: []const f16) [2]f64 {
        const k = x.len;
        const n_bc = k / 128;
        const row = wm[j * k ..][0..k];
        var v: f64 = 0;
        var mag: f64 = 0;
        for (0..n_bc) |bc| {
            var s: f64 = 0;
            var t: f64 = 0;
            for (row[bc * 128 ..][0..128], x[bc * 128 ..][0..128]) |w, xv| {
                const p = @as(f64, w) * @as(f64, xv);
                s += p;
                t += @abs(p);
            }
            const sc = m.w.scale(u, which, (j / 128) * n_bc + bc);
            v += sc * s;
            mag += @abs(sc) * t;
        }
        return .{ v, mag };
    }

    /// Pair p's output intervals, lows then highs: computed once a pool row and weight set.
    pub fn interval(m: *Model, p: usize) ![]const f64 {
        const u = @as(usize, @intCast(m.picks[p])) % unique;
        const src = m.src[m.inputRow(p)];
        if (src == planted) return error.Tfq3MmaPlantedRow;
        const key = @as(usize, src) * unique + u;
        if (m.memo[key]) |s| return s;
        const out = try m.a.alloc(f64, 2 * m.width());
        errdefer m.a.free(out);
        const k = m.sumLen();
        const x = m.pool_x[@as(usize, src) * k ..][0..k];
        switch (m.kind) {
            .gate_up => try m.gateUp(u, x, out),
            .down => try m.down(u, x, out),
        }
        m.memo[key] = out;
        return out;
    }

    fn down(m: *Model, u: usize, x: []const f16, out: []f64) !void {
        const wm = try m.w.mat(u, 2);
        const n = m.width();
        const g10 = c.gamma(fwht_depth, c.unit(.f32));
        for (0..n / 128) |br| {
            var y: [128]f64 = undefined;
            var spread: f64 = 0;
            var size: f64 = 0;
            for (&y, 0..) |*v, jj| {
                const d = m.dot(wm, u, 2, br * 128 + jj, x);
                const e = m.accErr(d[1]);
                v.* = d[0];
                spread += e;
                size += @abs(d[0]) + e;
            }
            wht(&y);
            const slack = inv * spread + g10 * inv * size + tiny;
            for (y, 0..) |v, i| {
                const at = br * 128 + i;
                const o = sgn(seed_a, at) * inv * v;
                out[at] = o - slack;
                out[n + at] = o + slack;
            }
        }
    }

    fn gateUp(m: *Model, u: usize, x: []const f16, out: []f64) !void {
        const mats = [2][]const f16{ try m.w.mat(u, 0), try m.w.mat(u, 1) };
        const n = m.width();
        const g10 = c.gamma(fwht_depth, c.unit(.f32));
        for (0..n / 128) |br| {
            var sums: [2][128]f64 = undefined;
            var spread = [2]f64{ 0, 0 };
            var size = [2]f64{ 0, 0 };
            for (0..128) |jj| for (mats, 0..) |wm, which| {
                const d = m.dot(wm, u, which, br * 128 + jj, x);
                const e = m.accErr(d[1]);
                sums[which][jj] = d[0];
                spread[which] += e;
                size[which] += @abs(d[0]) + e;
            };
            for (&sums) |*s| wht(s);
            const eg = inv * spread[0] + g10 * inv * size[0] + tiny;
            const eu = inv * spread[1] + g10 * inv * size[1] + tiny;
            var mid: [128]f64 = undefined;
            var half: f64 = 0;
            var most: f64 = 0;
            for (&mid, 0..) |*md, i| {
                const at = br * 128 + i;
                const gc = sgn(seed_a, at) * inv * sums[0][i];
                const uc = sgn(seed_a, at) * inv * sums[1][i];
                const z = gluRange(rb(gc - eg), rb(gc + eg), rb(uc - eu), rb(uc + eu));
                const zl = if (sgn(seed_b, at) > 0) z[0] else -z[1];
                const zh = if (sgn(seed_b, at) > 0) z[1] else -z[0];
                md.* = (zl + zh) / 2;
                half += (zh - zl) / 2;
                most += @max(@abs(zl), @abs(zh));
            }
            wht(&mid);
            const slack = inv * half + g10 * inv * most + tiny;
            for (mid, 0..) |v, i| {
                out[br * 128 + i] = rh(inv * v - slack);
                out[n + br * 128 + i] = rh(inv * v + slack);
            }
        }
    }

    /// Gate 1 (non-finite rows) or gate 3 (intervals) over the output bytes: null when they hold, else what failed.
    pub fn verify(m: *Model, out: []const u8, nonfinite: bool, msg: []u8) !?[]const u8 {
        const n = m.width();
        const elem: c.Elem = if (m.kind == .gate_up) .f16 else .f32;
        var seen = [2]usize{ 0, 0 }; // routed pairs with a finite, a planted input row
        for (0..m.rows * m.stride) |p| {
            const bytes = out[p * n * c.size(elem) ..][0 .. n * c.size(elem)];
            if (!m.routed(p)) {
                if (std.mem.indexOfNone(u8, bytes, &.{0xff})) |at| return try std.fmt.bufPrint(msg, "pair {d} (pick {d}) is not routed but its byte {d} was written", .{ p, m.picks[p], at });
                continue;
            }
            const bad = m.src[m.inputRow(p)] == planted;
            seen[@intFromBool(bad)] += 1;
            const iv: []const f64 = if (nonfinite) &.{} else try m.interval(p);
            for (0..n) |i| {
                const v = c.read(elem, bytes, i);
                if (nonfinite) {
                    if (std.math.isFinite(v) == bad) return try std.fmt.bufPrint(msg, "pair {d} output {d} is {e} from a {s} input row", .{ p, i, v, if (bad) "non-finite" else "finite" });
                } else if (!(v >= iv[i] and v <= iv[n + i])) {
                    return try std.fmt.bufPrint(msg, "pair {d} (expert {d}) output {d} is {e:.6}, outside [{e:.6}, {e:.6}]", .{ p, m.picks[p], i, v, iv[i], iv[n + i] });
                }
            }
        }
        if (nonfinite and (seen[0] == 0 or seen[1] == 0)) return try std.fmt.bufPrint(msg, "{d} finite and {d} planted routed pairs: no proof", .{ seen[0], seen[1] });
        return null;
    }

    /// Each output's interval midpoint (NaN where no pair is routed); gate 4 reads these with `bounds`.
    pub fn reference(m: *Model, want: []f64, mag: []f64) !void {
        @memset(mag, 0);
        const n = m.width();
        for (0..m.rows * m.stride) |p| {
            const dst = want[p * n ..][0..n];
            if (!m.routed(p)) {
                @memset(dst, std.math.nan(f64));
                continue;
            }
            const iv = try m.interval(p);
            for (dst, 0..) |*w, i| w.* = (iv[i] + iv[n + i]) / 2;
        }
    }

    /// Half each interval's width about the midpoint `reference` gave.
    pub fn bounds(m: *Model, want: []const f64, allow: []f64) !void {
        const n = m.width();
        for (0..m.rows * m.stride) |p| {
            const dst = allow[p * n ..][0..n];
            if (!m.routed(p)) {
                @memset(dst, 0);
                continue;
            }
            const iv = try m.interval(p);
            for (dst, want[p * n ..][0..n], 0..) |*l, w, i| l.* = @max(iv[n + i] - w, w - iv[i]);
        }
    }

    pub fn intervals(m: *Model, low: []f64, high: []f64) !void {
        const n = m.width();
        for (0..m.rows * m.stride) |p| {
            if (!m.routed(p)) return error.Tfq3MmaUnroutedPair;
            const iv = try m.interval(p);
            @memcpy(low[p * n ..][0..n], iv[0..n]);
            @memcpy(high[p * n ..][0..n], iv[n..]);
        }
    }

    /// Every output with each sum taken in `acc` in `order` (terms exact in f64), the rest as the kernels round it.
    pub fn simulate(m: *Model, acc: c.Accum, order: rowops.Order, out: []f64) !void {
        const n = m.width();
        const k = m.sumLen();
        var done: [pool * unique]?[]f64 = @splat(null);
        defer for (done) |s| if (s) |x| m.a.free(x);
        const terms = try m.a.alloc(f64, k);
        defer m.a.free(terms);
        for (0..m.rows * m.stride) |p| {
            const dst = out[p * n ..][0..n];
            if (!m.routed(p)) {
                @memset(dst, std.math.nan(f64));
                continue;
            }
            const src = m.src[m.inputRow(p)];
            if (src == planted) return error.Tfq3MmaPlantedRow;
            const u = @as(usize, @intCast(m.picks[p])) % unique;
            const key = @as(usize, src) * unique + u;
            if (done[key] == null) {
                done[key] = try m.a.alloc(f64, n);
                try m.simulated(u, m.pool_x[@as(usize, src) * k ..][0..k], acc, order, terms, done[key].?);
            }
            @memcpy(dst, done[key].?);
        }
    }

    fn simulated(m: *Model, u: usize, x: []const f16, acc: c.Accum, order: rowops.Order, terms: []f64, out: []f64) !void {
        const k = x.len;
        const n_bc = k / 128;
        const which = [2]usize{ if (m.kind == .gate_up) 0 else 2, 1 };
        const parts: usize = if (m.kind == .gate_up) 2 else 1;
        for (0..m.width() / 128) |br| {
            var sums: [2][128]f64 = undefined;
            for (0..parts) |w| {
                const wm = try m.w.mat(u, which[w]);
                for (&sums[w], 0..) |*v, jj| {
                    const row = wm[(br * 128 + jj) * k ..][0..k];
                    for (terms, row, x, 0..) |*t, wv, xv, i| t.* = m.w.scale(u, which[w], br * n_bc + i / 128) * @as(f64, wv) * @as(f64, xv);
                    v.* = rowops.sumIn(acc, order, terms);
                }
                wht(&sums[w]);
            }
            if (m.kind == .down) {
                for (sums[0], 0..) |v, i| out[br * 128 + i] = sgn(seed_a, br * 128 + i) * inv * v;
                continue;
            }
            var z: [128]f64 = undefined;
            for (&z, 0..) |*v, i| {
                const at = br * 128 + i;
                v.* = glu(sgn(seed_a, at) * inv * sums[0][i], sgn(seed_a, at) * inv * sums[1][i]) * sgn(seed_b, at);
            }
            wht(&z);
            for (z, 0..) |v, i| out[br * 128 + i] = rh(inv * v);
        }
    }
};
