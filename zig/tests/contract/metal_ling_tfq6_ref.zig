//! The host side of Ling's TFQ6 contract: inputs, float64 formulas with their error bounds, and sums replayed.
const std = @import("std");
const contract = @import("contract");
const format = @import("tfq3_format").tfq6;

const c = contract.spec;
const g = contract.gates;
const sumIn = contract.rows.sumIn;
const Allocator = std.mem.Allocator;

/// The first and last rate a file holds, in half bits; form i of a dense case is rate first_rate + i.
pub const first_rate = 3;
pub const rates = 10;
const root128: f64 = 1.0 / @sqrt(128.0);
/// The rotation's roundings: seven adds, its constant and its product, and the sign's product.
const rotate_depth = 10;

/// |stored - want| for a value `e` off at most when it is rounded to `elem`.
fn stored(elem: c.Accum, want: f64, e: f64) f64 {
    const least: f64 = if (elem == .bf16) 0x1p-133 else 0x1p-24;
    return e + c.unit(elem) * (@abs(want) + e) + least;
}

pub fn chain(depth: usize) f64 {
    return c.gamma(@floatFromInt(depth), c.unit(.f32));
}

pub fn half(v: f32) u16 {
    return @bitCast(@as(f16, @floatCast(v)));
}

fn fromHalf(v: u16) f64 {
    return @as(f16, @bitCast(v));
}

pub fn padded(n: usize) usize {
    return std.mem.alignForward(usize, n, 128);
}

/// NaN and both infinities in rows 1 to 3 of `stride` values.
fn plant(v: []f32, stride: usize) void {
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }, 1..) |x, r| {
        if ((r + 1) * stride <= v.len) v[r * stride + stride / 3] = x;
    }
}

fn signs(rng: std.Random, out: []u16) void {
    for (out) |*v| v.* = half(if (rng.boolean()) 1 else -1);
}

fn uniform(rng: std.Random, out: []f32, most: f32) void {
    for (out) |*v| v.* = (rng.float(f32) * 2 - 1) * most;
}

/// The Walsh-Hadamard sign of input j in output i.
fn walsh(i: usize, j: usize) f64 {
    return if (@popCount(i & j) % 2 == 0) 1 else -1;
}

/// A rotated block of `in` times `scale`, each sum replayed in `acc`.
fn rotateIn(acc: c.Accum, order: g.Order, in: *const [128]f64, scale: f64, out: *[128]f64) void {
    var t: [128]f64 = undefined;
    for (out, 0..) |*o, i| {
        for (&t, in, 0..) |*v, x, j| v.* = walsh(i, j) * x;
        o.* = sumIn(acc, order, &t) * scale;
    }
}

fn magnitude(in: *const [128]f64) f64 {
    var sum: f64 = 0;
    for (in) |v| sum += @abs(v);
    return sum * root128;
}

/// One matrix at one rate and the rotated FP32 rows it multiplies.
pub const Matrix = struct {
    rate: u32,
    shape: c.Shape,
    exact: bool,
    words: []u32,
    scales: []u16,
    sv: []u16,
    x: []f32,

    pub fn init(a: Allocator, s: c.Shape, rate: u32, fill: g.Fill, rng: std.Random) !Matrix {
        const n = padded(s.n);
        const blocks = n / 128 * (s.k / 128);
        const m: Matrix = .{
            .rate = rate,
            .shape = s,
            .exact = fill == .stress,
            .words = try a.alloc(u32, blocks * 64 * 4 * rate),
            .scales = try a.alloc(u16, blocks),
            .sv = try a.alloc(u16, n),
            .x = try a.alloc(f32, s.rows * s.k),
        };
        for (m.words) |*w| w.* = rng.int(u32);
        signs(rng, m.sv);
        for (m.scales) |*v| v.* = half((0.25 + rng.float(f32)) * (if (rng.boolean()) @as(f32, -1) else 1));
        uniform(rng, m.x, 2);
        if (fill == .nonfinite) plant(m.x, s.k);
        if (fill == .stress) try m.stress(a, rng);
        return m;
    }

    /// Integers FP32 sums exactly: block 1 is block 0 negated in another order, and the rest are zero.
    fn stress(m: Matrix, a: Allocator, rng: std.Random) !void {
        const k = m.shape.k;
        const tw = 4 * m.rate;
        for (m.scales) |*v| v.* = half(1);
        for (0..m.scales.len) |b| if (b % (k / 128) == 1) for (0..64) |t| {
            const from = ((b - 1) * 64 + 8 * (7 - t / 8) + t % 8) * tw;
            @memcpy(m.words[(b * 64 + t) * tw ..][0..tw], m.words[from..][0..tw]);
        };
        const w = try m.weights(a);
        defer a.free(w);
        for (0..m.shape.rows) |r| {
            const x = m.x[r * k ..][0..k];
            @memset(x, 0);
            for (0..128) |j| {
                // the first rotated output's terms share a sign, so its partial sums grow before they cancel
                const size: f32 = @floatFromInt(256 + rng.uintLessThan(u32, 256));
                const v = if (w[j] < 0) -size else size;
                x[j] = v;
                x[128 + (7 - j / 16) * 16 + j % 16] = if (j < 8) 1 - v else -v;
            }
        }
    }

    /// The decoded integers, a padded row after another.
    pub fn weights(m: Matrix, a: Allocator) ![]i8 {
        const k = m.shape.k;
        const tw = 4 * m.rate;
        const out = try a.alloc(i8, padded(m.shape.n) * k);
        var tile: [256]i8 = undefined;
        for (0..m.scales.len) |b| for (0..64) |t| {
            try format.decodeTileI8(m.words[(b * 64 + t) * tw ..][0..tw], m.rate, &tile, null);
            const row = b / (k / 128) * 128 + t % 8 * 16;
            const col = b % (k / 128) * 128 + t / 8 * 16;
            for (0..16) |i| @memcpy(out[(row + i) * k + col ..][0..16], tile[i * 16 ..][0..16]);
        };
        return out;
    }

    /// Output `r` for the row `xs` before its rotation: blocks of 128 terms, then the scaled blocks.
    pub fn sums(m: Matrix, w: []const i8, xs: []const f32, r: usize, acc: c.Accum, order: g.Order, mag: ?*f64) f64 {
        const k = m.shape.k;
        const n_bc = k / 128;
        const unit: f64 = format.rate_specs[m.rate].unitF32();
        var folded: [64]f64 = undefined;
        for (folded[0..n_bc], 0..) |*f, bc| {
            f.* = 0;
            if (m.exact and bc > 1) continue;
            var t: [128]f64 = undefined;
            var size = [2]f64{ 0, 0 };
            for (&t, w[r * k + bc * 128 ..][0..128], xs[bc * 128 ..][0..128], 0..) |*v, wt, x, j| {
                v.* = @as(f64, wt) * x;
                // the two lanes a rotated output has: exact integer sums carry no error into the fold
                size[j / 8 % 2] += if (m.exact) v.* else @abs(v.*);
            }
            const scale = fromHalf(m.scales[r / 128 * n_bc + bc]) * unit;
            f.* = sumIn(acc, order, &t) * scale;
            if (mag) |s| s.* += (@abs(size[0]) + @abs(size[1])) * @abs(scale);
        }
        return sumIn(acc, order, folded[0..n_bc]);
    }

    /// The product's outputs with the sums in `acc`; `allow` gets each one's error bound.
    pub fn eval(m: Matrix, a: Allocator, acc: c.Accum, order: g.Order, want: []f64, allow: ?[]f64) !void {
        const n = m.shape.n;
        const w = try m.weights(a);
        defer a.free(w);
        // a lane's 64 terms and the fold (exact sums: fold 2), a scale's product, the lanes' sum, the rotation
        const e = chain(@as(usize, if (m.exact) 2 else 64 + m.shape.k / 128) + 2 + rotate_depth);
        for (0..m.shape.rows) |row| for (0..padded(n) / 128) |rb| {
            var y: [128]f64 = undefined;
            var mag: f64 = 0;
            for (&y, 0..) |*v, i| v.* = m.sums(w, m.x[row * m.shape.k ..][0..m.shape.k], rb * 128 + i, acc, order, &mag);
            format.fwht128(&y);
            for (rb * 128..@min(n, rb * 128 + 128)) |i| {
                want[row * n + i] = y[i % 128] * fromHalf(m.sv[i]);
                if (allow) |l| l[row * n + i] = stored(.bf16, want[row * n + i], e * mag * root128);
            }
        };
    }
};

/// The FP32 sums the split decoder leaves for its last step.
pub const Rotated = struct {
    shape: c.Shape,
    exact: bool,
    sv: []u16,
    y: []f32,

    pub fn init(a: Allocator, s: c.Shape, fill: g.Fill, rng: std.Random) !Rotated {
        const n = padded(s.n);
        const p: Rotated = .{ .shape = s, .exact = fill == .stress, .sv = try a.alloc(u16, n), .y = try a.alloc(f32, s.rows * n) };
        signs(rng, p.sv);
        uniform(rng, p.y, 4);
        if (fill == .nonfinite) plant(p.y, n);
        if (fill == .stress) for (0..p.y.len / 128) |b| for (0..64) |j| {
            // large values in half of any order's lanes, taken back in the other half: 8 is left
            const v: f32 = @floatFromInt(if (j % 32 < 16) 1024 + rng.uintLessThan(u32, 900) else 1 + rng.uintLessThan(u32, 99));
            p.y[b * 128 + j] = v;
            p.y[b * 128 + 64 + (j ^ 16)] = if (j < 8) 1 - v else -v;
        };
        return p;
    }

    pub fn eval(p: Rotated, acc: c.Accum, order: g.Order, want: []f64, allow: ?[]f64) void {
        const n = p.shape.n;
        const pn = padded(n);
        for (0..p.shape.rows) |row| for (0..pn / 128) |rb| {
            var in: [128]f64 = undefined;
            var y: [128]f64 = undefined;
            for (&in, p.y[row * pn + rb * 128 ..][0..128]) |*v, x| v.* = x;
            rotateIn(acc, order, &in, root128, &y);
            for (rb * 128..@min(n, rb * 128 + 128)) |i| {
                const v = y[i % 128] * fromHalf(p.sv[i]);
                want[row * n + i] = v;
                // integers this small add exactly: the constant's and the two products' roundings are left
                const e = if (p.exact) chain(3) * @abs(v) else chain(rotate_depth) * magnitude(&in);
                if (allow) |l| l[row * n + i] = stored(.bf16, v, e);
            }
        };
    }
};

/// Tfq6ExpertDesc in deepseek_v41/tfq6_common.metal.
pub const Desc = extern struct {
    words: [3]u64 = @splat(0),
    scales: [3]u32 = @splat(0),
    su: [3]u32,
    sv: [3]u32,
    rates: [3]u8 = @splat(0),
    flags: u8 = 0,
};
comptime {
    if (@sizeOf(Desc) != 64) @compileError("Tfq6ExpertDesc must stay 64 bytes");
}

const no_vec: u32 = 0xffffffff;
/// Ling-3.3's expert limits: none on its first layers, 10 on its last eight.
pub const limits = [2]f32{ 0, 10 };

/// Picks' rotated gate and up values, through the SwiGLU to the down projection's rotated input.
pub const Swiglu = struct {
    shape: c.Shape,
    /// The BF16 steps land on integers, so the rotations' own sums are all that can miss.
    exact: bool,
    gate_up: []f32,
    pairs: []u32,
    ids: []u32,
    descs: [4]Desc,
    signs: []u16,

    pub fn init(a: Allocator, s: c.Shape, fill: g.Fill, rng: std.Random) !Swiglu {
        var p: Swiglu = .{
            .shape = s,
            .exact = fill == .stress,
            .gate_up = try a.alloc(f32, 2 * s.rows * s.n),
            .pairs = try a.alloc(u32, s.rows),
            .ids = try a.alloc(u32, s.rows),
            .descs = undefined,
            .signs = try a.alloc(u16, 9 * s.n),
        };
        signs(rng, p.signs);
        // three experts with sign vectors of their own and one with none
        for (&p.descs, 0..) |*d, e| {
            const at: u32 = @intCast(3 * e * s.n);
            const n: u32 = @intCast(s.n);
            d.* = if (e == 3) .{ .su = @splat(no_vec), .sv = @splat(no_vec) } else .{ .su = .{ no_vec, no_vec, at }, .sv = .{ at + n, at + 2 * n, no_vec } };
        }
        for (p.pairs, p.ids, 0..) |*v, *id, i| {
            v.* = @intCast(i);
            id.* = rng.uintLessThan(u32, p.descs.len);
        }
        rng.shuffle(u32, p.pairs);
        uniform(rng, p.gate_up, 12);
        // the gate's rows 1 to 3 and up's 4 to 6
        if (fill == .nonfinite) for ([_][2]usize{ .{ 0, 4 }, .{ s.rows + 3, 4 } }) |at| plant(p.gate_up[at[0] * s.n ..][0 .. at[1] * s.n], s.n);
        if (p.exact) for (0..s.rows) |row| for (0..s.n / 128) |rb| p.stress(rng, row, rb);
        return p;
    }

    /// Inputs whose rotated gate is |act| and up its sign, for activations that grow and are then taken back.
    fn stress(p: Swiglu, rng: std.Random, row: usize, rb: usize) void {
        const d = p.descs[p.ids[p.pairs[row]]];
        var in: [2][128]f64 = undefined;
        for (0..64) |j| {
            // eight bits each, as BF16 holds them, and far enough from 0 that the SiLU is its input
            const v: f64 = @floatFromInt(if (j % 32 < 16) 8 * (128 + rng.uintLessThan(u32, 120)) else 32 + rng.uintLessThan(u32, 90));
            const back = if (j < 8) v + 8 else v;
            for ([_]usize{ j, 64 + (j ^ 16) }, [_]f64{ v, -back }) |k, act| {
                const i = rb * 128 + k;
                in[0][k] = @abs(act) * p.signOf(d.sv[0], i);
                in[1][k] = std.math.sign(act) * p.signOf(d.su[2], i) * p.signOf(d.sv[1], i);
            }
        }
        for (&in, 0..) |*from, side| {
            var y: [128]f64 = undefined;
            rotateIn(.none, .sequential, from, root128, &y);
            for (p.gate_up[((side * p.shape.rows + row) * p.shape.n + rb * 128)..][0..128], y) |*v, x| v.* = @floatCast(x);
        }
    }

    /// A value and the most the kernel's own may differ from it.
    const Near = struct { v: f64, e: f64 };

    fn bf16(v: f64, e: f64) Near {
        return .{ .v = v, .e = stored(.bf16, v, e) };
    }

    /// Metal's fmin(fmax(v, lo), hi): the number wins over a NaN, and a non-finite value lands on a limit exactly.
    fn clamp(x: Near, lo: f64, hi: f64) Near {
        const low = if (std.math.isNan(x.v)) lo else @max(x.v, lo);
        return .{ .v = @min(low, hi), .e = if (std.math.isFinite(x.v)) x.e else 0 };
    }

    fn signOf(p: Swiglu, at: u32, i: usize) f64 {
        return if (at == no_vec) 1 else fromHalf(p.signs[at + i]);
    }

    /// The activation when each BF16 step is taken: the stress inputs keep all of them far from a tie.
    fn stepped(g0: f64, up0: f64, limit: f32) Near {
        const step = struct {
            fn f(v: f64) f64 {
                return c.fromBf16(c.toBf16(@floatCast(v)));
            }
        }.f;
        const gate = step(g0);
        var silu = step(gate / (1 + @exp(-gate)));
        var up = step(up0);
        if (limit > 0) {
            silu = @min(silu, limit);
            up = std.math.clamp(up, -limit, limit);
        }
        return .{ .v = step(silu * up), .e = 0 };
    }

    fn activation(g0: Near, up0: Near, limit: f32) Near {
        const gate = bf16(g0.v, g0.e);
        var up = bf16(up0.v, up0.e);
        const x = @exp(-@abs(gate.v));
        const s = (if (gate.v < 0) gate.v * x else gate.v) / (1 + x);
        // SiLU's slope is under 1.1; exp within 4 ulps twice over, then a product, an add and a quotient
        var silu = bf16(s, 1.1 * gate.e + chain(16) * @abs(s));
        if (limit > 0) {
            silu = if (std.math.isNan(silu.v)) .{ .v = limit, .e = 0 } else clamp(silu, -std.math.inf(f64), limit);
            up = clamp(up, -limit, limit);
        }
        const act = silu.v * up.v;
        const e = @abs(silu.v) * up.e + @abs(up.v) * silu.e + silu.e * up.e;
        return bf16(act, e + chain(1) * (@abs(act) + e));
    }

    pub fn eval(p: Swiglu, acc: c.Accum, order: g.Order, want: []f64, allow: ?[]f64) void {
        const n = p.shape.n;
        for (limits, 0..) |limit, li| for (0..p.shape.rows) |row| for (0..n / 128) |rb| {
            const d = p.descs[p.ids[p.pairs[row]]];
            var in: [2][128]f64 = undefined;
            var y: [2][128]f64 = undefined;
            for (&in, &y, 0..) |*from, *to, side| {
                for (from, p.gate_up[((side * p.shape.rows + row) * n + rb * 128)..][0..128]) |*v, x| v.* = x;
                rotateIn(acc, order, from, root128, to);
            }
            const e = [2]f64{ chain(rotate_depth) * magnitude(&in[0]), chain(rotate_depth) * magnitude(&in[1]) };
            var act: [128]f64 = undefined;
            var carried: f64 = 0;
            for (&act, 0..) |*v, j| {
                const i = rb * 128 + j;
                const at = [2]f64{ y[0][j] * p.signOf(d.sv[0], i), y[1][j] * p.signOf(d.sv[1], i) };
                const near = if (p.exact) stepped(at[0], at[1], limit) else activation(.{ .v = at[0], .e = e[0] }, .{ .v = at[1], .e = e[1] }, limit);
                v.* = near.v * p.signOf(d.su[2], i);
                carried += near.e * root128 / 4;
            }
            var out: [128]f64 = undefined;
            rotateIn(acc, order, &act, root128 / 4, &out);
            const own = carried + chain(rotate_depth) * (magnitude(&act) / 4 + carried);
            for (out, 0..) |v, j| {
                // integers this small add exactly: the constant's and the product's roundings are left
                const last = clamp(.{ .v = v, .e = if (p.exact) chain(2) * @abs(v) else own }, -65504, 65504);
                const i = (li * p.shape.rows + row) * n + rb * 128 + j;
                want[i] = last.v;
                if (allow) |l| l[i] = stored(.f16, last.v, last.e);
            }
        };
    }
};

/// Each row's picked experts, their weights and the shared expert's output.
pub const Sum = struct {
    shape: c.Shape,
    exact: bool,
    outs: []u16,
    where: []u32,
    weights: []f32,
    shared: []u16,

    pub fn init(a: Allocator, s: c.Shape, fill: g.Fill, rng: std.Random) !Sum {
        const p: Sum = .{
            .shape = s,
            .exact = fill == .stress,
            .outs = try a.alloc(u16, s.rows * s.k * s.n),
            .where = try a.alloc(u32, s.rows * s.k),
            .weights = try a.alloc(f32, s.rows * s.k),
            .shared = try a.alloc(u16, s.rows * s.n),
        };
        for (p.outs) |*v| v.* = c.toBf16(rng.float(f32) * 4 - 2);
        for (p.shared) |*v| v.* = c.toBf16(if (p.exact) 0 else rng.float(f32) * 4 - 2);
        for (p.weights) |*v| v.* = rng.float(f32);
        for (p.where, 0..) |*v, i| v.* = @intCast(i);
        rng.shuffle(u32, p.where);
        if (fill == .nonfinite) for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }, 0..) |v, i| {
            p.outs[i * (s.n + 1)] = c.toBf16(v);
        };
        if (fill == .stress) for (0..s.rows) |r| p.stress(rng, r);
        return p;
    }

    /// Three pairs of products that cancel, taken back in another order, and two small ones that stay.
    fn stress(p: Sum, rng: std.Random, r: usize) void {
        const w = p.weights[r * p.shape.k ..][0..8];
        for ([_]usize{ 0, 1, 2 }) |s| w[s] = @floatFromInt(257 + 2 * rng.uintLessThan(u32, 100));
        w.* = .{ w[0], w[1], w[2], 1, w[0], w[2], w[1], 1 };
        for (0..p.shape.n) |i| {
            var e: [8]f32 = undefined;
            for (e[0..3]) |*v| v.* = @floatFromInt(129 + 2 * rng.uintLessThan(u32, 63));
            e = .{ e[0], e[1], e[2], 3, -e[0], -e[2], -e[1], 2 };
            for (e, p.where[r * p.shape.k ..][0..8]) |v, at| p.outs[at * p.shape.n + i] = c.toBf16(v);
        }
    }

    /// First every row without the shared expert, then with it.
    pub fn eval(p: Sum, acc: c.Accum, order: g.Order, want: []f64, allow: ?[]f64) void {
        const count = p.shape.rows * p.shape.n;
        for (0..count) |i| {
            const first = i / p.shape.n * p.shape.k;
            var t: [8]f64 = undefined;
            var mag: f64 = 0;
            for (t[0..p.shape.k], p.where[first..][0..p.shape.k], p.weights[first..][0..p.shape.k]) |*v, at, w| {
                v.* = @as(f64, c.fromBf16(p.outs[at * p.shape.n + i % p.shape.n])) * w;
                mag += @abs(v.*);
            }
            want[i] = sumIn(acc, order, t[0..p.shape.k]);
            want[count + i] = want[i] + c.fromBf16(p.shared[i]);
            const l = allow orelse continue;
            // a term's product and the adds after it, then BF16; the shared expert adds FP32 and BF16 roundings
            l[i] = stored(.bf16, want[i], if (p.exact) 0 else chain(p.shape.k + 1) * mag);
            l[count + i] = stored(.bf16, want[count + i], l[i] + chain(1) * (@abs(want[count + i]) + l[i]));
        }
    }
};

pub const PlanArgs = extern struct { pairs: u32, experts: u32, most: u32 };

/// The picks grouped by expert on the host: slots, their count, pairs and where, all ones where unwritten.
pub const Plan = struct {
    ids: []u32,
    args: PlanArgs,
    slots: usize,
    want: []u32,

    pub fn init(a: Allocator, s: c.Shape, fill: g.Fill, rng: std.Random) !Plan {
        const n = s.rows * s.n;
        // the engine's: up to three rows decode a slot of at most a pair a row
        const most = if (s.rows <= 3) s.rows else n;
        const slots = if (most < n) n else @min(n, s.k);
        const p: Plan = .{
            .ids = try a.alloc(u32, n),
            .args = .{ .pairs = @intCast(n), .experts = @intCast(s.k), .most = @intCast(most) },
            .slots = slots,
            .want = try a.alloc(u32, slots * 3 + 1 + 2 * n),
        };
        // two picks in three fall on a few experts, the last of all among them
        for (p.ids) |*id| id.* = @intCast(if (rng.uintLessThan(u32, 3) > 0) s.k - 1 - rng.uintLessThan(usize, 5) * 7 else rng.uintLessThan(usize, s.k));
        if (fill == .nonfinite) for (0..s.rows) |r| if (r % 2 == 0) @memset(p.ids[r * s.n ..][0..s.n], 0);
        @memset(p.want, 0xffffffff);
        const pairs = p.want[slots * 3 + 1 ..][0..n];
        const where = p.want[slots * 3 + 1 + n ..];
        var at: u32 = 0;
        var made: u32 = 0;
        for (0..s.k) |e| {
            const first = at;
            for (p.ids, 0..) |id, i| if (id == e) {
                pairs[at] = @intCast(i);
                where[i] = at;
                at += 1;
            };
            var from = first;
            while (from < at) : (from += p.args.most) {
                p.want[made * 3 ..][0..3].* = .{ @intCast(e), from, @min(p.args.most, at - from) };
                made += 1;
            }
        }
        p.want[slots * 3] = made;
        return p;
    }
};

/// The least factor by which sums in `acc` miss an output's bound, over the orders gate 4 replays.
fn margin(p: anytype, acc: c.Accum, want: []const f64, allow: []const f64, got: []f64) !f64 {
    var least = std.math.inf(f64);
    for ([_]g.Order{ .sequential, .pairwise, .strided }) |order| {
        if (@TypeOf(p) == Matrix) try p.eval(std.testing.allocator, acc, order, got, null) else p.eval(acc, order, got, null);
        var most: f64 = 0;
        for (got, want, allow) |v, w, l| most = @max(most, if (std.math.isFinite(v)) @abs(v - w) / l else std.math.inf(f64));
        least = @min(least, most);
    }
    return least;
}

test "ling tfq6 contract: the stress inputs keep FP32 sums in their bounds and FP16 and BF16 ones 100 times out" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(3);
    const rng = prng.random();
    const buf = try a.alloc(f64, 6 * 2 * 128);
    inline for (.{ Matrix, Rotated, Swiglu, Sum }) |T| for (0..if (T == Matrix) rates else 1) |i| {
        // the SwiGLU's widths are whole blocks
        const s: c.Shape = .{ .rows = 2, .n = if (T == Swiglu) 128 else 100, .k = 512 };
        const n = s.rows * s.n;
        const len = if (T == Sum or T == Swiglu) 2 * n else n;
        const want = buf[0..len];
        const allow = buf[2 * n ..][0..len];
        const got = buf[4 * n ..][0..len];
        const at: c.Shape = if (T == Sum) .{ .rows = s.rows, .n = s.n, .k = 8 } else s;
        const p = if (T == Matrix) try T.init(a, at, @intCast(first_rate + i), .stress, rng) else try T.init(a, at, .stress, rng);
        if (T == Matrix) try p.eval(a, .none, .sequential, want, allow) else p.eval(.none, .sequential, want, allow);
        try std.testing.expect(try margin(p, .f32, want, allow, got) <= 1);
        inline for (.{ c.Accum.f16, c.Accum.bf16 }) |acc| {
            try std.testing.expect(try margin(p, acc, want, allow, got) >= 100);
        }
    };
}
