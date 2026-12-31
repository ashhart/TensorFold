//! Float64 references for GLM-5.4's loop kernels: the gate and its error bound, and the second cycle's key list.
const std = @import("std");
const core = @import("core");
const c = core.contract.spec;
const rows_ = core.contract.rows;

pub const threads = 256; // a gate block's: each sums every 256th value, then a tree over the threads

/// A value's roundings on the way through a row's sums at width `d`.
pub fn depth(d: usize) usize {
    return (d + threads - 1) / threads + std.math.log2_int(usize, threads);
}

/// One row's gate, sigmoid(sum(x w) / sqrt(sum(x x) / d + eps) + bias), and how far fp32 may put it from here.
pub const Gate = struct {
    beta: f64,
    off: f64,

    /// `exact`: the row's sums are integers fp32 holds in any order, so only the steps after them round.
    pub fn of(x: []const u16, w: []const u16, bias: u16, eps: f64, exact: bool) Gate {
        var squares: f64 = 0;
        var dot: f64 = 0;
        var size: f64 = 0;
        for (x, w) |a, b| {
            const u: f64 = c.fromBf16(a);
            const v: f64 = c.fromBf16(b);
            squares += u * u;
            dot += u * v;
            size += @abs(u * v);
        }
        return from(squares, dot, size, x.len, bias, eps, exact);
    }

    fn from(squares: f64, dot: f64, size: f64, d: usize, bias: u16, eps: f64, exact: bool) Gate {
        const u = 0x1p-24;
        const s = @sqrt(squares / @as(f64, @floatFromInt(d)) + eps);
        const z = dot / s + c.fromBf16(bias);
        const beta = 1 / (1 + @exp(-z));
        const work = if (exact) 0 else c.gamma(@floatFromInt(depth(d)), u);
        // the two sums, then the division by d, the eps, the root, the quotient and the bias
        const dz = work * size / s + @abs(dot / s) * (work / 2 + 4 * u) + @abs(z) * u;
        return .{ .beta = beta, .off = beta * (1 - beta) * dz + 5 * u * beta }; // expf within 2 ulp, the add, the division
    }

    /// The same gate with its sums taken in `acc`, for the harness's replay.
    pub fn summed(a: std.mem.Allocator, x: []const u16, w: []const u16, bias: u16, eps: f64, acc: c.Accum, order: rows_.Order) !f64 {
        const t = try a.alloc(f64, 2 * x.len);
        defer a.free(t);
        for (x, w, t[0..x.len], t[x.len..]) |p, q, *s, *v| {
            const f: f64 = c.fromBf16(p);
            s.* = f * f;
            v.* = f * c.fromBf16(q);
        }
        return from(rows_.sumIn(acc, order, t[0..x.len]), rows_.sumIn(acc, order, t[x.len..]), 0, x.len, bias, eps, true).beta;
    }

    pub fn blend(g: Gate, x: u16, h: u16) f64 {
        const v: f64 = c.fromBf16(x);
        return v + g.beta * (c.fromBf16(h) - v);
    }

    /// The most a bf16 output may miss `want` by: the gate's error, the difference and the sum in fp32, one rounding.
    pub fn allow(g: Gate, x: u16, h: u16, want: f64) f64 {
        const gap = @abs(@as(f64, c.fromBf16(h)) - c.fromBf16(x));
        const work = gap * (g.off + g.beta * 0x1p-24) + @abs(want) * 0x1p-24;
        return work + 0x1p-8 * (@abs(want) + work) + 0x1p-133;
    }
};

/// Integer rows whose products nearly cancel, exact in fp32 in any order, and `h` rows that put each output near zero.
pub fn stress(rng: std.Random, x: []u16, w: []u16, h: []u16, d: usize, bias: u16, eps: f64) void {
    const half = d / 2;
    for (w[0..d], 0..) |*v, i| {
        const n: f32 = @floatFromInt(rng.intRangeAtMost(i32, 1, 8));
        v.* = c.toBf16(if (i < half) n else -n);
    }
    for (0..x.len / d) |r| {
        const row = x[r * d ..][0..d];
        for (row) |*v| v.* = c.toBf16(@floatFromInt(rng.intRangeAtMost(i32, 1, 8)));
        // steps of one in x change the dot by w: walk it to the target
        var dot: f64 = 0;
        for (row, w[0..d]) |a, b| dot += @as(f64, c.fromBf16(a)) * c.fromBf16(b);
        const target: f64 = 4;
        var i: usize = 0;
        while (dot != target and i < 64 * d) : (i += 1) {
            const at = i % d;
            const a = c.fromBf16(row[at]);
            const b = c.fromBf16(w[at]);
            const step: f32 = if ((dot > target) == (b > 0)) -1 else 1;
            if (@abs(b) > @abs(dot - target) or a + step < 1 or a + step > 8) continue;
            row[at] = c.toBf16(a + step);
            dot += step * b;
        }
        const g: Gate = .of(row, w[0..d], bias, eps, true);
        for (h[r * d ..][0..d], row) |*v, a| v.* = c.toBf16(@floatCast(c.fromBf16(a) * (1 - 1 / g.beta)));
    }
}

/// Entry `i` of the list at position `q`: the first cycle's keys, then the last `window` own ones at row p + shift.
pub fn entry(picks: ?[]const i32, q: usize, window: usize, shift: i64, i: usize) ?i32 {
    const first = if (picks) |p| p.len else q + 1;
    const own = @min(q + 1, window);
    if (i < first) return if (picks) |p| p[i] else @intCast(i);
    if (i < first + own) return @intCast(@as(i64, @intCast(q + 1 - own + i - first)) + shift);
    return null;
}

pub const pair_heads = 64;
const pair_values = [_]f32{ 0, 1, 0.5, 2 };
const cancelled = [_]usize{ 5, 7, 16, 18, 19, 36, 63 }; // heads whose two keys leave only their weight's rounding

fn pairWeight(h: usize) f64 {
    return @exp(-@as(f64, @floatFromInt(h)) / 16);
}

/// The two keys' values at latent column `d`: pairs of pair_values, then minus a `cancelled` head's bf16 weight and 1.
pub fn pairValues(d: usize) struct { u16, u16 } {
    const i = d % 32;
    if (i < 16) return .{ c.toBf16(pair_values[i % 4]), c.toBf16(pair_values[i / 4]) };
    return .{ c.toBf16(-c.fromBf16(c.toBf16(@floatCast(pairWeight(cancelled[i % cancelled.len]))))), c.toBf16(1) };
}

/// The two-key output at head `h`, scored 0 and -h / 16: its weight `off` by a ratio, in `parts` bf16 values (0: fp32).
fn pairOff(h: usize, d: usize, parts: usize, off: f64) u16 {
    const e = pairWeight(h) * (1 + off);
    var w = if (parts == 0) e else 0;
    var left: f32 = @floatCast(e);
    for (0..parts) |_| {
        const part = c.fromBf16(c.toBf16(left));
        w += part;
        left -= @floatCast(part);
    }
    const first, const own = pairValues(d);
    return c.toBf16(@floatCast((@as(f64, c.fromBf16(first)) + w * c.fromBf16(own)) / (1 + e)));
}

pub fn pair(h: usize, d: usize, parts: usize) u16 {
    return pairOff(h, d, parts, 0);
}

test "GLM-5.4 contract: two keys' bits tell an fp32 weight from one and two bf16 parts, and hold for a weight 2^-20 off" {
    try std.testing.expectEqual(@as(u16, 0x3eab), pair(11, 4, 0)); // scores 0 and -11 / 16, values 0 and 1
    try std.testing.expectEqual(@as(u16, 0x3eac), pair(11, 4, 1));
    var plain: usize = 0;
    var differ: [4]usize = @splat(0);
    for (0..pair_heads) |h| for (0..32) |d| {
        const want = pair(h, d, 0);
        for (&differ, 0..) |*n, parts| n.* += @intFromBool(pair(h, d, parts) != want);
        if (d < 16) plain += @intFromBool(pair(h, d, 1) != want);
        for ([_]f64{ -0x1p-20, 0x1p-20 }) |off| try std.testing.expectEqual(want, pairOff(h, d, 0, off));
    };
    try std.testing.expectEqual(@as(usize, 66), plain);
    try std.testing.expect(differ[1] > plain and differ[2] >= cancelled.len and differ[3] == 0);
}

test "GLM-5.4 contract: fp32 replays the gate's stress rows exactly, and fp16 and bf16 sums miss by over 100 times" {
    const a = std.testing.allocator;
    const d = 6144;
    const rows = 4;
    const x = try a.alloc(u16, 2 * rows * d + d);
    defer a.free(x);
    const h = x[rows * d ..][0 .. rows * d];
    const w = x[2 * rows * d ..];
    const bias = c.toBf16(0.25);
    var rng = std.Random.DefaultPrng.init(54);
    stress(rng.random(), x[0 .. rows * d], w, h, d, bias, 0x1p-23);
    for ([_]rows_.Order{ .sequential, .pairwise, .strided }) |order| {
        var worst: [3]f64 = @splat(0);
        for (0..rows) |r| {
            const row = x[r * d ..][0..d];
            const g: Gate = .of(row, w, bias, 0x1p-23, true);
            for ([_]c.Accum{ .f32, .f16, .bf16 }, &worst) |acc, *most| {
                const other: Gate = .{ .beta = try Gate.summed(a, row, w, bias, 0x1p-23, acc, order), .off = 0 };
                for (row, h[r * d ..][0..d]) |p, q| {
                    const want = g.blend(p, q);
                    const miss = @abs(other.blend(p, q) - want) / g.allow(p, q, want);
                    most.* = @max(most.*, if (std.math.isFinite(miss)) miss else std.math.inf(f64));
                }
            }
        }
        try std.testing.expect(worst[0] <= 1);
        try std.testing.expect(worst[1] >= 100 and worst[2] >= 100);
    }
}

test "GLM-5.4 contract: the wrong epsilon, bf16's own, leaves the bound on small rows" {
    const d = 6144;
    var x: [d]u16 = undefined;
    var w: [d]u16 = undefined;
    var rng = std.Random.DefaultPrng.init(5);
    for (&x, &w) |*p, *q| {
        p.* = c.toBf16(1e-3 * rng.random().floatNorm(f32));
        q.* = c.toBf16(2 * rng.random().floatNorm(f32) / @sqrt(@as(f32, d)));
    }
    const right: Gate = .of(&x, &w, 0, 0x1p-23, false);
    const wrong: Gate = .of(&x, &w, 0, 0x1p-7, false);
    try std.testing.expect(@abs(right.beta - wrong.beta) > 1000 * right.off);
}

test "GLM-5.4 contract: a key list is the first cycle's keys, then the row's own window, then nothing" {
    try std.testing.expectEqual(@as(?i32, 5), entry(null, 5, 4, 100, 5));
    for ([_]i32{ 102, 103, 104, 105 }, 6..) |want, i| try std.testing.expectEqual(@as(?i32, want), entry(null, 5, 4, 100, i));
    try std.testing.expectEqual(@as(?i32, null), entry(null, 5, 4, 100, 10));
    try std.testing.expectEqual(@as(?i32, 9), entry(&.{ 3, 9 }, 700, 4, -50, 1));
    try std.testing.expectEqual(@as(?i32, 650), entry(&.{ 3, 9 }, 700, 4, -50, 5));
}
