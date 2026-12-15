//! The forward's operators: each op's value in float64, stored where and as torch stores it (bf16, or fp32 heads).
const std = @import("std");
const bf = @import("bf16_round");
const act = @import("act_ref");

/// Where an op stores its result: a bf16 tensor (the model) or an fp32 tensor (the alignment head).
pub const Store = enum { bf16, f32 };

/// A torch bf16 op's store: its fp32 opmath value, then bf16, both nearest-even.
pub fn r16(x: f64) f32 {
    return bf.round32(@floatCast(x));
}

/// An fp32 op's store.
pub fn r32(x: f64) f32 {
    return @floatCast(x);
}

pub fn store(s: Store, x: f64) f32 {
    return if (s == .bf16) r16(x) else r32(x);
}

/// A tensor times a Python float: torch takes the scalar as fp32; bf16 x fp32 is exact in float64.
pub fn scale(s: Store, x: f32, by: f64) f32 {
    const k: f32 = @floatCast(by);
    return store(s, @as(f64, x) * @as(f64, k));
}

/// A tensor plus a tensor, both bf16 (or both fp32): the float64 sum is the exact one torch rounds.
pub fn add(s: Store, a: f32, b: f32) f32 {
    return store(s, @as(f64, a) + @as(f64, b));
}

pub fn mul(s: Store, a: f32, b: f32) f32 {
    return store(s, @as(f64, a) * @as(f64, b));
}

/// SiLU as torch computes it for a bf16 tensor: x sigmoid(x) in opmath, one store.
pub fn silu(x: f32) f32 {
    return r16(@as(f64, x) * act.sigmoid(x));
}

/// Exact (erf) GELU, nn.functional.gelu's default, stored as fp32.
pub fn gelu32(x: f32) f32 {
    const v: f64 = x;
    return r32(0.5 * v * (1 + act.erf(v / std.math.sqrt2)));
}

/// GLU over a pair: a sigmoid(b), one store (torch's glu kernel computes it in opmath).
pub fn glu(a: f32, b: f32) f32 {
    return r16(@as(f64, a) * act.sigmoid(b));
}

/// y [rows, n] = x [rows, k] . w [n, k]^T + b, each output one store (nn.Linear, Conv1d with kernel 1).
pub fn linear(s: Store, y: []f32, x: []const f32, w: []const f32, b: ?[]const f32, rows: usize, n: usize, k: usize) void {
    std.debug.assert(x.len >= rows * k and w.len == n * k and y.len >= rows * n);
    for (0..rows) |r| {
        const xr = x[r * k ..][0..k];
        for (0..n) |o| {
            const wr = w[o * k ..][0..k];
            var acc: f64 = 0;
            for (xr, wr) |p, q| acc += @as(f64, p) * @as(f64, q);
            if (b) |bias| acc += bias[o];
            y[r * n + o] = store(s, acc);
        }
    }
}

/// RMSNorm over rows of `n`: x/sqrt(mean(x^2) + eps) in fp32 opmath, stored bf16, then times the bf16 weight.
pub fn rmsNorm(y: []f32, x: []const f32, w: []const f32, rows: usize, n: usize, eps: f64) void {
    const e: f64 = @as(f32, @floatCast(eps));
    for (0..rows) |r| {
        const xr = x[r * n ..][0..n];
        var ss: f64 = 0;
        for (xr) |v| ss += @as(f64, v) * @as(f64, v);
        const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(n)) + e);
        for (xr, w, 0..) |v, g, i| y[r * n + i] = mul(.bf16, g, r16(@as(f64, v) * inv));
    }
}

/// Default rotary: inv_freq as torch's fp32 table, cos and sin of fp32 position x inv_freq stored bf16.
pub const Rope = struct {
    half: usize,
    inv: []f32,

    pub fn init(a: std.mem.Allocator, dim: usize, theta: f64) !Rope {
        const half = dim / 2;
        const inv = try a.alloc(f32, half);
        const base: f32 = @floatCast(theta);
        for (inv, 0..) |*v, i| {
            const e: f32 = @as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(dim));
            const p: f32 = @floatCast(std.math.pow(f64, base, e));
            v.* = 1.0 / p;
        }
        return .{ .half = half, .inv = inv };
    }

    pub fn deinit(r: Rope, a: std.mem.Allocator) void {
        a.free(r.inv);
    }

    /// cos and sin [2 * half] at `pos`: the table is cat(freqs, freqs), so both halves share one angle.
    pub fn at(r: Rope, pos: usize, cos: []f32, sin: []f32) void {
        const p: f32 = @floatFromInt(pos);
        for (0..r.half) |i| {
            const angle: f64 = p * r.inv[i];
            cos[i] = r16(@cos(angle));
            sin[i] = r16(@sin(angle));
            cos[r.half + i] = cos[i];
            sin[r.half + i] = sin[i];
        }
    }

    /// x cos + rotate_half(x) sin, in place on one head; rotate_half is cat(-x2, x1).
    pub fn apply(r: Rope, x: []f32, cos: []const f32, sin: []const f32) void {
        const h = r.half;
        var rot: [512]f32 = undefined;
        for (0..h) |i| {
            rot[i] = -x[h + i];
            rot[h + i] = x[i];
        }
        for (x[0 .. 2 * h], 0..) |*v, i| v.* = add(.bf16, mul(.bf16, v.*, cos[i]), mul(.bf16, rot[i], sin[i]));
    }
};

/// Which keys a query sees: `keys` of them from the start, or causally up to `pos0 + query`.
pub const Mask = union(enum) { prefix: usize, causal: usize };

/// Eager attention, q [nq, heads, dim] over k/v [nk, kv_heads, dim]: bf16 scores, fp32 softmax stored bf16, then v.
pub fn attention(a: std.mem.Allocator, out: []f32, q: []const f32, k: []const f32, v: []const f32, nq: usize, nk: usize, heads: usize, kv_heads: usize, dim: usize, mask: Mask) !void {
    const group = heads / kv_heads;
    const s = try a.alloc(f32, nk);
    defer a.free(s);
    const e = try a.alloc(f64, nk);
    defer a.free(e);
    const sc = 1.0 / @sqrt(@as(f64, @floatFromInt(dim)));
    for (0..nq) |i| {
        const seen = switch (mask) {
            .prefix => |n| @min(n, nk),
            .causal => |pos0| @min(pos0 + i + 1, nk),
        };
        if (seen == 0) return error.NoKeys;
        for (0..heads) |h| {
            const qh = q[(i * heads + h) * dim ..][0..dim];
            const g = h / group;
            var top: f64 = -std.math.inf(f64);
            for (0..seen) |j| {
                const kh = k[(j * kv_heads + g) * dim ..][0..dim];
                var dot: f64 = 0;
                for (qh, kh) |x, y| dot += @as(f64, x) * @as(f64, y);
                s[j] = scale(.bf16, r16(dot), sc);
                top = @max(top, s[j]);
            }
            var den: f64 = 0;
            for (0..seen) |j| {
                e[j] = @exp(@as(f64, s[j]) - top);
                den += e[j];
            }
            for (0..seen) |j| s[j] = r16(e[j] / den);
            for (0..dim) |d| {
                var acc: f64 = 0;
                for (0..seen) |j| acc += @as(f64, s[j]) * @as(f64, v[(j * kv_heads + g) * dim + d]);
                out[(i * heads + h) * dim + d] = r16(acc);
            }
        }
    }
}

/// x + c y over a residual row set, each sum one bf16 store (the encoder's feed-forwards add half: c = 0.5).
pub fn residual(x: []f32, y: []const f32, c: f64) void {
    for (x, y) |*p, q| p.* = add(.bf16, p.*, if (c == 1.0) q else scale(.bf16, q, c));
}

test "r16 rounds through fp32 to bf16, nearest-even" {
    try std.testing.expectEqual(@as(f32, 1.0), r16(1.0 + 0x1p-8));
    try std.testing.expectEqual(@as(f32, 1.0 + 0x1p-6), r16(1.0 + 3 * 0x1p-8));
    try std.testing.expectEqual(@as(f32, 1.0 + 0x1p-7), r16(1.0 + 0x1p-8 + 0x1p-20));
    try std.testing.expectEqual(@as(f32, -2.5), r16(-2.5));
}

test "scale takes the Python float as fp32 first" {
    // 0.1 as fp32 is 0x3dcccccd; 3 x that is 0.30000001192..., whose bf16 is 0.30078125
    try std.testing.expectEqual(@as(f32, 0.30078125), scale(.bf16, 3.0, 0.1));
    try std.testing.expectEqual(@as(f32, 0.5), scale(.bf16, 1.0, 0.5));
}

test "rmsNorm: a hand row" {
    var y: [2]f32 = undefined;
    rmsNorm(&y, &.{ 3, 4 }, &.{ 1, 2 }, 1, 2, 0);
    // rms = sqrt(12.5); 3 / rms = 0.8485..., bf16 0.84765625; 4 / rms = 1.1313..., bf16 1.1328125, times 2
    try std.testing.expectEqualSlices(f32, &.{ 0.84765625, 2.265625 }, &y);
}

test "rope: position 0 is the identity and rotate_half pairs i with i + half" {
    const a = std.testing.allocator;
    const r = try Rope.init(a, 4, 10000);
    defer r.deinit(a);
    try std.testing.expectEqual(@as(f32, 1.0), r.inv[0]);
    try std.testing.expectEqual(@as(f32, 0.01), r.inv[1]);
    var c: [4]f32 = undefined;
    var s: [4]f32 = undefined;
    r.at(0, &c, &s);
    var x = [_]f32{ 1, 2, 3, 4 };
    r.apply(&x, &c, &s);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4 }, &x);
    r.at(1, &c, &s);
    x = .{ 1, 0, 0, 0 };
    r.apply(&x, &c, &s);
    // x0 = 1 rotates into x2 by angle 1: (cos 1, 0, sin 1, 0)
    try std.testing.expectEqualSlices(f32, &.{ r16(@cos(1.0)), 0, r16(@sin(1.0)), 0 }, &x);
}

test "attention: one key is copied, masked keys take no weight, GQA shares a key head" {
    const a = std.testing.allocator;
    var out: [4]f32 = undefined;
    // two query heads over one kv head, one visible key
    try attention(a, &out, &.{ 1, 0, 0, 1 }, &.{ 1, 1, 9, 9 }, &.{ 0.5, -2, 7, 7 }, 1, 2, 2, 1, 2, .{ .prefix = 1 });
    try std.testing.expectEqualSlices(f32, &.{ 0.5, -2, 0.5, -2 }, &out);
    var two: [2]f32 = undefined;
    // equal scores over two keys average the values
    try attention(a, &two, &.{ 0, 0 }, &.{ 1, 1, 1, 1 }, &.{ 1, 2, 3, 4 }, 1, 2, 1, 1, 2, .{ .causal = 1 });
    try std.testing.expectEqualSlices(f32, &.{ 2, 3 }, &two);
}
