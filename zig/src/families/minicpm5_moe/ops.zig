//! The reference's arithmetic: each op in float64, its result stored where a torch BF16 module stores it.
const std = @import("std");
const round = @import("bf16_round");

pub const bf16 = round.bf16;

/// float64 to the nearest float32, as a float32 tensor stores it.
pub fn f32r(v: f64) f64 {
    return @as(f32, @floatCast(v));
}

pub fn dot(w: []const f64, x: []const f64) f64 {
    var s: f64 = 0;
    for (w, x) |a, b| s += a * b;
    return s;
}

/// A BF16 nn.Linear without bias: out[r] = bf16(w[r, :] . x).
pub fn linear(out: []f64, w: []const f64, x: []const f64) void {
    const cols = x.len;
    for (out, 0..) |*o, r| o.* = bf16(dot(w[r * cols ..][0..cols], x));
}

/// RMSNorm: x * rsqrt(mean(x^2) + eps) stored BF16, then times the weight, stored BF16.
pub fn rmsNorm(out: []f64, x: []const f64, w: []const f64, eps: f64) void {
    var ss: f64 = 0;
    for (x) |v| ss += v * v;
    const inv = 1 / @sqrt(ss / @as(f64, @floatFromInt(x.len)) + eps);
    for (out, x, w) |*o, v, g| o.* = bf16(g * bf16(v * inv));
}

pub fn sigmoid(v: f64) f64 {
    return 1 / (1 + @exp(-v));
}

pub fn silu(v: f64) f64 {
    return v * sigmoid(v);
}

/// The rotary angle's frequency for pair `i` of `dim`: 1 / theta^(2i/dim).
pub fn invFreq(theta: f64, i: usize, dim: usize) f64 {
    return 1 / std.math.pow(f64, theta, @as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(dim)));
}

/// Rotate-half rotary over the whole head in place: pair (i, i + dim/2) turns by pos * invFreq(i).
pub fn rope(v: []f64, pos: usize, theta: f64) void {
    const half = v.len / 2;
    for (0..half) |i| {
        const ang = @as(f64, @floatFromInt(pos)) * invFreq(theta, i, v.len);
        const cs = @cos(ang);
        const sn = @sin(ang);
        const x1 = v[i];
        const x2 = v[i + half];
        v[i] = bf16(x1 * cs - x2 * sn);
        v[i + half] = bf16(x2 * cs + x1 * sn);
    }
}

/// SwiGLU: down(bf16(bf16(silu(gate x)) * up x)), every projection BF16.
pub fn mlp(a: std.mem.Allocator, out: []f64, gate: []const f64, up: []const f64, down: []const f64, inter: usize, x: []const f64) !void {
    const g = try a.alloc(f64, inter);
    defer a.free(g);
    const u = try a.alloc(f64, inter);
    defer a.free(u);
    linear(g, gate, x);
    linear(u, up, x);
    for (g, u) |*gv, uv| gv.* = bf16(bf16(silu(gv.*)) * uv);
    linear(out, down, g);
}

pub const max_top_k = 64;

/// One token's routing: picks in rank order and their float32 weights.
pub const Route = struct {
    ids: [max_top_k]u32 = undefined,
    weights: [max_top_k]f64 = undefined,
    len: usize = 0,
};

/// Top k of float32 sigmoid score + bias (ties: lower id), weighed by unbiased score, normalized, times scale.
pub fn route(logits: []const f64, bias: []const f64, k: usize, scale: f64) Route {
    var r: Route = .{ .len = k };
    var taken: [1024]bool = @splat(false);
    var sum: f64 = 0;
    for (0..k) |slot| {
        var best: ?usize = null;
        var best_v: f64 = 0;
        for (logits, bias, 0..) |l, b, e| {
            if (taken[e]) continue;
            const v = f32r(f32r(sigmoid(l)) + b);
            if (best == null or v > best_v) {
                best = e;
                best_v = v;
            }
        }
        taken[best.?] = true;
        r.ids[slot] = @intCast(best.?);
        r.weights[slot] = f32r(sigmoid(logits[best.?]));
        sum = f32r(sum + r.weights[slot]);
    }
    const denom = f32r(sum + 1e-20);
    for (r.weights[0..k]) |*w| w.* = f32r(f32r(w.* / denom) * f32r(scale));
    return r;
}
