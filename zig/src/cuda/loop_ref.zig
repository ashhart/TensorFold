//! CPU reference for the Looped Qwen3.8 adapter glue, in the kernels' operation and reduction order.
const std = @import("std");
const bf = @import("mhc_ref.zig").bf;

const threads = 256;

/// One warp's xor butterfly, offsets 16 down to 1 (common/reduce.cuh's `warp_sum`); every lane gets lane 0's total.
fn butterfly(v: *[32]f32) f32 {
    @setFloatMode(.strict);
    var o: usize = 16;
    while (o > 0) : (o /= 2) {
        var next: [32]f32 = undefined;
        for (0..32) |l| next[l] = v[l] + v[l ^ o];
        v.* = next;
    }
    return v[0];
}

/// The kernels' block sum (`block_sum_tree`): each warp's butterfly, then one over the eight warp sums.
fn tree(parts: *[threads]f32) f32 {
    var sums: [32]f32 = @splat(0);
    for (0..threads / 32) |w| {
        var lane: [32]f32 = parts[w * 32 ..][0..32].*;
        sums[w] = butterfly(&lane);
    }
    return butterfly(&sums);
}

fn sumSquares(x: []const f32) f32 {
    var parts: [threads]f32 = undefined;
    for (&parts, 0..) |*p, t| {
        var s: f32 = 0;
        var i = t;
        while (i < x.len) : (i += threads) s = s + x[i] * x[i];
        p.* = s;
    }
    return tree(&parts);
}

fn inverse(x: []const f32, eps: f32) f32 {
    return 1.0 / @sqrt(sumSquares(x) / @as(f32, @floatFromInt(x.len)) + eps);
}

/// u[k] for one row: the normalized x0 (and x1) against row k of `a`, which is [rank][parts * d].
pub fn down(x0: []const f32, w0: []const f32, x1: ?[]const f32, w1: []const f32, a: []const f32, rank: usize, eps: f32, u: []f32) void {
    @setFloatMode(.strict);
    const d = x0.len;
    const xs = [2]?[]const f32{ x0, x1 };
    const ws = [2][]const f32{ w0, w1 };
    const parts: usize = if (x1 != null) 2 else 1;
    var inv: [2]f32 = undefined;
    for (0..parts) |q| inv[q] = inverse(xs[q].?, eps);
    for (0..rank) |k| {
        var partial: [threads]f32 = undefined;
        for (&partial, 0..) |*p, t| {
            var acc: f32 = 0;
            for (0..parts) |q| {
                var i = t;
                while (i < d) : (i += threads) acc = acc + xs[q].?[i] * inv[q] * ws[q][i] * a[k * parts * d + q * d + i];
            }
            p.* = acc;
        }
        u[k] = tree(&partial);
    }
}

fn lowRank(u: []const f32, b: []const f32, i: usize) f32 {
    var delta: f32 = 0;
    for (u, 0..) |v, k| delta = delta + v * b[i * u.len + k];
    return delta;
}

/// One row of the workspace entry; `b` is [d][rank]. Results are FP32, before the BF16 store.
pub fn entry(anchor: []const f32, s_prev: []const f32, ws: []const f32, u: []const f32, b: []const f32, gs: []const f32, gm: []const f32, eps: f32, match_eps: f32, out: []f32) void {
    @setFloatMode(.strict);
    const d = anchor.len;
    const inv = inverse(s_prev, eps);
    var s_parts: [threads]f32 = undefined;
    var t_parts: [threads]f32 = undefined;
    for (0..threads) |t| {
        var s: f32 = 0;
        var r: f32 = 0;
        var i = t;
        while (i < d) : (i += threads) {
            const ns = s_prev[i] * inv * ws[i];
            s = s + ns * ns;
            r = r + anchor[i] * anchor[i];
        }
        s_parts[t] = s;
        t_parts[t] = r;
    }
    const n: f32 = @floatFromInt(d);
    const scale = @sqrt(tree(&t_parts) / n + match_eps) / @sqrt(tree(&s_parts) / n + match_eps);
    for (0..d) |i| {
        const ns = s_prev[i] * inv * ws[i];
        out[i] = anchor[i] + gs[i] * (ns * scale - anchor[i]) + gm[i] * lowRank(u, b, i);
    }
}

/// One row of the cross-pass mixer, in place on `x` (FP32 values of its BF16 inputs): x + dk * x + g * delta.
pub fn mix(x: []f32, u: []const f32, b: []const f32, g: []const f32, dk: []const f32) void {
    @setFloatMode(.strict);
    for (x, 0..) |*v, i| v.* = bf(v.* + dk[i] * v.* + g[i] * lowRank(u, b, i));
}

/// One row of a LoRA's first matrix: t[k] = bf16(x @ a_t[:, k]); `a_t` is [in][rank].
pub fn loraDown(x: []const f32, a_t: []const f32, rank: usize, t: []f32) void {
    @setFloatMode(.strict);
    for (0..rank) |k| {
        var partial: [threads]f32 = undefined;
        for (&partial, 0..) |*p, th| {
            var acc: f32 = 0;
            var i = th;
            while (i < x.len) : (i += threads) acc = acc + x[i] * a_t[i * rank + k];
            p.* = acc;
        }
        t[k] = bf(tree(&partial));
    }
}

/// One row of a LoRA's second matrix added to `out[col0 ..][0..n]`: bf16(out + bf16(t @ b_t)); `b_t` is [rank][n].
pub fn loraUp(out: []f32, col0: usize, n: usize, t: []const f32, b_t: []const f32) void {
    @setFloatMode(.strict);
    for (0..n) |j| {
        var acc: f32 = 0;
        for (t, 0..) |v, k| acc = acc + v * b_t[k * n + j];
        out[col0 + j] = bf(out[col0 + j] + bf(acc));
    }
}

test "loop reference: a zero mixer leaves x and a zero LoRA leaves the output" {
    var x = [_]f32{ 1, 2, 3, 4 };
    const zero = [_]f32{ 0, 0, 0, 0 };
    const none: [8]f32 = @splat(0);
    mix(&x, &.{ 1, 1 }, &none, &zero, &zero);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4 }, &x);
    var out = [_]f32{ 1, 2, 3, 4 };
    const flat: [4]f32 = @splat(0);
    loraUp(&out, 1, 2, &.{ 1, 1 }, &flat);
    try std.testing.expectEqualSlices(f32, &.{ 1, 2, 3, 4 }, &out);
}
