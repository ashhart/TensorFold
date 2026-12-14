//! Component references for the Maxwell RFC; callers supply selection policy, tensor names and composition order.
const std = @import("std");
const core = @import("core");

pub fn attention(q: []const f64, k: []const f64, v: []const f64, keys: []const usize, position: usize, scale: f64, out: []f64, tolerance: []f64) !void {
    if (q.len == 0 or out.len != q.len or tolerance.len != q.len or k.len != v.len or k.len % q.len != 0 or
        keys.len == 0 or !std.math.isFinite(scale) or scale <= 0) return error.BadMaxwellAttention;
    for (keys, 0..) |key, i| {
        if (key > position or key >= k.len / q.len or (i != 0 and key <= keys[i - 1])) return error.BadMaxwellAttention;
    }
    core.attention_ref.head(q, k, v, keys, q.len, scale, out, tolerance);
}

pub fn route(logits: []const f64, bias: []const f64, scale: f64, ids: []usize, weights: []f64) !void {
    if (logits.len == 0 or logits.len > 4096 or bias.len != logits.len or ids.len == 0 or
        ids.len > logits.len or weights.len != ids.len or !std.math.isFinite(scale) or scale <= 0)
        return error.BadMaxwellRoute;
    var scores: [4096]f64 = undefined;
    var mass: [4096]f64 = undefined;
    for (logits, bias, 0..) |logit, correction, i| {
        if (!std.math.isFinite(logit) or !std.math.isFinite(correction)) return error.BadMaxwellRoute;
        const y = 1 / (1 + @exp(-@abs(logit)));
        mass[i] = if (logit >= 0) y else @exp(logit) * y;
        scores[i] = mass[i] + correction;
        if (!std.math.isFinite(scores[i])) return error.BadMaxwellRoute;
    }
    core.route_ref.topk(scores[0..logits.len], ids, weights);
    var total: f64 = 0;
    for (ids) |id| total += mass[id];
    if (total == 0) return error.EmptyMaxwellRoute;
    for (ids, weights) |id, *weight| weight.* = mass[id] / total * scale;
}

pub fn merge(residual: []const f64, branch: []const f64, post: []const f64, mix: []const f64, out: []f64) !void {
    const streams = post.len;
    const wide = std.math.mul(usize, streams, branch.len) catch return error.BadMaxwellMhc;
    const coefficients = std.math.mul(usize, streams, streams) catch return error.BadMaxwellMhc;
    if (streams < 2 or streams > 8 or branch.len == 0 or residual.len != wide or out.len != wide or
        mix.len != coefficients or overlaps(branch, out)) return error.BadMaxwellMhc;
    // The coefficients are copied first, so post or mix may share storage with out; residual may be out itself.
    var gain: [8]f64 = undefined;
    var weight: [64]f64 = undefined;
    @memcpy(gain[0..streams], post);
    @memcpy(weight[0..coefficients], mix);
    for (branch, 0..) |value, h| {
        var input: [8]f64 = undefined;
        for (0..streams) |i| input[i] = residual[i * branch.len + h];
        for (0..streams) |o| {
            var sum: f64 = 0;
            for (0..streams) |i| sum += weight[i * streams + o] * input[i];
            out[o * branch.len + h] = sum + gain[o] * value;
        }
    }
}

fn overlaps(a: []const f64, b: []const f64) bool {
    const a0 = @intFromPtr(a.ptr);
    const b0 = @intFromPtr(b.ptr);
    return a0 < b0 + b.len * @sizeOf(f64) and b0 < a0 + a.len * @sizeOf(f64);
}

test "sigmoid-bias routing ranks corrected scores and combines uncorrected weights" {
    var ids: [2]usize = undefined;
    var weights: [2]f64 = undefined;
    try route(&.{ 0, 2, -2 }, &.{ 1, 0, 2 }, 2, &ids, &weights);
    try std.testing.expectEqualSlices(usize, &.{ 2, 0 }, &ids);
    const sigmoid = 1 / (1 + @exp(@as(f64, 2)));
    try std.testing.expectApproxEqAbs(2 * sigmoid / (sigmoid + 0.5), weights[0], 1e-15);
    try std.testing.expectApproxEqAbs(@as(f64, 2), weights[0] + weights[1], 1e-15);
    try route(&.{ 0, 0, 0 }, &.{ 0, 0, 0 }, 1, &ids, &weights);
    try std.testing.expectEqualSlices(usize, &.{ 0, 1 }, &ids);
}

test "selected attention excludes future keys and mHC preserves coefficient orientation" {
    var out: [2]f64 = undefined;
    var tolerance: [2]f64 = undefined;
    try attention(&.{ 0, 0 }, &.{ 1, 0, 0, 1, 1, 1 }, &.{ 2, 4, 6, 8, 99, 99 }, &.{ 0, 1 }, 1, 1, &out, &tolerance);
    try std.testing.expectEqualSlices(f64, &.{ 4, 6 }, &out);
    try std.testing.expectError(error.BadMaxwellAttention, attention(&.{ 0, 0 }, &.{ 1, 0, 0, 1 }, &.{ 2, 4, 6, 8 }, &.{1}, 0, 1, &out, &tolerance));
    var merged: [4]f64 = undefined;
    try merge(&.{ 1, 2, 10, 20 }, &.{ 3, 4 }, &.{ 2, 1 }, &.{ 1, 0, 0.5, 0.5 }, &merged);
    try std.testing.expectEqualSlices(f64, &.{ 12, 20, 8, 14 }, &merged);
    var inplace = [_]f64{ 1, 2, 10, 20 };
    try merge(&inplace, &.{ 3, 4 }, &.{ 2, 1 }, &.{ 1, 0, 0.5, 0.5 }, &inplace);
    try std.testing.expectEqualSlices(f64, &merged, &inplace);
}

test "mHC merge reads its post and mix coefficients before it writes an output that shares their storage" {
    const want = [_]f64{ 12, 20, 8, 14 };
    var shared = [_]f64{ 2, 1, 0, 0 };
    try merge(&.{ 1, 2, 10, 20 }, &.{ 3, 4 }, shared[0..2], &.{ 1, 0, 0.5, 0.5 }, &shared);
    try std.testing.expectEqualSlices(f64, &want, &shared);
    shared = .{ 1, 0, 0.5, 0.5 };
    try merge(&.{ 1, 2, 10, 20 }, &.{ 3, 4 }, &.{ 2, 1 }, &shared, &shared);
    try std.testing.expectEqualSlices(f64, &want, &shared);
    shared = .{ 3, 4, 0, 0 };
    try std.testing.expectError(error.BadMaxwellMhc, merge(&.{ 1, 2, 10, 20 }, shared[0..2], &.{ 2, 1 }, &.{ 1, 0, 0.5, 0.5 }, &shared));
    try std.testing.expectEqualSlices(f64, &.{ 3, 4, 0, 0 }, &shared);
}
