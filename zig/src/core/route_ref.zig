//! Softmax top-k routing in float64, the reference every backend's routing kernels are checked against.
const std = @import("std");

/// x . w for one router row.
pub fn dot(x: []const f64, w: []const f64) f64 {
    var t: f64 = 0;
    for (x, w) |a, b| t += a * b;
    return t;
}

/// An fp32 dot's tolerance: every product exact, at most one rounding a term of 2^-24 of the running |sum|.
pub fn dotTolerance(x: []const f64, w: []const f64) f64 {
    var t: f64 = 0;
    for (x, w) |a, b| t += @abs(a * b);
    return t * @as(f64, @floatFromInt(x.len)) * std.math.pow(f64, 2, -24) + 1e-30;
}

/// The `ids.len` largest logits (the lower id among equal ones), largest first, and weights e^(l_k - l_0) / their sum.
pub fn topk(logits: []const f64, ids: []usize, weights: []f64) void {
    for (ids, 0..) |*id, k| {
        var best: ?usize = null;
        for (logits, 0..) |v, i| {
            if (std.mem.indexOfScalar(usize, ids[0..k], i) != null) continue;
            if (best == null or v > logits[best.?]) best = i;
        }
        id.* = best.?;
    }
    var total: f64 = 0;
    for (ids) |id| total += @exp(logits[id] - logits[ids[0]]);
    for (ids, weights) |id, *w| w.* = @exp(logits[id] - logits[ids[0]]) / total;
}

fn select(logits: []const f64, sel: []usize) void {
    for (sel, 0..) |*id, k| {
        var best: ?usize = null;
        for (logits, 0..) |v, i| {
            if (std.mem.indexOfScalar(usize, sel[0..k], i) != null) continue;
            if (best == null or v > logits[best.?]) best = i;
        }
        id.* = best.?;
    }
}

/// Eq. 4 of "Watch Your Norms" (EMNLP 2026): `ids.len` <= `train` picks normed over `train` (renorm(top_r) * alpha).
pub fn topkScaled(logits: []const f64, train: usize, ids: []usize, weights: []f64) void {
    std.debug.assert(ids.len == weights.len and 0 < ids.len and ids.len <= train and train <= @min(logits.len, 4096));
    var sel: [4096]usize = undefined;
    select(logits, sel[0..train]);
    var total: f64 = 0;
    for (sel[0..train]) |id| total += @exp(logits[id] - logits[sel[0]]);
    @memcpy(ids, sel[0..ids.len]);
    for (ids, weights) |id, *w| w.* = @exp(logits[id] - logits[ids[0]]) / total;
}

/// The paper's alpha: the served picks' share of the `train`-pick softmax mass (1 when served == train).
pub fn alpha(logits: []const f64, train: usize, served: usize) f64 {
    std.debug.assert(0 < served and served <= train and train <= @min(logits.len, 4096));
    var sel: [4096]usize = undefined;
    select(logits, sel[0..train]);
    var kept: f64 = 0;
    var total: f64 = 0;
    for (sel[0..train], 0..) |id, k| {
        const e = @exp(logits[id] - logits[sel[0]]);
        if (k < served) kept += e;
        total += e;
    }
    return kept / total;
}

test "the top picks are the largest, ties to the lower id, weights summing to one" {
    const l = [_]f64{ 1, 3, 3, -1, 2 };
    var ids: [3]usize = undefined;
    var w: [3]f64 = undefined;
    topk(&l, &ids, &w);
    try std.testing.expectEqualSlices(usize, &.{ 1, 2, 4 }, &ids);
    try std.testing.expectApproxEqAbs(@as(f64, 1), w[0] + w[1] + w[2], 1e-12);
    try std.testing.expectEqual(w[0], w[1]);
    try std.testing.expect(dotTolerance(&.{ 1, 2 }, &.{ 3, -4 }) > 0);
}

test "served == train is bit-identical to topk, and served < train keeps the train-normed share" {
    const l = [_]f64{ 1, 3, 3, -1, 2, 0.5, -2 };
    var ids_all: [5]usize = undefined;
    var w_all: [5]f64 = undefined;
    topkScaled(&l, 5, &ids_all, &w_all);
    var ids_ref: [5]usize = undefined;
    var w_ref: [5]f64 = undefined;
    topk(&l, &ids_ref, &w_ref);
    try std.testing.expectEqualSlices(usize, &ids_ref, &ids_all);
    try std.testing.expectEqualSlices(f64, &w_ref, &w_all);
    try std.testing.expectEqual(@as(f64, 1), alpha(&l, 5, 5));

    var ids_r: [3]usize = undefined;
    var w_r: [3]f64 = undefined;
    topkScaled(&l, 5, &ids_r, &w_r);
    try std.testing.expectEqualSlices(usize, ids_all[0..3], &ids_r);
    // renorm(top_r(p)) * alpha equals the train-normed weights the selection already emitted
    const a = alpha(&l, 5, 3);
    try std.testing.expect(a > 0 and a < 1);
    var kept: f64 = 0;
    for (w_r) |v| kept += v;
    try std.testing.expectApproxEqAbs(a, kept, 1e-15);
    for (w_r, ids_r) |v, id| {
        const mass_r = w_all[0] + w_all[1] + w_all[2];
        try std.testing.expectApproxEqAbs(v, (v / mass_r) * a, 1e-15);
        try std.testing.expect(id < l.len);
    }
}
