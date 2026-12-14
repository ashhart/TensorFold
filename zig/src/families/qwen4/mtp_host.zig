//! The MTP drafter's host arithmetic: embedding norm, expert routing and combine, greedy pick. Drafts only.
const std = @import("std");

pub fn float(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}
/// Round to nearest even, quieting NaN.
pub fn bf16(x: f32) u16 {
    const b: u32 = @bitCast(x);
    if (std.math.isNan(x)) return @truncate((b >> 16) | 0x40);
    return @truncate((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}
/// RMS norm of one row with prepared multipliers.
pub fn norm(x: []const u16, w: []const f32, eps: f32, out: []u16) void {
    var sum: f32 = 0;
    for (x) |v| sum += float(v) * float(v);
    const r = 1 / @sqrt(sum / @as(f32, @floatFromInt(x.len)) + eps);
    for (x, w, out) |v, m, *o| o.* = bf16(float(v) * r * m);
}
/// The `picks.len` most likely experts (lowest index on ties) and their softmax weights renormalized to one.
pub fn route(logits: []const u16, picks: []usize, weights: []f32) void {
    var top: f32 = -std.math.inf(f32);
    for (logits) |v| top = @max(top, float(v));
    for (0..picks.len) |k| {
        var best: ?usize = null;
        for (logits, 0..) |v, i| {
            for (picks[0..k]) |taken| {
                if (taken == i) break;
            } else if (best == null or float(v) > float(logits[best.?])) best = i;
        }
        picks[k] = best.?;
        weights[k] = @exp(float(logits[picks[k]]) - top);
    }
    var sum: f32 = 0;
    for (weights) |w| sum += w;
    for (weights) |*w| w.* /= sum;
}
/// y = sum of weights[i] * experts[i] + sigmoid(gate) * shared, rounded once per element.
pub fn combine(experts: []const []const u16, weights: []const f32, shared: []const u16, gate: u16, out: []u16) void {
    const g = 1 / (1 + @exp(-float(gate)));
    for (out, 0..) |*o, j| {
        var acc: f32 = g * float(shared[j]);
        for (experts, weights) |e, w| acc += w * float(e[j]);
        o.* = bf16(acc);
    }
}
/// The greedy pick: the largest logit, lowest index on ties.
pub fn argmax(logits: []const u16) u32 {
    var best: usize = 0;
    for (logits, 0..) |v, i| if (float(v) > float(logits[best])) {
        best = i;
    };
    return @intCast(best);
}

test "Qwen4 MTP host: routing takes the top experts in order, renormalized; combine and pick are exact on small values" {
    var logits: [8]u16 = undefined;
    for (&logits, [_]f32{ 0.5, 2, -1, 2, 1, 0, 3, -2 }) |*l, v| l.* = bf16(v);
    var picks: [3]usize = undefined;
    var weights: [3]f32 = undefined;
    route(&logits, &picks, &weights);
    try std.testing.expectEqualSlices(usize, &.{ 6, 1, 3 }, &picks);
    try std.testing.expectApproxEqAbs(@as(f32, 1), weights[0] + weights[1] + weights[2], 1e-6);
    try std.testing.expectEqual(weights[1], weights[2]);
    try std.testing.expect(weights[0] > weights[1]);
    const one = [_]u16{ bf16(1), bf16(2) };
    const two = [_]u16{ bf16(3), bf16(-4) };
    var out: [2]u16 = undefined;
    combine(&.{ &one, &two }, &.{ 0.5, 0.5 }, &.{ bf16(8), bf16(8) }, bf16(0), &out);
    try std.testing.expectEqual(@as(f32, 6), float(out[0]));
    try std.testing.expectEqual(@as(f32, 3), float(out[1]));
    try std.testing.expectEqual(@as(u32, 6), argmax(&logits));
    try std.testing.expectEqual(@as(u32, 1), argmax(&.{ bf16(1), bf16(4), bf16(4) }));
    var normed: [4]u16 = undefined;
    norm(&.{ bf16(2), bf16(-2), bf16(2), bf16(-2) }, &.{ 1, 1, 0.5, 2 }, 0, &normed);
    try std.testing.expectEqual(@as(f32, 1), float(normed[0]));
    try std.testing.expectEqual(@as(f32, 0.5), float(normed[2]));
    try std.testing.expectEqual(@as(f32, -2), float(normed[3]));
    try std.testing.expectEqual(@as(u16, 0x3f80), bf16(1));
    try std.testing.expectEqual(@as(u16, 0x3f80), bf16(@bitCast(@as(u32, 0x3f808000))));
    try std.testing.expectEqual(@as(u16, 0x3f82), bf16(@bitCast(@as(u32, 0x3f818000))));
}
