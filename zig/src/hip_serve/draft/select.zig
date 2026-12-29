//! A hold's chain from the frame's downloads: lanes' shared walker (core/lanes/draft_tree.zig) on the rows apart.
const std = @import("std");
const lanes = @import("lanes");
const walker = lanes.draft_tree;
const gpu_rule = lanes.gpu_rule;
const config = @import("config.zig");

pub const Candidates = walker.Candidates;
pub const chain = walker.chain;
pub const grow = walker.grow;
pub const Landing = walker.Landing;
pub const nodes = walker.nodes;

comptime {
    // a row's candidates fit the walker's arrays
    std.debug.assert(config.max_top <= walker.lp_top);
}

fn bf32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

fn drawn(c: Candidates, r: usize, token: u32, logit: f64) f64 {
    const s = c.sampling orelse return logit;
    const u = @min(gpu_rule.uniform24(s.seed, @intCast(c.position + r), token), @as(f32, @bitCast(@as(u32, 0x3F7FFFFF))));
    return logit / @max(s.temperature, 1e-6) + walker.noise_weight * -@log(-@log(@as(f64, u)));
}

/// Like `chain`, also returning each picked draft's softmax share of its row's top-k candidate scores.
pub fn chainProbs(c: Candidates, pending: u32, out: []u32, probs: []f64) !void {
    if (probs.len < out.len) return error.ProposalNonfinite;
    if (c.topk == 0 or c.topk > walker.lp_top) return error.ProposalNonfinite;
    const apart = c.apart orelse return error.ProposalNonfinite;
    var pred = pending;
    for (out, probs[0..out.len], 0..) |*o, *p, r| {
        const row1 = r + 1;
        const need_k = try std.math.mul(usize, row1, c.topk);
        if (need_k > apart.ids.len or need_k > apart.logits.len) return error.ProposalNonfinite;
        if (try std.math.mul(usize, row1, c.rank) > apart.projected.len) return error.ProposalNonfinite;
        if (c.rank > 0 and @as(usize, pred) >= c.predecessor.len / c.rank) return error.ProposalNonfinite;
        const succ_vocab = if (c.rank > 0) c.successor.len / c.rank else 0;
        const hp = apart.projected[r * c.rank ..][0..c.rank];
        const pred_row = if (c.rank > 0) c.predecessor[@as(usize, pred) * c.rank ..][0..c.rank] else &[_]u16{};
        var scores: [walker.lp_top]f32 = undefined;
        var best: f32 = -std.math.inf(f32);
        var pick: usize = 0;
        var found = false;
        for (0..c.topk) |j| {
            const id = apart.ids[r * c.topk + j];
            const unary: f64 = apart.logits[r * c.topk + j];
            if (std.math.isNan(unary) or unary == std.math.inf(f64)) return error.ProposalNonfinite;
            var edge: f32 = 0;
            if (c.rank > 0) {
                if (@as(usize, id) >= succ_vocab) return error.ProposalNonfinite;
                const succ_row = c.successor[@as(usize, id) * c.rank ..][0..c.rank];
                for (0..c.rank) |k| edge += bf32(pred_row[k]) * hp[k] * bf32(succ_row[k]);
                if (!std.math.isFinite(edge)) return error.ProposalNonfinite;
            }
            const sc: f32 = @floatCast(drawn(c, r, id, @as(f32, @floatCast(unary)) + edge));
            if (std.math.isNan(sc) or sc == std.math.inf(f32)) return error.ProposalNonfinite;
            scores[j] = sc;
            if (sc > best) {
                best = sc;
                pick = j;
                found = true;
            }
        }
        if (!found) return error.ProposalNonfinite;
        var sum: f64 = 0;
        for (scores[0..c.topk]) |sc| sum += @exp(@as(f64, sc - best));
        p.* = if (std.math.isFinite(sum) and sum > 0) 1.0 / sum else 0;
        o.* = apart.ids[r * c.topk + pick];
        pred = o.*;
    }
}

fn testBf16(x: f32) u16 {
    return @intCast(@as(u32, @bitCast(x)) >> 16);
}

test "a chain takes each row's best logit when the selector is silent, ties to the earlier candidate" {
    const ids = [_]u32{ 3, 1, 2, 0, 1, 2 };
    const logits = [_]f32{ 1, 5, 5, 2, 0, -1 };
    const zero: [4 * 2]u16 = @splat(0);
    const c: Candidates = .{
        .apart = .{ .ids = &ids, .logits = &logits, .projected = &.{ 0, 0, 0, 0 } },
        .topk = 3,
        .rank = 2,
        .predecessor = &zero,
        .successor = &zero,
    };
    var out: [2]u32 = undefined;
    try chain(c, 0, &out);
    try std.testing.expectEqualSlices(u32, &.{ 1, 0 }, &out);
}

test "the selector's edge after the previous draft can overturn a row's unary order" {
    // vocab 4, rank 1: predecessor 3 pulls candidate 2 up by 1 * 2 * 4 = 8 over candidate 1's lead of 1
    const pred = [_]u16{ testBf16(0), testBf16(0), testBf16(0), testBf16(1) };
    const succ = [_]u16{ testBf16(0), testBf16(0), testBf16(4), testBf16(0) };
    const ids = [_]u32{ 1, 2 };
    const logits = [_]f32{ 3, 2 };
    const c: Candidates = .{
        .apart = .{ .ids = &ids, .logits = &logits, .projected = &.{2} },
        .topk = 2,
        .rank = 1,
        .predecessor = &pred,
        .successor = &succ,
    };
    var out: [1]u32 = undefined;
    try chain(c, 3, &out);
    try std.testing.expectEqual(@as(u32, 2), out[0]);
    try chain(c, 0, &out);
    try std.testing.expectEqual(@as(u32, 1), out[0]);
}

test "temperature 0 keeps the logits' order over the noise; a sampled rule is a fixed draw of its seed" {
    const ids = [_]u32{ 7, 8, 9 };
    const logits = [_]f32{ 0.3, 0.2, 0.1 };
    const zero: [10]u16 = @splat(0);
    var c: Candidates = .{
        .apart = .{ .ids = &ids, .logits = &logits, .projected = &.{0} },
        .topk = 3,
        .rank = 1,
        .predecessor = &zero,
        .successor = &zero,
        .sampling = .{ .seed = 5, .temperature = 0 },
    };
    var out: [1]u32 = undefined;
    try chain(c, 0, &out);
    try std.testing.expectEqual(@as(u32, 7), out[0]);
    c.sampling = .{ .seed = 5, .temperature = 1.0 };
    c.position = 40;
    try chain(c, 0, &out);
    const first = out[0];
    try chain(c, 0, &out);
    try std.testing.expectEqual(first, out[0]);
    var seen = false;
    for (0..64) |p| {
        c.position = p;
        try chain(c, 0, &out);
        seen = seen or out[0] != 7;
    }
    try std.testing.expect(seen);
}

/// A fixed fill: an LCG's next value in [-scale, scale) at 16 bits, most of them between bf16 steps.
fn testFill(s: *u32, scale: f32) f32 {
    s.* = s.* *% 1664525 +% 1013904223;
    return @as(f32, @floatFromInt(@as(i32, @intCast(s.* >> 16)) - 32768)) / 32768 * scale;
}

test "fixed rows pick a fixed chain, greedy and sampled" {
    const rows = 7;
    const topk = 20;
    const rank = 8;
    const vocab = 64;
    var s: u32 = 1;
    var ids: [rows * topk]u32 = undefined;
    var logits: [rows * topk]f32 = undefined;
    var projected: [rows * rank]f32 = undefined;
    var pred: [vocab * rank]u16 = undefined;
    var succ: [vocab * rank]u16 = undefined;
    for (&ids, &logits) |*id, *l| {
        id.* = @intFromFloat(@abs(testFill(&s, vocab)));
        l.* = testFill(&s, 2);
    }
    for (&projected) |*p| p.* = testFill(&s, 1);
    for (&pred, &succ) |*p, *q| {
        p.* = testBf16(testFill(&s, 0.5));
        q.* = testBf16(testFill(&s, 0.5));
    }
    var c: Candidates = .{
        .apart = .{ .ids = &ids, .logits = &logits, .projected = &projected },
        .topk = topk,
        .rank = rank,
        .predecessor = &pred,
        .successor = &succ,
    };
    var out: [rows]u32 = undefined;
    var out_p: [rows]u32 = undefined;
    var probs: [rows]f64 = undefined;
    try chain(c, 5, &out);
    try chainProbs(c, 5, &out_p, &probs);
    try std.testing.expectEqualSlices(u32, &.{ 4, 58, 9, 58, 24, 46, 15 }, &out);
    try std.testing.expectEqualSlices(u32, &out, &out_p);
    for (probs) |p| try std.testing.expect(p > 0 and p <= 1);
    c.sampling = .{ .seed = 11, .temperature = 0.7 };
    c.position = 100;
    try chain(c, 5, &out);
    try chainProbs(c, 5, &out_p, &probs);
    try std.testing.expectEqualSlices(u32, &.{ 4, 37, 52, 58, 46, 54, 61 }, &out);
    try std.testing.expectEqualSlices(u32, &out, &out_p);
    for (probs) |p| try std.testing.expect(p > 0 and p <= 1);
}

test "a selector projection between bf16 steps keeps its f32 value (an f16 target's)" {
    // vocab 2, rank 1: hp 1 + 2^-10 lifts candidate 0 over candidate 1's unary 1 + 2^-11; hp at bf16 (1.0) would not
    const pred = [_]u16{ testBf16(1), testBf16(1) };
    const succ = [_]u16{ testBf16(1), testBf16(0) };
    const ids = [_]u32{ 0, 1 };
    const logits = [_]f32{ 0, 1 + 0x1p-11 };
    const c: Candidates = .{
        .apart = .{ .ids = &ids, .logits = &logits, .projected = &.{1 + 0x1p-10} },
        .topk = 2,
        .rank = 1,
        .predecessor = &pred,
        .successor = &succ,
    };
    var out: [1]u32 = undefined;
    try chain(c, 0, &out);
    try std.testing.expectEqual(@as(u32, 0), out[0]);
}

test "serial fp32 cancellation and tie witnesses pick candidate 0 for rank 8 and rank 256" {
    inline for ([_]usize{ 8, 256 }) |rank| {
        const big: f32 = 16777216.0; // 2^24: exact in bf16; (2^24 + 1) - 2^24 == 0 in serial fp32
        var pred: [3 * rank]u16 = @splat(testBf16(1.0));
        var succ: [3 * rank]u16 = @splat(0);
        succ[1 * rank + 0] = testBf16(big);
        succ[1 * rank + 1] = testBf16(1.0);
        succ[1 * rank + 2] = testBf16(-big);
        var hp: [rank]f32 = @splat(1.0);
        const ids = [_]u32{ 0, 1, 2 };
        const logits = [_]f32{ 0.5, 0.0, 0.5 }; // candidate 2 ties candidate 0 at 0.5
        const c: Candidates = .{
            .apart = .{ .ids = &ids, .logits = &logits, .projected = &hp },
            .topk = 3,
            .rank = rank,
            .predecessor = &pred,
            .successor = &succ,
        };
        var out: [1]u32 = undefined;
        var probs: [1]f64 = undefined;
        try chainProbs(c, 0, &out, &probs);
        try std.testing.expectEqual(@as(u32, 0), out[0]);
        const want_p = 1.0 / (2.0 + @exp(@as(f64, -0.5)));
        try std.testing.expectApproxEqAbs(want_p, probs[0], 1e-12);
    }
}
