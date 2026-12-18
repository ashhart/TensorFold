//! Inkling 2 on the Intel GPU: logprob rows and decision scores from the card's capped f32 logits rows (XPU-LOGROW).
const std = @import("std");
const lanes = @import("lanes");

pub const Row = lanes.logprob.Row;
pub const max_top = lanes.logprob.max_top;

/// The capped logits row for `pick`: the shared f32 row, f64 normalizer, logprobs rounded once, lower id on ties.
pub const row = lanes.logprob.f32Row;

/// The labels' logits of the row and its f64 logsumexp when `mass` (else 0); a non-finite logit is refused.
pub fn labels(l: []const f32, wanted: []const u32, logits: []f64, mass: bool) !f64 {
    if (wanted.len == 0 or wanted.len != logits.len) return error.UnexpectedTensor;
    for (wanted, logits) |t, *v| {
        if (t >= l.len) return error.LabelOutsideVocabulary;
        v.* = l[t];
        if (!std.math.isFinite(v.*)) return error.NonFiniteScore;
    }
    if (!mass) return 0;
    var top: f64 = -std.math.inf(f64);
    for (l) |x| {
        if (!std.math.isFinite(x)) return error.NonFiniteScore;
        top = @max(top, x);
    }
    var sum: f64 = 0;
    for (l) |x| sum += @exp(@as(f64, x) - top);
    return top + @log(sum);
}

test "xpu logrow: two equal logits keep the lower id first where logprob + lse would not give the logit back" {
    var raw: [64]f32 = @splat(-40);
    raw[0] = 20;
    var top: f64 = -std.math.inf(f64);
    for (raw) |w| top = @max(top, w);
    var sum: f64 = 0;
    for (raw) |w| sum += @exp(@as(f64, w) - top);
    const lse: f64 = top + @log(sum);
    const lse32: f32 = @floatCast(lse);
    var x: f32 = -5;
    for (0..64) |_| { // the rounding a ranking on logprob + lse trips on
        if ((x - lse32) + lse32 < x) break;
        x = std.math.nextAfter(f32, x, 0);
    } else return error.TestNoRoundingTie;
    raw[5] = x;
    raw[9] = x;
    const got = row(&raw, 0, 3);
    try std.testing.expectEqual([3]u32{ 0, 5, 9 }, got.ids[0..3].*);
    const want: f32 = @floatCast(@as(f64, x) - lse);
    try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got.logprobs[1])));
}

test "xpu logrow: a row is the f64 normalizer rounded once, the pick and the best ids with ties to the lower id" {
    var raw: [300]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(7);
    for (&raw) |*w| w.* = @floatCast(prng.random().floatNorm(f64) * 3);
    raw[5] = raw[200]; // a tie between two ids
    raw[9] = raw[200];
    const got = row(&raw, 123, 20);
    // independent: sort by (logit desc, id asc)
    var ids: [300]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast(i);
    std.mem.sort(u32, &ids, &raw, struct {
        fn less(r: *const [300]f32, a: u32, b: u32) bool {
            const x = r[a];
            const y = r[b];
            return x > y or (x == y and a < b);
        }
    }.less);
    var top: f64 = -std.math.inf(f64);
    for (raw) |w| top = @max(top, w);
    var sum: f64 = 0;
    for (raw) |w| sum += @exp(@as(f64, w) - top);
    const lse: f64 = top + @log(sum);
    try std.testing.expectEqual(@as(u8, 20), got.count);
    for (0..20) |i| {
        try std.testing.expectEqual(ids[i], got.ids[i]);
        const want: f32 = @floatCast(@as(f64, raw[ids[i]]) - lse);
        try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got.logprobs[i])));
    }
    const want_pick: f32 = @floatCast(@as(f64, raw[123]) - lse);
    try std.testing.expectEqual(@as(u32, @bitCast(want_pick)), @as(u32, @bitCast(got.logprob)));
    // the rule is pinned: on this row, lse rounded to f32 first (the bf16 row's way) gives other bits for some value
    const lse32: f32 = @floatCast(lse);
    var apart: u32 = 0;
    for (0..20) |i| apart += @intFromBool(@as(u32, @bitCast(raw[ids[i]] - lse32)) != @as(u32, @bitCast(got.logprobs[i])));
    try std.testing.expect(apart > 0);
    const few = row(&raw, 123, 3);
    try std.testing.expectEqual(@as(u8, 3), few.count);
    try std.testing.expectEqual(got.logprob, few.logprob);
}

test "xpu logrow: labels read the row's logits, the mass is a logsumexp, and non-finite values and bad labels are refused" {
    const raw = [_]f32{ 1, 2, 1 };
    var out: [2]f64 = undefined;
    const lse = try labels(&raw, &.{ 1, 2 }, &out, true);
    try std.testing.expectEqualSlices(f64, &.{ 2, 1 }, &out);
    try std.testing.expectApproxEqRel(2.0 + @log(1.0 + 2.0 * @exp(@as(f64, -1.0))), lse, 1e-15);
    try std.testing.expectEqual(@as(f64, 0), try labels(&raw, &.{0}, out[0..1], false));
    try std.testing.expectError(error.LabelOutsideVocabulary, labels(&raw, &.{3}, out[0..1], false));
    try std.testing.expectError(error.UnexpectedTensor, labels(&raw, &.{ 0, 1 }, out[0..1], false));
    try std.testing.expectError(error.NonFiniteScore, labels(&.{ 1, std.math.inf(f32) }, &.{0}, out[0..1], true));
    try std.testing.expectError(error.NonFiniteScore, labels(&.{ 1, std.math.inf(f32) }, &.{1}, out[0..1], false));
}

/// What a refused decision is called to its client.
pub const Refusal = error{ BadLabels, BadPrompt };

pub fn problemOf(err: Refusal) []const u8 {
    return switch (err) {
        error.BadLabels => "a decision needs a label count for every branch, the labels within the vocabulary, and one logit slot each",
        error.BadPrompt => "a decision's trunk and branches must be non-empty tokens within the vocabulary and the context",
    };
}

/// A decision's checks before any work: a count a branch, no empty branch, ids and labels in range, sizes agreeing.
pub fn checkDecision(trunk: []const u32, branches: []const []const u32, counts: []const usize, ids_wanted: []const u32, logits: []const f64, context: usize, vocab: usize) Refusal!void {
    if (branches.len == 0 or counts.len != branches.len) return error.BadLabels;
    for (trunk) |id| if (id >= vocab) return error.BadPrompt;
    var total: usize = 0;
    for (branches, counts) |b, n| {
        if (b.len == 0 or trunk.len + b.len > context) return error.BadPrompt;
        for (b) |id| if (id >= vocab) return error.BadPrompt;
        if (n == 0) return error.BadLabels;
        total += n;
    }
    if (total != ids_wanted.len or logits.len != ids_wanted.len) return error.BadLabels;
    for (ids_wanted) |id| if (id >= vocab) return error.BadLabels;
}

test "xpu logrow: a decision is checked before any work" {
    var out: [3]f64 = undefined;
    const b0 = [_]u32{ 4, 5 };
    const b1 = [_]u32{6};
    try checkDecision(&.{1}, &.{ &b0, &b1 }, &.{ 2, 1 }, &.{ 7, 8, 9 }, &out, 8, 10);
    try std.testing.expectError(error.BadLabels, checkDecision(&.{1}, &.{}, &.{}, &.{}, out[0..0], 8, 10));
    try std.testing.expectError(error.BadLabels, checkDecision(&.{1}, &.{ &b0, &b1 }, &.{2}, &.{ 7, 8, 9 }, &out, 8, 10));
    try std.testing.expectError(error.BadLabels, checkDecision(&.{1}, &.{ &b0, &b1 }, &.{ 2, 0 }, &.{ 7, 8 }, out[0..2], 8, 10));
    try std.testing.expectError(error.BadLabels, checkDecision(&.{1}, &.{ &b0, &b1 }, &.{ 2, 1 }, &.{ 7, 8, 10 }, &out, 8, 10));
    try std.testing.expectError(error.BadLabels, checkDecision(&.{1}, &.{ &b0, &b1 }, &.{ 2, 1 }, &.{ 7, 8 }, out[0..2], 8, 10));
    try std.testing.expectError(error.BadPrompt, checkDecision(&.{10}, &.{&b0}, &.{1}, &.{7}, out[0..1], 8, 10));
    try std.testing.expectError(error.BadPrompt, checkDecision(&.{1}, &.{&.{}}, &.{1}, &.{7}, out[0..1], 8, 10));
    try std.testing.expectError(error.BadPrompt, checkDecision(&.{ 1, 2, 3 }, &.{&b0}, &.{1}, &.{7}, out[0..1], 4, 10));
}
