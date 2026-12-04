//! Inkling 2 on the Intel GPU: logprob rows and decision scores from the card's bf16 logits rows (XPU-LOGROW).
const std = @import("std");
const lanes = @import("lanes");

pub const Row = lanes.logprob.Row;
pub const max_top = lanes.logprob.max_top;

/// The row of `raw` (the bf16 words of the tokens a row can draw) for the committed token `pick`, `count` best ids.
pub fn row(raw: []const u16, pick: u32, count: u8) Row {
    return lanes.logprob.bf16Row(raw, pick, count);
}

fn wide(w: u16) f64 {
    return @as(f32, @bitCast(@as(u32, w) << 16));
}

/// The labels' logits of the row, widened, and its f64 logsumexp when `mass` (else 0); a non-finite logit is refused.
pub fn labels(raw: []const u16, wanted: []const u32, logits: []f64, mass: bool) !f64 {
    if (wanted.len == 0 or wanted.len != logits.len) return error.UnexpectedTensor;
    for (wanted, logits) |t, *v| {
        if (t >= raw.len) return error.LabelOutsideVocabulary;
        v.* = wide(raw[t]);
        if (!std.math.isFinite(v.*)) return error.NonFiniteScore;
    }
    if (!mass) return 0;
    var top: f64 = -std.math.inf(f64);
    for (raw) |w| {
        const v = wide(w);
        if (!std.math.isFinite(v)) return error.NonFiniteScore;
        top = @max(top, v);
    }
    var sum: f64 = 0;
    for (raw) |w| sum += @exp(wide(w) - top);
    return top + @log(sum);
}

test "xpu logrow: a row is the f64 normalizer rounded once, the pick and the best ids with ties to the lower id" {
    var raw: [300]u16 = undefined;
    var prng = std.Random.DefaultPrng.init(7);
    for (&raw) |*w| w.* = @truncate(@as(u32, @bitCast(@as(f32, @floatCast(prng.random().floatNorm(f64) * 3)))) >> 16);
    raw[5] = raw[200]; // a tie between two ids
    raw[9] = raw[200];
    const got = row(&raw, 123, 20);
    // independent: sort by (logit desc, id asc)
    var ids: [300]u32 = undefined;
    for (&ids, 0..) |*x, i| x.* = @intCast(i);
    std.mem.sort(u32, &ids, &raw, struct {
        fn less(r: *const [300]u16, a: u32, b: u32) bool {
            const x = wide(r[a]);
            const y = wide(r[b]);
            return x > y or (x == y and a < b);
        }
    }.less);
    var top: f64 = -std.math.inf(f64);
    for (raw) |w| top = @max(top, wide(w));
    var sum: f64 = 0;
    for (raw) |w| sum += @exp(wide(w) - top);
    const lse: f32 = @floatCast(top + @log(sum));
    try std.testing.expectEqual(@as(u8, 20), got.count);
    for (0..20) |i| {
        try std.testing.expectEqual(ids[i], got.ids[i]);
        try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, @floatCast(wide(raw[ids[i]]))) - lse)), @as(u32, @bitCast(got.logprobs[i])));
    }
    try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, @floatCast(wide(raw[123]))) - lse)), @as(u32, @bitCast(got.logprob)));
    const few = row(&raw, 123, 3);
    try std.testing.expectEqual(@as(u8, 3), few.count);
    try std.testing.expectEqual(got.logprob, few.logprob);
}

test "xpu logrow: labels read the widened logits, the mass is a logsumexp, and non-finite values and bad labels are refused" {
    const raw = [_]u16{ 0x3f80, 0x4000, 0x3f80 }; // 1, 2, 1
    var out: [2]f64 = undefined;
    const lse = try labels(&raw, &.{ 1, 2 }, &out, true);
    try std.testing.expectEqualSlices(f64, &.{ 2, 1 }, &out);
    try std.testing.expectApproxEqRel(2.0 + @log(1.0 + 2.0 * @exp(@as(f64, -1.0))), lse, 1e-15);
    try std.testing.expectEqual(@as(f64, 0), try labels(&raw, &.{0}, out[0..1], false));
    try std.testing.expectError(error.LabelOutsideVocabulary, labels(&raw, &.{3}, out[0..1], false));
    try std.testing.expectError(error.UnexpectedTensor, labels(&raw, &.{ 0, 1 }, out[0..1], false));
    try std.testing.expectError(error.NonFiniteScore, labels(&.{ 0x3f80, 0x7f80 }, &.{0}, out[0..1], true));
    try std.testing.expectError(error.NonFiniteScore, labels(&.{ 0x3f80, 0x7f80 }, &.{1}, out[0..1], false));
}
