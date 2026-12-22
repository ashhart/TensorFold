//! NaN-safety gate: production clamps pass NaN through, and the moe/route
//! top-k selectors resolve a candidate-free row to the padded sentinel NE.
const std = @import("std");
const t = std.testing;
extern fn tf_clamp_hi_host(f32, f32) f32;
extern fn tf_clamp_lo_hi_host(f32, f32, f32) f32;
extern fn old_clamp_hi(f32, f32) f32;
extern fn old_clamp_lo_hi(f32, f32, f32) f32;
extern fn moe_pick_host([*]const f32, c_int, c_int, [*]i32, [*]f32) c_int;

test "clamps: NaN passes through where fminf dropped it" {
    const nan = std.math.nan(f32);
    try t.expect(std.math.isNan(tf_clamp_hi_host(nan, 10.0)));
    try t.expect(std.math.isNan(tf_clamp_lo_hi_host(nan, -10.0, 10.0)));
    // The old forms silently returned the limit.
    try t.expectEqual(@as(f32, 10.0), old_clamp_hi(nan, 10.0));
    try t.expectEqual(@as(f32, 10.0), old_clamp_lo_hi(nan, -10.0, 10.0));
}

test "clamps: finite inputs identical to fminf/fmaxf forms" {
    const cases = [_]f32{ -1e30, -10.5, -10.0, -0.0, 0.0, 3.25, 10.0, 10.5, 1e30, std.math.inf(f32), -std.math.inf(f32) };
    for (cases) |v| {
        try t.expectEqual(old_clamp_hi(v, 10.0), tf_clamp_hi_host(v, 10.0));
        try t.expectEqual(old_clamp_lo_hi(v, -10.0, 10.0), tf_clamp_lo_hi_host(v, -10.0, 10.0));
    }
}

test "moe top-k: all-NaN row publishes the NE sentinel, not 0x7fffffff" {
    const nan = std.math.nan(f32);
    var row: [64]f32 = @splat(nan);
    var picks: [8]i32 = undefined;
    var values: [8]f32 = undefined;
    _ = moe_pick_host(&row, 64, 8, &picks, &values);
    for (picks) |p| try t.expectEqual(@as(i32, 64), p);
    for (values) |w| try t.expect(std.math.isNan(w));
}

test "moe top-k: one finite logit in a NaN row wins; exhausted picks repeat the lowest -inf index" {
    const nan = std.math.nan(f32);
    var row: [64]f32 = @splat(nan);
    row[17] = -5.0;
    row[40] = 2.0;
    var picks: [8]i32 = undefined;
    var values: [8]f32 = undefined;
    _ = moe_pick_host(&row, 64, 4, &picks, &values);
    try t.expectEqual(@as(i32, 40), picks[0]);
    try t.expectEqual(@as(i32, 17), picks[1]);
    // Consumed picks sit at -inf and tie below the sentinel: the padded block rule's
    // existing semantics, so the lowest consumed index repeats (never out of range).
    try t.expectEqual(@as(i32, 17), picks[2]);
    try t.expectEqual(@as(i32, 17), picks[3]);
}

test "moe top-k: finite controls keep exact ordering, lower id on ties" {
    var row = [_]f32{ 1.0, 3.0, 3.0, -std.math.inf(f32) };
    var picks: [4]i32 = undefined;
    var values: [4]f32 = undefined;
    _ = moe_pick_host(&row, 4, 4, &picks, &values);
    try t.expectEqualSlices(i32, &.{ 1, 2, 0, 0 }, &picks);
}
