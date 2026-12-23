//! HIP router picks stay inside the experts for NaN logits, on the production selector without a GPU.
const std = @import("std");
const t = std.testing;
extern fn tf_moe_select_host([*]const f32, [*]i32, [*]f32, ?[*]i32, ?[*]i32, c_int, c_int, c_int, c_int) void;
const top_k = 8;
const slots = top_k + 1;
const nan = std.math.nan(f32);
const inf = std.math.inf(f32);

test "HIP MoE select: an all-NaN router row picks experts in range with NaN weights, in the one-row plan too" {
    for ([_]usize{ 64, 128, 1024 }) |experts| for ([_]f32{ nan, -nan }) |value| {
        const logits: [1025]f32 = @splat(value);
        var pick: [slots]i32 = undefined;
        var wts: [slots]f32 = undefined;
        var items: [3 * 16]i32 = undefined;
        var members: [slots]i32 = undefined;
        tf_moe_select_host(&logits, &pick, &wts, &items, &members, 16, 1, @intCast(experts), top_k);
        for (0..top_k) |k| {
            try t.expect(pick[k] >= 0 and pick[k] < experts);
            try t.expect(std.math.isNan(wts[k]));
        }
        try t.expectEqual(@as(i32, @intCast(experts)), pick[top_k]);
        for (0..slots) |k| try t.expectEqual(pick[k], items[3 * k]);
    };
}

test "HIP MoE select: a row's NaN logits rank as -inf; ties, infinities and signed zeros keep the highest, lowest-id rule" {
    const experts = 128;
    var logits: [2 * (experts + 1)]f32 = undefined;
    var rng: std.Random.DefaultPrng = .init(11377);
    for (&logits) |*v| v.* = @floatFromInt(rng.random().intRangeAtMost(i8, -6, 6));
    for ([_]usize{ 3, 40, 77 }, [_]f32{ -inf, -0.0, 0.0 }) |i, v| logits[i] = v;
    @memcpy(logits[experts + 1 ..], logits[0 .. experts + 1]);
    for ([_]usize{ 0, 31, 32, 100 }) |i| {
        logits[i] = -inf;
        logits[experts + 1 + i] = nan;
    }
    var pick: [2 * slots]i32 = undefined;
    var wts: [2 * slots]f32 = undefined;
    tf_moe_select_host(&logits, &pick, &wts, null, null, 0, 2, experts, top_k);
    var taken: [experts]bool = @splat(false);
    for (pick[0..top_k]) |got| {
        var best: ?usize = null;
        for (logits[0..experts], 0..) |v, i| {
            if (!taken[i] and (best == null or v > logits[best.?])) best = i;
        }
        taken[best.?] = true;
        try t.expectEqual(@as(i32, @intCast(best.?)), got);
    }
    try t.expectEqualSlices(i32, pick[0..slots], pick[slots..]);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(wts[0..slots]), std.mem.sliceAsBytes(wts[slots..]));
}
