//! Host draws under grammar masks, preserving the target's raw logits for caches and logprobs.
const std = @import("std");
const lanes = @import("dsv41").lanes;
const Target = @import("target.zig").Target;
const pick = @import("pick.zig");

/// The stride of a segment's grammar masks, or zero for no mask.
pub fn maskWords(vocab: usize, rows: usize, masks: []const u32) !usize {
    if (masks.len == 0) return 0;
    const words = vocab / 32 + @intFromBool(vocab % 32 != 0);
    if (rows == 0 or words == 0 or masks.len % words != 0 or masks.len / words != rows) return error.InvalidGrammarMasks;
    return words;
}

/// Mask only the draw, not the raw logits (also used by logprobs and the prompt cache).
pub fn choose(t: *const Target, row: []const f32, bits: []const u32, draw: u64, smp: ?lanes.Sampling) !u32 {
    if (bits.len == 0) return pick.choose(t, row, draw, smp);
    _ = try maskWords(row.len, 1, bits);
    const sampled = smp != null and smp.?.temperature > 0;
    const vals = t.pick_vals[0..row.len];
    var best: ?usize = null;
    for (row, 0..) |x, i| {
        const allowed = lanes.grammar.allows(bits, i);
        if (sampled) vals[i] = if (allowed) x else -std.math.inf(f64);
        if (allowed and x > -std.math.inf(f32) and (best == null or x > row[best.?])) best = i;
    }
    const greedy = best orelse return error.NoAllowedToken;
    if (!sampled) return @intCast(greedy);
    const id: u32 = @intCast(try lanes.sampling.choose(t.a, vals, t.pick_ids[0..row.len], draw, smp.?));
    if (!lanes.grammar.allows(bits, id)) return error.NoAllowedToken;
    return id;
}

test "Metal grammar picks: greedy ties, mask width, padding bits and no mask" {
    var row: [33]f32 = @splat(0);
    row[0] = 100;
    row[30] = 5;
    row[32] = 5;
    const raw = row;
    var vals: [row.len]f64 = undefined;
    var ids: [row.len]u64 = undefined;
    for (&ids, 0..) |*id, i| id.* = i;
    var t: Target = undefined;
    t.a = std.testing.allocator;
    t.pick_vals = &vals;
    t.pick_ids = &ids;
    try std.testing.expectEqual(@as(u32, 30), try choose(&t, &row, &.{ 1 << 30, 1 }, 0, null));
    try std.testing.expectEqual(@as(u32, 32), try choose(&t, &row, &.{ 0, 0xffffffff }, 0, null));
    try std.testing.expectError(error.NoAllowedToken, choose(&t, &row, &.{ 0, 0 }, 0, null));
    try std.testing.expectError(error.NoAllowedToken, choose(&t, &row, &.{ 0, 2 }, 0, .{ .seed = 8 }));
    try std.testing.expectError(error.InvalidGrammarMasks, choose(&t, &row, &.{1}, 0, null));
    try std.testing.expectEqual(@as(u32, 0), try choose(&t, &row, &.{}, 0, null));
    try std.testing.expectEqualSlices(f32, &raw, &row);
}

test "Metal grammar picks: sampled draws use the masked reference and original ids" {
    const neg_inf = -std.math.inf(f64);
    const row = [_]f32{ 100, 1, 1, 100, 1 };
    const masked = [_]f64{ neg_inf, 1, 1, neg_inf, 1 };
    const raw_ids = [_]u64{ 0, 1, 2, 3, 4 };
    var ids = raw_ids;
    var vals: [row.len]f64 = undefined;
    var t: Target = undefined;
    t.a = std.testing.allocator;
    t.pick_vals = &vals;
    t.pick_ids = &ids;
    const bits = [_]u32{0b10110};
    const smp: lanes.Sampling = .{ .seed = 41, .top_k = 0, .top_p = 0.95 };
    var seen: u32 = 0;
    for (20..36) |draw| {
        const want: u32 = @intCast(try lanes.sampling.choose(t.a, &masked, &raw_ids, draw, smp));
        const got = try choose(&t, &row, &bits, draw, smp);
        try std.testing.expectEqual(want, got);
        try std.testing.expect(lanes.grammar.allows(&bits, got));
        seen |= @as(u32, 1) << @as(u5, @intCast(got));
    }
    try std.testing.expect(@popCount(seen) > 1);
    try std.testing.expectEqualSlices(u64, &raw_ids, &ids);
}
