//! Raw-logit rows for the Metal target: the head's f32 logits are already on the host, so a row is a CPU top-k.
const std = @import("std");
const host = @import("dsv41");
const lanes = host.lanes;
const Row = lanes.logprob.Row;
const iface = host.iface;

/// Fill `row` with the logits' row for `choice`; a missing head snapshot is the generic target's own error.
pub fn promptRow(row: ?*Row, k: u8, logits: []const f32, choice: u32) !void {
    const r = row orelse return;
    if (logits.len == 0) return error.LogprobsNoHeadSnapshot;
    r.* = lanes.logprob.f32Row(logits, choice, k);
}

/// One row a decode step: `picks[r]`'s row from the window's logits at row `r0 + r`, `V` a row.
pub fn fill(lg: []const f32, r0: usize, V: usize, picks: []const u32, k: u8, out: []Row) void {
    for (picks, 0..) |pick, r| out[r] = lanes.logprob.f32Row(lg[(r0 + r) * V ..][0..V], pick, k);
}

/// A window segment gets one logprob row per token when requested, and none otherwise.
pub fn checkWindow(g: iface.Segment) !void {
    if (g.logrows.len != (if (g.logprobs != null) g.tokens.len else 0)) return error.LogprobRow;
}

pub fn windowRows(lg: []const f32, r0: usize, V: usize, g: iface.Segment, picks: []const u32) !void {
    try checkWindow(g);
    const k = g.logprobs orelse return;
    fill(lg, r0, V, picks, k, g.logrows);
}

test "a prompt row is the f32 top-k of the head's logits, and an empty head is refused" {
    var l: [24]f32 = undefined;
    for (&l, 0..) |*w, i| w.* = @floatFromInt(i % 5);
    var row: Row = undefined;
    try promptRow(&row, 20, &l, 3);
    const want = lanes.logprob.f32Row(&l, 3, 20);
    try std.testing.expectEqual(want.logprob, row.logprob);
    try std.testing.expectEqual(want.count, row.count);
    try std.testing.expectEqualSlices(u32, want.ids[0..want.count], row.ids[0..row.count]);
    try std.testing.expectError(error.LogprobsNoHeadSnapshot, promptRow(&row, 20, &.{}, 0));
    try promptRow(null, 20, &l, 0); // no row asked for: nothing to do
}

test "window rows follow the picks and the window's logits" {
    var lg: [4 * 32]f32 = undefined;
    for (&lg, 0..) |*w, i| w.* = @floatFromInt((i * 3) % 7);
    var out: [4]Row = undefined;
    try std.testing.expectEqual(@as(usize, 4), out.len);
    const picks = [_]u32{ 2, 5, 9, 14 };
    fill(&lg, 0, 32, &picks, 20, &out);
    for (out, 0..) |r, i| {
        const want = lanes.logprob.f32Row(lg[i * 32 ..][0..32], picks[i], 20);
        try std.testing.expectEqual(want.logprob, r.logprob);
        try std.testing.expectEqualSlices(u32, want.ids[0..want.count], r.ids[0..r.count]);
    }
}
