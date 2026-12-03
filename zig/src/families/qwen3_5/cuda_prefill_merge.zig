//! TF_QWEN_STARTS_MERGE: a prompt pass cut at a request's chunk starts runs neighbouring cold chunks as one forward.
const std = @import("std");
const lanes = @import("lanes");
const E = @import("cuda_engine.zig");
const prefill = @import("cuda_prefill.zig");
const Fill = prefill.Fill;

/// A chunk of at most this many rows runs alone: its projections take the small-row tiles, whose bits differ.
pub const alone_rows = 16;
/// The inner cuts a merged forward holds at most: each chunk it joins has more than alone_rows rows.
pub const most = @import("cuda_round.zig").max_rows / (alone_rows + 1) + 1;

var state: std.atomic.Value(u8) = .init(0); // 0 unread, 1 off, 2 on
var logged: std.atomic.Value(bool) = .init(false);

pub fn on() bool {
    var v = state.load(.monotonic);
    if (v == 0) {
        const env = @import("sys").environment;
        const set = env.value(bool, "TF_QWEN_STARTS_MERGE", @import("profile").lookup("TF_QWEN_STARTS_MERGE"), false) catch false;
        v = if (set) 2 else 1;
        state.store(v, .monotonic);
    }
    return v == 2;
}

/// Whether `f`'s pass may merge: request starts cut it, no images, no MTP suffix cut, and `keeps` does not hold.
pub fn admits(self: anytype, stream: *const lanes.Stream, f: *const Fill, solo: bool) bool {
    if (!on() or stream.chunks.len == 0 or f.media != null or f.mtp_tap_from != null or f.direct_mtp_norm) return false;
    if (comptime @TypeOf(self.e) == *E.Engine) return !keeps(self.e.affine.pdl, solo, self.e.int8.on);
    return true;
}

/// Whether a pass keeps its unmerged forwards: GB10's projection shapes, and an int8 solo pass, which falls back whole.
pub fn keeps(pdl: bool, solo: bool, int8: bool) bool {
    return pdl or (solo and int8);
}

/// A merged forward's rows at most: a capped step's, else the solo rows a lone pass may take, else the grid chunk.
pub fn rows(scratch: usize, solo: bool, max_rows: u32) usize {
    const widest = if (solo) scratch else @min(scratch, E.grid_rows);
    if (max_rows == 0) return widest;
    return @min(widest, @max(prefill.cap_grid, @as(usize, max_rows) / prefill.cap_grid * prefill.cap_grid));
}

/// A merged forward's end: `capped`'s step, then the next cold chunks of more than alone_rows rows; a mark ends it.
pub fn end(len: usize, chunks: []const u32, f: *Fill, max_rows: u32, most_rows: usize, marks: []const u32) usize {
    f.n_pieces = 0;
    var at = prefill.capped(len, chunks, f, max_rows);
    if (at != f.cold or at - f.at <= alone_rows) return at; // a capped step inside a chunk and a short chunk run alone
    while (at < len and std.mem.indexOfScalar(u32, marks, @intCast(at)) == null and f.n_pieces < most) {
        const next = prefill.keptCut(len, chunks, f, at);
        if (next - at <= alone_rows or next - f.at > most_rows) break;
        f.pieces[f.n_pieces] = @intCast(at - f.at);
        f.n_pieces += 1;
        at = next;
    }
    f.cold = at; // the merged cuts' last: the pass lands on it, as on any cold cut
    return at;
}

/// Logged once, when the first forward merges.
pub fn note(f: *const Fill, most_rows: usize) void {
    if (f.n_pieces == 0 or logged.swap(true, .monotonic)) return;
    std.log.info("qwen3_5: TF_QWEN_STARTS_MERGE: request-start chunks run merged, up to {d} rows a forward", .{most_rows});
}

test "Qwen merged starts: cold chunks of more than 16 rows join up to the rows; marks, short chunks and caps keep their cuts" {
    const t = std.testing;
    const pair: u32 = 438;
    var starts: [40]u32 = undefined;
    for (&starts, 1..) |*s, i| s.* = @intCast(i * pair);
    const len: usize = 40 * pair + 7; // the generation header: a 7-row last chunk
    var f: Fill = .{ .at = 0, .media = null };
    try t.expectEqual(@as(usize, 9 * pair), end(len, &starts, &f, 0, 4096, &.{}));
    try t.expectEqual(@as(usize, 9 * pair), f.cold);
    try t.expectEqual(@as(usize, 8), f.n_pieces);
    try t.expectEqual(pair, f.pieces[0]);
    try t.expectEqual(8 * pair, f.pieces[7]);
    f.at = 9 * pair;
    try t.expectEqual(@as(usize, 12 * pair), end(len, &starts, &f, 0, 4096, &.{12 * pair})); // the mark keeps its cut
    f.at = 36 * pair;
    try t.expectEqual(@as(usize, 40 * pair), end(len, &starts, &f, 0, 4096, &.{})); // stops before the 7 rows
    f.at = 40 * pair;
    try t.expectEqual(len, end(len, &starts, &f, 0, 4096, &.{})); // which run alone
    try t.expectEqual(@as(usize, 0), f.n_pieces);
    // a 10-row chunk in the middle runs alone, and the merge before it stops at it
    const odd = [_]u32{ 400, 800, 810, 1200 };
    f = .{ .at = 0, .media = null };
    try t.expectEqual(@as(usize, 800), end(2000, &odd, &f, 0, 4096, &.{}));
    f.at = 800;
    try t.expectEqual(@as(usize, 810), end(2000, &odd, &f, 0, 4096, &.{}));
    f.at = 810;
    try t.expectEqual(@as(usize, 2000), end(2000, &odd, &f, 0, 4096, &.{}));
    // a 17-row chunk joins, a 16-row one does not
    const edge = [_]u32{ 500, 517, 533 };
    f = .{ .at = 0, .media = null };
    try t.expectEqual(@as(usize, 517), end(1000, &edge, &f, 0, 4096, &.{}));
    // a capped step: whole chunks up to its rows, and a chunk wider than the cap is cut inside as without the merge
    f = .{ .at = 0, .media = null };
    try t.expectEqual(@as(usize, 2 * pair), end(len, &starts, &f, 1024, rows(4096, false, 1024), &.{}));
    const wide = [_]u32{ 1000, 1400 };
    f = .{ .at = 0, .media = null };
    try t.expectEqual(@as(usize, 512), end(2000, &wide, &f, 512, rows(4096, false, 512), &.{}));
    try t.expectEqual(@as(usize, 0), f.n_pieces);
    f.at = 512;
    try t.expectEqual(@as(usize, 1000), end(2000, &wide, &f, 512, rows(4096, false, 512), &.{})); // the rest alone
    // with no chunk starts the grid chunks are whole forwards already: nothing joins under 4096 rows
    f = .{ .at = 0, .media = null };
    try t.expectEqual(@as(usize, E.grid_rows), end(3 * E.grid_rows, &.{}, &f, 0, 4096, &.{}));
    try t.expectEqual(@as(usize, 4096), rows(4096, false, 0));
    try t.expectEqual(@as(usize, 8192), rows(8192, true, 0));
    try t.expectEqual(@as(usize, 4096), rows(8192, false, 0));
    try t.expectEqual(@as(usize, 384), rows(4096, false, 500));
    // GB10 and an int8 solo pass keep their forwards; a bf16 solo pass and an int8 grid pass merge
    try t.expect(keeps(true, false, false) and keeps(false, true, true));
    try t.expect(!keeps(false, true, false) and !keeps(false, false, true));
}
