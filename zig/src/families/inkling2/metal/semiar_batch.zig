//! Row ranges in the shared proposal and ingest scratch.
const std = @import("std");
const c = @import("../semiar_config.zig");
const storage = @import("semiar_storage.zig");

pub const Error = error{SemiARIngestRows};

/// Streams a drafter keeps a lane for at most.
pub const max_streams: usize = storage.max_lanes;

/// Rows one ingest chunk holds at most.
pub const max_ingest: usize = storage.max_ingest;

/// Bytes of one row's four target taps in BF16.
pub const tap_bytes: usize = storage.tap_bytes;

/// Rows the passes of `streams` streams share: a stream that continues holds two blocks of eight rows.
pub const scratchRows = storage.scratchRows;

/// Streams a pass of a round with `active` streams takes together: `limit` once more than one is active, else one.
pub fn activeWidth(limit: usize, active_streams: usize) usize {
    return if (active_streams > 1) @min(limit, active_streams) else 1;
}

/// Stop before the chunk would write the same ring slot twice.
pub fn chunk(n: usize, done: usize, window: u32) usize {
    return @min(n - done, max_ingest, @as(usize, window));
}

/// One stream's rows of a pass: where they sit in the shared scratch, and the position their first row is rotated at.
pub const RingDesc = struct {
    first: u32,
    rows: u32,
    pos: u32,

    /// The rows stream `index` fills in `pass`: its block of eight, or the block drafted so far with the next one.
    pub fn hold(index: usize, anchor: u32, pass: u32) RingDesc {
        const block: u32 = if (pass == 0) c.block_size else 2 * c.block_size;
        return .{ .first = @intCast(index * @as(usize, block)), .rows = block, .pos = anchor };
    }

    /// Pending token and masks in the first pass, the previous block in later passes.
    pub fn inputs(r: RingDesc, pending: u32, drafted: []const u32, pass: u32, ids: []i32, positions: []i32) void {
        const past = (pass -| 1) * @as(u32, c.block_size);
        const base = r.first / r.rows * @as(u32, c.block_size);
        const block = ids[base..][0..c.block_size];
        if (pass == 0) {
            block[0] = @intCast(pending);
            @memset(block[1..], c.mask);
        } else {
            for (block, drafted[past..][0..c.block_size]) |*id, token| id.* = @bitCast(token);
        }
        for (positions[r.first..][0..r.rows], 0..) |*p, t| p.* = @intCast(r.pos + past + @as(u32, @intCast(t)));
    }
};

/// The rows an absorb names: `rows` picks `n` of the `available` feature rows, or the first `n` are taken in order.
pub fn validateRows(n: usize, available: u32, rows: ?[]const u32) Error!void {
    if (rows) |indices| {
        if (indices.len != n) return error.SemiARIngestRows;
        for (indices) |row| if (row >= available) return error.SemiARIngestRows;
    } else if (n > available) return error.SemiARIngestRows;
}

test "Semi-AR batch: a pass shares its scratch at the width it is run, and an ingest names rows inside the tap view" {
    const t = std.testing;
    try t.expectEqual(@as(usize, 1), activeWidth(max_streams, 1));
    try t.expectEqual(@as(usize, 8), activeWidth(max_streams, 9));
    try t.expectEqual(@as(usize, 4), activeWidth(max_streams, 4));
    try t.expectEqual(@as(usize, 16), scratchRows(1));
    try t.expectEqual(@as(usize, 32), scratchRows(2));
    try t.expectEqual(@as(usize, 64), scratchRows(8));
    try t.expectEqual(@as(usize, 13), chunk(13, 0, 2048));
    try t.expectEqual(@as(usize, max_ingest), chunk(max_ingest + 1, 1, 2048));
    try t.expectEqual(@as(usize, 256), chunk(5000, 0, 1024));
    try t.expectEqual(@as(usize, 128), chunk(5000, 0, 128));
    try t.expectEqual(@as(usize, 7), chunk(1024, 1017, 1024));
    try t.expectError(error.SemiARIngestRows, validateRows(2, 1, null));
    try t.expectError(error.SemiARIngestRows, validateRows(2, 2, &.{0}));
    try t.expectError(error.SemiARIngestRows, validateRows(2, 2, &.{ 0, 2 }));
    try validateRows(2, 2, &.{ 1, 0 });
}

test "Semi-AR batch: each pass fills its rows with the pending token or the block drafted so far, then the next masks" {
    const t = std.testing;
    var drafted: [c.max_blocks * c.block_size]u32 = @splat(0);
    for (&drafted, 0..) |*token, j| token.* = @intCast(100 + j);
    for ([_]usize{ 1, 2, 4 }) |n| {
        for (0..3) |pass| {
            const block: usize = if (pass == 0) c.block_size else 2 * c.block_size;
            var ids: [64]i32 = undefined;
            var positions: [64]i32 = undefined;
            for (0..n) |i| {
                const r = RingDesc.hold(i, @intCast(1000 * i), @intCast(pass));
                try t.expect(r.first + r.rows <= scratchRows(n));
                r.inputs(@intCast(500 + i), &drafted, @intCast(pass), &ids, &positions);
                const past = (pass -| 1) * c.block_size;
                for (0..block) |j| try t.expectEqual(@as(i32, @intCast(1000 * i + past + j)), positions[block * i + j]);
                const base = i * c.block_size;
                for (0..c.block_size) |j| {
                    const expected: i32 = if (pass == 0) (if (j == 0) @intCast(500 + i) else c.mask) else @intCast(100 + past + j);
                    try t.expectEqual(expected, ids[base + j]);
                }
            }
        }
    }
}
