//! A borrowed completed fragment retains its memory and charge until its last reader returns.
const std = @import("std");
const file = @import("rows_file.zig");
const pref = @import("rows_prefetch.zig");
const Piece = pref.Piece;
const Prefetch = pref.Prefetch;
const Read = pref.Read;
const buffers_bytes = 2 * pref.chunk_bytes;

test "prefetch: forgetting a borrowed block preserves its bytes and charge until the copy returns" {
    const t = std.testing;
    const piece: Piece = .{ .name = @splat(7), .kind = .block, .at = 0, .len = 1, .first = 0, .end = 0, .off = 0 };
    var f: Prefetch = .{ .gpa = t.allocator, .io = t.io, .limits = .{}, .dir = undefined, .block = 512 };
    var transferred = false;
    const pieces = try t.allocator.dupe(Piece, &.{piece});
    errdefer if (!transferred) t.allocator.free(pieces);
    const buf = try file.stage(t.allocator, file.alignment);
    errdefer if (!transferred) t.allocator.free(buf);
    const rd = try t.allocator.create(Read);
    errdefer if (!transferred) t.allocator.destroy(rd);
    buf[0] = 53;
    rd.* = .{ .name = @splat(9), .plan = .{ .pieces = pieces, .bytes = buf.len }, .slots = .{ .{ .buf = buf, .len = 1, .state = .full }, .{} }, .phase = .ready, .since = 0 };
    try f.reads.append(t.allocator, rd);
    transferred = true;
    defer f.reads.deinit(t.allocator);
    f.held_reads = 1;
    f.held_bytes = buffers_bytes;
    const block = f.borrowBlock(piece) orelse {
        f.forget(rd.name);
        return error.BlockNotBorrowed;
    };
    f.forget(rd.name);
    const held = f.snapshot().held_reads;
    const got = block.read.payload(block.piece)[0];
    f.returnBlock(block);
    const released = f.snapshot();
    try t.expectEqual(@as(usize, 1), held);
    try t.expectEqual(@as(u8, 53), got);
    try t.expectEqual(@as(usize, 0), released.held_reads);
    try t.expectEqual(@as(u64, 1), released.counts.freed);
}
