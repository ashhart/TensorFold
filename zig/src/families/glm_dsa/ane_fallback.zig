//! A failed ANE fc transaction is recomputed on the GPU in its own command buffer: the worker sets its indirect grid.
const std = @import("std");

/// Transactions tracked at once; each has its own 16-byte indirect-dispatch slot.
pub const ring = 64;
pub const args_bytes = ring * 16;

/// The slot of the transaction whose GPU wait value is `wait` (2t + 2 for transaction t).
pub fn slot(wait: u64) usize {
    return @intCast((wait / 2 - 1) % ring);
}

/// Threadgroup counts for the GPU fc: its whole grid when the transaction failed, none when the ANE output stands.
pub fn args(failed: bool, grid: [2]u32) [4]u32 {
    return if (failed) .{ grid[0], grid[1], 1, 0 } else .{ 0, 0, 0, 0 };
}

/// Runs every slice of `chunks` x `used`, none skipped after a failure so the transaction drains; true if any failed.
pub fn drain(chunks: usize, used: usize, ctx: anytype, comptime run: anytype) bool {
    var failed = false;
    for (0..chunks) |c| for (0..used) |sl| {
        if (!run(ctx, c, sl)) failed = true;
    };
    return failed;
}

const Fake = struct {
    fail: ?[2]usize,
    ran: [4][4]bool = @splat(@splat(false)),
    fn run(f: *Fake, c: usize, sl: usize) bool {
        f.ran[c][sl] = true;
        return if (f.fail) |at| !(at[0] == c and at[1] == sl) else true;
    }
};

test "ANE fallback: a first or middle slice failure drains every slice and sets the GPU grid for that transaction" {
    for ([_]?[2]usize{ null, .{ 0, 0 }, .{ 1, 2 }, .{ 2, 3 } }) |fail| {
        var f: Fake = .{ .fail = fail };
        const failed = drain(3, 4, &f, Fake.run);
        try std.testing.expectEqual(fail != null, failed);
        for (0..3) |c| for (0..4) |sl| try std.testing.expect(f.ran[c][sl]);
        const grid = args(failed, .{ 96, 4 });
        const want: [4]u32 = if (failed) .{ 96, 4, 1, 0 } else .{ 0, 0, 0, 0 };
        try std.testing.expectEqualSlices(u32, &want, &grid);
    }
}

test "ANE fallback: each transaction's wait value names its own slot" {
    try std.testing.expectEqual(@as(usize, 0), slot(2));
    try std.testing.expectEqual(@as(usize, 1), slot(4));
    try std.testing.expectEqual(@as(usize, 63), slot(128));
    try std.testing.expectEqual(@as(usize, 0), slot(130));
}
