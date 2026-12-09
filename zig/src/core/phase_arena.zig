//! Phase overlay arenas: buffers of phases that never run at once share one device allocation, 256-byte aligned.
const std = @import("std");

pub const alignment: usize = 256;

/// The aligned offset of a new `bytes`-byte buffer at `cursor`, which moves past it (an empty buffer takes one byte).
pub fn bump(cursor: *usize, bytes: usize) usize {
    const start = std.mem.alignForward(usize, cursor.*, alignment);
    cursor.* = start + @max(bytes, 1);
    return start;
}

/// Offset a device pointer by `byte_off` bytes inside the shared phase arena.
pub fn ptrAt(base: *anyopaque, byte_off: usize) *anyopaque {
    return @ptrFromInt(@intFromPtr(base) + byte_off);
}

/// One phase's buffers as device addresses from `base` (0: offsets only, to size the arena before it exists).
pub const Phase = struct {
    base: u64 = 0,
    cursor: usize = 0,

    pub fn alloc(p: *Phase, n: usize) !u64 {
        return p.base + bump(&p.cursor, n);
    }

    /// The phase's aligned size.
    pub fn bytes(p: Phase) usize {
        return std.mem.alignForward(usize, p.cursor, alignment);
    }
};

/// Spans [offset, bytes] are aligned, inside `limit` and pairwise disjoint.
pub fn expectDisjoint(spans: []const [2]usize, limit: usize) !void {
    for (spans, 0..) |a, i| {
        try std.testing.expectEqual(@as(usize, 0), a[0] % alignment);
        try std.testing.expect(a[0] + a[1] <= limit);
        for (spans[i + 1 ..]) |b| {
            try std.testing.expect(a[0] + a[1] <= b[0] or b[0] + b[1] <= a[0]);
        }
    }
}

test "phase arena: bumps align to 256, an empty buffer still takes a byte, offsets rebase on the arena" {
    var p: Phase = .{};
    const a = try p.alloc(3);
    const b = try p.alloc(0);
    const c = try p.alloc(300);
    try std.testing.expectEqual(@as(u64, 0), a);
    try std.testing.expectEqual(@as(u64, 256), b);
    try std.testing.expectEqual(@as(u64, 512), c);
    try std.testing.expectEqual(@as(usize, 1024), p.bytes());
    try expectDisjoint(&.{ .{ @intCast(a), 3 }, .{ @intCast(b), 1 }, .{ @intCast(c), 300 } }, p.bytes());
    var q: Phase = .{ .base = 0x10000 };
    try std.testing.expectEqual(@as(u64, 0x10000), try q.alloc(3));
    try std.testing.expectEqual(@as(u64, 0x10100), try q.alloc(0));
    try std.testing.expectError(error.TestUnexpectedResult, expectDisjoint(&.{ .{ 0, 257 }, .{ 256, 1 } }, 1024));
}
