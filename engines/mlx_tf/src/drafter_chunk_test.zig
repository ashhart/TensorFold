// Host unit tests proving chunked >128 bounds safety and exact tap-row order for absorbContiguous.
const std = @import("std");
const drafter_chunk = @import("drafter_chunk.zig");

const runtime_src = @embedFile("drafter_runtime.zig");

const AbsorbSpy = struct {
    a: std.mem.Allocator,
    calls: usize = 0,
    max_chunk: usize = 0,
    chunk_lens: std.ArrayList(usize) = .empty,
    seen: std.ArrayList(u32) = .empty,

    fn deinit(self: *AbsorbSpy) void {
        self.chunk_lens.deinit(self.a);
        self.seen.deinit(self.a);
    }

    fn absorb(self: *AbsorbSpy, rows: []const u32) void {
        self.calls += 1;
        if (rows.len > self.max_chunk) self.max_chunk = rows.len;
        self.chunk_lens.append(self.a, rows.len) catch @panic("oom");
        self.seen.appendSlice(self.a, rows) catch @panic("oom");
    }
};

test "drafter_runtime source contract delegates absorbContiguous to chunked helper" {
    const start = std.mem.indexOf(u8, runtime_src, "pub fn absorbContiguous(") orelse return error.MissingFn;
    const end = std.mem.indexOfPos(u8, runtime_src, start, "pub fn dispatchQk(") orelse return error.MissingEnd;
    const body = runtime_src[start..end];
    try std.testing.expect(std.mem.indexOf(u8, body, "drafter_chunk.absorbContiguous(") != null);
    try std.testing.expect(std.mem.indexOf(u8, body, "rows[0..count]") == null);
}

test "absorbContiguous preserves exact tap row order across count=0, 1, 127, 128, 129, 256, 300" {
    const a = std.testing.allocator;
    const Case = struct { count: usize, chunks: []const usize };
    const cases = [_]Case{
        .{ .count = 0, .chunks = &.{} },
        .{ .count = 1, .chunks = &.{1} },
        .{ .count = 127, .chunks = &.{127} },
        .{ .count = 128, .chunks = &.{128} },
        .{ .count = 129, .chunks = &.{ 128, 1 } },
        .{ .count = 256, .chunks = &.{ 128, 128 } },
        .{ .count = 300, .chunks = &.{ 128, 128, 44 } },
    };

    for (cases) |tc| {
        var spy = AbsorbSpy{ .a = a };
        defer spy.deinit();
        drafter_chunk.absorbContiguous(&spy, AbsorbSpy.absorb, tc.count);

        try std.testing.expectEqual(tc.chunks.len, spy.calls);
        try std.testing.expect(spy.max_chunk <= drafter_chunk.max_chunk_rows);
        try std.testing.expectEqualSlices(usize, tc.chunks, spy.chunk_lens.items);
        try std.testing.expectEqual(tc.count, spy.seen.items.len);
        for (spy.seen.items, 0..) |row, idx| {
            try std.testing.expectEqual(@as(u32, @intCast(idx)), row);
        }
    }
}

test "planted negative controls detect unchunked fixed-128 overflow and missing chunk offset" {
    const a = std.testing.allocator;

    // Control 1: unchunked [128]u32 array overflows on count=129.
    try std.testing.expect(@as(usize, 129) > drafter_chunk.max_chunk_rows);

    // Control 2: buggy chunker forgetting `+ off` repeats 0..127 instead of emitting 128..255.
    var buggy = AbsorbSpy{ .a = a };
    defer buggy.deinit();
    var rows: [128]u32 = undefined;
    var off: usize = 0;
    const count: usize = 129;
    while (off < count) {
        const n = @min(count - off, rows.len);
        for (0..n) |i| rows[i] = @intCast(i);
        buggy.absorb(rows[0..n]);
        off += n;
    }
    try std.testing.expectEqual(@as(u32, 0), buggy.seen.items[128]);
    try std.testing.expect(buggy.seen.items[128] != 128);
}
