//! Stream-parallel SSE checks with an in-memory sink: exact deltas, buffer reuse, and failure latching.
const std = @import("std");

var sent: std.ArrayList(u8) = .empty;
var writes: usize = 0;

fn sink(fd: c_int, data: []const u8) bool {
    writes += 1;
    if (fd < 0) return false;
    sent.appendSlice(std.testing.allocator, data) catch return false;
    return true;
}

const Wave = @import("server_wave_sse.zig").WaveSse(struct {}, sink);
const labels = [_][]const u8{ "a\"0", "b1" };

fn wave(a: std.mem.Allocator, fd: c_int) Wave {
    writes = 0;
    return .{ .a = a, .fd = fd, .tok = undefined, .labels = &labels };
}

test "wave sse: deltas keep their exact bytes and parse as JSON" {
    defer sent.clearAndFree(std.testing.allocator);
    var s = wave(std.testing.allocator, 0);
    defer s.deinit();
    s.push(0, "x\"\n");
    s.push(1, "y");
    const want = "data: {\"stream_index\":0,\"id\":\"a\\\"0\",\"delta\":\"x\\\"\\n\"}\n\n" ++
        "data: {\"stream_index\":1,\"id\":\"b1\",\"delta\":\"y\"}\n\n";
    try std.testing.expectEqualStrings(want, sent.items);
    var lines = std.mem.splitSequence(u8, sent.items, "\n\n");
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, line["data: ".len..], .{});
        parsed.deinit();
    }
    try std.testing.expect(!s.broken);
}

test "wave sse: deltas reuse one chunk buffer" {
    defer sent.clearAndFree(std.testing.allocator);
    var counting = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var s = wave(counting.allocator(), 0);
    defer s.deinit();
    s.push(0, "token");
    const before = counting.alloc_index;
    for (0..32) |k| s.push(k % 2, "token");
    try std.testing.expectEqual(before, counting.alloc_index);
}

test "wave sse: a delta that cannot be built stops later deltas instead of leaving a gap" {
    defer sent.clearAndFree(std.testing.allocator);
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var s = wave(failing.allocator(), 0);
    defer s.deinit();
    failing.fail_index = failing.alloc_index;
    s.push(0, "lost");
    failing.fail_index = std.math.maxInt(usize);
    s.push(0, "after");
    try std.testing.expect(s.broken);
    try std.testing.expectEqual(@as(usize, 0), sent.items.len);
}

test "wave sse: a failed write stops formatting and writing later deltas" {
    var s = wave(std.testing.allocator, -1);
    defer s.deinit();
    for (0..8) |_| s.push(0, "x");
    try std.testing.expect(s.broken);
    try std.testing.expectEqual(@as(usize, 1), writes);
}

test "wave sse: out-of-bounds stream index and null emit context latch broken instead of panicking" {
    defer sent.clearAndFree(std.testing.allocator);
    const FakeTok = struct {
        pub fn decodeToken(_: *@This(), _: u32) []const u8 {
            return "tok";
        }
    };
    const EmitWave = @import("server_wave_sse.zig").WaveSse(FakeTok, sink);
    EmitWave.emit(null, 0, 0);

    var s = wave(std.testing.allocator, 0);
    defer s.deinit();
    s.push(labels.len, "oob");
    try std.testing.expect(s.broken);
    try std.testing.expectEqual(@as(usize, 0), sent.items.len);
    s.push(0, "after");
    try std.testing.expectEqual(@as(usize, 0), sent.items.len);
}
