//! Strided row copies: one queued 2D copy where the backend has one, else the row-by-row copies it replaces.
const std = @import("std");

fn Owner(comptime T: type) type {
    return if (@typeInfo(T) == .pointer) @typeInfo(T).pointer.child else T;
}

/// `rows` rows of `width` bytes from `from` to `to`, each side's rows its pitch apart, in queue order.
pub fn copyRows(backend: anytype, to: anytype, to_offset: usize, to_pitch: usize, from: anytype, from_offset: usize, from_pitch: usize, width: usize, rows: usize) !void {
    if (comptime @hasDecl(Owner(@TypeOf(backend)), "copyRows")) {
        if (rows > 1) return backend.copyRows(to, to_offset, to_pitch, from, from_offset, from_pitch, width, rows);
    }
    for (0..rows) |r| try backend.copy(to, to_offset + r * to_pitch, from, from_offset + r * from_pitch, width);
}

/// One past the last byte `rows` rows of `width` bytes at `offset`, `pitch` apart, touch; refuses overlap and overflow.
pub fn end(offset: usize, pitch: usize, width: usize, rows: usize) error{Qwen4StateRange}!usize {
    if (rows == 0 or width == 0) return offset;
    if (rows > 1 and pitch < width) return error.Qwen4StateRange;
    const span = std.math.mul(usize, rows - 1, pitch) catch return error.Qwen4StateRange;
    return std.math.add(usize, offset, std.math.add(usize, span, width) catch return error.Qwen4StateRange) catch error.Qwen4StateRange;
}

/// Byte buffers with `copy` alone, Metal's and Vulkan's shape, counting queued copies.
const Plain = struct {
    copies: usize = 0,
    pub fn copy(b: *Plain, to: []u8, to_offset: usize, from: []const u8, from_offset: usize, n: usize) !void {
        b.copies += 1;
        @memcpy(to[to_offset..][0..n], from[from_offset..][0..n]);
    }
};

/// CUDA's shape: `copy` and `copyRows`, each one queued copy.
const Strided = struct {
    copies: usize = 0,
    pub fn copy(b: *Strided, to: []u8, to_offset: usize, from: []const u8, from_offset: usize, n: usize) !void {
        b.copies += 1;
        @memcpy(to[to_offset..][0..n], from[from_offset..][0..n]);
    }
    pub fn copyRows(b: *Strided, to: []u8, to_offset: usize, to_pitch: usize, from: []const u8, from_offset: usize, from_pitch: usize, width: usize, rows: usize) !void {
        b.copies += 1;
        if (try end(to_offset, to_pitch, width, rows) > to.len or try end(from_offset, from_pitch, width, rows) > from.len) return error.Qwen4StateRange;
        for (0..rows) |r| @memcpy(to[to_offset + r * to_pitch ..][0..width], from[from_offset + r * from_pitch ..][0..width]);
    }
};

test "Qwen4 row copies: one strided copy where the backend has it, the same bytes and guards as row by row" {
    var random = std.Random.DefaultPrng.init(0x7472);
    var from: [4096]u8 = undefined;
    random.random().bytes(&from);
    for ([_]usize{ 1, 2, 3, 16 }) |rows| for ([_][2]usize{ .{ 40, 64 }, .{ 64, 64 }, .{ 24, 200 } }) |shape| {
        const width, const pitch = shape;
        var plain: [4096]u8 = @splat(0xa5);
        var strided: [4096]u8 = @splat(0xa5);
        var p: Plain = .{};
        var s: Strided = .{};
        try copyRows(&p, plain[0..], 8, pitch + 8, from[0..], 3, pitch, width, rows);
        try copyRows(&s, strided[0..], 8, pitch + 8, from[0..], 3, pitch, width, rows);
        try std.testing.expectEqualSlices(u8, &plain, &strided);
        try std.testing.expectEqual(rows, p.copies);
        try std.testing.expectEqual(@as(usize, 1), s.copies);
        for (plain, 0..) |byte, i| {
            const row = if (i >= 8) (i - 8) / (pitch + 8) else rows;
            const payload = row < rows and (i - 8) % (pitch + 8) < width;
            if (payload) try std.testing.expectEqual(from[3 + row * pitch + (i - 8) % (pitch + 8)], byte) else try std.testing.expectEqual(@as(u8, 0xa5), byte);
        }
    };
}

test "Qwen4 row copies: the span of strided rows refuses overlapping rows and overflow by name" {
    try std.testing.expectEqual(@as(usize, 10 + 3 * 64 + 40), try end(10, 64, 40, 4));
    try std.testing.expectEqual(@as(usize, 10), try end(10, 64, 40, 0));
    try std.testing.expectEqual(@as(usize, 50), try end(10, 0, 40, 1));
    try std.testing.expectError(error.Qwen4StateRange, end(10, 39, 40, 2));
    try std.testing.expectError(error.Qwen4StateRange, end(std.math.maxInt(usize) - 8, 64, 40, 2));
    try std.testing.expectError(error.Qwen4StateRange, end(0, std.math.maxInt(usize) / 2, 40, 4));
}
