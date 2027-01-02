//! Preclassified wire lines keep the expected event independent of the parser's field splitting.
const std = @import("std");
const sse = @import("benchmark_sse.zig");
const t = std.testing;

const Line = struct {
    wire: []const u8,
    value: ?[]const u8 = null,
    blank: bool = false,
};

const alphabet = [_]Line{
    .{ .wire = "\n", .blank = true },
    .{ .wire = "\r\n", .blank = true },
    .{ .wire = "data:\n", .value = "" },
    .{ .wire = "data: a\n", .value = "a" },
    .{ .wire = "data:  λ\r\n", .value = " λ" },
    .{ .wire = ": keepalive\r\n" },
    .{ .wire = "data:x\r\n", .value = "x" },
    .{ .wire = "event: ping\n" },
    .{ .wire = "data: \r\n", .value = "" },
    .{ .wire = "data:\tt\n", .value = "\tt" },
    .{ .wire = "data: data:k\n", .value = "data:k" },
    .{ .wire = "data:€😀\r\n", .value = "€😀" },
    .{ .wire = "DATA: x\n" },
    .{ .wire = " data: x\r\n" },
    .{ .wire = "data\n" },
    .{ .wire = "id: 7\n" },
};

fn exhaust(comptime width: usize, comptime depth: usize) !void {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (0..std.math.pow(usize, width, depth)) |sequence| {
        _ = arena.reset(.retain_capacity);
        var frames: sse.Frames = .{};
        var pending: [depth][]const u8 = undefined;
        var count: usize = 0;
        var digits = sequence;
        var previous: ?struct { expected: []const u8, got: []const u8 } = null;
        // Force a final delimiter so every pending payload is compared.
        for (0..depth + 1) |i| {
            const line = alphabet[digits % width];
            digits /= width;
            errdefer std.debug.print("sequence {d} in base {d}, line {d}\n", .{ sequence, width, i });
            const got = try frames.line(a, line.wire);
            if (previous) |p| try t.expectEqualStrings(p.expected, p.got);
            if (line.value) |value| {
                pending[count] = value;
                count += 1;
            }
            if (line.blank and count != 0) {
                const expected = try std.mem.join(a, "\n", pending[0..count]);
                try t.expectEqualStrings(expected, got orelse return error.MissingEvent);
                previous = .{ .expected = expected, .got = got.? };
                count = 0;
            } else try t.expect(got == null);
        }
    }
}

test "benchmark SSE Frames: mixed events, independent slices and field spellings" {
    try exhaust(8, 5);
    try exhaust(alphabet.len, 3);
}

test "benchmark SSE Frames: invalid UTF-8 in ignored and data lines before or during an event" {
    const bad = [_][]const u8{ "\xff", "\x80", "\xc3\x28", "\xe2\x82", "\xc0\xaf", "\xed\xa0\x80", "\xf4\x90\x80\x80" };
    const prefixes = [_][]const u8{ "data: ", "data:", ": ", "event: " };
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (bad) |bytes| for (prefixes) |prefix| for ([_][]const u8{ "\n", "\r\n" }) |end| {
        const wire = try std.mem.concat(a, u8, &.{ prefix, bytes, end });
        var solo: sse.Frames = .{};
        try t.expectError(error.InvalidStream, solo.line(a, wire));
        var mid: sse.Frames = .{};
        try t.expect(try mid.line(a, "data: ok\n") == null);
        try t.expectError(error.InvalidStream, mid.line(a, wire));
    };
}

fn sized(a: std.mem.Allocator, prefix: []const u8, raw: usize, crlf: bool) ![]u8 {
    const wire = try a.alloc(u8, raw + 1);
    @memcpy(wire[0..prefix.len], prefix);
    @memset(wire[prefix.len..raw], 'x');
    if (crlf) wire[raw - 1] = '\r';
    wire[raw] = '\n';
    return wire;
}

test "benchmark SSE Frames: charge CR and field bytes, exclude LF and ignored lines, reset on dispatch" {
    const cap = sse.max_event;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]usize{ 0, 5, cap / 2, cap - 7 }) |first| for ([_]bool{ false, true }) |crlf| {
        _ = arena.reset(.retain_capacity);
        const comment = try sized(a, ": ", cap, crlf);
        var frames: sse.Frames = .{};
        for ([_]usize{ cap - 1, cap, cap + 1 }) |total| {
            if (first > 0) try t.expect(try frames.line(a, try sized(a, "data:", first, false)) == null);
            try t.expect(try frames.line(a, comment) == null);
            const last = try sized(a, "data:", total - first, crlf);
            if (total > cap) {
                try t.expectError(error.InvalidStream, frames.line(a, last));
            } else {
                try t.expect(try frames.line(a, last) == null);
                const event = try frames.line(a, "\r\n") orelse return error.MissingEvent;
                const overhead: usize = if (first > 0) 9 else 5;
                try t.expectEqual(total - overhead - @as(usize, @intFromBool(crlf)), event.len);
                if (first > 0) try t.expectEqual('\n', event[first - 5]);
            }
        }
        var ignored: sse.Frames = .{};
        try t.expectError(error.InvalidStream, ignored.line(a, try sized(a, ": ", cap + 1, crlf)));
        comment[cap - 2] = 0xff;
        try t.expectError(error.InvalidStream, ignored.line(a, comment));
    };
}
