//! Single-write HTTP JSON framing and overflow-safe Content-Length helpers for mlx_tf.
const std = @import("std");

pub const stack_frame_bytes: usize = 4096;

pub fn statusText(status: u16) []const u8 {
    return switch (status) {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        else => "Internal Server Error",
    };
}

pub fn formatJsonHeader(buf: []u8, status: u16, body_len: usize) ![]const u8 {
    return std.fmt.bufPrint(
        buf,
        "HTTP/1.1 {d} {s}\r\nContent-Type: application/json\r\nContent-Length: {d}\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        .{ status, statusText(status), body_len },
    );
}

/// Coalesce HTTP header + JSON body into a single writeAll call via stack fast path or heap fallback.
pub fn sendJsonWith(a: std.mem.Allocator, writer: anytype, status: u16, body: []const u8) void {
    var stack_buf: [stack_frame_bytes]u8 = undefined;
    const hdr = formatJsonHeader(&stack_buf, status, body.len) catch return;
    const total = std.math.add(usize, hdr.len, body.len) catch {
        _ = writer.writeAll(hdr);
        _ = writer.writeAll(body);
        return;
    };
    if (total <= stack_buf.len) {
        @memcpy(stack_buf[hdr.len..total], body);
        _ = writer.writeAll(stack_buf[0..total]);
        return;
    }
    if (a.alloc(u8, total)) |frame| {
        defer a.free(frame);
        @memcpy(frame[0..hdr.len], hdr);
        @memcpy(frame[hdr.len..total], body);
        _ = writer.writeAll(frame);
        return;
    } else |_| {}
    _ = writer.writeAll(hdr);
    _ = writer.writeAll(body);
}

pub fn parseContentLength(headers: []const u8) usize {
    var it = std.mem.splitSequence(u8, headers, "\r\n");
    while (it.next()) |line| {
        if (line.len >= 15 and std.ascii.eqlIgnoreCase(line[0..15], "content-length:")) {
            const val = std.mem.trim(u8, line[15..], " \t");
            return std.fmt.parseInt(usize, val, 10) catch 0;
        }
    }
    return 0;
}

pub fn hasCompleteBody(buf_len: usize, header_end: usize, content_len: usize) bool {
    return buf_len >= header_end and (buf_len - header_end) >= content_len;
}

pub fn sliceRequestBody(buf: []const u8, header_end: usize, content_len: usize) []const u8 {
    if (header_end >= buf.len) return &.{};
    const avail = buf.len - header_end;
    return buf[header_end .. header_end + @min(avail, content_len)];
}

const MockWriter = struct {
    a: std.mem.Allocator,
    writes: usize = 0,
    bytes: std.ArrayList(u8) = .empty,

    fn deinit(self: *MockWriter) void {
        self.bytes.deinit(self.a);
    }

    pub fn writeAll(self: *MockWriter, data: []const u8) bool {
        self.writes += 1;
        self.bytes.appendSlice(self.a, data) catch return false;
        return true;
    }
};

fn legacyWireBytes(a: std.mem.Allocator, status: u16, body: []const u8) ![]u8 {
    var hdr_buf: [256]u8 = undefined;
    const hdr = try formatJsonHeader(&hdr_buf, status, body.len);
    const out = try a.alloc(u8, hdr.len + body.len);
    @memcpy(out[0..hdr.len], hdr);
    @memcpy(out[hdr.len..], body);
    return out;
}

test "sendJsonWith coalesces small stack payloads into 1 write with 0 heap allocs" {
    const a = std.testing.allocator;
    var fail_alloc = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    for ([_]u16{ 200, 400, 404, 500 }) |st| {
        var mw = MockWriter{ .a = a };
        defer mw.deinit();
        const body = "{\"status\":\"ok\"}";
        sendJsonWith(fail_alloc.allocator(), &mw, st, body);
        try std.testing.expectEqual(@as(usize, 1), mw.writes);
        const want = try legacyWireBytes(a, st, body);
        defer a.free(want);
        try std.testing.expectEqualSlices(u8, want, mw.bytes.items);
    }
}

test "sendJsonWith coalesces >4KiB payloads via heap and falls back cleanly on OOM" {
    const a = std.testing.allocator;
    const big = try a.alloc(u8, 6000);
    defer a.free(big);
    @memset(big, 'x');
    const want = try legacyWireBytes(a, 200, big);
    defer a.free(want);

    var mw_heap = MockWriter{ .a = a };
    defer mw_heap.deinit();
    sendJsonWith(a, &mw_heap, 200, big);
    try std.testing.expectEqual(@as(usize, 1), mw_heap.writes);
    try std.testing.expectEqualSlices(u8, want, mw_heap.bytes.items);

    var oom = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    var mw_oom = MockWriter{ .a = a };
    defer mw_oom.deinit();
    sendJsonWith(oom.allocator(), &mw_oom, 200, big);
    try std.testing.expectEqual(@as(usize, 2), mw_oom.writes);
    try std.testing.expectEqualSlices(u8, want, mw_oom.bytes.items);
}

test "Content-Length helpers resist maxInt(usize) overflow and slice exact bodies" {
    const hdr = "POST /v1/completions HTTP/1.1\r\nContent-Length: 18446744073709551615\r\n\r\n{}";
    const he = std.mem.indexOf(u8, hdr, "\r\n\r\n").? + 4;
    const cl = parseContentLength(hdr[0 .. he - 4]);
    try std.testing.expectEqual(std.math.maxInt(usize), cl);
    try std.testing.expect(!hasCompleteBody(hdr.len, he, cl));
    try std.testing.expectEqualStrings("{}", sliceRequestBody(hdr, he, cl));

    const ok_hdr = "POST /v1/completions HTTP/1.1\r\ncontent-length: 5\r\n\r\nhelloEXTRA";
    const ok_he = std.mem.indexOf(u8, ok_hdr, "\r\n\r\n").? + 4;
    const ok_cl = parseContentLength(ok_hdr[0 .. ok_he - 4]);
    try std.testing.expectEqual(@as(usize, 5), ok_cl);
    try std.testing.expect(hasCompleteBody(ok_hdr.len, ok_he, ok_cl));
    try std.testing.expectEqualStrings("hello", sliceRequestBody(ok_hdr, ok_he, ok_cl));
}
