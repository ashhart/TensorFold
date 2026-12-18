//! Request framing reads: the incremental terminator search frames exactly as the full rescan did, in linear time.
const std = @import("std");
const frame = @import("server_http_frame.zig");
const FramedRequest = frame.FramedRequest;
const ReadRequestError = frame.ReadRequestError;
const RequestHead = frame.RequestHead;
const hasCompleteBody = frame.hasCompleteBody;
const parseRequestHead = frame.parseRequestHead;

// readRequestWith as it was before the incremental search, kept verbatim as the exactness reference.
fn legacyRead(
    a: std.mem.Allocator,
    reader: anytype,
    req_buf: *std.ArrayList(u8),
    max_bytes: usize,
) ReadRequestError!?FramedRequest {
    var chunk: [8192]u8 = undefined;
    var header_end: ?usize = null;
    var req_head: ?RequestHead = null;

    while (true) {
        const n = reader.readSome(&chunk);
        if (n == 0) break;
        try req_buf.appendSlice(a, chunk[0..n]);
        if (header_end == null) {
            if (std.mem.indexOf(u8, req_buf.items, "\r\n\r\n")) |pos| {
                header_end = pos + 4;
                req_head = try parseRequestHead(req_buf.items[0..pos], max_bytes);
            }
        }
        if (header_end) |he| {
            if (hasCompleteBody(req_buf.items.len, he, req_head.?.content_length)) break;
        }
        if (req_buf.items.len > max_bytes) return error.RequestTooLarge;
    }

    const he = header_end orelse return null;
    const head = req_head orelse return null;
    return .{ .head = head, .header_end = he };
}

/// Hands out `data` in chunk sizes drawn from a seeded generator, so two readers with one seed split it identically.
const ChunkReader = struct {
    data: []const u8,
    pos: usize = 0,
    prng: std.Random.DefaultPrng,
    max_step: usize,

    fn init(data: []const u8, seed: u64, max_step: usize) ChunkReader {
        return .{ .data = data, .prng = std.Random.DefaultPrng.init(seed), .max_step = max_step };
    }

    pub fn readSome(self: *ChunkReader, dst: []u8) usize {
        if (self.pos >= self.data.len) return 0;
        const step = 1 + self.prng.random().uintLessThan(usize, self.max_step);
        const n = @min(@min(dst.len, step), self.data.len - self.pos);
        @memcpy(dst[0..n], self.data[self.pos .. self.pos + n]);
        self.pos += n;
        return n;
    }
};

fn expectSameFraming(a: std.mem.Allocator, wire: []const u8, seed: u64, max_step: usize, max_bytes: usize) !void {
    var want_buf: std.ArrayList(u8) = .empty;
    defer want_buf.deinit(a);
    var got_buf: std.ArrayList(u8) = .empty;
    defer got_buf.deinit(a);
    var want_reader = ChunkReader.init(wire, seed, max_step);
    var got_reader = ChunkReader.init(wire, seed, max_step);
    const want = legacyRead(a, &want_reader, &want_buf, max_bytes);
    const got = frame.readRequestWith(a, &got_reader, &got_buf, max_bytes);
    try std.testing.expectEqualDeep(want, got);
    try std.testing.expectEqualSlices(u8, want_buf.items, got_buf.items);
    try std.testing.expectEqual(want_reader.pos, got_reader.pos);
}

test "request read: a terminator split at every read boundary frames as before" {
    const a = std.testing.allocator;
    const wire = "POST /v1/completions?x=1 HTTP/1.1\r\nHost: h\r\nContent-Length: 4\r\n\r\nbody";
    for (1..12) |step| {
        for (0..8) |seed| try expectSameFraming(a, wire, seed, step, frame.max_request_bytes);
    }
    for ([_][]const u8{ "\r\n\r\n", "\r\n\r", "GET / HTTP/1.1\r\n\r\n", "GET / HTTP/1.1\r\n\r\n\r\n\r\n", "" }) |w| {
        for (1..6) |step| try expectSameFraming(a, w, step, step, frame.max_request_bytes);
    }
}

test "request read: random wires, chunkings and size limits frame exactly as the full rescan did" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x4EAD_2026);
    const rng = prng.random();
    const heads = [_][]const u8{
        "POST /v1/chat/completions HTTP/1.1\r\nContent-Length: 3\r\n",
        "GET /health HTTP/1.1\r\nHost: x\r\n",
        "POST /v1/completions HTTP/1.1\r\nContent-Length: 2\r\nContent-Length: 3\r\n",
        "POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n",
        "BROKEN\r\n",
    };
    const noise = "\r\n a:b\r";
    var wire: std.ArrayList(u8) = .empty;
    defer wire.deinit(a);
    for (0..3000) |_| {
        wire.clearRetainingCapacity();
        try wire.appendSlice(a, heads[rng.uintLessThan(usize, heads.len)]);
        for (0..rng.uintLessThan(usize, 96)) |_| try wire.append(a, noise[rng.uintLessThan(usize, noise.len)]);
        if (rng.boolean()) try wire.appendSlice(a, "\r\n\r\nabcdef\r\n\r\n");
        const max_bytes = 16 + rng.uintLessThan(usize, 256);
        try expectSameFraming(a, wire.items, rng.int(u64), 1 + rng.uintLessThan(usize, 24), max_bytes);
    }
}

fn nowNs() i128 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(i128, ts.sec) * std.time.ns_per_s + ts.nsec;
}

test "request read: a 256 KiB head arriving 16 bytes at a time frames within a linear time budget" {
    const a = std.testing.allocator;
    const prefix = "POST /v1/completions HTTP/1.1\r\nX-Pad: ";
    const wire = try a.alloc(u8, 256 * 1024);
    defer a.free(wire);
    @memset(wire, 'a');
    @memcpy(wire[0..prefix.len], prefix);
    @memcpy(wire[wire.len - 4 ..], "\r\n\r\n");
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    var reader = ChunkReader.init(wire, 0, 1);
    reader.max_step = 16;
    const t0 = nowNs();
    const framed = (try frame.readRequestWith(a, &reader, &buf, frame.max_request_bytes)) orelse return error.TestUnexpectedResult;
    try std.testing.expect(nowNs() - t0 < 1000 * std.time.ns_per_ms);
    try std.testing.expectEqual(wire.len, framed.header_end);
}

test "request read: a trickling client past the overall receive deadline fails with RequestTimeout" {
    const a = std.testing.allocator;
    const FakeClock = struct {
        ms: f64 = 0.0,
        step: f64,
        fn now(self: *@This()) f64 {
            const cur = self.ms;
            self.ms += self.step;
            return cur;
        }
    };
    const wire = "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: 8\r\n\r\n12345678";

    var slow_buf: std.ArrayList(u8) = .empty;
    defer slow_buf.deinit(a);
    var slow_reader = ChunkReader.init(wire, 0, 1);
    var slow_clock: FakeClock = .{ .step = 100.0 };
    try std.testing.expectError(
        error.RequestTimeout,
        frame.readRequestWithDeadline(a, &slow_reader, &slow_buf, frame.max_request_bytes, 250.0, &slow_clock, FakeClock.now),
    );

    var fast_buf: std.ArrayList(u8) = .empty;
    defer fast_buf.deinit(a);
    var fast_reader = ChunkReader.init(wire, 0, 16);
    var fast_clock: FakeClock = .{ .step = 10.0 };
    const framed = (try frame.readRequestWithDeadline(a, &fast_reader, &fast_buf, frame.max_request_bytes, 5000.0, &fast_clock, FakeClock.now)) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("12345678", framed.body(fast_buf.items));
}
