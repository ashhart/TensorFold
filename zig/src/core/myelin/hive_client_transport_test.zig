const std = @import("std");
const hive = @import("hive_client.zig");
const policy = @import("hive_client_url.zig");
const t = std.testing;
const Io = std.Io;
var active: *FakeIo = undefined;

const FakeIo = struct {
    response: []const u8 = "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}",
    offset: usize = 0,
    connects: usize = 0,
    closes: usize = 0,
    lookups: usize = 0,
    private_dns: bool = false,
    stall: bool = false,
    expire_on_close: bool = false,
    expired: std.atomic.Value(bool) = .init(false),
    finish_close: std.atomic.Value(bool) = .init(false),
    request: [4096]u8 = undefined,
    written: usize = 0,
    fn vtable() Io.VTable {
        var vt = t.io.vtable.*;
        vt.netLookup = lookup;
        vt.netConnectIp = connect;
        vt.netClose = close;
        vt.operate = operate;
        vt.now = now;
        return vt;
    }
    fn lookup(_: ?*anyopaque, host: Io.net.HostName, queue: *Io.Queue(Io.net.HostName.LookupResult), opts: Io.net.HostName.LookupOptions) Io.net.HostName.LookupError!void {
        defer queue.close(t.io);
        active.lookups += 1;
        const ip = Io.net.IpAddress.parse(host.bytes, opts.port) catch Io.net.IpAddress{ .ip4 = .{
            .bytes = if (active.private_dns) .{ 10, 0, 0, 1 } else .{ 8, 8, 8, 8 },
            .port = opts.port,
        } };
        queue.putOne(t.io, .{ .address = ip }) catch |err| return if (err == error.Canceled) error.Canceled else error.Unexpected;
    }
    fn connect(_: ?*anyopaque, ip: *const Io.net.IpAddress, _: Io.net.IpAddress.ConnectOptions) Io.net.IpAddress.ConnectError!Io.net.Socket {
        active.connects += 1;
        return .{ .handle = if (@typeInfo(Io.net.Socket.Handle) == .pointer) @ptrFromInt(16) else 16, .address = ip.* };
    }
    fn close(_: ?*anyopaque, sockets: []const Io.net.Socket) void {
        active.closes += sockets.len;
        if (active.expire_on_close) {
            active.expired.store(true, .release);
            while (!active.finish_close.load(.acquire)) std.atomic.spinLoopHint();
        }
    }
    fn now(ctx: ?*anyopaque, clock: Io.Clock) Io.Timestamp {
        const original = t.io.vtable.now(ctx, clock);
        if (clock == .awake and active.expired.load(.acquire)) {
            active.finish_close.store(true, .release);
            return .fromNanoseconds(original.toNanoseconds() + 1_000 * std.time.ns_per_s);
        }
        return original;
    }
    fn record(bytes: []const u8) void {
        const n = @min(bytes.len, active.request.len - active.written);
        @memcpy(active.request[active.written..][0..n], bytes[0..n]);
        active.written += n;
    }
    fn operate(ctx: ?*anyopaque, op: Io.Operation) Io.Cancelable!Io.Operation.Result {
        switch (op) {
            .net_write => |w| {
                record(w.header);
                var n = w.header.len;
                for (w.data, 0..) |bytes, i| {
                    const times = if (i + 1 == w.data.len) w.splat else 1;
                    for (0..times) |_| record(bytes);
                    n += bytes.len * times;
                }
                return .{ .net_write = n };
            },
            .net_read => |r| {
                if (active.stall) try t.io.sleep(.fromMilliseconds(10_000), .awake);
                var n: usize = 0;
                for (r.data) |buf| {
                    const count = @min(buf.len, active.response.len - active.offset);
                    @memcpy(buf[0..count], active.response[active.offset..][0..count]);
                    active.offset += count;
                    n += count;
                }
                return .{ .net_read = .{ .data_len = n } };
            },
            else => return t.io.vtable.operate(ctx, op),
        }
    }
};

fn adapter(vt: *const Io.VTable) hive.StdHttpTransport {
    return .{ .io = .{ .userdata = t.io.userdata, .vtable = vt } };
}

test "transport: real send validates URL, headers, timeout and concurrency before I/O" {
    var fake = FakeIo{};
    active = &fake;
    var vt = FakeIo.vtable();
    var transport = adapter(&vt);
    try t.expectError(error.UrlRefused, transport.transport().send(t.allocator, .{ .method = .GET, .url = "file:///x" }));
    try t.expectError(error.Timeout, transport.transport().send(t.allocator, .{ .method = .GET, .url = "http://localhost", .timeout_ms = 0 }));
    try t.expectError(error.InvalidAuthorization, transport.transport().send(t.allocator, .{ .method = .GET, .url = "http://localhost", .authorization = "bad\r\nheader" }));
    vt.concurrent = Io.failingConcurrent;
    try t.expectError(error.TransportFailure, transport.transport().send(t.allocator, .{ .method = .GET, .url = "http://localhost" }));
    try t.expectEqual(@as(usize, 0), fake.connects);
    try t.expectEqual(@as(usize, 0), fake.lookups);
}

test "transport: private DNS answers are rejected before TLS or any connection" {
    var fake = FakeIo{ .private_dns = true };
    active = &fake;
    const vt = FakeIo.vtable();
    var transport = adapter(&vt);
    try t.expectError(error.UrlRefused, transport.transport().send(t.allocator, .{ .method = .GET, .url = "https://hive.example.org" }));
    try t.expectEqual(@as(usize, 0), fake.connects);
    try t.expectEqual(@as(usize, 1), fake.lookups);
}

test "transport: std.http serializes Host and authorization without following a redirect" {
    var fake = FakeIo{};
    active = &fake;
    const vt = FakeIo.vtable();
    var transport = adapter(&vt);
    var response = try transport.transport().send(t.allocator, .{
        .method = .POST,
        .url = "HTTP://LOCALHOST:8787/v1/votes",
        .body = "{}",
        .content_type = "application/json",
        .authorization = "Bearer fixture-token",
    });
    defer response.deinit(t.allocator);
    try t.expectEqual(@as(u16, 200), response.status);
    try t.expectEqualStrings("{}", response.body);
    const wire = fake.request[0..fake.written];
    try t.expect(std.mem.indexOf(u8, wire, "POST /v1/votes HTTP/1.1") != null);
    try t.expect(std.mem.indexOf(u8, wire, "LOCALHOST:8787") != null);
    try t.expect(std.mem.indexOf(u8, wire, "Bearer fixture-token") != null);
    fake = .{ .response = "HTTP/1.1 302 Found\r\nLocation: https://other.example\r\nContent-Length: 999999999\r\n\r\n" };
    try t.expectError(error.RedirectRefused, transport.transport().send(t.allocator, .{ .method = .GET, .url = "http://localhost" }));
    try t.expectEqual(@as(usize, 1), fake.connects);
    try t.expectEqual(fake.connects, fake.closes);
}

test "transport: early content-length and streamed body caps are enforced by real adapter" {
    var fake = FakeIo{ .response = "HTTP/1.1 200 OK\r\nContent-Length: 999999999\r\n\r\n" };
    active = &fake;
    const vt = FakeIo.vtable();
    var transport = adapter(&vt);
    try t.expectError(error.ResponseTooLarge, transport.transport().send(t.allocator, .{ .method = .GET, .url = "http://localhost" }));
    try t.expectEqual(fake.connects, fake.closes);
    const header = "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n";
    const huge = try t.allocator.alloc(u8, header.len + hive.max_response_bytes + 1);
    defer t.allocator.free(huge);
    @memcpy(huge[0..header.len], header);
    @memset(huge[header.len..], 'x');
    fake = .{ .response = huge[0 .. header.len + hive.max_response_bytes] };
    var exact = try transport.transport().send(t.allocator, .{ .method = .GET, .url = "http://localhost" });
    defer exact.deinit(t.allocator);
    try t.expectEqual(hive.max_response_bytes, exact.body.len);
    fake = .{ .response = huge };
    try t.expectError(error.ResponseTooLarge, transport.transport().send(t.allocator, .{ .method = .GET, .url = "http://localhost" }));
    try t.expectEqual(fake.connects, fake.closes);
    const chunked = try std.fmt.allocPrint(t.allocator, "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{x}\r\n{s}\r\n0\r\n\r\n", .{ huge.len - header.len, huge[header.len..] });
    defer t.allocator.free(chunked);
    fake = .{ .response = chunked };
    try t.expectError(error.ResponseTooLarge, transport.transport().send(t.allocator, .{ .method = .GET, .url = "http://localhost" }));
    try t.expectEqual(fake.connects, fake.closes);
}

test "transport: deadline cancels blocked I/O and frees a response completed at timeout" {
    var fake = FakeIo{ .stall = true };
    active = &fake;
    const vt = FakeIo.vtable();
    var transport = adapter(&vt);
    try t.expectError(error.Timeout, transport.transport().send(t.allocator, .{ .method = .GET, .url = "http://localhost", .timeout_ms = 10 }));
    try t.expectEqual(fake.connects, fake.closes);
    fake = .{ .expire_on_close = true };
    try t.expectError(error.Timeout, transport.transport().send(t.allocator, .{ .method = .GET, .url = "http://localhost" }));
    try t.expectEqual(fake.connects, fake.closes);
}

test "transport: address policy rejects all special address families and private DNS loopback" {
    var fake = FakeIo{};
    active = &fake;
    const vt = FakeIo.vtable();
    const io = Io{ .userdata = t.io.userdata, .vtable = &vt };
    const ip = try policy.resolve(io, "hive.example.org", 443);
    try t.expectEqualSlices(u8, &.{ 8, 8, 8, 8 }, &ip.ip4.bytes);
    for ([_][]const u8{ "https://[::100:1]", "https://[2002:7f00:1::]", "https://metadata.google.internal", "https://sub.localhost" }) |url| try t.expect(!hive.urlAllowed(url));
    try t.expect(!policy.addressAllowed(.{ .ip4 = .loopback(443) }, false));
    try t.expect(policy.addressAllowed(.{ .ip4 = .loopback(443) }, true));
}

fn allocationCase(a: std.mem.Allocator, raw: []const u8, expected: ?hive.ClientError) !void {
    var fake = FakeIo{ .response = raw };
    active = &fake;
    const vt = FakeIo.vtable();
    var transport = adapter(&vt);
    var response = transport.transport().send(a, .{ .method = .GET, .url = "http://localhost" }) catch |err| {
        try t.expectEqual(fake.connects, fake.closes);
        if (expected != null and err == expected.?) return;
        return err;
    };
    defer response.deinit(a);
    try t.expect(expected == null);
    try t.expectEqual(fake.connects, fake.closes);
}

test "transport: allocator failure sweeps release real HTTP client buffers and sockets" {
    for ([_]struct { []const u8, ?hive.ClientError }{
        .{ "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}", null },
        .{ "HTTP/1.1 302 Found\r\nLocation: https://other.example\r\nContent-Length: 0\r\n\r\n", error.RedirectRefused },
        .{ "HTTP/1.1 200 OK\r\nContent-Length: 999999999\r\n\r\n", error.ResponseTooLarge },
    }) |case| {
        var stable = t.FailingAllocator.init(t.allocator, .{ .resize_fail_index = 0 });
        try t.checkAllAllocationFailures(stable.allocator(), allocationCase, case);
        try t.expectEqual(stable.allocated_bytes, stable.freed_bytes);
    }
}
