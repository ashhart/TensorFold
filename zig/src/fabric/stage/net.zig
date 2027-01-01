//! TCP for the stage link on Linux and macOS: listen on one address, connect and accept with deadlines, whole sends.
const std = @import("std");
const c = std.c;
const posix = std.posix;

pub const Fd = c.fd_t;

pub const Error = error{ SocketFailed, AddressUnresolved, AddressInUse, WildcardAddress, Timeout, Closed };

/// MSG_NOSIGNAL where the platform has it; macOS sets SO_NOSIGPIPE on the socket instead.
const nosignal: u32 = if (@hasDecl(posix.MSG, "NOSIGNAL")) posix.MSG.NOSIGNAL else 0;

pub fn nowNs() u64 {
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

pub fn sleepNs(ns: u64) void {
    var ts: c.timespec = .{ .sec = @intCast(ns / std.time.ns_per_s), .nsec = @intCast(ns % std.time.ns_per_s) };
    while (c.nanosleep(&ts, &ts) != 0) {}
}

/// No Nagle (a decode row is one small frame), keepalive (a vanished host fails a read), no SIGPIPE on a dead peer.
fn tune(fd: Fd) void {
    const one: c_int = 1;
    _ = c.setsockopt(fd, posix.IPPROTO.TCP, posix.TCP.NODELAY, &one, @sizeOf(c_int));
    _ = c.setsockopt(fd, posix.SOL.SOCKET, posix.SO.KEEPALIVE, &one, @sizeOf(c_int));
    if (@hasDecl(posix.SO, "NOSIGPIPE")) _ = c.setsockopt(fd, posix.SOL.SOCKET, posix.SO.NOSIGPIPE, &one, @sizeOf(c_int));
    const idle: c_int = 30;
    const intvl: c_int = 10;
    const cnt: c_int = 6;
    _ = c.setsockopt(fd, posix.IPPROTO.TCP, (if (@hasDecl(posix.TCP, "KEEPIDLE")) posix.TCP.KEEPIDLE else posix.TCP.KEEPALIVE), &idle, @sizeOf(c_int));
    _ = c.setsockopt(fd, posix.IPPROTO.TCP, posix.TCP.KEEPINTVL, &intvl, @sizeOf(c_int));
    _ = c.setsockopt(fd, posix.IPPROTO.TCP, posix.TCP.KEEPCNT, &cnt, @sizeOf(c_int));
}

/// A link never blocks in send or recv: macOS ignores MSG_DONTWAIT on a blocking socket, so a stalled peer hung a send.
fn nonBlocking(fd: Fd) bool {
    const flags = c.fcntl(fd, posix.F.GETFL);
    return flags >= 0 and c.fcntl(fd, posix.F.SETFL, flags | @as(c_int, @bitCast(posix.O{ .NONBLOCK = true }))) >= 0;
}

fn closeOnExec(fd: Fd) void {
    _ = c.fcntl(fd, posix.F.SETFD, @as(c_int, posix.FD_CLOEXEC));
}

/// The IPv4 address `host` names, in network order.
fn resolve(host: []const u8) Error!u32 {
    var name: [256]u8 = undefined;
    if (host.len >= name.len) return error.AddressUnresolved;
    @memcpy(name[0..host.len], host);
    name[host.len] = 0;
    const hints: c.addrinfo = .{ .flags = .{}, .family = posix.AF.INET, .socktype = posix.SOCK.STREAM, .protocol = 0, .addrlen = 0, .addr = null, .canonname = null, .next = null };
    var res: ?*c.addrinfo = null;
    if (@backingInt(c.getaddrinfo(name[0..host.len :0], null, &hints, &res)) != 0) return error.AddressUnresolved;
    defer c.freeaddrinfo(res.?);
    const in: *const posix.sockaddr.in = @ptrCast(@alignCast(res.?.addr.?));
    return in.addr;
}

/// A listening socket on `host`'s address only (never every interface), at `port` (0: the kernel picks one).
pub fn listen(host: []const u8, at: u16) Error!Fd {
    const ip = try resolve(host);
    if (ip == 0) return error.WildcardAddress; // 0.0.0.0 would listen on every interface
    const fd = c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketFailed;
    closeOnExec(fd);
    errdefer _ = c.close(fd);
    const one: c_int = 1;
    _ = c.setsockopt(fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, &one, @sizeOf(c_int));
    var addr: posix.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, at), .addr = ip };
    if (c.bind(fd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) != 0) return error.AddressInUse;
    if (c.listen(fd, 8) != 0) return error.SocketFailed;
    return fd;
}

/// The port a listening socket holds.
pub fn port(fd: Fd) Error!u16 {
    var addr: posix.sockaddr.in = undefined;
    var len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    if (c.getsockname(fd, @ptrCast(&addr), &len) != 0) return error.SocketFailed;
    return std.mem.bigToNative(u16, addr.port);
}

/// One connection before `deadline` (monotonic ns).
pub fn accept(fd: Fd, deadline: u64) Error!Fd {
    while (true) {
        try wait(fd, posix.POLL.IN, deadline);
        const conn = c.accept(fd, null, null);
        if (conn >= 0) {
            closeOnExec(conn);
            if (!nonBlocking(conn)) {
                _ = c.close(conn);
                return error.SocketFailed;
            }
            tune(conn);
            return conn;
        }
    }
}

pub const Ready = enum { accept, watch };

/// Waits until `listener` has a pending connection or `watch` is readable/hung up, or returns `error.Timeout`.
pub fn waitAcceptOrWatch(listener: Fd, watch: Fd, deadline: u64) Error!Ready {
    while (true) {
        const now = nowNs();
        if (now >= deadline) return error.Timeout;
        var p = [_]c.pollfd{
            .{ .fd = listener, .events = posix.POLL.IN, .revents = 0 },
            .{ .fd = watch, .events = posix.POLL.IN, .revents = 0 },
        };
        const ms: c_int = @intCast(@min((deadline - now) / std.time.ns_per_ms + 1, 1000));
        if (c.poll(&p, 2, ms) <= 0) continue;
        if (p[0].revents != 0) return .accept;
        if (p[1].revents != 0) return .watch;
    }
}

/// Non-blocking accept when `listener` is already ready; returns null on EAGAIN/EINTR.
pub fn tryAccept(fd: Fd) Error!?Fd {
    const conn = c.accept(fd, null, null);
    if (conn >= 0) {
        closeOnExec(conn);
        if (!nonBlocking(conn)) {
            _ = c.close(conn);
            return error.SocketFailed;
        }
        tune(conn);
        return conn;
    }
    const e = posix.errno(conn);
    if (e == .AGAIN or e == .INTR or e == .CONNABORTED) return null;
    return error.SocketFailed;
}

/// Non-blocking read of up to `out.len` bytes; returns 0 if none ready, `error.Closed` on EOF or error.
pub fn tryRecv(fd: Fd, out: []u8) Error!usize {
    const n = c.recv(fd, out.ptr, out.len, posix.MSG.DONTWAIT);
    if (n > 0) return @intCast(n);
    if (n < 0 and (posix.errno(n) == .INTR or posix.errno(n) == .AGAIN)) return 0;
    return error.Closed;
}

/// Non-blocking send of what the socket takes now, without SIGPIPE; returns 0 if it takes nothing.
pub fn trySend(fd: Fd, bytes: []const u8) Error!usize {
    const n = c.send(fd, bytes.ptr, bytes.len, nosignal | posix.MSG.DONTWAIT);
    if (n > 0) return @intCast(n);
    if (n < 0 and (posix.errno(n) == .INTR or posix.errno(n) == .AGAIN)) return 0;
    return error.Closed;
}

/// Connects to `host:port`, retrying every 50 ms (the peer may not listen yet) until `deadline`.
pub fn connect(host: []const u8, to: u16, deadline: u64) Error!Fd {
    const ip = try resolve(host);
    var addr: posix.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, to), .addr = ip };
    while (true) {
        const fd = c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
        if (fd < 0) return error.SocketFailed;
        closeOnExec(fd);
        if (connectBefore(fd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in), deadline)) {
            tune(fd);
            return fd;
        }
        _ = c.close(fd);
        if (nowNs() >= deadline) return error.Timeout;
        sleepNs(50 * std.time.ns_per_ms);
    }
}

/// Connects without blocking; the socket stays non-blocking for `sendAll` and `recvExact`.
fn connectBefore(fd: Fd, address: *const posix.sockaddr, len: posix.socklen_t, deadline: u64) bool {
    if (!nonBlocking(fd)) return false;
    const rc = c.connect(fd, address, len);
    if (rc == 0) return true;
    if (posix.errno(rc) != .INPROGRESS) return false;
    wait(fd, posix.POLL.OUT, deadline) catch return false;
    var err: c_int = 0;
    var size: posix.socklen_t = @sizeOf(c_int);
    return c.getsockopt(fd, posix.SOL.SOCKET, posix.SO.ERROR, @ptrCast(&err), &size) == 0 and err == 0;
}

/// Until `fd` is ready for `events`, or `error.Timeout` at `deadline`; a hung-up peer counts as ready (the read fails).
fn wait(fd: Fd, events: i16, deadline: u64) Error!void {
    while (true) {
        const now = nowNs();
        if (now >= deadline) return error.Timeout;
        var p = [_]c.pollfd{.{ .fd = fd, .events = events, .revents = 0 }};
        const ms: c_int = @intCast(@min((deadline - now) / std.time.ns_per_ms + 1, 1000));
        if (c.poll(&p, 1, ms) > 0) return;
    }
}

const Step = union(enum) { bytes: usize, retry, would_block, closed };

fn classifyTransfer(n: isize) Step {
    if (n > 0) return .{ .bytes = @intCast(n) };
    if (n < 0) {
        const err = posix.errno(n);
        if (err == .INTR) return .retry;
        if (err == .AGAIN) return .would_block;
    }
    return .closed;
}

/// Opportunistic non-blocking loop: checks deadline before each transfer and skips poll() when ready.
fn sendAllWith(ctx: anytype, bytes: []const u8) Error!void {
    var at: usize = 0;
    while (at < bytes.len) {
        if (ctx.expired()) return error.Timeout;
        switch (ctx.step(bytes[at..])) {
            .bytes => |n| at += n,
            .retry => continue,
            .would_block => try ctx.waitReady(),
            .closed => return error.Closed,
        }
    }
}

fn recvExactWith(ctx: anytype, out: []u8) Error!void {
    var at: usize = 0;
    while (at < out.len) {
        if (ctx.expired()) return error.Timeout;
        switch (ctx.step(out[at..])) {
            .bytes => |n| at += n,
            .retry => continue,
            .would_block => try ctx.waitReady(),
            .closed => return error.Closed,
        }
    }
}

/// Every byte of `bytes` before `deadline`, or `error.Closed` when the peer is gone.
pub fn sendAll(fd: Fd, bytes: []const u8, deadline: u64) Error!void {
    const Ops = struct {
        fd: Fd,
        deadline: u64,
        fn expired(o: @This()) bool {
            return nowNs() >= o.deadline;
        }
        fn step(o: @This(), slice: []const u8) Step {
            return classifyTransfer(c.send(o.fd, slice.ptr, slice.len, nosignal | posix.MSG.DONTWAIT));
        }
        fn waitReady(o: @This()) Error!void {
            return wait(o.fd, posix.POLL.OUT, o.deadline);
        }
    };
    return sendAllWith(Ops{ .fd = fd, .deadline = deadline }, bytes);
}

/// Fills `out` before `deadline`, or `error.Closed` at the end of the stream.
pub fn recvExact(fd: Fd, out: []u8, deadline: u64) Error!void {
    const Ops = struct {
        fd: Fd,
        deadline: u64,
        fn expired(o: @This()) bool {
            return nowNs() >= o.deadline;
        }
        fn step(o: @This(), slice: []u8) Step {
            return classifyTransfer(c.recv(o.fd, slice.ptr, slice.len, posix.MSG.DONTWAIT));
        }
        fn waitReady(o: @This()) Error!void {
            return wait(o.fd, posix.POLL.IN, o.deadline);
        }
    };
    return recvExactWith(Ops{ .fd = fd, .deadline = deadline }, out);
}

/// Ends the stream both ways, the descriptor kept: the peer sees `error.Closed`, and `close` still frees it.
pub fn hangUp(fd: Fd) void {
    _ = c.shutdown(fd, posix.SHUT.RDWR);
}

pub fn close(fd: Fd) void {
    hangUp(fd);
    _ = c.close(fd);
}

test "stage net: a listener on loopback trades bytes, times out and sees the hang-up" {
    const l = try listen("127.0.0.1", 0);
    defer close(l);
    const deadline = nowNs() + 5 * std.time.ns_per_s;
    const a = try connect("127.0.0.1", try port(l), deadline);
    const b = try accept(l, deadline);
    defer close(b);
    try sendAll(a, "hello", deadline);
    var got: [5]u8 = undefined;
    try recvExact(b, &got, deadline);
    try std.testing.expectEqualStrings("hello", &got);
    try std.testing.expectError(error.Timeout, recvExact(b, &got, nowNs() + 20 * std.time.ns_per_ms));
    close(a);
    try std.testing.expectError(error.Closed, recvExact(b, &got, deadline));
}

test "stage net: an unknown host is refused, and a connect with no listener times out" {
    try std.testing.expectError(error.AddressUnresolved, listen("no-such-host.invalid", 0));
    try std.testing.expectError(error.WildcardAddress, listen("0.0.0.0", 0));
    const l = try listen("127.0.0.1", 0);
    const free = try port(l);
    close(l);
    try std.testing.expectError(error.Timeout, connect("127.0.0.1", free, nowNs() + 120 * std.time.ns_per_ms));
}

test "stage net: opportunistic sendAllWith and recvExactWith honor expired deadlines and skip poll when ready" {
    const t = std.testing;
    const MockSend = struct {
        script: []const Step,
        idx: usize = 0,
        waits: usize = 0,
        now_ns: u64 = 0,
        deadline_ns: u64 = 1_000,
        step_ns: u64 = 0,
        timeout_on_wait: bool = false,
        fn expired(m: *@This()) bool {
            const cur = m.now_ns;
            m.now_ns += m.step_ns;
            return cur >= m.deadline_ns;
        }
        fn step(m: *@This(), _: []const u8) Step {
            const s = m.script[m.idx];
            m.idx += 1;
            return s;
        }
        fn waitReady(m: *@This()) Error!void {
            m.waits += 1;
            if (m.timeout_on_wait) return error.Timeout;
        }
    };
    const MockRecv = struct {
        script: []const Step,
        idx: usize = 0,
        waits: usize = 0,
        now_ns: u64 = 0,
        deadline_ns: u64 = 1_000,
        step_ns: u64 = 0,
        fill: u8 = 0x5a,
        fn expired(m: *@This()) bool {
            const cur = m.now_ns;
            m.now_ns += m.step_ns;
            return cur >= m.deadline_ns;
        }
        fn step(m: *@This(), slice: []u8) Step {
            const s = m.script[m.idx];
            m.idx += 1;
            if (s == .bytes) @memset(slice[0..s.bytes], m.fill);
            return s;
        }
        fn waitReady(m: *@This()) Error!void {
            m.waits += 1;
        }
    };

    // 1. Ready multi-chunk send completes with zero poll waits.
    var s_ready: MockSend = .{ .script = &.{ .{ .bytes = 3 }, .{ .bytes = 5 } } };
    try sendAllWith(&s_ready, "12345678");
    try t.expectEqual(@as(usize, 0), s_ready.waits);

    // 2. EAGAIN triggers exactly one waitReady, EINTR retries without waiting.
    var s_block: MockSend = .{ .script = &.{ .would_block, .retry, .{ .bytes = 4 } } };
    try sendAllWith(&s_block, "abcd");
    try t.expectEqual(@as(usize, 1), s_block.waits);

    // 3. Expired deadline on a ready transport returns Timeout before any transfer.
    var s_expired: MockSend = .{ .script = &.{.{ .bytes = 4 }}, .now_ns = 1_000, .deadline_ns = 1_000 };
    try t.expectError(error.Timeout, sendAllWith(&s_expired, "abcd"));
    try t.expectEqual(@as(usize, 0), s_expired.idx);
    try t.expectEqual(@as(usize, 0), s_expired.waits);

    // 4. Deadline expiring between ready chunks returns Timeout before the next chunk.
    var s_mid_exp: MockSend = .{ .script = &.{ .{ .bytes = 2 }, .{ .bytes = 2 } }, .now_ns = 900, .deadline_ns = 1_000, .step_ns = 200 };
    try t.expectError(error.Timeout, sendAllWith(&s_mid_exp, "abcd"));
    try t.expectEqual(@as(usize, 1), s_mid_exp.idx);
    try t.expectEqual(@as(usize, 0), s_mid_exp.waits);

    // 5. Timeout on wait and closed propagate cleanly.
    var s_timeout: MockSend = .{ .script = &.{.would_block}, .timeout_on_wait = true };
    try t.expectError(error.Timeout, sendAllWith(&s_timeout, "x"));
    var s_closed: MockSend = .{ .script = &.{.closed} };
    try t.expectError(error.Closed, sendAllWith(&s_closed, "x"));

    // 6. Recv honors expired deadline on ready transport and skips poll on valid arrival.
    var buf: [6]u8 = @splat(0);
    var r_expired: MockRecv = .{ .script = &.{.{ .bytes = 6 }}, .now_ns = 2_000, .deadline_ns = 1_000 };
    try t.expectError(error.Timeout, recvExactWith(&r_expired, &buf));
    try t.expectEqual(@as(usize, 0), r_expired.idx);
    try t.expectEqual(@as(usize, 0), r_expired.waits);

    var r_ready: MockRecv = .{ .script = &.{ .{ .bytes = 2 }, .would_block, .{ .bytes = 4 } } };
    try recvExactWith(&r_ready, &buf);
    try t.expectEqual(@as(usize, 1), r_ready.waits);
    try t.expect(std.mem.allEqual(u8, &buf, 0x5a));
}
