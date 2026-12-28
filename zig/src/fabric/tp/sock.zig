//! TCP for the bootstrap and the fate channel: listen, accept and connect with deadlines, whole sends and receives.
const std = @import("std");
const c = std.c;
const posix = std.posix;
const sealed = @import("sealed.zig");
const auth = @import("sys").rank_auth;
/// MSG_MORE on Linux: what follows leaves in the same segment.
const more: u32 = 0x8000;

pub const Fd = c.fd_t;

pub const Error = error{ SocketFailed, AddressUnresolved, AddressInUse, AddressNotLocal, Timeout, Closed, Interrupted };

pub fn nowNs() u64 {
    var ts: c.timespec = undefined;
    _ = c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

pub fn sleepNs(ns: u64) void {
    var ts: c.timespec = .{ .sec = @intCast(ns / std.time.ns_per_s), .nsec = @intCast(ns % std.time.ns_per_s) };
    while (c.nanosleep(&ts, &ts) != 0) {}
}

/// TCP_NODELAY (frames are tiny and latency matters) and keepalive (a vanished host fails a read in ~90 s, not never).
fn tune(fd: Fd) void {
    const one: c_int = 1;
    _ = c.setsockopt(fd, posix.IPPROTO.TCP, posix.TCP.NODELAY, &one, @sizeOf(c_int));
    _ = c.setsockopt(fd, posix.SOL.SOCKET, posix.SO.KEEPALIVE, &one, @sizeOf(c_int));
    const idle: c_int = 30;
    const intvl: c_int = 10;
    const cnt: c_int = 6;
    _ = c.setsockopt(fd, posix.IPPROTO.TCP, (if (@hasDecl(posix.TCP, "KEEPIDLE")) posix.TCP.KEEPIDLE else posix.TCP.KEEPALIVE), &idle, @sizeOf(c_int));
    _ = c.setsockopt(fd, posix.IPPROTO.TCP, posix.TCP.KEEPINTVL, &intvl, @sizeOf(c_int));
    _ = c.setsockopt(fd, posix.IPPROTO.TCP, posix.TCP.KEEPCNT, &cnt, @sizeOf(c_int));
}

/// Rank 0's listening socket on `host` (one of this machine's IPv4 addresses; "0.0.0.0": all of them) at `port`.
pub fn listen(host: []const u8, port: u16) Error!Fd {
    var addr = try resolve(host, port);
    const fd = c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (fd < 0) return error.SocketFailed;
    _ = c.fcntl(fd, posix.F.SETFD, @as(c_int, posix.FD_CLOEXEC));
    errdefer _ = c.close(fd);
    const one: c_int = 1;
    _ = c.setsockopt(fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, &one, @sizeOf(c_int));
    if (c.bind(fd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in)) != 0)
        return if (posix.errno(-1) == .ADDRNOTAVAIL) error.AddressNotLocal else error.AddressInUse;
    if (c.listen(fd, 64) != 0) return error.SocketFailed;
    return fd;
}

/// `host`'s first IPv4 address at `port`, as `connect` resolves it.
fn resolve(host: []const u8, port: u16) Error!posix.sockaddr.in {
    var name: [256]u8 = undefined;
    if (host.len >= name.len) return error.AddressUnresolved;
    @memcpy(name[0..host.len], host);
    name[host.len] = 0;
    const hints: c.addrinfo = .{ .flags = .{}, .family = posix.AF.INET, .socktype = posix.SOCK.STREAM, .protocol = 0, .addrlen = 0, .addr = null, .canonname = null, .next = null };
    var res: ?*c.addrinfo = null;
    if (@backingInt(c.getaddrinfo(name[0..host.len :0], null, &hints, &res)) != 0) return error.AddressUnresolved;
    defer c.freeaddrinfo(res.?);
    var addr: posix.sockaddr.in = @as(*const posix.sockaddr.in, @ptrCast(@alignCast(res.?.addr.?))).*;
    addr.port = std.mem.nativeToBig(u16, port);
    return addr;
}

/// Where rank 0 listens; `fallback`: every interface, because `master` was loopback without being written as one.
pub const Listen = struct { host: []const u8, fallback: bool = false };

/// TF_TP_LISTEN (`given`) as given, unresolved; else `master` as `pick` decides from its resolved address.
pub fn listenHost(given: ?[]const u8, master: []const u8) Error!Listen {
    if (given) |l| return .{ .host = l };
    return pick(master, (try resolve(master, 0)).addr);
}

/// `master`, unless its address `addr` (network order) is loopback while `master` names no loopback itself.
pub fn pick(master: []const u8, addr: u32) Listen {
    const looped = std.mem.toBytes(addr)[0] == 127;
    const written = std.mem.eql(u8, master, "localhost") or std.mem.startsWith(u8, master, "127.");
    return if (looped and !written) .{ .host = "0.0.0.0", .fallback = true } else .{ .host = master };
}

/// One connection before `deadline_ns` (monotonic).
pub fn accept(fd: Fd, deadline_ns: u64) Error!Fd {
    while (true) {
        try waitReadable(fd, deadline_ns);
        const conn = c.accept(fd, null, null);
        if (conn >= 0) {
            sealed.drop(conn); // a new socket is sealed by its own proof, never by the one its number named before
            _ = c.fcntl(conn, posix.F.SETFD, @as(c_int, posix.FD_CLOEXEC));
            tune(conn);
            return conn;
        }
    }
}

/// A connection the rank gate accepted and proved: sealed by its own proof only, and tuned as `accept` tunes one.
pub fn adopt(conn: Fd) void {
    sealed.drop(conn);
    _ = c.fcntl(conn, posix.F.SETFD, @as(c_int, posix.FD_CLOEXEC));
    tune(conn);
}

/// Connects to `host:port`, retrying every 50 ms (the master may not listen yet) until `deadline_ns`.
pub fn connect(host: []const u8, port: u16, deadline_ns: u64) Error!Fd {
    if (host.len >= 256) return error.AddressUnresolved;
    while (true) {
        if (resolve(host, port)) |addr| {
            const fd = c.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
            if (fd < 0) return error.SocketFailed;
            sealed.drop(fd);
            _ = c.fcntl(fd, posix.F.SETFD, @as(c_int, posix.FD_CLOEXEC));
            if (connectBefore(fd, @ptrCast(&addr), @sizeOf(posix.sockaddr.in), deadline_ns)) {
                tune(fd);
                return fd;
            }
            _ = c.close(fd);
        } else |_| {}
        if (nowNs() >= deadline_ns) return error.Timeout;
        sleepNs(50 * std.time.ns_per_ms);
    }
}

fn connectBefore(fd: Fd, address: *const posix.sockaddr, len: posix.socklen_t, deadline: u64) bool {
    const flags = c.fcntl(fd, posix.F.GETFL);
    if (flags < 0) return false;
    if (c.fcntl(fd, posix.F.SETFL, flags | @as(c_int, @bitCast(posix.O{ .NONBLOCK = true }))) < 0) return false;
    defer _ = c.fcntl(fd, posix.F.SETFL, flags);
    const rc = c.connect(fd, address, len);
    if (rc == 0) return true;
    if (posix.errno(rc) != .INPROGRESS) return false;
    waitWritable(fd, deadline) catch return false;
    var err: c_int = 0;
    var size: posix.socklen_t = @sizeOf(c_int);
    return c.getsockopt(fd, posix.SOL.SOCKET, posix.SO.ERROR, @ptrCast(&err), &size) == 0 and err == 0;
}

pub fn waitWritable(fd: Fd, deadline: u64) Error!void {
    while (true) {
        const now = nowNs();
        if (now >= deadline) return error.Timeout;
        var p = [_]c.pollfd{.{ .fd = fd, .events = posix.POLL.OUT, .revents = 0 }};
        const ms: c_int = @intCast(@min((deadline - now) / std.time.ns_per_ms + 1, 1000));
        if (c.poll(&p, 1, ms) > 0) return;
    }
}

/// From here on every byte these helpers move on `fd` is a record sealed under its key proof's `session`.
pub fn seal(fd: Fd, session: *const auth.Key, connector: bool) Error!void {
    return sealed.add(fd, session, connector);
}

/// Whether `fd` carries sealed records.
pub fn isSealed(fd: Fd) bool {
    return sealed.of(fd) != null;
}

/// Whether bytes of a sealed record already wait for `recvExact`, which a poll of the socket does not show.
pub fn waiting(fd: Fd) bool {
    return if (sealed.of(fd)) |line| line.seal.waiting() > 0 else false;
}

pub fn sendBefore(fd: Fd, bytes: []const u8, deadline: u64) Error!void {
    if (sealed.of(fd)) |line| return line.send(fd, bytes, deadline, 0);
    var at: usize = 0;
    while (at < bytes.len) {
        try waitWritable(fd, deadline);
        const n = c.send(fd, bytes[at..].ptr, bytes.len - at, posix.MSG.NOSIGNAL | posix.MSG.DONTWAIT);
        if (n < 0 and (posix.errno(n) == .INTR or posix.errno(n) == .AGAIN)) continue;
        if (n <= 0) return error.Closed;
        at += @intCast(n);
    }
}

pub fn waitReadable(fd: Fd, deadline_ns: u64) Error!void {
    while (true) {
        const t = nowNs();
        if (t >= deadline_ns) return error.Timeout;
        const ms: c_int = @intCast(@min((deadline_ns - t) / std.time.ns_per_ms + 1, 1000));
        var p = [_]c.pollfd{.{ .fd = fd, .events = posix.POLL.IN, .revents = 0 }};
        const n = c.poll(&p, 1, ms);
        if (n > 0) return;
    }
}

/// Every byte of `bytes`, or `error.Closed`.
pub fn sendAll(fd: Fd, bytes: []const u8) Error!void {
    return sendWith(fd, bytes, 0);
}

/// `sendAll` for bytes more follow at once (a frame's length before its body).
pub fn sendMore(fd: Fd, bytes: []const u8) Error!void {
    return sendWith(fd, bytes, more);
}

fn sendWith(fd: Fd, bytes: []const u8, flags: u32) Error!void {
    if (sealed.of(fd)) |line| return line.send(fd, bytes, null, flags);
    var off: usize = 0;
    while (off < bytes.len) {
        const n = c.send(fd, bytes[off..].ptr, bytes.len - off, posix.MSG.NOSIGNAL | flags);
        if (n <= 0) {
            if (n < 0 and posix.errno(n) == .INTR) continue;
            return error.Closed;
        }
        off += @intCast(n);
    }
}

/// Fills `out` before `deadline_ns` (null: no deadline), or `error.Closed` at the end of the stream.
pub fn recvExact(fd: Fd, out: []u8, deadline_ns: ?u64) Error!void {
    if (sealed.of(fd)) |line| return line.recv(fd, out, deadline_ns);
    var off: usize = 0;
    while (off < out.len) {
        if (deadline_ns) |d| try waitReadable(fd, d);
        const n = c.recv(fd, out[off..].ptr, out.len - off, 0);
        if (n <= 0) {
            if (n < 0 and posix.errno(n) == .INTR) continue;
            return error.Closed;
        }
        off += @intCast(n);
    }
}

/// A non-blocking send of the whole of `bytes` if the socket buffer has room (false: dropped, or the peer is gone).
pub fn trySend(fd: Fd, bytes: []const u8) bool {
    if (sealed.of(fd)) |line| return line.trySend(fd, bytes);
    const n = c.send(fd, bytes.ptr, bytes.len, posix.MSG.NOSIGNAL | posix.MSG.DONTWAIT);
    return n == @as(isize, @intCast(bytes.len));
}

pub fn hangup(fd: Fd) void {
    _ = c.shutdown(fd, posix.SHUT.RDWR);
}

pub fn close(fd: Fd) void {
    sealed.drop(fd);
    _ = c.close(fd);
}

/// This host's identity (the kernel's boot id, else the host name): ranks with equal ids share memory.
pub fn hostId(out: *[64]u8) []const u8 {
    @memset(out, 0);
    const f = c.open("/proc/sys/kernel/random/boot_id", .{ .ACCMODE = .RDONLY });
    if (f >= 0) {
        defer _ = c.close(f);
        const n = c.read(f, out, out.len);
        if (n > 0) return std.mem.trim(u8, out[0..@intCast(n)], " \n");
    }
    if (c.gethostname(out, out.len) != 0) return "";
    return std.mem.sliceTo(out, 0);
}

test "a listener and a client trade bytes and see the hang-up" {
    const l = try listen("127.0.0.1", 0);
    defer close(l);
    var addr: posix.sockaddr.in = undefined;
    var len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    try std.testing.expectEqual(@as(c_int, 0), c.getsockname(l, @ptrCast(&addr), &len));
    const port = std.mem.bigToNative(u16, addr.port);
    const deadline = nowNs() + 5 * std.time.ns_per_s;
    const a = try connect("localhost", port, deadline);
    defer close(a);
    const b = try accept(l, deadline);
    defer close(b);
    try sendAll(a, "hello");
    var got: [5]u8 = undefined;
    try recvExact(b, &got, deadline);
    try std.testing.expectEqualStrings("hello", &got);
    try std.testing.expectError(error.Timeout, recvExact(b, &got, nowNs() + 20 * std.time.ns_per_ms));
    hangup(a);
    try std.testing.expectError(error.Closed, recvExact(b, &got, deadline));
}

test "listen: the named address alone, every address only when asked, and an address this machine lacks refused" {
    const one = try listen("127.0.0.1", 0);
    defer close(one);
    try std.testing.expectEqual(std.mem.nativeToBig(u32, 0x7f000001), boundAddr(one)); // not 0.0.0.0
    const all = try listen("0.0.0.0", 0);
    defer close(all);
    try std.testing.expectEqual(@as(u32, 0), boundAddr(all));
    try std.testing.expectError(error.AddressNotLocal, listen("192.0.2.1", 0)); // TEST-NET-1: on no machine
    try std.testing.expectError(error.AddressUnresolved, listen("no-such-host.invalid", 0));
}

fn boundAddr(fd: Fd) u32 {
    var addr: posix.sockaddr.in = undefined;
    var len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    std.debug.assert(c.getsockname(fd, @ptrCast(&addr), &len) == 0);
    return addr.addr;
}

test "listen host: an IP master is the address, a hostname on loopback falls back to every interface, TF_TP_LISTEN wins" {
    const ip = struct {
        fn of(a: u8, b: u8, cc: u8, d: u8) u32 {
            return @bitCast([4]u8{ a, b, cc, d });
        }
    }.of;
    // an IP literal master is where rank 0 listens
    try expectListen("192.0.2.7", false, pick("192.0.2.7", ip(192, 0, 2, 7)));
    // a hostname /etc/hosts maps to 127.0.1.1 (Debian's default): every interface, and a fallback to warn about
    try expectListen("0.0.0.0", true, pick("node0", ip(127, 0, 1, 1)));
    // loopback written as loopback stays loopback: one machine's ranks
    try expectListen("localhost", false, pick("localhost", ip(127, 0, 0, 1)));
    try expectListen("127.0.0.1", false, pick("127.0.0.1", ip(127, 0, 0, 1)));
    // a hostname on a link address is that address
    try expectListen("node0", false, pick("node0", ip(10, 0, 0, 1)));
    // TF_TP_LISTEN wins, unresolved and whatever master is
    try expectListen("0.0.0.0", false, try listenHost("0.0.0.0", "no-such-host.invalid"));
    try expectListen("192.0.2.9", false, try listenHost("192.0.2.9", "localhost"));
    // resolved for real: localhost binds loopback and nothing else
    const at = try listenHost(null, "localhost");
    const l = try listen(at.host, 0);
    defer close(l);
    try std.testing.expectEqual(std.mem.nativeToBig(u32, 0x7f000001), boundAddr(l));
}

fn expectListen(host: []const u8, fallback: bool, got: Listen) !void {
    try std.testing.expectEqualStrings(host, got.host);
    try std.testing.expectEqual(fallback, got.fallback);
}
