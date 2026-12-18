//! Cross-platform sockets and IPv4 parsing for the Vulkan HTTP server.
const is_macos = @import("builtin").os.tag == .macos;
const is_windows = @import("builtin").os.tag == .windows;
const std = @import("std");

pub const net = struct {
    pub const Socket = if (is_windows) usize else c_int;
    const invalid_sock: Socket = if (is_windows) std.math.maxInt(usize) else -1;

    const SockAddrIn = if (is_macos) extern struct {
        sin_len: u8 = @sizeOf(@This()),
        sin_family: u8 = 2,
        sin_port: u16,
        sin_addr: u32,
        sin_zero: [8]u8 = @splat(0),
    } else extern struct {
        sin_family: u16 = 2,
        sin_port: u16,
        sin_addr: u32,
        sin_zero: [8]u8 = @splat(0),
    };

    const AF_INET: c_int = 2;
    const SOCK_STREAM: c_int = 1;
    const IPPROTO_TCP: c_int = 6;
    const TCP_NODELAY: c_int = 1;
    const SOL_SOCKET: c_int = if (is_windows or is_macos) 0xffff else 1;
    const SO_REUSEADDR: c_int = if (is_windows or is_macos) 0x0004 else 2;
    const SO_SNDTIMEO: c_int = if (is_windows or is_macos) 0x1005 else 21;
    const SO_RCVTIMEO: c_int = if (is_windows or is_macos) 0x1006 else 20;
    const SO_NOSIGPIPE: c_int = 0x1022;
    pub const recv_timeout_ms: u32 = 5_000;
    pub const send_timeout_ms: u32 = 30_000;
    const MSG_NOSIGNAL: c_int = if (!is_windows and !is_macos) 0x4000 else 0;
    const SIGPIPE: c_int = 13;
    const SIG_IGN: usize = 1;

    const WSAData = extern struct {
        raw: [512]u8 align(8) = @splat(0),
    };

    const win = struct {
        extern "ws2_32" fn WSAStartup(wVersionRequired: u16, lpWSAData: *WSAData) callconv(.winapi) c_int;
        extern "ws2_32" fn WSACleanup() callconv(.winapi) c_int;
        extern "ws2_32" fn socket(af: c_int, sock_type: c_int, protocol: c_int) callconv(.winapi) usize;
        extern "ws2_32" fn setsockopt(s: usize, level: c_int, optname: c_int, optval: [*]const u8, optlen: c_int) callconv(.winapi) c_int;
        extern "ws2_32" fn bind(s: usize, name: *const SockAddrIn, namelen: c_int) callconv(.winapi) c_int;
        extern "ws2_32" fn listen(s: usize, backlog: c_int) callconv(.winapi) c_int;
        extern "ws2_32" fn accept(s: usize, addr: ?*anyopaque, addrlen: ?*c_int) callconv(.winapi) usize;
        extern "ws2_32" fn recv(s: usize, buf: [*]u8, len: c_int, flags: c_int) callconv(.winapi) c_int;
        extern "ws2_32" fn send(s: usize, buf: [*]const u8, len: c_int, flags: c_int) callconv(.winapi) c_int;
        extern "ws2_32" fn closesocket(s: usize) callconv(.winapi) c_int;
    };

    const posix = struct {
        extern "c" fn socket(domain: c_int, sock_type: c_int, protocol: c_int) c_int;
        extern "c" fn setsockopt(fd: c_int, level: c_int, optname: c_int, optval: *const anyopaque, optlen: u32) c_int;
        extern "c" fn bind(fd: c_int, addr: *const SockAddrIn, len: u32) c_int;
        extern "c" fn listen(fd: c_int, backlog: c_int) c_int;
        extern "c" fn accept(fd: c_int, addr: ?*anyopaque, len: ?*u32) c_int;
        extern "c" fn recv(fd: c_int, buf: [*]u8, count: usize, flags: c_int) isize;
        extern "c" fn send(fd: c_int, buf: [*]const u8, count: usize, flags: c_int) isize;
        extern "c" fn close(fd: c_int) c_int;
        extern "c" fn signal(sig: c_int, handler: usize) usize;
    };

    pub fn startup() !void {
        if (comptime is_windows) {
            var wsa = WSAData{};
            if (win.WSAStartup(0x0202, &wsa) != 0) return error.SocketInitFailed;
        } else {
            _ = posix.signal(SIGPIPE, SIG_IGN);
        }
    }

    pub fn cleanup() void {
        if (comptime is_windows) {
            _ = win.WSACleanup();
        }
    }

    pub fn openListen(host: []const u8, port: u16) !Socket {
        // A host this parser cannot read refuses: binding loopback in its place would hide the unmet request.
        const ipv4 = parseIpv4(host) orelse return error.InvalidHost;
        const s: Socket = if (comptime is_windows)
            win.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP)
        else
            posix.socket(AF_INET, SOCK_STREAM, 0);
        if (s == invalid_sock or (!is_windows and s < 0)) return error.SocketFailed;
        errdefer closeSock(s);

        const one: c_int = 1;
        setOptInt(s, SOL_SOCKET, SO_REUSEADDR, one);

        const addr = SockAddrIn{
            .sin_port = std.mem.nativeToBig(u16, port),
            .sin_addr = std.mem.nativeToBig(u32, ipv4),
        };
        if (comptime is_windows) {
            if (win.bind(s, &addr, @sizeOf(SockAddrIn)) != 0) return error.BindFailed;
            if (win.listen(s, 64) != 0) return error.ListenFailed;
        } else {
            if (posix.bind(s, &addr, @sizeOf(SockAddrIn)) < 0) return error.BindFailed;
            if (posix.listen(s, 64) < 0) return error.ListenFailed;
        }
        return s;
    }

    fn setOptInt(s: Socket, level: c_int, opt: c_int, val: c_int) void {
        const v = val;
        if (comptime is_windows) {
            _ = win.setsockopt(s, level, opt, @ptrCast(&v), @sizeOf(c_int));
        } else {
            _ = posix.setsockopt(s, level, opt, &v, @sizeOf(c_int));
        }
    }

    fn setOptTimeoutMs(s: Socket, opt: c_int, ms: u32) void {
        if (comptime is_windows) {
            const v: u32 = ms;
            _ = win.setsockopt(s, SOL_SOCKET, opt, @ptrCast(&v), @sizeOf(u32));
        } else {
            const tv: std.c.timeval = .{
                .sec = @intCast(ms / 1000),
                .usec = @intCast((ms % 1000) * 1000),
            };
            _ = posix.setsockopt(s, SOL_SOCKET, opt, &tv, @sizeOf(std.c.timeval));
        }
    }

    pub fn acceptClient(srv: Socket) ?Socket {
        const c: Socket = if (comptime is_windows)
            win.accept(srv, null, null)
        else
            posix.accept(srv, null, null);
        if (c == invalid_sock or (!is_windows and c < 0)) return null;
        setOptInt(c, IPPROTO_TCP, TCP_NODELAY, 1);
        if (comptime is_macos) {
            setOptInt(c, SOL_SOCKET, SO_NOSIGPIPE, 1);
        }
        setOptTimeoutMs(c, SO_RCVTIMEO, recv_timeout_ms);
        setOptTimeoutMs(c, SO_SNDTIMEO, send_timeout_ms);
        return c;
    }

    pub fn recvChunk(s: Socket, buf: []u8) isize {
        if (comptime is_windows) {
            const n = win.recv(s, buf.ptr, @intCast(@min(buf.len, 0x7FFF_FFFF)), 0);
            return @intCast(n);
        } else {
            return posix.recv(s, buf.ptr, buf.len, 0);
        }
    }

    pub fn sendAll(s: Socket, data: []const u8) bool {
        var off: usize = 0;
        while (off < data.len) {
            const rem = data.len - off;
            const n: isize = if (comptime is_windows)
                @intCast(win.send(s, data.ptr + off, @intCast(@min(rem, 0x7FFF_FFFF)), 0))
            else
                posix.send(s, data.ptr + off, rem, MSG_NOSIGNAL);
            if (n <= 0) return false;
            off += @intCast(n);
        }
        return true;
    }

    pub fn closeSock(s: Socket) void {
        if (comptime is_windows) {
            _ = win.closesocket(s);
        } else {
            _ = posix.close(s);
        }
    }
};

pub fn parseIpv4(host: []const u8) ?u32 {
    if (std.mem.eql(u8, host, "localhost")) return 0x7F000001;
    var parts = std.mem.splitScalar(u8, host, '.');
    var out: u32 = 0;
    var count: usize = 0;
    while (parts.next()) |p| {
        if (count >= 4 or p.len == 0 or p.len > 3) return null;
        for (p) |ch| if (!std.ascii.isDigit(ch)) return null;
        const v = std.fmt.parseInt(u8, p, 10) catch return null;
        out = (out << 8) | @as(u32, v);
        count += 1;
    }
    return if (count == 4) out else null;
}

test "server net: a listen host that is not IPv4 or localhost refuses instead of binding loopback" {
    for ([_][]const u8{ "::", "example.local", "1.2.3.x", "1.2.3", "1.2.3.", "" }) |host| {
        try std.testing.expectError(error.InvalidHost, net.openListen(host, 0));
    }
    try std.testing.expectEqual(@as(?u32, 0x7F000001), parseIpv4("localhost"));
    try std.testing.expectEqual(@as(?u32, 0x7F000001), parseIpv4("127.0.0.1"));
}

test "server net: IPv4 octets are one to three decimal digits, not parseInt's signs or separators" {
    for ([_][]const u8{ "+127.0.0.1", "127.0.0.1_0", "127.0.0.+1", "127.0.0.0001", "127.0.0.256", "127..0.1", " 127.0.0.1" }) |host| {
        try std.testing.expectEqual(@as(?u32, null), parseIpv4(host));
        try std.testing.expectError(error.InvalidHost, net.openListen(host, 0));
    }
}
