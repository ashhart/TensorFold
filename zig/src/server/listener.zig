//! Reserve and activate TCP and Unix stream sockets with a backlog of 128.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const posix = platform.posix;
const net = std.Io.net;
const log = @import("log.zig");
const file_meta = @import("file_meta.zig").meta;
const boot = @import("profile").boot_profile;
const Threaded = std.Io.Threaded;
const cloexec = if (builtin.os.tag.isDarwin()) 0 else posix.SOCK.CLOEXEC;
const backlog = 128;

/// The run has said once that accepts ran out of descriptors; a successful accept arms it again.
var nofile_logged = std.atomic.Value(bool).init(false);

pub const Listener = struct {
    fd: posix.socket_t,
    unix_path: ?[:0]const u8 = null,
    /// The bound socket file's device and inode: close removes the path only while it is still that file.
    unix_file: [2]u64 = .{ 0, 0 },
    /// --listen-fd: the parent's socket, kept open for it, served to one process only.
    inherited: bool = false,
    /// The process that passed an inherited socket, read once when it is taken: the only one it serves.
    parent: i32 = 0,
    needs_listen: bool = false,

    pub fn open(address: net.IpAddress) !Listener {
        const binding = boot.span(.server_bind);
        defer binding.end();
        const listener = try bindTcp(address, true);
        errdefer listener.close();
        try startListening(listener.fd);
        return listener;
    }

    pub fn reserve(address: net.IpAddress) !Listener {
        const binding = boot.span(.server_bind);
        defer binding.end();
        var listener = bindTcp(address, false) catch |err| retry: {
            if (platform.windows or address.getPort() == 0 or err != error.AddressInUse) return err;
            break :retry try reserveReusing(address);
        };
        listener.needs_listen = true;
        return listener;
    }

    fn reserveReusing(address: net.IpAddress) !Listener {
        // A previous listener's TIME_WAIT connections may need SO_REUSEADDR for this bind.
        const bound = try bindTcp(address, true);
        errdefer bound.close();
        try setReuseAddress(bound.fd, 0);
        if (builtin.os.tag == .linux) {
            // If the port emptied before the retry, Linux can still cache the reusable binding.
            if (bindTcp(address, true)) |duplicate| {
                duplicate.close();
                return error.AddressInUse;
            } else |err| if (err != error.AddressInUse) return err;
        }
        return bound;
    }

    pub fn activate(l: *Listener) !void {
        if (!l.needs_listen) return;
        if (!platform.windows and l.unix_path == null) try setReuseAddress(l.fd, 1);
        try startListening(l.fd);
        l.needs_listen = false;
    }

    fn startListening(fd: posix.socket_t) error{ListenFailed}!void {
        if (posix.errno(posix.system.listen(fd, backlog)) != .SUCCESS) return error.ListenFailed;
    }

    fn setReuseAddress(fd: posix.socket_t, value: c_int) !void {
        try posix.setsockopt(fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, std.mem.asBytes(&value));
    }

    fn bindTcp(address: net.IpAddress, reuse_address: bool) !Listener {
        var storage: Threaded.PosixAddress = undefined;
        const len = Threaded.addressToPosix(&address, &storage);
        const family: u32 = if (address == .ip4) posix.AF.INET else posix.AF.INET6;
        const rc = posix.system.socket(family, posix.SOCK.STREAM | cloexec, 0);
        if (posix.errno(rc) != .SUCCESS) return error.SocketFailed;
        const fd: posix.socket_t = @intCast(rc);
        errdefer _ = posix.system.close(fd);
        if (builtin.os.tag.isDarwin() and !setCloseOnExec(fd)) return error.SocketFailed;
        if (comptime platform.windows) {
            const one: c_int = 1;
            try posix.setsockopt(fd, posix.SOL.SOCKET, posix.SO.EXCLUSIVEADDRUSE, std.mem.asBytes(&one));
        } else if (reuse_address) {
            try setReuseAddress(fd, 1);
        }
        switch (posix.errno(posix.system.bind(fd, &storage.any, len))) {
            .SUCCESS => {},
            .ADDRINUSE => return error.AddressInUse,
            .ACCES => return error.AccessDenied,
            else => return error.BindFailed,
        }
        return .{ .fd = fd };
    }

    pub const UnixError = error{ Unsupported, NameTooLong, NoSpaceLeft, NoParentDirectory, ParentWritableByOthers, SocketFailed, PathExists, AccessDenied, BindFailed, ListenFailed };

    /// An owner-only Unix socket; refuses an existing path and a parent others can write to unless sticky.
    pub fn openUnix(path: [:0]const u8) UnixError!Listener {
        var listener = try reserveUnix(path);
        errdefer listener.close();
        try startListening(listener.fd);
        listener.needs_listen = false;
        return listener;
    }

    pub fn reserveUnix(path: [:0]const u8) UnixError!Listener {
        if (comptime platform.windows) return error.Unsupported;
        const binding = boot.span(.server_bind);
        defer binding.end();
        const c = platform.c;
        var addr: c.sockaddr.un = .{ .path = undefined };
        if (path.len == 0 or path.len >= addr.path.len) return error.NameTooLong;
        @memset(&addr.path, 0);
        @memcpy(addr.path[0..path.len], path);
        var dir_buf: [@sizeOf(@TypeOf(addr.path)) + 1]u8 = undefined;
        const dir = try std.fmt.bufPrintSentinel(&dir_buf, "{s}", .{std.fs.path.dirnamePosix(path) orelse "."}, 0);
        const parent = file_meta(-1, dir) orelse return error.NoParentDirectory;
        if (parent.mode & 0o022 != 0 and parent.mode & 0o1000 == 0) return error.ParentWritableByOthers; // 0o1000: sticky
        const fd = c.socket(c.AF.UNIX, c.SOCK.STREAM | cloexec, 0);
        if (fd < 0) return error.SocketFailed;
        errdefer _ = c.close(fd);
        if (builtin.os.tag.isDarwin() and !setCloseOnExec(fd)) return error.SocketFailed;
        switch (posix.errno(c.bind(fd, @ptrCast(&addr), @sizeOf(c.sockaddr.un)))) {
            .SUCCESS => {},
            .ADDRINUSE => return error.PathExists,
            .ACCES => return error.AccessDenied,
            else => return error.BindFailed,
        }
        errdefer _ = c.unlink(path);
        // Set before listen: no one can connect while the socket still has the default mode.
        if (c.chmod(path, 0o600) != 0) return error.AccessDenied;
        const file = fileId(path) orelse return error.BindFailed;
        return .{ .fd = fd, .unix_path = path, .unix_file = file, .needs_listen = true };
    }

    pub const InheritError = error{ Unsupported, NotOpen, NotSocket, NotUnix, NotBound, NotStream, CannotListen };

    /// A bound Unix stream socket the parent passed as descriptor `fd`, listening from here on and closed on exec.
    pub fn inherit(fd: posix.socket_t) InheritError!Listener {
        if (comptime platform.windows) return error.Unsupported;
        const c = platform.c;
        const flags = c.fcntl(fd, c.F.GETFD);
        if (flags < 0) return error.NotOpen;
        var value: c_int = 0;
        var len: posix.socklen_t = @sizeOf(c_int);
        if (c.getsockopt(fd, c.SOL.SOCKET, c.SO.TYPE, &value, &len) != 0) return error.NotSocket;
        var storage: Threaded.PosixAddress = undefined;
        var size: posix.socklen_t = @sizeOf(Threaded.PosixAddress);
        if (posix.errno(posix.system.getsockname(fd, &storage.any, &size)) != .SUCCESS or storage.any.family != c.AF.UNIX) return error.NotUnix;
        if (value != c.SOCK.STREAM) return error.NotStream;
        if (!named(std.mem.asBytes(&storage)[0..@min(size, @sizeOf(Threaded.PosixAddress))])) return error.NotBound;
        // macOS cannot read SO_ACCEPTCONN; on a bound socket listen sets only the backlog, or starts it listening
        if (c.listen(fd, backlog) != 0) return error.CannotListen;
        _ = c.fcntl(fd, c.F.SETFD, flags | c.FD_CLOEXEC);
        return .{ .fd = fd, .inherited = true, .parent = parentPid() };
    }

    /// Clears FD_CLOEXEC on an inherited socket, right before the exec whose replacement serves it by number.
    pub fn keepAcrossExec(l: Listener) void {
        if (!l.inherited) return;
        if (comptime platform.windows) return;
        const c = platform.c;
        const flags = c.fcntl(l.fd, c.F.GETFD);
        if (flags < 0) return;
        _ = c.fcntl(l.fd, c.F.SETFD, flags & ~@as(c_int, c.FD_CLOEXEC));
    }

    /// Whether the process that passed an inherited socket lives: its exit reparents this one, so getppid changes.
    pub fn parentAlive(l: Listener) bool {
        return parentPid() == l.parent;
    }

    pub fn boundAddress(l: Listener) ?net.IpAddress {
        if (l.unix_path != null or l.inherited) return null;
        var storage: Threaded.PosixAddress = undefined;
        var len: posix.socklen_t = @sizeOf(Threaded.PosixAddress);
        if (posix.errno(posix.system.getsockname(l.fd, &storage.any, &len)) != .SUCCESS) return null;
        return Threaded.addressFromPosix(&storage);
    }
    pub fn port(l: Listener) u16 {
        return if (l.boundAddress()) |a| a.getPort() else 0;
    }

    pub const Accepted = struct { fd: posix.socket_t, peer: net.IpAddress };

    /// The next connection; null once ``stop`` is set or the socket fails.
    pub fn accept(l: Listener, stop: *const std.atomic.Value(bool)) ?Accepted {
        while (true) {
            if (stop.load(.acquire)) return null;
            var fds = [_]posix.pollfd{.{ .fd = l.fd, .events = posix.POLL.IN, .revents = 0 }};
            const ready = posix.poll(&fds, 200) catch return null;
            if (ready == 0) continue;
            var storage: Threaded.PosixAddress = undefined;
            var len: posix.socklen_t = @sizeOf(Threaded.PosixAddress);
            const rc = posix.system.accept(l.fd, &storage.any, &len);
            const e = posix.errno(rc);
            switch (e) {
                .SUCCESS => {
                    const fd: posix.socket_t = @intCast(rc);
                    if (l.inherited) {
                        if (l.parentAlive() and peerPid(fd) == l.parent) {
                            nofile_logged.store(false, .release);
                            return .{ .fd = fd, .peer = .{ .ip4 = .loopback(0) } };
                        }
                        _ = posix.system.close(fd);
                        log.line("refused a connection from a process other than the one that passed --listen-fd", .{});
                        continue;
                    }
                    // A Unix peer reads as loopback; its user is checked, as not every OS enforces the mode.
                    if (l.unix_path != null) {
                        if (peerIsOwner(fd)) {
                            nofile_logged.store(false, .release);
                            return .{ .fd = fd, .peer = .{ .ip4 = .loopback(0) } };
                        }
                        _ = posix.system.close(fd);
                        log.line("refused a Unix socket connection from another user", .{});
                        continue;
                    }
                    // macOS hands over a stream its peer already reset, with no address or refusing options: dropped.
                    if (len == 0 or !noDelay(fd)) {
                        _ = posix.system.close(fd);
                        continue;
                    }
                    nofile_logged.store(false, .release);
                    return .{ .fd = fd, .peer = Threaded.addressFromPosix(&storage) };
                },
                .INTR, .AGAIN, .CONNABORTED, .MFILE, .NFILE, .NOBUFS, .NOMEM => {
                    if (e != .INTR) {
                        if (firstNofile(e)) log.line("out of file descriptors ({s}): new connections wait until open ones close; raise the open-file limit (ulimit -n)", .{@tagName(e)});
                        std.Io.sleep(log.io(), .fromMilliseconds(10), .awake) catch {};
                    }
                    continue;
                },
                else => return null,
            }
        }
    }

    pub fn close(l: Listener) void {
        if (!l.inherited) _ = posix.system.shutdown(l.fd, posix.SHUT.RDWR); // the parent may serve its copy again
        _ = posix.system.close(l.fd);
        if (!platform.windows) if (l.unix_path) |path| {
            const now = fileId(path) orelse return;
            if (std.mem.eql(u64, &now, &l.unix_file)) _ = platform.c.unlink(path);
        };
    }
};

fn setCloseOnExec(fd: posix.socket_t) bool {
    const c = platform.c;
    return c.fcntl(fd, c.F.SETFD, @as(c_int, c.FD_CLOEXEC)) == 0;
}

/// A path's device and inode.
fn fileId(path: [:0]const u8) ?[2]u64 {
    const m = file_meta(-1, path) orelse return null;
    return .{ m.dev, m.ino };
}

fn peerIsOwner(fd: posix.socket_t) bool {
    if (comptime platform.windows) return false;
    return peerUid(fd) == std.c.geteuid();
}

/// The effective user ID of a Unix socket's peer (SO_PEERCRED on Linux, getpeereid on macOS); null when unknown.
fn peerUid(fd: posix.socket_t) ?std.c.uid_t {
    if (comptime platform.windows) return null;
    if (comptime builtin.os.tag == .linux) {
        var cred: extern struct { pid: i32, uid: u32, gid: u32 } = undefined;
        var len: posix.socklen_t = @sizeOf(@TypeOf(cred));
        if (std.c.getsockopt(fd, std.c.SOL.SOCKET, std.c.SO.PEERCRED, &cred, &len) != 0) return null;
        return cred.uid;
    }
    var uid: std.c.uid_t = undefined;
    var gid: std.c.gid_t = undefined;
    return if (getpeereid(fd, &uid, &gid) == 0) uid else null;
}

/// Whether a Unix socket address names a path or, on Linux, an abstract name: an unbound socket names neither.
fn named(address: []const u8) bool {
    const at = @offsetOf(std.c.sockaddr.un, "path");
    if (address.len <= at) return false;
    return address[at] != 0 or (builtin.os.tag == .linux and address.len > at + 1);
}

/// This process's parent, read now: after the parent exits it names whoever adopted the process.
fn parentPid() i32 {
    return if (comptime platform.windows) 0 else std.c.getppid();
}

/// The process that connected to a Unix socket (SO_PEERCRED on Linux, LOCAL_PEERPID on macOS); null when unknown.
fn peerPid(fd: posix.socket_t) ?i32 {
    if (comptime platform.windows) return null;
    if (comptime builtin.os.tag == .linux) {
        var cred: extern struct { pid: i32, uid: u32, gid: u32 } = undefined;
        var len: posix.socklen_t = @sizeOf(@TypeOf(cred));
        if (std.c.getsockopt(fd, std.c.SOL.SOCKET, std.c.SO.PEERCRED, &cred, &len) != 0) return null;
        return cred.pid;
    }
    if (comptime !builtin.os.tag.isDarwin()) return null;
    var pid: i32 = 0;
    var len: posix.socklen_t = @sizeOf(i32);
    return if (std.c.getsockopt(fd, 0, 2, &pid, &len) == 0) pid else null; // SOL_LOCAL, LOCAL_PEERPID
}
extern "c" fn getpeereid(fd: c_int, uid: *std.c.uid_t, gid: *std.c.gid_t) c_int;

/// Sets TCP_NODELAY by the raw call off Windows: after a reset macOS answers EINVAL, which std.posix calls unreachable.
fn noDelay(fd: posix.socket_t) bool {
    const one: c_int = 1;
    if (comptime platform.windows) {
        posix.setsockopt(fd, posix.IPPROTO.TCP, posix.TCP.NODELAY, std.mem.asBytes(&one)) catch return false;
        return true;
    }
    return posix.errno(posix.system.setsockopt(fd, posix.IPPROTO.TCP, posix.TCP.NODELAY, std.mem.asBytes(&one).ptr, @sizeOf(c_int))) == .SUCCESS;
}

/// Whether this failure is the burst's first descriptor exhaustion (EMFILE, ENFILE): one log line per burst.
fn firstNofile(e: posix.E) bool {
    return (e == .MFILE or e == .NFILE) and !nofile_logged.swap(true, .acq_rel);
}

test "the descriptor log fires once per burst" {
    defer nofile_logged.store(false, .release);
    try std.testing.expect(firstNofile(.MFILE));
    try std.testing.expect(!firstNofile(.NFILE));
    try std.testing.expect(!firstNofile(.AGAIN));
    nofile_logged.store(false, .release); // what a successful accept does
    try std.testing.expect(firstNofile(.NFILE));
}

/// The peer's address as Python's ``client_address[0]`` prints it.
pub fn peerText(buf: []u8, peer: net.IpAddress) []const u8 {
    switch (peer) {
        .ip4 => |a| return std.fmt.bufPrint(buf, "{d}.{d}.{d}.{d}", .{ a.bytes[0], a.bytes[1], a.bytes[2], a.bytes[3] }) catch "",
        .ip6 => |a| {
            var groups: [8]u16 = undefined;
            for (0..8) |i| groups[i] = std.mem.readInt(u16, a.bytes[2 * i ..][0..2], .big);
            var best_start: usize = 8;
            var best_len: usize = 0;
            var i: usize = 0;
            while (i < 8) {
                if (groups[i] != 0) {
                    i += 1;
                    continue;
                }
                const start = i;
                while (i < 8 and groups[i] == 0) i += 1;
                if (i - start > best_len and i - start > 1) {
                    best_start = start;
                    best_len = i - start;
                }
            }
            var w: std.Io.Writer = .fixed(buf);
            i = 0;
            while (i < 8) {
                if (i == best_start) {
                    w.writeAll(if (i == 0) "::" else ":") catch {};
                    i += best_len;
                    continue;
                }
                w.print("{x}", .{groups[i]}) catch {};
                if (i < 7) w.writeAll(":") catch {};
                i += 1;
            }
            return w.buffered();
        },
    }
}

test "peer text" {
    var buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("127.0.0.1", peerText(&buf, .{ .ip4 = .loopback(0) }));
    try std.testing.expectEqualStrings("::1", peerText(&buf, .{ .ip6 = .loopback(0) }));
}

test "accepted IPv4 and IPv6 TCP streams disable Nagle for incremental responses" {
    for ([_]net.IpAddress{ .{ .ip4 = .loopback(0) }, .{ .ip6 = .loopback(0) } }) |address| {
        const listener = try Listener.open(address);
        defer listener.close();
        const rc = posix.system.socket(if (address == .ip4) posix.AF.INET else posix.AF.INET6, posix.SOCK.STREAM, 0);
        if (posix.errno(rc) != .SUCCESS) return error.SocketFailed;
        const client: posix.socket_t = @intCast(rc);
        defer _ = posix.system.close(client);
        const peer: net.IpAddress = if (address == .ip4) .{ .ip4 = .loopback(listener.port()) } else .{ .ip6 = .loopback(listener.port()) };
        var storage: Threaded.PosixAddress = undefined;
        const len = Threaded.addressToPosix(&peer, &storage);
        if (posix.errno(posix.system.connect(client, &storage.any, len)) != .SUCCESS) return error.ConnectFailed;
        const accepted = acceptWithin(listener, 2000) orelse return error.AcceptFailed;
        defer _ = posix.system.close(accepted.fd);
        if (!platform.windows) { // sys wraps no getsockopt to read the option back on Windows
            var value: c_int = 0;
            var size: posix.socklen_t = @sizeOf(c_int);
            try std.testing.expect(std.c.getsockopt(accepted.fd, posix.IPPROTO.TCP, posix.TCP.NODELAY, &value, &size) == 0);
            try std.testing.expect(value != 0);
        }
    }
}

test "security: a TCP stream its peer reset before accept is dropped, and the next client is served" {
    if (platform.windows) return error.SkipZigTest; // sys wraps no SO_LINGER on Windows
    for ([_]net.IpAddress{ .{ .ip4 = .loopback(0) }, .{ .ip6 = .loopback(0) } }) |address| {
        const listener = try Listener.open(address);
        defer listener.close();
        const gone = try connectTo(listener, address);
        const reset: posix.linger = .{ .onoff = 1, .linger = 0 }; // close then sends a reset, not an orderly end
        if (posix.errno(posix.system.setsockopt(gone, posix.SOL.SOCKET, posix.SO.LINGER, std.mem.asBytes(&reset).ptr, @sizeOf(posix.linger))) != .SUCCESS) return error.SocketFailed;
        _ = posix.system.close(gone);
        std.Io.sleep(log.io(), .fromMilliseconds(20), .awake) catch {};
        const client = try connectTo(listener, address);
        defer _ = posix.system.close(client);
        var local: Threaded.PosixAddress = undefined;
        var size: posix.socklen_t = @sizeOf(Threaded.PosixAddress);
        if (posix.errno(posix.system.getsockname(client, &local.any, &size)) != .SUCCESS) return error.SocketFailed;
        const port = Threaded.addressFromPosix(&local).getPort();
        // macOS hands the reset stream to accept and refuses its options; Linux serves it until its first read
        var accepted = acceptWithin(listener, 2000) orelse return error.AcceptFailed;
        if (accepted.peer.getPort() != port) {
            _ = posix.system.close(accepted.fd);
            accepted = acceptWithin(listener, 2000) orelse return error.AcceptFailed;
        }
        defer _ = posix.system.close(accepted.fd);
        try std.testing.expectEqual(port, accepted.peer.getPort());
    }
}

/// A client stream connected to a loopback listener of `address`'s family.
fn connectTo(listener: Listener, address: net.IpAddress) !posix.socket_t {
    const rc = posix.system.socket(if (address == .ip4) posix.AF.INET else posix.AF.INET6, posix.SOCK.STREAM, 0);
    if (posix.errno(rc) != .SUCCESS) return error.SocketFailed;
    const fd: posix.socket_t = @intCast(rc);
    errdefer _ = posix.system.close(fd);
    const peer: net.IpAddress = if (address == .ip4) .{ .ip4 = .loopback(listener.port()) } else .{ .ip6 = .loopback(listener.port()) };
    var storage: Threaded.PosixAddress = undefined;
    const len = Threaded.addressToPosix(&peer, &storage);
    if (posix.errno(posix.system.connect(fd, &storage.any, len)) != .SUCCESS) return error.ConnectFailed;
    return fd;
}

fn acceptWithin(listener: Listener, timeout_ms: u32) ?Listener.Accepted {
    const Watchdog = struct {
        stop: std.atomic.Value(bool) = .init(false),
        done: std.atomic.Value(bool) = .init(false),

        fn run(w: *@This(), milliseconds: u32) void {
            var elapsed: u32 = 0;
            while (elapsed < milliseconds and !w.done.load(.acquire)) : (elapsed += 10) {
                std.Io.sleep(log.io(), .fromMilliseconds(10), .awake) catch break;
            }
            if (!w.done.load(.acquire)) w.stop.store(true, .release);
        }
    };
    var watchdog: Watchdog = .{};
    const thread = std.Thread.spawn(.{}, Watchdog.run, .{ &watchdog, timeout_ms }) catch return null;
    defer {
        watchdog.done.store(true, .release);
        thread.join();
    }
    return listener.accept(&watchdog.stop);
}

test "the accepted-stream test stops when no usable connection arrives" {
    const listener = try Listener.open(.{ .ip4 = .loopback(0) });
    defer listener.close();
    try std.testing.expect(acceptWithin(listener, 20) == null);
}

test "serve reservation: Linux rejects a reusable retry if the previous owner has closed" {
    if (comptime builtin.os.tag != .linux) return error.SkipZigTest;
    const prior = try Listener.open(.{ .ip4 = .loopback(0) });
    const address = prior.boundAddress().?;
    prior.close();
    const reserved = Listener.reserveReusing(address) catch |err| {
        try std.testing.expectEqual(error.AddressInUse, err);
        return;
    };
    defer reserved.close();
    if (Listener.bindTcp(address, true)) |duplicate| {
        duplicate.close();
        return error.ReusableReservation;
    } else |err| try std.testing.expectEqual(error.AddressInUse, err);
}

test "a Unix socket listener is owner-only, accepts its owner, refuses an existing path and removes only its own path" {
    if (platform.windows) return error.SkipZigTest;
    const c = platform.c;
    var buf: [64]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&buf, "/tmp/tf-listener-{d}.sock", .{c.getpid()}, 0);
    const listener = try Listener.openUnix(path);
    var closed = false;
    defer if (!closed) listener.close();
    try std.testing.expectError(error.PathExists, Listener.openUnix(path));
    try std.testing.expectEqual(@as(u32, 0o600), file_meta(-1, path).?.mode & 0o777);
    var addr: c.sockaddr.un = .{ .path = undefined };
    @memset(&addr.path, 0);
    @memcpy(addr.path[0..path.len], path);
    const client = c.socket(c.AF.UNIX, c.SOCK.STREAM, 0);
    try std.testing.expect(client >= 0);
    defer _ = c.close(client);
    try std.testing.expectEqual(@as(c_int, 0), c.connect(client, @ptrCast(&addr), @sizeOf(c.sockaddr.un)));
    const accepted = acceptWithin(listener, 2000) orelse return error.AcceptFailed;
    try std.testing.expectEqual(c.geteuid(), peerUid(accepted.fd).?);
    _ = posix.system.close(accepted.fd);
    try std.testing.expect(listener.boundAddress() == null);
    listener.close();
    closed = true;
    try std.testing.expect(c.access(path, c.F_OK) != 0);
}

test "a Unix socket is refused in a directory others can write to, and close leaves a path that replaced it" {
    if (platform.windows) return error.SkipZigTest;
    const c = platform.c;
    var dir_buf: [64]u8 = undefined;
    const dir = try std.fmt.bufPrintSentinel(&dir_buf, "/tmp/tf-listener-dir-{d}", .{c.getpid()}, 0);
    try std.testing.expectEqual(@as(c_int, 0), c.mkdir(dir, 0o700));
    defer _ = c.rmdir(dir);
    var buf: [96]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&buf, "{s}/s.sock", .{dir}, 0);
    _ = c.chmod(dir, 0o777);
    try std.testing.expectError(error.ParentWritableByOthers, Listener.openUnix(path));
    _ = c.chmod(dir, 0o1777);
    const sticky = try Listener.openUnix(path);
    sticky.close();
    _ = c.chmod(dir, 0o700);
    const listener = try Listener.openUnix(path);
    try std.testing.expectEqual(@as(c_int, 0), c.unlink(path));
    const other = c.open(path, .{ .CREAT = true, .ACCMODE = .WRONLY }, @as(c.mode_t, 0o600));
    try std.testing.expect(other >= 0);
    _ = c.close(other);
    defer _ = c.unlink(path);
    listener.close();
    try std.testing.expectEqual(@as(c_int, 0), c.access(path, c.F_OK));
}
