//! Authenticated, AEAD-sealed, binary-framed TCP stream with explicit deadlines and per-frame CRC-32 checks.
const std = @import("std");
const platform = @import("sys");
const posix = platform.posix;
const auth = platform.rank_auth;
const Threaded = std.Io.Threaded;
const Allocator = std.mem.Allocator;

pub const frame_magic = "TFTF";
pub const frame_version: u16 = 1;
pub const frame_header_bytes: usize = 24;
pub const default_max_frame_bytes: usize = 16 << 20;

pub const Error = error{
    SocketFailed,
    AddressUnresolved,
    AddressInUse,
    BindFailed,
    ConnectFailed,
    Timeout,
    Closed,
    FrameTooLarge,
    BadMagic,
    BadVersion,
    SeqMismatch,
    ChecksumMismatch,
    OutOfMemory,
} || auth.Error || auth.seal.Error;

pub const Header = struct {
    kind: u16,
    len: u32,
    seq: u64,
    crc32: u32,
};

pub const Frame = struct {
    kind: u16,
    seq: u64,
    payload: []u8,
};

pub const FrameSlice = struct {
    kind: u16,
    seq: u64,
    payload: []const u8,
};

/// True when `addr` is IPv4 loopback (127/8), IPv6 ::1, or IPv4-mapped loopback.
pub fn isLoopbackAddress(addr: std.Io.net.IpAddress) bool {
    return switch (addr) {
        .ip4 => |v4| v4.bytes[0] == 127,
        .ip6 => |v6| blk: {
            if (std.mem.allEqual(u8, v6.bytes[0..15], 0) and v6.bytes[15] == 1) break :blk true;
            break :blk std.mem.allEqual(u8, v6.bytes[0..10], 0) and v6.bytes[10] == 0xff and
                v6.bytes[11] == 0xff and v6.bytes[12] == 127;
        },
    };
}

/// True only for explicit loopback host spellings ("localhost", 127/8, ::1); never wildcard or remote names.
pub fn isLoopbackHost(host: []const u8) bool {
    if (std.ascii.eqlIgnoreCase(host, "localhost")) return true;
    const ip = std.Io.net.IpAddress.parse(host, 0) catch return false;
    return isLoopbackAddress(ip);
}

/// Fail-closed gate: any non-loopback host string requires a keyed rank secret before sockets open.
pub fn requireSecretForHost(host: []const u8, secret: *const auth.Secret) Error!void {
    if (!secret.keyed and !isLoopbackHost(host)) return error.RankAuthKeyRequired;
}

/// Fail-closed gate on a resolved IP: non-loopback binds or peers require a keyed rank secret.
pub fn requireSecretForAddress(addr: std.Io.net.IpAddress, secret: *const auth.Secret) Error!void {
    if (!secret.keyed and !isLoopbackAddress(addr)) return error.RankAuthKeyRequired;
}

/// Resolves a numeric IPv4/IPv6 literal or host name into a socket address.
pub fn resolveAddress(io: std.Io, host: []const u8, port: u16) Error!std.Io.net.IpAddress {
    if (host.len == 0) return error.AddressUnresolved;
    if (std.Io.net.IpAddress.parse(host, port)) |ip| return ip else |_| {}
    return std.Io.net.IpAddress.resolve(io, host, port) catch error.AddressUnresolved;
}

/// Packs the 24-byte frame header and computes CRC-32 over header bytes [0..20] plus payload.
pub fn packHeader(kind: u16, seq: u64, payload: []const u8) [frame_header_bytes]u8 {
    var out: [frame_header_bytes]u8 = undefined;
    @memcpy(out[0..4], frame_magic);
    std.mem.writeInt(u16, out[4..6], frame_version, .little);
    std.mem.writeInt(u16, out[6..8], kind, .little);
    std.mem.writeInt(u32, out[8..12], @intCast(payload.len), .little);
    std.mem.writeInt(u64, out[12..20], seq, .little);
    var crc = std.hash.Crc32.init();
    crc.update(out[0..20]);
    crc.update(payload);
    std.mem.writeInt(u32, out[20..24], crc.final(), .little);
    return out;
}

/// Validates magic, version, bounded length, and strict sequence order before allocating payload storage.
pub fn unpackHeader(raw: *const [frame_header_bytes]u8, expected_seq: u64, max_bytes: usize) Error!Header {
    if (!std.mem.eql(u8, raw[0..4], frame_magic)) return error.BadMagic;
    if (std.mem.readInt(u16, raw[4..6], .little) != frame_version) return error.BadVersion;
    const len = std.mem.readInt(u32, raw[8..12], .little);
    if (len > max_bytes) return error.FrameTooLarge;
    const seq = std.mem.readInt(u64, raw[12..20], .little);
    if (seq != expected_seq) return error.SeqMismatch;
    return .{
        .kind = std.mem.readInt(u16, raw[6..8], .little),
        .len = len,
        .seq = seq,
        .crc32 = std.mem.readInt(u32, raw[20..24], .little),
    };
}

/// Verifies the per-frame CRC-32 over header prefix [0..20] and payload bytes.
pub fn verifyPayload(raw: *const [frame_header_bytes]u8, hdr: Header, payload: []const u8) Error!void {
    if (payload.len != hdr.len) return error.ChecksumMismatch;
    var crc = std.hash.Crc32.init();
    crc.update(raw[0..20]);
    crc.update(payload);
    if (crc.final() != hdr.crc32) return error.ChecksumMismatch;
}

pub const Accepted = struct {
    stream: Stream,
    proven: auth.Proven,
};

/// Listening TCP socket that enforces fail-closed non-loopback secret policy before binding.
pub const Listener = struct {
    fd: posix.socket_t,
    port: u16,

    pub fn open(io: std.Io, host: []const u8, port: u16, secret: *const auth.Secret) Error!Listener {
        try requireSecretForHost(host, secret);
        const addr = try resolveAddress(io, host, port);
        try requireSecretForAddress(addr, secret);
        var storage: Threaded.PosixAddress = undefined;
        const len = Threaded.addressToPosix(&addr, &storage);
        const family: u32 = if (addr == .ip4) posix.AF.INET else posix.AF.INET6;
        const rc = posix.system.socket(family, posix.SOCK.STREAM, 0);
        if (posix.errno(rc) != .SUCCESS) return error.SocketFailed;
        const fd: posix.socket_t = @intCast(rc);
        errdefer _ = posix.system.close(fd);
        setCloexec(fd);
        const one: c_int = 1;
        posix.setsockopt(fd, posix.SOL.SOCKET, posix.SO.REUSEADDR, std.mem.asBytes(&one)) catch {};
        switch (posix.errno(posix.system.bind(fd, &storage.any, len))) {
            .SUCCESS => {},
            .ADDRINUSE => return error.AddressInUse,
            else => return error.BindFailed,
        }
        if (posix.errno(posix.system.listen(fd, 64)) != .SUCCESS) return error.SocketFailed;
        var bound: Threaded.PosixAddress = undefined;
        var bound_len: posix.socklen_t = @sizeOf(Threaded.PosixAddress);
        if (posix.errno(posix.system.getsockname(fd, &bound.any, &bound_len)) != .SUCCESS) return error.SocketFailed;
        return .{ .fd = fd, .port = Threaded.addressFromPosix(&bound).getPort() };
    }

    /// Accepts one TCP peer and completes mutual HMAC-SHA256 rank-secret authentication within `timeout_ms`.
    pub fn accept(l: *const Listener, secret: *const auth.Secret, allowed: []const auth.Purpose, timeout_ms: u64) Error!Accepted {
        const until = auth.nowMs() +| timeout_ms;
        try waitSocket(l.fd, posix.POLL.IN, until);
        const rc = posix.system.accept(l.fd, null, null);
        if (posix.errno(rc) != .SUCCESS) return error.Closed;
        const fd: posix.socket_t = @intCast(rc);
        errdefer _ = posix.system.close(fd);
        setCloexec(fd);
        tuneSocket(fd);
        const rem = until -| auth.nowMs();
        if (rem == 0) return error.Timeout;
        const proven = try auth.accept(fd, secret, allowed, rem);
        return .{ .stream = Stream.init(fd, &proven.session, false), .proven = proven };
    }

    /// A connection the rank gate proved on this listener, tuned and sealed as `accept` makes one.
    pub fn adopt(got: auth.gate.Accepted) Accepted {
        tuneSocket(got.fd);
        return .{ .stream = Stream.init(got.fd, &got.proven.session, false), .proven = got.proven };
    }

    pub fn close(l: *Listener) void {
        if (l.fd < 0) return;
        _ = posix.system.shutdown(l.fd, posix.SHUT.RDWR);
        _ = posix.system.close(l.fd);
        l.fd = -1;
    }
};

/// Mutually authenticated, AEAD-sealed, binary-framed TCP stream.
pub const Stream = struct {
    fd: posix.socket_t,
    seal: auth.seal.Seal,
    arriving: auth.seal.Arriving = .{},
    send_seq: u64 = 0,
    recv_seq: u64 = 0,
    send_lock: std.atomic.Mutex = .unlocked,
    closed: std.atomic.Value(bool) = .init(false),

    pub fn init(fd: posix.socket_t, session: *const auth.Key, connector: bool) Stream {
        return .{ .fd = fd, .seal = .init(session, connector) };
    }

    /// Connects to `host:port`, enforces non-loopback secret policy, proves the key, and enables AEAD sealing.
    pub fn connect(io: std.Io, host: []const u8, port: u16, secret: *const auth.Secret, purpose: auth.Purpose, rank: u32, world: u32, timeout_ms: u64) Error!Stream {
        try requireSecretForHost(host, secret);
        const addr = try resolveAddress(io, host, port);
        try requireSecretForAddress(addr, secret);
        const until = auth.nowMs() +| timeout_ms;
        const fd = try connectBefore(addr, until);
        errdefer _ = posix.system.close(fd);
        const rem = until -| auth.nowMs();
        if (rem == 0) return error.Timeout;
        const session = try auth.connect(fd, secret, purpose, rank, world, rem);
        return Stream.init(fd, &session, true);
    }

    /// Sends one bounded, sequence-numbered, CRC-32-checked binary frame inside AEAD-sealed records.
    pub fn sendFrame(s: *Stream, kind: u16, payload: []const u8, max_bytes: usize, timeout_ms: u64) Error!void {
        if (payload.len > max_bytes or payload.len > std.math.maxInt(u32)) return error.FrameTooLarge;
        while (!s.send_lock.tryLock()) std.atomic.spinLoopHint();
        defer s.send_lock.unlock();
        if (s.closed.load(.acquire)) return error.Closed;
        const until = auth.nowMs() +| timeout_ms;
        const hdr = packHeader(kind, s.send_seq, payload);
        s.sendSealed(&hdr, until) catch |err| {
            s.abort();
            return err;
        };
        if (payload.len > 0) {
            s.sendSealed(payload, until) catch |err| {
                s.abort();
                return err;
            };
        }
        s.send_seq += 1;
    }

    /// Reads one verified frame, allocating payload storage only after header and sequence checks pass.
    pub fn recvFrameAlloc(s: *Stream, a: Allocator, max_bytes: usize, timeout_ms: u64) Error!Frame {
        if (s.closed.load(.acquire)) return error.Closed;
        errdefer s.abort();
        const until = auth.nowMs() +| timeout_ms;
        var raw_hdr: [frame_header_bytes]u8 = undefined;
        try s.recvSealed(&raw_hdr, until);
        const hdr = try unpackHeader(&raw_hdr, s.recv_seq, max_bytes);
        const payload = try a.alloc(u8, hdr.len);
        errdefer a.free(payload);
        if (hdr.len > 0) try s.recvSealed(payload, until);
        try verifyPayload(&raw_hdr, hdr, payload);
        s.recv_seq += 1;
        return .{ .kind = hdr.kind, .seq = hdr.seq, .payload = payload };
    }

    /// Reads one verified frame into caller buffer `buf` without heap allocation.
    pub fn recvFrameInto(s: *Stream, buf: []u8, timeout_ms: u64) Error!FrameSlice {
        if (s.closed.load(.acquire)) return error.Closed;
        errdefer s.abort();
        const until = auth.nowMs() +| timeout_ms;
        var raw_hdr: [frame_header_bytes]u8 = undefined;
        try s.recvSealed(&raw_hdr, until);
        const hdr = try unpackHeader(&raw_hdr, s.recv_seq, buf.len);
        if (hdr.len > 0) try s.recvSealed(buf[0..hdr.len], until);
        try verifyPayload(&raw_hdr, hdr, buf[0..hdr.len]);
        s.recv_seq += 1;
        return .{ .kind = hdr.kind, .seq = hdr.seq, .payload = buf[0..hdr.len] };
    }

    /// True if decrypted bytes or readable socket data wait right now (non-blocking check).
    pub fn hasReadable(s: *const Stream) bool {
        return s.waitReadable(0);
    }

    /// Poll while idle; once a frame begins, its receive owns the full configured deadline.
    pub fn waitReadable(s: *const Stream, timeout_ms: u32) bool {
        if (s.closed.load(.acquire)) return false;
        if (s.seal.waiting() > 0) return true;
        var fds = [_]posix.pollfd{.{ .fd = s.fd, .events = posix.POLL.IN, .revents = 0 }};
        const n = posix.poll(&fds, @intCast(@min(timeout_ms, std.math.maxInt(i32)))) catch return false;
        return n > 0;
    }

    pub fn abort(s: *Stream) void {
        s.closed.store(true, .release);
        if (s.fd >= 0) _ = posix.system.shutdown(s.fd, posix.SHUT.RDWR);
    }

    pub fn close(s: *Stream) void {
        s.closed.store(true, .release);
        if (s.fd >= 0) {
            _ = posix.system.shutdown(s.fd, posix.SHUT.RDWR);
            _ = posix.system.close(s.fd);
            s.fd = -1;
        }
        std.crypto.secureZero(u8, std.mem.asBytes(&s.seal));
    }

    fn sendSealed(s: *Stream, bytes: []const u8, until: u64) Error!void {
        var wire: [auth.seal.max_record]u8 = undefined;
        var at: usize = 0;
        while (at < bytes.len) {
            const n = @min(bytes.len - at, auth.seal.max_plain);
            const len = s.seal.seal(bytes[at..][0..n], &wire);
            try sendRaw(s.fd, wire[0..len], until);
            at += n;
        }
    }

    fn recvSealed(s: *Stream, out: []u8, until: u64) Error!void {
        var at: usize = 0;
        while (at < out.len) {
            at += s.seal.take(out[at..]);
            if (at == out.len) return;
            if (s.closed.load(.acquire)) return error.Closed;
            const want = s.arriving.want() catch {
                s.abort();
                return error.RankSealBroken;
            };
            try waitSocket(s.fd, posix.POLL.IN, until);
            const got = recvRawOnce(s.fd, want) catch |err| switch (err) {
                error.Again => continue,
                else => |e| return e,
            };
            s.arriving.fed(&s.seal, got) catch {
                s.abort();
                return error.RankSealBroken;
            };
        }
    }
};

fn setCloexec(fd: posix.socket_t) void {
    if (comptime platform.windows) return;
    _ = std.c.fcntl(fd, std.posix.F.SETFD, @as(c_int, std.posix.FD_CLOEXEC));
}

fn tuneSocket(fd: posix.socket_t) void {
    const one: c_int = 1;
    posix.setsockopt(fd, posix.IPPROTO.TCP, posix.TCP.NODELAY, std.mem.asBytes(&one)) catch {};
    posix.setsockopt(fd, posix.SOL.SOCKET, posix.SO.KEEPALIVE, std.mem.asBytes(&one)) catch {};
}

fn waitSocket(fd: posix.socket_t, events: i16, until: u64) Error!void {
    while (true) {
        const now = auth.nowMs();
        if (now >= until) return error.Timeout;
        const step: i32 = @intCast(@min(until - now, 250));
        var fds = [_]posix.pollfd{.{ .fd = fd, .events = events, .revents = 0 }};
        const n = posix.poll(&fds, step) catch return error.Closed;
        if (n > 0) return;
    }
}

fn sendRaw(fd: posix.socket_t, bytes: []const u8, until: u64) Error!void {
    var at: usize = 0;
    while (at < bytes.len) {
        try waitSocket(fd, posix.POLL.OUT, until);
        const rc = if (comptime platform.windows)
            posix.system.write(fd, bytes[at..].ptr, bytes.len - at)
        else
            std.c.send(fd, bytes[at..].ptr, bytes.len - at, std.posix.MSG.NOSIGNAL | std.posix.MSG.DONTWAIT);
        switch (posix.errno(rc)) {
            .SUCCESS => {
                if (rc <= 0) return error.Closed;
                at += @intCast(rc);
            },
            .INTR, .AGAIN => {},
            else => return error.Closed,
        }
    }
}

fn recvRawOnce(fd: posix.socket_t, out: []u8) (Error || error{Again})!usize {
    const rc = if (comptime platform.windows)
        posix.system.read(fd, out.ptr, out.len)
    else
        std.c.recv(fd, out.ptr, out.len, std.posix.MSG.DONTWAIT);
    return switch (posix.errno(rc)) {
        .SUCCESS => if (rc == 0) error.Closed else @intCast(rc),
        .INTR, .AGAIN => error.Again,
        else => error.Closed,
    };
}

fn connectBefore(addr: std.Io.net.IpAddress, until: u64) Error!posix.socket_t {
    var storage: Threaded.PosixAddress = undefined;
    const len = Threaded.addressToPosix(&addr, &storage);
    const family: u32 = if (addr == .ip4) posix.AF.INET else posix.AF.INET6;
    while (true) {
        const rc = posix.system.socket(family, posix.SOCK.STREAM, 0);
        if (posix.errno(rc) != .SUCCESS) return error.SocketFailed;
        const fd: posix.socket_t = @intCast(rc);
        setCloexec(fd);
        if (tryConnectOnce(fd, &storage.any, len, until)) {
            tuneSocket(fd);
            return fd;
        }
        _ = posix.system.close(fd);
        if (auth.nowMs() >= until) return error.Timeout;
        sleepMs(20);
    }
}

fn tryConnectOnce(fd: posix.socket_t, addr: *const anyopaque, len: anytype, until: u64) bool {
    if (comptime platform.windows) {
        return posix.errno(posix.system.connect(fd, addr, len)) == .SUCCESS;
    }
    const flags = std.c.fcntl(fd, std.posix.F.GETFL);
    if (flags < 0) return false;
    if (std.c.fcntl(fd, std.posix.F.SETFL, flags | @as(c_int, @bitCast(std.posix.O{ .NONBLOCK = true }))) < 0) return false;
    defer _ = std.c.fcntl(fd, std.posix.F.SETFL, flags);
    const rc = std.c.connect(fd, @ptrCast(@alignCast(addr)), @intCast(len));
    if (rc == 0) return true;
    if (std.posix.errno(rc) != .INPROGRESS) return false;
    waitSocket(fd, posix.POLL.OUT, until) catch return false;
    var err_code: c_int = 0;
    var size: std.posix.socklen_t = @sizeOf(c_int);
    return std.c.getsockopt(fd, std.posix.SOL.SOCKET, std.posix.SO.ERROR, @ptrCast(&err_code), &size) == 0 and err_code == 0;
}

fn sleepMs(ms: u64) void {
    var ts: platform.c.timespec = .{ .sec = @intCast(ms / 1000), .nsec = @intCast((ms % 1000) * std.time.ns_per_ms) };
    _ = platform.c.nanosleep(&ts, null);
}

fn fragmentedFrameCase(gap_ms: u64, timeout_ms: u64, expected_timeout: bool) !void {
    const secret = try auth.Secret.fromBytes("tensorfold-fragmented-frame-test-key-2026");
    var listener = try Listener.open(std.testing.io, "127.0.0.1", 0, &secret);
    defer listener.close();
    const Sender = struct {
        listener: *Listener,
        secret: *const auth.Secret,
        gap: u64,
        fn run(ctx: *@This()) void {
            var accepted = ctx.listener.accept(ctx.secret, &.{.disagg_control}, 2000) catch return;
            defer accepted.stream.close();
            const header = packHeader(1, 0, "fragmented");
            const until = auth.nowMs() + 2000;
            accepted.stream.sendSealed(header[0..7], until) catch return;
            std.Io.sleep(std.testing.io, .fromMilliseconds(@intCast(ctx.gap)), .awake) catch return;
            accepted.stream.sendSealed(header[7..], until) catch return;
            accepted.stream.sendSealed("fragmented", until) catch return;
        }
    };
    var sender: Sender = .{ .listener = &listener, .secret = &secret, .gap = gap_ms };
    const thread = try std.Thread.spawn(.{}, Sender.run, .{&sender});
    defer thread.join();
    var client = try Stream.connect(std.testing.io, "127.0.0.1", listener.port, &secret, .disagg_control, 1, 2, 2000);
    defer client.close();
    try std.testing.expect(client.waitReadable(1000));
    if (expected_timeout) {
        try std.testing.expectError(error.Timeout, client.recvFrameAlloc(std.testing.allocator, 64, timeout_ms));
        try std.testing.expect(client.closed.load(.acquire));
        try std.testing.expectError(error.Closed, client.recvFrameAlloc(std.testing.allocator, 64, 1000));
    } else {
        const frame = try client.recvFrameAlloc(std.testing.allocator, 64, timeout_ms);
        defer std.testing.allocator.free(frame.payload);
        try std.testing.expectEqualSlices(u8, "fragmented", frame.payload);
    }
}

test "tcp live revision: a fragmented control frame survives a gap above the idle poll and closes after partial timeout" {
    try fragmentedFrameCase(250, 1500, false);
    try fragmentedFrameCase(250, 100, true);
}
