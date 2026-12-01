//! Bounded Linux TCP control channel. Tensor bytes travel over NCCL; this channel owns command order and peer EOF.
const std = @import("std");
const builtin = @import("builtin");
const platform = @import("sys");
const p = std.posix;
const net = std.Io.net;
const auth = platform.rank_auth;

pub const max_payload = 1 << 20;
pub const Kind = enum(u32) { hello = 1, ready, create, forward, round, drop_seq, save, restore, drop_snap, stop, ack, verify, keep, media, verify_many };
pub const Header = struct {
    kind: Kind,
    sequence: u64 = 0,
    object: u64 = 0,
    arg: u64 = 0,
    bytes: u32 = 0,
    flags: u32 = 0,

    pub fn encode(h: Header) ![40]u8 {
        if (h.bytes > max_payload) return error.BadRankFrame;
        var out: [40]u8 = @splat(0);
        @memcpy(out[0..4], "TFR1");
        std.mem.writeInt(u32, out[4..8], @backingInt(h.kind), .little);
        std.mem.writeInt(u64, out[8..16], h.sequence, .little);
        std.mem.writeInt(u64, out[16..24], h.object, .little);
        std.mem.writeInt(u64, out[24..32], h.arg, .little);
        std.mem.writeInt(u32, out[32..36], h.bytes, .little);
        std.mem.writeInt(u32, out[36..40], h.flags, .little);
        return out;
    }

    pub fn decode(raw: *const [40]u8) !Header {
        if (!std.mem.eql(u8, raw[0..4], "TFR1")) return error.BadRankFrame;
        const h: Header = .{
            .kind = std.enums.fromInt(Kind, std.mem.readInt(u32, raw[4..8], .little)) orelse return error.BadRankFrame,
            .sequence = std.mem.readInt(u64, raw[8..16], .little),
            .object = std.mem.readInt(u64, raw[16..24], .little),
            .arg = std.mem.readInt(u64, raw[24..32], .little),
            .bytes = std.mem.readInt(u32, raw[32..36], .little),
            .flags = std.mem.readInt(u32, raw[36..40], .little),
        };
        if (h.bytes > max_payload) return error.BadRankFrame;
        return h;
    }
};

pub fn now() u64 {
    var ts: platform.c.timespec = undefined;
    if (platform.c.clock_gettime(platform.c.CLOCK.MONOTONIC, &ts) != 0 or ts.sec < 0) return 0;
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_ms * 1000 + @as(u64, @intCast(ts.nsec));
}

pub fn deadline(ms: u64) u64 {
    return now() +| (ms *| std.time.ns_per_ms);
}

pub fn pause() void {
    const ts: platform.c.timespec = .{ .sec = 0, .nsec = 50_000 };
    _ = platform.c.nanosleep(&ts, null);
}

/// How long a wait polls with a short timeout before it blocks: a core idle through a whole round wakes late.
pub const warm_ns = 50 * std.time.ns_per_ms;

fn wait(fd: p.socket_t, events: i16, until: ?u64) !void {
    const start = now();
    while (true) {
        const current = now();
        if (until) |end| if (current >= end) return error.RankTimeout;
        const ms: i32 = if (until) |end| @intCast(@min(1000, (end - current + std.time.ns_per_ms - 1) / std.time.ns_per_ms)) else 1000;
        var fds = [_]p.pollfd{.{ .fd = fd, .events = events, .revents = 0 }};
        const count = if (current - start < warm_ns) try shortPoll(&fds) else try p.poll(&fds, ms);
        if (count == 0) continue;
        if (fds[0].revents & events != 0) return;
        if (fds[0].revents & (p.POLL.ERR | p.POLL.HUP | p.POLL.NVAL) != 0) return error.RankDisconnected;
    }
}

/// One poll ending within about 50 us: the core stays in a shallow idle state, and data wakes it at once.
fn shortPoll(fds: []p.pollfd) !usize {
    if (builtin.os.tag != .linux) return p.poll(fds, 1);
    const short: p.timespec = .{ .sec = 0, .nsec = 50_000 };
    return p.ppoll(fds, &short, null) catch |err| switch (err) {
        error.SignalInterrupt => 0,
        else => err,
    };
}

pub const Link = struct {
    fd: p.socket_t,

    pub fn close(l: Link) void {
        _ = std.c.shutdown(l.fd, p.SHUT.RDWR);
        _ = std.c.close(l.fd);
    }

    /// Exactly two rank processes, each proving `secret` first. Retry only the connect, never an accepted command.
    pub fn open(io: std.Io, host: []const u8, port: u16, rank: usize, timeout_ms: u64, secret: *const auth.Secret) !Link {
        if (builtin.os.tag != .linux) return error.RankPlatform;
        if (rank > 1 or port == 0) return error.BadRank;
        const address = net.IpAddress.parse(host, port) catch try net.IpAddress.resolve(io, host, port);
        var storage: std.Io.Threaded.PosixAddress = undefined;
        const len = std.Io.Threaded.addressToPosix(&address, &storage);
        const family: u32 = if (address == .ip4) p.AF.INET else p.AF.INET6;
        const until = deadline(timeout_ms);
        if (rank == 0) {
            const fd = try socket(family);
            defer _ = std.c.close(fd);
            const one: c_int = 1;
            try p.setsockopt(fd, p.SOL.SOCKET, p.SO.REUSEADDR, std.mem.asBytes(&one));
            if (std.c.bind(fd, &storage.any, len) != 0) return error.RankBind;
            if (std.c.listen(fd, 1) != 0) return error.RankListen;
            while (true) {
                try wait(fd, p.POLL.IN, until);
                const peer = std.c.accept4(fd, null, null, p.SOCK.NONBLOCK | p.SOCK.CLOEXEC);
                switch (p.errno(peer)) {
                    .SUCCESS => {
                        if (proven(peer, secret, until)) return .{ .fd = peer };
                        _ = std.c.close(peer);
                    },
                    .INTR, .AGAIN => continue,
                    else => return error.RankAccept,
                }
            }
        }
        while (now() < until) {
            const fd = try socket(family);
            const rc = std.c.connect(fd, &storage.any, len);
            if (rc == 0) return prove(fd, secret, until);
            const e = p.errno(rc);
            if (e == .INPROGRESS or e == .INTR) {
                wait(fd, p.POLL.OUT, until) catch |err| {
                    _ = std.c.close(fd);
                    if (err == error.RankTimeout) return err;
                    pause();
                    continue;
                };
                var status: c_int = 0;
                var size: p.socklen_t = @sizeOf(c_int);
                if (std.c.getsockopt(fd, p.SOL.SOCKET, p.SO.ERROR, &status, &size) == 0 and status == 0) return prove(fd, secret, until);
            }
            _ = std.c.close(fd);
            pause();
        }
        return error.RankTimeout;
    }

    pub fn send(l: Link, bytes: []const u8, until: u64) !void {
        if (builtin.os.tag == .windows) return error.RankPlatform; // no MSG.NOSIGNAL or DONTWAIT in Winsock
        var at: usize = 0;
        while (at < bytes.len) {
            if (now() >= until) return error.RankTimeout;
            const rc = std.c.send(l.fd, bytes.ptr + at, bytes.len - at, p.MSG.NOSIGNAL);
            switch (p.errno(rc)) {
                .SUCCESS => {
                    if (rc == 0) return error.RankDisconnected;
                    at += @intCast(rc);
                },
                .INTR => continue,
                .AGAIN => try wait(l.fd, p.POLL.OUT, until),
                else => return error.RankDisconnected,
            }
        }
    }

    pub fn receive(l: Link, bytes: []u8, until: ?u64) !void {
        if (builtin.os.tag == .windows) return error.RankPlatform;
        var at: usize = 0;
        while (at < bytes.len) {
            if (until) |end| if (now() >= end) return error.RankTimeout;
            const rc = std.c.recv(l.fd, bytes.ptr + at, bytes.len - at, 0);
            switch (p.errno(rc)) {
                .SUCCESS => {
                    if (rc == 0) return error.RankDisconnected;
                    at += @intCast(rc);
                },
                .INTR => continue,
                .AGAIN => try wait(l.fd, p.POLL.IN, until),
                else => return error.RankDisconnected,
            }
        }
    }

    pub fn sendHeader(l: Link, h: Header, until: u64) !void {
        const raw = try h.encode();
        try l.send(&raw, until);
    }

    pub fn receiveHeader(l: Link, until: ?u64) !Header {
        var raw: [40]u8 = undefined;
        // An idle follower can wait indefinitely; a partial frame cannot.
        try l.receive(raw[0..1], until);
        try l.receive(raw[1..], until orelse deadline(30_000));
        return Header.decode(&raw);
    }

    /// A non-consuming EOF check while a GPU collective progresses. A future control frame stays queued.
    pub fn checkPeer(l: Link) !void {
        if (builtin.os.tag == .windows) return error.RankPlatform;
        var byte: u8 = 0;
        const rc = std.c.recv(l.fd, &byte, 1, p.MSG.PEEK | p.MSG.DONTWAIT);
        if (rc == 0) return error.RankDisconnected;
        if (rc < 0) switch (p.errno(rc)) {
            .AGAIN, .INTR => {},
            else => return error.RankDisconnected,
        };
    }

    /// Whether this end sees both ranks on one host; the collective splits only when both ends say so.
    pub fn oneHost(l: Link) !bool {
        var local: std.Io.Threaded.PosixAddress = undefined;
        var peer: std.Io.Threaded.PosixAddress = undefined;
        var local_len: p.socklen_t = @sizeOf(std.Io.Threaded.PosixAddress);
        var peer_len: p.socklen_t = @sizeOf(std.Io.Threaded.PosixAddress);
        if (std.c.getsockname(l.fd, &local.any, &local_len) != 0 or std.c.getpeername(l.fd, &peer.any, &peer_len) != 0) return error.RankLink;
        return sameHost(&local, &peer);
    }
};

/// Whole milliseconds from now to `until`.
fn msLeft(until: u64) u64 {
    return (until -| now()) / std.time.ns_per_ms;
}

/// Rank 0: whether the connection `peer` proved the key as rank 1 of 2. One that did not is the caller's to close.
fn proven(peer: p.socket_t, secret: *const auth.Secret, until: u64) bool {
    noDelay(peer) catch return false;
    const who = auth.accept(peer, secret, &.{.flashnext}, msLeft(until)) catch |e| {
        var at: [64]u8 = undefined;
        std.log.warn("flashnext: a connection from {s} proved no key and is ignored: {s}", .{ auth.peerText(peer, &at), auth.explain(e) orelse @errorName(e) });
        return false;
    };
    return who.rank == 1 and who.world == 2;
}

/// Rank 1: proves the key to rank 0 over the connected `fd`, which closes when the proof fails.
fn prove(fd: p.socket_t, secret: *const auth.Secret, until: u64) !Link {
    _ = auth.connect(fd, secret, .flashnext, 1, 2, msLeft(until)) catch |e| {
        std.log.warn("flashnext: rank 1 and rank 0 did not prove the group's key: {s}", .{auth.explain(e) orelse @errorName(e)});
        _ = std.c.close(fd);
        return error.RankUnproven;
    };
    return .{ .fd = fd };
}

/// A Unix socket, a loopback peer, or the same address at both ends of the link.
pub fn sameHost(local: *const std.Io.Threaded.PosixAddress, peer: *const std.Io.Threaded.PosixAddress) bool {
    if (peer.any.family == p.AF.UNIX) return true;
    if (local.any.family != peer.any.family) return false;
    const loop6 = [16]u8{ 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 };
    return switch (peer.any.family) {
        p.AF.INET => peer.in.addr == local.in.addr or std.mem.toBytes(peer.in.addr)[0] == 127,
        p.AF.INET6 => std.mem.eql(u8, &peer.in6.addr, &local.in6.addr) or std.mem.eql(u8, &peer.in6.addr, &loop6),
        else => false,
    };
}

fn socket(family: u32) !p.socket_t {
    const fd = std.c.socket(family, p.SOCK.STREAM | p.SOCK.NONBLOCK | p.SOCK.CLOEXEC, 0);
    if (p.errno(fd) != .SUCCESS) return error.RankSocket;
    errdefer _ = std.c.close(fd);
    try noDelay(fd);
    return fd;
}

fn noDelay(fd: p.socket_t) !void {
    const one: c_int = 1;
    try p.setsockopt(fd, p.IPPROTO.TCP, p.TCP.NODELAY, std.mem.asBytes(&one));
}

test "rank frames are versioned, bounded and exact" {
    const h: Header = .{ .kind = .forward, .sequence = 700, .object = 19, .arg = 42, .bytes = max_payload, .flags = 3 };
    var raw = try h.encode();
    try std.testing.expectEqualDeep(h, try Header.decode(&raw));
    raw[0] = 0;
    try std.testing.expectError(error.BadRankFrame, Header.decode(&raw));
    raw = try h.encode();
    @memset(raw[4..8], 0xff);
    try std.testing.expectError(error.BadRankFrame, Header.decode(&raw));
    raw = try h.encode();
    @memset(raw[32..36], 0xff);
    try std.testing.expectError(error.BadRankFrame, Header.decode(&raw));
    try std.testing.expectError(error.BadRankFrame, (Header{ .kind = .forward, .bytes = max_payload + 1 }).encode());
}

fn sendLater(fd: c_int, ms: u64, close: bool) void {
    const ts: platform.c.timespec = .{ .sec = @intCast(ms / 1000), .nsec = @intCast((ms % 1000) * std.time.ns_per_ms) };
    _ = platform.c.nanosleep(&ts, null);
    const byte: u8 = 7;
    if (close) _ = std.c.close(fd) else _ = std.c.send(fd, &byte, 1, 0);
}

fn sleeps() isize {
    return if (builtin.os.tag == .linux) p.getrusage(p.rusage.THREAD).nvcsw else 0;
}

test "a link wait polls briefly, then blocks, and still ends at its data, its deadline or its peer's exit" {
    if (builtin.os.tag == .windows) return error.SkipZigTest;
    var pair: [2]c_int = undefined;
    if (std.c.socketpair(p.AF.UNIX, p.SOCK.STREAM, 0, &pair) != 0) return error.SocketPair;
    defer _ = std.c.close(pair[0]);
    const flags = std.c.fcntl(pair[0], p.F.GETFL);
    _ = std.c.fcntl(pair[0], p.F.SETFL, flags | @as(c_int, @bitCast(@as(u32, @bitCast(p.O{ .NONBLOCK = true })))));
    const l: Link = .{ .fd = pair[0] };
    var byte: [1]u8 = .{0};
    var start = now();
    try std.testing.expectError(error.RankTimeout, l.receive(&byte, deadline(20)));
    try std.testing.expect(now() - start >= 20 * std.time.ns_per_ms and now() - start < std.time.ns_per_s);
    // a byte inside the short polls, then one after them: the short polls stop at warm_ns, then one poll blocks
    for ([_]u64{ 5, 600 }) |late| {
        start = now();
        const t = try std.Thread.spawn(.{}, sendLater, .{ pair[1], late, false });
        const before = sleeps();
        try l.receive(&byte, null);
        const polls = sleeps() - before;
        t.join();
        try std.testing.expect(byte[0] == 7 and now() - start >= late * std.time.ns_per_ms);
        if (builtin.os.tag == .linux and late > 50) try std.testing.expect(polls > 20 and polls < 2000);
        byte[0] = 0;
    }
    const t = try std.Thread.spawn(.{}, sendLater, .{ pair[1], 5, true });
    defer t.join();
    try std.testing.expectError(error.RankDisconnected, l.receive(&byte, deadline(1000)));
}
test "one host is a Unix socket, a loopback peer or one address at both ends; two addresses are two hosts" {
    const P = std.Io.Threaded.PosixAddress;
    const at = struct {
        fn v4(text: []const u8) P {
            var out: P = undefined;
            _ = std.Io.Threaded.addressToPosix(&(net.IpAddress.parse(text, 1) catch unreachable), &out);
            return out;
        }
    }.v4;
    const a = at("192.0.2.1");
    const b = at("192.0.2.2");
    const loop = at("127.0.0.1");
    const six = at("::1");
    const other6 = at("fd00::2");
    try std.testing.expect(!sameHost(&a, &b) and !sameHost(&b, &a));
    try std.testing.expect(sameHost(&a, &a) and sameHost(&loop, &loop) and sameHost(&a, &loop));
    try std.testing.expect(sameHost(&six, &six) and !sameHost(&other6, &at("fd00::3")) and !sameHost(&a, &other6));
    if (builtin.os.tag == .windows) return;
    var pair: [2]c_int = undefined;
    try std.testing.expect(std.c.socketpair(p.AF.UNIX, p.SOCK.STREAM, 0, &pair) == 0);
    defer for (pair) |fd| {
        _ = std.c.close(fd);
    };
    try std.testing.expect(try (Link{ .fd = pair[0] }).oneHost());
}

/// A port nothing listens on yet: bound once at 0 and released.
fn testPort() !u16 {
    const fd = try socket(p.AF.INET);
    defer _ = std.c.close(fd);
    var addr: p.sockaddr.in = .{ .port = 0, .addr = std.mem.nativeToBig(u32, 0x7f000001) };
    var len: p.socklen_t = @sizeOf(p.sockaddr.in);
    if (std.c.bind(fd, @ptrCast(&addr), len) != 0 or std.c.getsockname(fd, @ptrCast(&addr), &len) != 0) return error.RankBind;
    return std.mem.bigToNative(u16, addr.port);
}

const TestRank = struct {
    err: ?anyerror = null,
    got: ?Header = null,

    /// One rank of the pair: rank 0 sends its first frame once its peer is in, rank 1 reads it.
    fn run(port: u16, rank: usize, secret: auth.Secret, out: *TestRank) void {
        const link = Link.open(std.testing.io, "127.0.0.1", port, rank, 5000, &secret) catch |e| {
            out.err = e;
            return;
        };
        defer link.close();
        const until = deadline(5000);
        if (rank == 0) {
            link.sendHeader(.{ .kind = .hello, .arg = 0 }, until) catch |e| {
                out.err = e;
            };
            var end: [1]u8 = undefined;
            link.receive(&end, until) catch {}; // rank 1 leaves first
        } else out.got = link.receiveHeader(until) catch |e| blk: {
            out.err = e;
            break :blk null;
        };
    }
};

test "security: rank 0 takes only the peer that proves the key, and a stranger that came first gets no frame" {
    if (builtin.os.tag != .linux) return error.SkipZigTest; // Link.open is Linux's
    const secret = try auth.Secret.fromBytes("the pair's rank secret for the tests");
    const port = try testPort();
    var lead: TestRank = .{};
    const t0 = try std.Thread.spawn(.{}, TestRank.run, .{ port, 0, secret, &lead });
    // a stranger first, saying what an older build's rank 1 said: before the proof it was the peer and got the identity
    const stranger = blk: {
        const until = deadline(5000);
        while (now() < until) : (pause()) {
            const fd = std.c.socket(p.AF.INET, p.SOCK.STREAM | p.SOCK.CLOEXEC, 0);
            var addr: p.sockaddr.in = .{ .port = std.mem.nativeToBig(u16, port), .addr = std.mem.nativeToBig(u32, 0x7f000001) };
            if (std.c.connect(fd, @ptrCast(&addr), @sizeOf(p.sockaddr.in)) == 0) break :blk fd;
            _ = std.c.close(fd);
        }
        return error.RankTimeout;
    };
    defer _ = std.c.close(stranger);
    var said: [60]u8 = @splat(0);
    said[0..40].* = try (Header{ .kind = .hello, .arg = 1, .bytes = 20 }).encode();
    try std.testing.expectEqual(@as(isize, said.len), std.c.send(stranger, &said, said.len, p.MSG.NOSIGNAL));
    var back: [1]u8 = undefined;
    try std.testing.expectEqual(@as(isize, 0), std.c.recv(stranger, &back, 1, 0)); // closed with nothing sent
    var follow: TestRank = .{};
    const t1 = try std.Thread.spawn(.{}, TestRank.run, .{ port, 1, secret, &follow });
    t1.join();
    t0.join();
    try std.testing.expectEqual(@as(?anyerror, null), follow.err);
    try std.testing.expectEqual(@as(?anyerror, null), lead.err);
    try std.testing.expectEqual(Kind.hello, follow.got.?.kind);
}

test "security: a rank 1 with another key is refused and rank 0 keeps waiting for its peer" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const secret = try auth.Secret.fromBytes("the pair's rank secret for the tests");
    const other = try auth.Secret.fromBytes("another pair's secret for the tests");
    const port = try testPort();
    var lead: TestRank = .{};
    const t0 = try std.Thread.spawn(.{}, TestRank.run, .{ port, 0, secret, &lead });
    var wrong: TestRank = .{};
    TestRank.run(port, 1, other, &wrong);
    try std.testing.expectEqual(@as(?anyerror, error.RankUnproven), wrong.err);
    var follow: TestRank = .{};
    TestRank.run(port, 1, secret, &follow);
    t0.join();
    try std.testing.expectEqual(@as(?anyerror, null), follow.err);
    try std.testing.expectEqual(@as(?anyerror, null), lead.err);
}
