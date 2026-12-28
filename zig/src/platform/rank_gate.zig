//! Rank 0's accept loop: unproven connections prove the key side by side, so a silent one delays no rank.
const std = @import("std");
const builtin = @import("builtin");
const auth = @import("rank_auth.zig");
const windows = builtin.os.tag == .windows;
const posix = if (windows) @import("win_posix.zig") else std.posix;

/// Connections proving at once. A new one past this closes the oldest, so a flood of strangers holds no rank out.
pub const slots = 16;

pub const Error = error{
    /// The caller's deadline came before a connection proved the key.
    RankAuthTimeout,
    /// The listening socket failed.
    AcceptFailed,
};

/// A connection that proved the key, now the caller's to close.
pub const Accepted = struct { fd: posix.socket_t, proven: auth.Proven };

/// The real sockets' operations.
pub const Native = struct {
    pub const Pending = auth.Pending;
    pub const nowMs = auth.nowMs;

    pub fn poll(fds: []posix.pollfd, ms: i32) usize {
        return posix.poll(fds, ms) catch 0;
    }

    /// A connection waiting on `l`, kept out of child processes; null when it left before it was taken.
    pub fn accept(l: posix.socket_t) Error!?posix.socket_t {
        const rc = posix.system.accept(l, null, null);
        switch (posix.errno(rc)) {
            .SUCCESS => {},
            .INTR, .AGAIN, .CONNABORTED => return null,
            else => return error.AcceptFailed,
        }
        const fd: posix.socket_t = @intCast(rc);
        if (!windows) _ = std.c.fcntl(fd, posix.F.SETFD, @as(c_int, posix.FD_CLOEXEC));
        return fd;
    }

    pub fn close(fd: posix.socket_t) void {
        _ = posix.system.close(fd);
    }

    pub fn refused(name: []const u8, fd: posix.socket_t, e: anyerror) void {
        var at: [64]u8 = undefined;
        std.log.warn("{s}: a connection from {s} proved no key and is ignored: {s}", .{ name, auth.peerText(fd, &at), auth.explain(e) orelse @errorName(e) });
    }
};

/// The gate over real sockets.
pub const Gate = GateOf(Native);

/// A gate over `Ops`: `Pending`, `nowMs`, `poll`, `accept`, `close` and `refused` as `Native` has them.
pub fn GateOf(comptime Ops: type) type {
    return struct {
        const G = @This();
        listen: posix.socket_t,
        secret: *const auth.Secret,
        allowed: []const auth.Purpose,
        /// What a refusal's log line starts with, such as "tp bootstrap".
        name: []const u8,
        pending: [slots]?Ops.Pending = @splat(null),
        /// When each slot's connection came, as a count: the smallest is the oldest.
        order: [slots]u64 = @splat(0),
        taken: u64 = 0,

        /// The next connection to prove the key before `until` (ms, `nowMs`); the rest keep proving for the next call.
        pub fn next(g: *G, until: u64) Error!Accepted {
            while (true) {
                const now = Ops.nowMs();
                for (&g.pending) |*slot| if (slot.*) |*p| if (now >= p.deadline()) g.drop(slot, p.failed(g.secret, error.RankAuthTimeout));
                if (now >= until) return error.RankAuthTimeout;
                var fds: [slots + 1]posix.pollfd = undefined;
                var at: [slots + 1]usize = undefined;
                fds[0] = .{ .fd = g.listen, .events = posix.POLL.IN, .revents = 0 };
                var n: usize = 1;
                var wake = until;
                for (&g.pending, 0..) |*slot, i| if (slot.*) |*p| {
                    fds[n] = .{ .fd = p.fd, .events = p.events(), .revents = 0 };
                    at[n] = i;
                    n += 1;
                    wake = @min(wake, p.deadline());
                };
                if (Ops.poll(fds[0..n], @intCast(@min(wake -| now, 1000))) == 0) continue;
                for (fds[1..n], at[1..n]) |f, i| {
                    if (f.revents == 0) continue;
                    const slot = &g.pending[i];
                    const p = &slot.*.?;
                    const proven = (p.step(g.secret, g.allowed) catch |e| {
                        g.drop(slot, e);
                        continue;
                    }) orelse continue;
                    const fd = p.fd;
                    slot.* = null;
                    return .{ .fd = fd, .proven = proven };
                }
                if (fds[0].revents != 0) if (try Ops.accept(g.listen)) |fd| {
                    const i = g.free();
                    g.taken += 1;
                    g.order[i] = g.taken;
                    g.pending[i] = Ops.Pending.begin(fd, until -| Ops.nowMs());
                };
            }
        }

        /// Closes every connection still proving: rank 0 has its group, or has given up.
        pub fn deinit(g: *G) void {
            for (&g.pending) |*slot| if (slot.*) |p| {
                Ops.close(p.fd);
                slot.* = null;
            };
        }

        /// An empty slot, made by closing the oldest connection when every slot is proving.
        fn free(g: *G) usize {
            var oldest: usize = 0;
            for (g.pending, g.order, 0..) |slot, o, i| {
                if (slot == null) return i;
                if (o < g.order[oldest]) oldest = i;
            }
            g.drop(&g.pending[oldest], error.RankAuthCrowded);
            return oldest;
        }

        fn drop(g: *G, slot: *?Ops.Pending, e: anyerror) void {
            const fd = slot.*.?.fd;
            Ops.refused(g.name, fd, e);
            Ops.close(fd);
            slot.* = null;
        }
    };
}

const Test = struct {
    fn listener() !struct { posix.socket_t, posix.sockaddr.in } {
        const l: posix.socket_t = @intCast(posix.system.socket(posix.AF.INET, posix.SOCK.STREAM, 0));
        errdefer _ = posix.system.close(l);
        var addr: posix.sockaddr.in = .{ .port = 0, .addr = std.mem.nativeToBig(u32, 0x7f000001) };
        if (posix.errno(posix.system.bind(l, @ptrCast(&addr), @sizeOf(posix.sockaddr.in))) != .SUCCESS) return error.Bind;
        if (posix.errno(posix.system.listen(l, 64)) != .SUCCESS) return error.Listen;
        var len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
        if (posix.errno(posix.system.getsockname(l, @ptrCast(&addr), &len)) != .SUCCESS) return error.Name;
        return .{ l, addr };
    }

    fn dial(addr: *const posix.sockaddr.in) !posix.socket_t {
        const fd: posix.socket_t = @intCast(posix.system.socket(posix.AF.INET, posix.SOCK.STREAM, 0));
        errdefer _ = posix.system.close(fd);
        if (posix.errno(posix.system.connect(fd, @ptrCast(addr), @sizeOf(posix.sockaddr.in))) != .SUCCESS) return error.Connect;
        return fd;
    }

    /// A rank that waits for `after_ms`, then proves `secret` as rank 1 of 2; its fd stays open until `done`.
    fn rank(addr: posix.sockaddr.in, secret: auth.Secret, after_ms: u64, out: *?anyerror, done: *std.atomic.Value(bool)) void {
        std.Io.sleep(std.testing.io, .fromMilliseconds(@intCast(after_ms)), .awake) catch {};
        const fd = dial(&addr) catch |e| {
            out.* = e;
            return;
        };
        defer _ = posix.system.close(fd);
        _ = auth.connect(fd, &secret, .tp_control, 1, 2, 5000) catch |e| {
            out.* = e;
        };
        while (!done.load(.acquire)) std.Io.sleep(std.testing.io, .fromMilliseconds(5), .awake) catch {};
    }

    /// A stranger that sends one byte of a hello every 300 ms: each byte resets no deadline.
    fn drip(fd: posix.socket_t, done: *std.atomic.Value(bool)) void {
        const nonce: auth.key.Nonce = @splat(7);
        const h = auth.hello(@backingInt(auth.Purpose.tp_control), 1, 2, true, &nonce);
        for (h) |b| {
            if (done.load(.acquire)) return;
            _ = posix.system.write(fd, &[_]u8{b}, 1);
            std.Io.sleep(std.testing.io, .fromMilliseconds(300), .awake) catch {};
        }
    }
};

test "rank gate: silent and slow strangers that connect first do not delay a rank's proof" {
    if (windows) return error.SkipZigTest;
    const secret = try auth.Secret.fromBytes("a shared rank secret for the gate tests");
    const l, const addr = try Test.listener();
    defer _ = posix.system.close(l);
    var done: std.atomic.Value(bool) = .init(false);
    // silent strangers and one that drips a hello connect before the rank, and stay open throughout
    var strangers: [4]posix.socket_t = undefined;
    for (&strangers) |*fd| fd.* = try Test.dial(&addr);
    defer for (strangers) |fd| {
        _ = posix.system.close(fd);
    };
    const dripper = try std.Thread.spawn(.{}, Test.drip, .{ strangers[3], &done });
    defer dripper.join();
    var err: ?anyerror = null;
    const thread = try std.Thread.spawn(.{}, Test.rank, .{ addr, secret, 100, &err, &done });
    defer thread.join();
    defer done.store(true, .release);
    var g: Gate = .{ .listen = l, .secret = &secret, .allowed = &.{.tp_control}, .name = "rank gate test" };
    defer g.deinit();
    const t0 = auth.nowMs();
    const got = try g.next(t0 + 10_000);
    defer _ = posix.system.close(got.fd);
    const took = auth.nowMs() - t0;
    // one stranger's own hello budget is first_ms: a serial acceptor would still be waiting on the first one
    try std.testing.expect(took < auth.first_ms / 2);
    try std.testing.expectEqual(@as(u32, 1), got.proven.rank);
    try std.testing.expectEqual(auth.Purpose.tp_control, got.proven.purpose);
    try std.testing.expectEqual(@as(?anyerror, null), err);
}

test "rank gate: a flood past the slots closes the oldest stranger and the rank still proves" {
    if (windows) return error.SkipZigTest;
    const secret = try auth.Secret.fromBytes("a shared rank secret for the gate tests");
    const l, const addr = try Test.listener();
    defer _ = posix.system.close(l);
    var strangers: [slots + 4]posix.socket_t = undefined;
    for (&strangers) |*fd| fd.* = try Test.dial(&addr);
    defer for (strangers) |fd| {
        _ = posix.system.close(fd);
    };
    var done: std.atomic.Value(bool) = .init(false);
    var err: ?anyerror = null;
    const thread = try std.Thread.spawn(.{}, Test.rank, .{ addr, secret, 50, &err, &done });
    defer thread.join();
    defer done.store(true, .release);
    var g: Gate = .{ .listen = l, .secret = &secret, .allowed = &.{.tp_control}, .name = "rank gate test" };
    defer g.deinit();
    const t0 = auth.nowMs();
    const got = try g.next(t0 + 10_000);
    defer _ = posix.system.close(got.fd);
    try std.testing.expect(auth.nowMs() - t0 < auth.first_ms / 2);
    try std.testing.expectEqual(@as(u32, 1), got.proven.rank);
    var held: usize = 0;
    for (g.pending) |slot| held += @intFromBool(slot != null);
    try std.testing.expect(held <= slots);
    // with no rank left to come, the strangers still held prove nothing and the call ends at its deadline
    try std.testing.expectError(error.RankAuthTimeout, g.next(auth.nowMs() + 50));
}
