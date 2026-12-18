//! Fail fast on every rank: a failure or a vanished rank ends all ranks with exit 70 about a second later.
const std = @import("std");
const log = @import("log.zig");
const sock = @import("sock.zig");
const Config = @import("config.zig").Config;
const posix = std.posix;
/// Linux POLLRDHUP: the peer shut its side down (std has no name for it).
const pollrdhup: i16 = 0x2000;

pub const exit_code: u8 = 70;
const magic: u32 = 0x46463431;
const kind_mem: u32 = 1;
const kind_fail: u32 = 2;
/// rank 0's clean stop: the hang-up that follows is no failure (sent before rank 0 closes its sockets)
const kind_stop: u32 = 3;
const Frame = extern struct { magic: u32, kind: u32, value: i64 };
/// The reason kept when a peer's FAIL body does not arrive whole and open: fixed text, never the peer's bytes.
const cut_reason = "a peer's failure reason was cut short or did not open";

pub const max_ranks = 64;
pub const max_hooks = 8;

/// A callback with its context (an abort of a collective, rank 0's request failing); `reason` lives until exit.
pub const Hook = struct { ctx: *anyopaque, call: *const fn (ctx: *anyopaque, reason: []const u8) void };

pub const Fate = struct {
    rank: u32,
    world: u32,
    fds: [max_ranks]sock.Fd,
    grace_ns: u64,
    report_ns: u64,
    /// This rank's usable memory in bytes for the MEM report (default: MemAvailable).
    usable: *const fn () u64 = memAvailable,
    /// The process exit; tests replace it (it may return there).
    exit_fn: *const fn (u8) void = exitNow,
    hooks: [max_hooks]Hook = undefined,
    n_hooks: std.atomic.Value(u32) = .init(0),
    dead: std.atomic.Value(bool) = .init(false),
    closing: std.atomic.Value(bool) = .init(false),
    /// The exit callback returned and the failure owner stopped using this; serving exits inside the callback.
    exited: std.atomic.Value(bool) = .init(false),
    reason_buf: [512]u8 = undefined,
    reason_len: usize = 0,
    send_lock: std.atomic.Value(bool) = .init(false),
    /// Rank 0: each rank's last report (bytes) and its monotonic time.
    peer_mem: [max_ranks]std.atomic.Value(u64) = @splat(.init(0)),
    peer_mem_at: [max_ranks]std.atomic.Value(u64) = @splat(.init(0)),
    wake: [2]sock.Fd = .{ -1, -1 },
    thread: ?std.Thread = null,
    hook_thread: ?std.Thread = null,

    /// The channel over the bootstrap's sockets (`Bootstrap.release`); `start` runs its thread.
    pub fn init(cfg: Config, fds: [max_ranks]sock.Fd) Fate {
        return .{ .rank = cfg.rank, .world = cfg.world, .fds = fds, .grace_ns = cfg.grace_ns, .report_ns = cfg.report_ns };
    }

    pub fn start(f: *Fate) !void {
        return f.startWith(spawnWatcher);
    }

    fn spawnWatcher(f: *Fate) !std.Thread {
        return if (f.rank == 0) std.Thread.spawn(.{}, watch0, .{f}) else std.Thread.spawn(.{}, watchK, .{f});
    }

    fn startWith(f: *Fate, spawn: anytype) !void {
        var p: [2]c_int = undefined;
        const rc = if (@import("builtin").os.tag == .linux)
            std.c.pipe2(&p, .{ .CLOEXEC = true })
        else
            std.c.pipe(&p);
        if (rc != 0) return error.SocketFailed;
        for (p) |fd| _ = std.c.fcntl(fd, posix.F.SETFD, @as(c_int, posix.FD_CLOEXEC));
        f.wake = p;
        errdefer f.close();
        f.thread = try spawn(f);
    }

    /// Runs `hook` when the ranks go down; collectives register their abort here.
    pub fn onFail(f: *Fate, hook: Hook) void {
        const i = f.n_hooks.load(.acquire);
        std.debug.assert(i < max_hooks);
        f.hooks[i] = hook;
        f.n_hooks.store(i + 1, .release);
    }

    /// This rank failed (`where`: what it was doing): every rank goes down. Returns only in tests.
    pub fn fatal(f: *Fate, where: []const u8, err: anyerror) void {
        var buf: [256]u8 = undefined;
        const msg = std.fmt.bufPrint(&buf, "rank {d} failed in {s}: {t}", .{ f.rank, where, err }) catch "rank failed";
        f.die(msg, true);
    }

    /// This rank failed while booting: every rank goes down, and the thread is joined before the caller frees this.
    pub fn failBoot(f: *Fate, where: []const u8, err: anyerror) void {
        f.fatal(where, err);
        f.close();
    }

    /// A normal stop is coming (rank 0 before it tells the others; the others when told): later hang-ups are fine.
    pub fn expectStop(f: *Fate) void {
        f.closing.store(true, .release);
    }

    /// Rank 0's clean stop of every rank: a STOP frame to each ahead of its close, so followers end quietly.
    pub fn announceStop(f: *Fate) void {
        if (f.closing.swap(true, .acq_rel)) return;
        if (f.rank != 0) return;
        const h: Frame = .{ .magic = magic, .kind = kind_stop, .value = 0 };
        f.lock();
        defer f.unlock();
        for (f.fds[1..f.world]) |fd| if (fd >= 0) {
            _ = sock.trySend(fd, std.mem.asBytes(&h));
        };
    }

    /// Joins the watcher, any returning failure owner and its hooks before the sockets or callback owners go away.
    pub fn close(f: *Fate) void {
        f.closing.store(true, .release);
        if (f.wake[1] >= 0) _ = std.c.write(f.wake[1], "x", 1);
        if (f.thread) |t| t.join();
        f.thread = null;
        while (f.dead.load(.acquire) and !f.exited.load(.acquire)) sock.sleepNs(std.time.ns_per_ms);
        if (f.hook_thread) |t| t.join();
        f.hook_thread = null;
        for (&f.fds) |*fd| if (fd.* >= 0) {
            sock.close(fd.*);
            fd.* = -1;
        };
        for (f.wake) |fd| if (fd >= 0) sock.close(fd);
        f.wake = .{ -1, -1 };
    }

    /// Rank 0: rank `r`'s last reported usable bytes and the age of the report, or null before its first.
    pub fn peerMem(f: *const Fate, r: u32) ?struct { bytes: u64, age_ns: u64 } {
        const at = f.peer_mem_at[r].load(.acquire);
        if (at == 0) return null;
        return .{ .bytes = f.peer_mem[r].load(.acquire), .age_ns = sock.nowNs() -| at };
    }

    pub fn reason(f: *const Fate) []const u8 {
        return f.reason_buf[0..f.reason_len];
    }

    fn lock(f: *Fate) void {
        while (f.send_lock.swap(true, .acquire)) std.atomic.spinLoopHint();
    }

    fn unlock(f: *Fate) void {
        f.send_lock.store(false, .release);
    }

    fn die(f: *Fate, why: []const u8, own: bool) void {
        f.dieWith(why, own, spawnHooks);
    }

    fn spawnHooks(f: *Fate, r: []const u8) !std.Thread {
        return std.Thread.spawn(.{}, runHooks, .{ f, r });
    }

    fn dieWith(f: *Fate, why: []const u8, own: bool, spawn: anytype) void {
        if (f.dead.swap(true, .acq_rel)) {
            // the first caller exits the process; a second (the fate thread or a round thread) waits for it
            while (!f.exited.load(.acquire)) sock.sleepNs(10 * std.time.ns_per_ms);
            return;
        }
        const n = @min(why.len, f.reason_buf.len);
        @memcpy(f.reason_buf[0..n], why[0..n]);
        f.reason_len = n;
        const r = f.reason();
        log.warn("[tensorfold] tp fail-fast: rank {d}: {s}; exiting ({d}) in {d} ms so every rank restarts", .{ f.rank, r, exit_code, f.grace_ns / std.time.ns_per_ms });
        // aborts first: kernels waiting on the dead peer end now; a hook that blocks cannot hold the exit
        if (spawn(f, r)) |t| f.hook_thread = t else |err| {
            log.warn("[tensorfold] tp fail-fast: abort hooks could not start ({t}); the exit deadline still applies", .{err});
        }
        if (!f.closing.load(.acquire)) {
            const head: Frame = .{ .magic = magic, .kind = kind_fail, .value = @intCast(r.len) };
            f.lock();
            for (f.fds[0..f.world]) |fd| if (fd >= 0) {
                if (own or f.rank == 0) {
                    _ = sock.trySend(fd, std.mem.asBytes(&head));
                    _ = sock.trySend(fd, r);
                }
                sock.hangup(fd);
            };
            f.unlock();
        }
        sock.sleepNs(f.grace_ns);
        f.exit_fn(exit_code);
        f.exited.store(true, .release);
    }

    fn runHooks(f: *Fate, r: []const u8) void {
        const n = f.n_hooks.load(.acquire);
        for (f.hooks[0..n]) |h| h.call(h.ctx, r);
    }

    /// Reads one frame from `fd`: a MEM report, a FAIL (the ranks go down), or the end (the peer is gone).
    fn readFrame(f: *Fate, peer: u32, fd: sock.Fd) bool {
        var h: Frame = undefined;
        const deadline = sock.nowNs() + std.time.ns_per_s;
        sock.recvExact(fd, std.mem.asBytes(&h), deadline) catch {
            if (f.closing.load(.acquire)) return false;
            var buf: [128]u8 = undefined;
            f.die(std.fmt.bufPrint(&buf, "rank {d} closed the fate channel (it failed, exited or was killed)", .{peer}) catch "peer gone", false);
            return false;
        };
        if (h.magic != magic) {
            f.die("a frame that is not the fate channel's", false);
            return false;
        }
        if (h.kind == kind_stop) {
            // rank 0 stops every rank: its hang-up is next, and no failure
            f.closing.store(true, .release);
            return false;
        }
        if (h.kind == kind_mem) {
            f.peer_mem[peer].store(@intCast(@max(h.value, 0)), .release);
            f.peer_mem_at[peer].store(sock.nowNs(), .release);
            return true;
        }
        var text: [512]u8 = undefined;
        const len: usize = @intCast(std.math.clamp(h.value, 0, text.len));
        sock.recvExact(fd, text[0..len], deadline) catch {
            // a reason cut short or not opened is never kept, logged or relayed: only this rank's own words
            var buf: [128]u8 = undefined;
            f.die(std.fmt.bufPrint(&buf, "rank {d} sent a failure whose reason was cut short or did not open", .{peer}) catch cut_reason, false);
            return false;
        };
        f.die(if (len > 0) text[0..len] else "a peer failed", false);
        return false;
    }

    fn watch0(f: *Fate) void {
        var p: [max_ranks + 1]std.c.pollfd = undefined;
        var who: [max_ranks + 1]u32 = undefined;
        var n: usize = 0;
        for (f.fds[1..f.world], 1..) |fd, r| if (fd >= 0) {
            p[n] = .{ .fd = fd, .events = posix.POLL.IN | pollrdhup, .revents = 0 };
            who[n] = @intCast(r);
            n += 1;
        };
        p[n] = .{ .fd = f.wake[0], .events = posix.POLL.IN, .revents = 0 };
        while (!f.dead.load(.acquire) and !f.closing.load(.acquire)) {
            if (std.c.poll(&p, @intCast(n + 1), -1) <= 0) continue;
            for (p[0..n], who[0..n]) |*q, r| if (q.revents != 0) {
                if (!f.readFrame(r, q.fd)) return;
                while (sock.waiting(q.fd)) if (!f.readFrame(r, q.fd)) return; // frames one sealed record carried
            };
        }
    }

    fn watchK(f: *Fate) void {
        const fd = f.fds[0];
        var p = [_]std.c.pollfd{
            .{ .fd = fd, .events = posix.POLL.IN | pollrdhup, .revents = 0 },
            .{ .fd = f.wake[0], .events = posix.POLL.IN, .revents = 0 },
        };
        const ms: c_int = @intCast(@max(f.report_ns / std.time.ns_per_ms, 1));
        f.report(fd);
        while (!f.dead.load(.acquire) and !f.closing.load(.acquire)) {
            const ready = std.c.poll(&p, 2, ms);
            if (ready == 0) {
                f.report(fd);
                continue;
            }
            if (ready > 0 and p[0].revents != 0 and !f.readFrame(0, fd)) return;
            while (sock.waiting(fd)) if (!f.readFrame(0, fd)) return; // frames one sealed record carried
        }
    }

    /// One MEM frame, never blocking (a full buffer drops it: the next comes one period later).
    fn report(f: *Fate, fd: sock.Fd) void {
        const h: Frame = .{ .magic = magic, .kind = kind_mem, .value = @intCast(f.usable()) };
        f.lock();
        defer f.unlock();
        _ = sock.trySend(fd, std.mem.asBytes(&h));
    }
};

fn exitNow(code: u8) void {
    std.c._exit(code);
}

/// MemAvailable from /proc/meminfo in bytes (0 when unreadable).
pub fn memAvailable() u64 {
    const fd = std.c.open("/proc/meminfo", .{ .ACCMODE = .RDONLY });
    if (fd < 0) return 0;
    defer _ = std.c.close(fd);
    var buf: [4096]u8 = undefined;
    const n = std.c.read(fd, &buf, buf.len);
    if (n <= 0) return 0;
    const text = buf[0..@intCast(n)];
    const key = "MemAvailable:";
    const at = std.mem.indexOf(u8, text, key) orelse return 0;
    var it = std.mem.tokenizeAny(u8, text[at + key.len ..], " \n");
    const kb = std.fmt.parseInt(u64, it.next() orelse return 0, 10) catch return 0;
    return kb * 1024;
}

test "Failure boundaries: a failed watcher start gives back its wake pipe" {
    const Fail = struct {
        fn spawn(_: *Fate) !std.Thread {
            return error.OutOfMemory;
        }
    };
    var f = Fate.init(.{ .world = 1 }, @splat(-1));
    defer f.close();
    try std.testing.expectError(error.OutOfMemory, f.startWith(Fail.spawn));
    try std.testing.expectEqual(@as([2]sock.Fd, .{ -1, -1 }), f.wake);
}

test "Failure boundaries: an abort worker that cannot start never runs a blocking hook inline" {
    const Fail = struct {
        var exits: u32 = 0;
        fn spawn(_: *Fate, _: []const u8) !std.Thread {
            return error.OutOfMemory;
        }
        fn hook(_: *anyopaque, _: []const u8) void {
            @panic("an abort hook must not block the exit thread");
        }
        fn exit(code: u8) void {
            std.debug.assert(code == exit_code);
            exits += 1;
        }
    };
    var f = Fate.init(.{ .world = 1, .grace_ns = 0 }, @splat(-1));
    defer f.close();
    Fail.exits = 0;
    f.exit_fn = Fail.exit;
    f.onFail(.{ .ctx = &f, .call = Fail.hook });
    f.dieWith("failed abort start", true, Fail.spawn);
    try std.testing.expectEqual(@as(u32, 1), Fail.exits);
    try std.testing.expect(f.exited.load(.acquire));
    try std.testing.expect(f.hook_thread == null);
}

/// Rank 0's watcher after rank 1's FAIL header declares `peer_text`: what it keeps, gives its hooks and sends rank 2.
const Cut = struct {
    const peer_text = "PEER REASON 5e1f: never stored, logged or relayed whole or in part";
    const fixed = "rank 1 sent a failure whose reason was cut short or did not open";
    const End = enum { whole, closed, broken };
    var exits: std.atomic.Value(u32) = .init(0);
    var heard: [512]u8 = undefined;
    var heard_len: std.atomic.Value(usize) = .init(0);
    fn exit(_: u8) void {
        _ = exits.fetchAdd(1, .acq_rel);
    }
    fn hook(_: *anyopaque, r: []const u8) void {
        const n = @min(r.len, heard.len);
        @memcpy(heard[0..n], r[0..n]);
        heard_len.store(n, .release);
    }
    /// A connected pair of sockets, both sealed under one session when `keyed`.
    fn pair(keyed: bool) ![2]sock.Fd {
        const l = try @import("bootstrap.zig").testListener();
        defer sock.close(l.fd);
        const until = sock.nowNs() + 5 * std.time.ns_per_s;
        const a = try sock.connect("localhost", l.port, until);
        const b = try sock.accept(l.fd, until);
        if (keyed) {
            const session: [32]u8 = @splat(7);
            try sock.seal(a, &session, true);
            try sock.seal(b, &session, false);
        }
        return .{ a, b };
    }
    /// Rank 1 sends the header and `sent` bytes of the body, then ends as `end` says; checks what rank 0 did with it.
    fn run(keyed: bool, sent: usize, end: End) !void {
        const t = std.testing;
        exits.store(0, .release);
        heard_len.store(0, .release);
        const one = try pair(keyed);
        defer sock.close(one[0]);
        const two = try pair(false);
        defer sock.close(two[1]);
        var fds: [max_ranks]sock.Fd = @splat(-1);
        fds[1] = one[1];
        fds[2] = two[0];
        var f = Fate.init(.{ .world = 3, .rank = 0, .grace_ns = 0, .report_ns = 20 * std.time.ns_per_ms }, fds);
        f.exit_fn = exit;
        f.onFail(.{ .ctx = &f, .call = hook });
        try f.start();
        errdefer f.close();
        const head: Frame = .{ .magic = magic, .kind = kind_fail, .value = peer_text.len };
        try sock.sendAll(one[0], std.mem.asBytes(&head));
        if (sent > 0) try sock.sendAll(one[0], peer_text[0..sent]);
        switch (end) {
            .whole => {},
            .closed => _ = std.c.shutdown(one[0], posix.SHUT.WR),
            .broken => _ = std.c.send(one[0], &@as([64]u8, @splat(0x5a)), 64, posix.MSG.NOSIGNAL),
        }
        const t0 = sock.nowNs();
        while (exits.load(.acquire) < 1) {
            if (sock.nowNs() - t0 > 5 * std.time.ns_per_s) return error.RankStayedUp;
            sock.sleepNs(std.time.ns_per_ms);
        }
        f.close();
        const want: []const u8 = if (end == .whole) peer_text else fixed;
        try t.expectEqual(@as(u32, 1), exits.load(.acquire));
        try t.expectEqualStrings(want, f.reason()); // the stored reason is the one the fail-fast log line prints
        try t.expectEqualStrings(want, heard[0..heard_len.load(.acquire)]);
        // rank 2 gets that FAIL and that reason, then the hang-up: no byte of a cut reason follows
        var got: [@sizeOf(Frame) + 1 + peer_text.len]u8 = undefined;
        const fwd: Frame = .{ .magic = magic, .kind = kind_fail, .value = @intCast(want.len) };
        try sock.recvExact(two[1], got[0 .. @sizeOf(Frame) + want.len], sock.nowNs() + 5 * std.time.ns_per_s);
        try t.expectEqualSlices(u8, std.mem.asBytes(&fwd), got[0..@sizeOf(Frame)]);
        try t.expectEqualStrings(want, got[@sizeOf(Frame)..][0..want.len]);
        try t.expectEqual(@as(isize, 0), std.c.recv(two[1], &got, got.len, 0));
    }
};

test "Failure boundaries: a FAIL whose reason is cut short or does not open keeps, hooks and relays fixed text only" {
    try Cut.run(false, 0, .closed);
    try Cut.run(false, 12, .closed);
    try Cut.run(true, 0, .closed);
    try Cut.run(true, 12, .closed);
    try Cut.run(true, 12, .broken);
    // and a whole reason, keyed or not, is kept, hooked and relayed as sent
    try Cut.run(false, Cut.peer_text.len, .whole);
    try Cut.run(true, Cut.peer_text.len, .whole);
}
