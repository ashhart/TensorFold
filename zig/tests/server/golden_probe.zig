//! Batches 300 ms keep-alive probes across up to 16 connections so golden checks overlap idle waits.
const std = @import("std");
const platform = @import("sys");
const posix = platform.posix;
const Io = std.Io;

pub const window_ms: i64 = 300;
pub const max_pending: usize = 16;

pub const Result = struct {
    outcome_idx: usize,
    expected: []const u8,
    actual: []const u8,
};

pub const Entry = struct {
    fd: posix.socket_t,
    outcome_idx: usize,
    expected: []const u8,
    deadline: Io.Timestamp,
};

/// Blocking 300 ms probe for steps/cases that must run isolated; event = closed/data, silence = open.
pub fn blocking(fd: posix.socket_t) []const u8 {
    var pfd: [1]posix.pollfd = .{.{ .fd = fd, .events = posix.POLL.IN, .revents = 0 }};
    const n = posix.poll(&pfd, @intCast(window_ms)) catch return "open";
    if (n == 0) return "open";
    return classifyReadable(fd);
}

/// Non-blocking check for a connection that already closed or sent trailing bytes.
pub fn immediate(fd: posix.socket_t) ?[]const u8 {
    var pfd: [1]posix.pollfd = .{.{ .fd = fd, .events = posix.POLL.IN, .revents = 0 }};
    const n = posix.poll(&pfd, 0) catch return "open";
    if (n == 0) return null;
    return classifyReadable(fd);
}

fn classifyReadable(fd: posix.socket_t) []const u8 {
    var buf: [64]u8 = undefined;
    const got = posix.read(fd, &buf) catch return "closed";
    return if (got == 0) "closed" else "data";
}

/// Appends one mismatch line to an owned `why` slice without mutating the original backing memory.
pub fn appendWhy(a: std.mem.Allocator, existing: []const []const u8, res: Result) ![]const []const u8 {
    const msg = try std.fmt.allocPrint(a, "connection after: golden {s}, zig {s}", .{ res.expected, res.actual });
    const merged = try a.alloc([]const u8, existing.len + 1);
    @memcpy(merged[0..existing.len], existing);
    merged[existing.len] = msg;
    return merged;
}

/// Steps with explicit connection or inflight caps probe synchronously to keep counts isolated.
pub fn stepAllowsBatch(args: []const []const u8) bool {
    for (args) |arg| {
        if (std.mem.eql(u8, arg, "--max-connections") or
            std.mem.startsWith(u8, arg, "--max-connections=") or
            std.mem.eql(u8, arg, "--max-inflight") or
            std.mem.startsWith(u8, arg, "--max-inflight=")) return false;
    }
    return true;
}

/// Cases observing open_connections or cancellation drain pending idle probes before running.
pub fn caseNeedsExclusive(group: []const u8, name: []const u8) bool {
    return std.mem.indexOf(u8, group, "metrics") != null or
        std.mem.indexOf(u8, name, "metrics") != null or
        std.mem.eql(u8, group, "cancel") or
        std.mem.eql(u8, group, "admission");
}

pub const Batch = struct {
    entries: [max_pending]Entry = undefined,
    len: usize = 0,

    pub fn closeAll(self: *Batch) void {
        for (self.entries[0..self.len]) |e| _ = posix.system.close(e.fd);
        self.len = 0;
    }

    /// Reaps ready or expired entries without blocking, then queues `fd` (waiting for a slot if full).
    pub fn push(
        self: *Batch,
        io: Io,
        fd: posix.socket_t,
        outcome_idx: usize,
        expected: []const u8,
        ctx: anytype,
        comptime onResult: fn (@TypeOf(ctx), Result) anyerror!void,
    ) !void {
        try self.pollOnce(io, false, ctx, onResult);
        while (self.len == max_pending) try self.pollOnce(io, true, ctx, onResult);
        self.entries[self.len] = .{
            .fd = fd,
            .outcome_idx = outcome_idx,
            .expected = expected,
            .deadline = Io.Clock.awake.now(io).addDuration(.fromMilliseconds(window_ms)),
        };
        self.len += 1;
    }

    pub fn drainAll(
        self: *Batch,
        io: Io,
        ctx: anytype,
        comptime onResult: fn (@TypeOf(ctx), Result) anyerror!void,
    ) !void {
        while (self.len > 0) try self.pollOnce(io, true, ctx, onResult);
    }

    fn pollOnce(
        self: *Batch,
        io: Io,
        wait: bool,
        ctx: anytype,
        comptime onResult: fn (@TypeOf(ctx), Result) anyerror!void,
    ) !void {
        if (self.len == 0) return;
        var pfds: [max_pending]posix.pollfd = undefined;
        for (self.entries[0..self.len], 0..) |e, i| {
            pfds[i] = .{ .fd = e.fd, .events = posix.POLL.IN, .revents = 0 };
        }
        var timeout_ms: i32 = 0;
        if (wait) {
            const now = Io.Clock.awake.now(io);
            var min_ms: i64 = window_ms;
            for (self.entries[0..self.len]) |e| {
                const left = now.durationTo(e.deadline).toMilliseconds();
                if (left < min_ms) min_ms = left;
            }
            timeout_ms = if (min_ms <= 0) 0 else @intCast(@min(min_ms, window_ms));
        }
        const poll_err = blk: {
            _ = posix.poll(pfds[0..self.len], timeout_ms) catch break :blk true;
            break :blk false;
        };
        const now = Io.Clock.awake.now(io);
        var done: [max_pending]Result = undefined;
        var done_len: usize = 0;
        var write_i: usize = 0;
        for (0..self.len) |i| {
            const e = self.entries[i];
            const expired = poll_err or now.durationTo(e.deadline).toMilliseconds() <= 0;
            const ready = !poll_err and pfds[i].revents != 0;
            if (ready or expired) {
                const actual = if (ready) classifyReadable(e.fd) else "open";
                _ = posix.system.close(e.fd);
                done[done_len] = .{ .outcome_idx = e.outcome_idx, .expected = e.expected, .actual = actual };
                done_len += 1;
            } else {
                self.entries[write_i] = e;
                write_i += 1;
            }
        }
        self.len = write_i;
        for (done[0..done_len]) |r| try onResult(ctx, r);
    }
};

fn loopbackPair() !struct { client: posix.socket_t, server: posix.socket_t } {
    const ls_rc = posix.system.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (posix.errno(ls_rc) != .SUCCESS) return error.SocketFailed;
    const ls: posix.socket_t = @intCast(ls_rc);
    defer _ = posix.system.close(ls);
    var addr: posix.sockaddr.in = .{ .family = posix.AF.INET, .port = 0, .addr = 1 << 24 | 127 };
    if (posix.errno(posix.system.bind(ls, @ptrCast(&addr), @sizeOf(posix.sockaddr.in))) != .SUCCESS) return error.BindFailed;
    if (posix.errno(posix.system.listen(ls, 4)) != .SUCCESS) return error.ListenFailed;
    var len: posix.socklen_t = @sizeOf(posix.sockaddr.in);
    if (posix.errno(posix.system.getsockname(ls, @ptrCast(&addr), &len)) != .SUCCESS) return error.SockNameFailed;
    const cl_rc = posix.system.socket(posix.AF.INET, posix.SOCK.STREAM, 0);
    if (posix.errno(cl_rc) != .SUCCESS) return error.SocketFailed;
    const cl: posix.socket_t = @intCast(cl_rc);
    errdefer _ = posix.system.close(cl);
    if (posix.errno(posix.system.connect(cl, @ptrCast(&addr), @sizeOf(posix.sockaddr.in))) != .SUCCESS) return error.ConnectFailed;
    const sv_rc = posix.system.accept(ls, null, null);
    if (posix.errno(sv_rc) != .SUCCESS) return error.AcceptFailed;
    return .{ .client = cl, .server = @intCast(sv_rc) };
}

test "golden probe: step and case isolation predicates" {
    try std.testing.expect(stepAllowsBatch(&.{ "--api-key", "sk-cli", "--metrics-open" }));
    try std.testing.expect(!stepAllowsBatch(&.{ "--max-connections", "4" }));
    try std.testing.expect(!stepAllowsBatch(&.{"--max-connections=4"}));
    try std.testing.expect(!stepAllowsBatch(&.{ "--max-inflight", "0" }));
    try std.testing.expect(!stepAllowsBatch(&.{"--max-inflight=0"}));
    try std.testing.expect(caseNeedsExclusive("metrics-open", "metrics"));
    try std.testing.expect(caseNeedsExclusive("keys", "metrics-counted"));
    try std.testing.expect(caseNeedsExclusive("cancel", "client-leaves"));
    try std.testing.expect(caseNeedsExclusive("admission", "reject"));
    try std.testing.expect(!caseNeedsExclusive("chat", "basic"));
    try std.testing.expect(!caseNeedsExclusive("framing", "keepalive-three"));
}

test "golden probe: batch overlaps 300ms waits and classifies open, closed, and data" {
    const io = std.testing.io;
    var batch: Batch = .{};
    defer batch.closeAll();
    const Collector = struct {
        results: [max_pending]Result = undefined,
        count: usize = 0,
        fn record(self: *@This(), r: Result) !void {
            self.results[self.count] = r;
            self.count += 1;
        }
    };
    var col: Collector = .{};

    // 1. Peer-closed and trailing-data sockets resolve immediately when pushed.
    const closed_pair = try loopbackPair();
    _ = posix.system.close(closed_pair.server);
    const data_pair = try loopbackPair();
    defer _ = posix.system.close(data_pair.server);
    _ = posix.system.write(data_pair.server, "x", 1);

    // 2. Open sockets overlap their 300 ms observation windows in one batch (~300 ms, not 8 * 300 ms).
    var peers: [8]posix.socket_t = undefined;
    var opened: usize = 0;
    defer for (peers[0..opened]) |fd| {
        _ = posix.system.close(fd);
    };
    const t0 = Io.Clock.awake.now(io);
    try batch.push(io, closed_pair.client, 100, "closed", &col, Collector.record);
    try batch.push(io, data_pair.client, 101, "data", &col, Collector.record);
    for (0..peers.len) |i| {
        const p = try loopbackPair();
        peers[i] = p.server;
        opened += 1;
        try batch.push(io, p.client, i, "open", &col, Collector.record);
    }
    try batch.drainAll(io, &col, Collector.record);
    const elapsed_ms = t0.durationTo(Io.Clock.awake.now(io)).toMilliseconds();

    try std.testing.expectEqual(@as(usize, 10), col.count);
    for (col.results[0..col.count]) |r| {
        try std.testing.expectEqualStrings(r.expected, r.actual);
    }
    // 8 sequential 300 ms probes would take >= 2400 ms; batched must stay well below 1500 ms and >= 280 ms.
    try std.testing.expect(elapsed_ms >= 280);
    try std.testing.expect(elapsed_ms < 1500);
}
