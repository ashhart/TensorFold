//! Cross-platform deadline-bounded TCP mutual-auth peer exchange and coordinator accept loop.
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const cluster_state_store = @import("cluster_state_store.zig");
const cluster_wizard = @import("cluster_wizard.zig");
const net = cluster_wizard.net;

pub const default_handshake_timeout_ms: u32 = 5_000;

const wire_magic = "TFJH";
const wire_version: u8 = 1;
const max_name_len: usize = net.max_cluster_name_len;
const max_ep_len: usize = 300;
const max_resolved_addrs: usize = 16;

const Status = enum(u8) {
    ok = 0,
    auth_failed = 1,
    cluster_id_mismatch = 2,
    token_expired = 3,
    transport_mismatch = 4,
    not_initialized = 5,
    bad_request = 6,
    capacity_full = 7,
    persist_failed = 8,
};

fn statusFromError(e: anyerror) Status {
    return switch (e) {
        error.PeerAuthFailed => .auth_failed,
        error.ClusterIdMismatch => .cluster_id_mismatch,
        error.TokenExpired, error.TokenNotYetValid => .token_expired,
        error.TransportMismatch => .transport_mismatch,
        error.CoordinatorNotInitialized => .not_initialized,
        error.TooManyPeers => .capacity_full,
        else => .bad_request,
    };
}

fn errorFromStatus(code: u8) anyerror {
    return switch (code) {
        @backingInt(Status.auth_failed) => error.PeerAuthFailed,
        @backingInt(Status.cluster_id_mismatch) => error.ClusterIdMismatch,
        @backingInt(Status.token_expired) => error.TokenExpired,
        @backingInt(Status.transport_mismatch) => error.TransportMismatch,
        @backingInt(Status.not_initialized) => error.CoordinatorNotInitialized,
        else => error.PeerUnavailable,
    };
}

fn transportFromByte(v: u8) !net.SelectedTransport {
    return switch (v) {
        1 => .rdma,
        2 => .thunderbolt,
        3 => .nccl,
        4 => .tcp,
        else => error.InvalidTransport,
    };
}

fn makeDeadline(io: std.Io, timeout_ms: u32) std.Io.Timeout {
    const ms: i64 = @intCast(@max(@as(u32, 1), timeout_ms));
    const now = std.Io.Clock.Timestamp.now(io, .awake);
    return .{ .deadline = now.addDuration(.{ .raw = std.Io.Duration.fromMilliseconds(ms), .clock = .awake }) };
}

fn remainingMs(io: std.Io, deadline: std.Io.Timeout) ?u32 {
    switch (deadline) {
        .deadline => |ts| {
            const now = std.Io.Clock.Timestamp.now(io, .awake);
            const rem_ns = ts.raw.nanoseconds - now.raw.nanoseconds;
            if (rem_ns <= 0) return null;
            const rem_ms = @divTrunc(rem_ns + std.time.ns_per_ms - 1, std.time.ns_per_ms);
            return @intCast(@min(rem_ms, std.math.maxInt(u32)));
        },
        .duration => |d| {
            if (d.raw.nanoseconds <= 0) return null;
            const rem_ms = @divTrunc(d.raw.nanoseconds + std.time.ns_per_ms - 1, std.time.ns_per_ms);
            return @intCast(@min(rem_ms, std.math.maxInt(u32)));
        },
        .none => return default_handshake_timeout_ms,
    }
}

fn applySocketTimeouts(stream: std.Io.net.Stream, ms: u32) void {
    if (comptime builtin.os.tag == .windows) return;
    const c = std.c;
    const tv: c.timeval = .{ .sec = @intCast(ms / 1000), .usec = @intCast((ms % 1000) * 1000) };
    _ = c.setsockopt(stream.socket.handle, c.SOL.SOCKET, c.SO.RCVTIMEO, &tv, @sizeOf(c.timeval));
    _ = c.setsockopt(stream.socket.handle, c.SOL.SOCKET, c.SO.SNDTIMEO, &tv, @sizeOf(c.timeval));
}

fn sleepMs(i: std.Io, d_ms: u32) std.Io.Cancelable!void {
    return i.sleep(std.Io.Duration.fromMilliseconds(@intCast(d_ms)), .awake);
}

/// Windows-safe single read bounded by `ms` via `Io.Select` + `io.operate(.net_read)` (`NtCancelIoFileEx`).
pub fn readOnceSelect(stream: std.Io.net.Stream, io: std.Io, dst: []u8, ms: u32) !usize {
    const Outcome = union(enum) { done: (std.Io.Cancelable || std.Io.net.Stream.Reader.Error)!std.Io.net.Stream.ReadResult, timed_out: std.Io.Cancelable!void };
    const H = struct {
        fn run(s: std.Io.net.Stream, i: std.Io, buf: []u8) (std.Io.Cancelable || std.Io.net.Stream.Reader.Error)!std.Io.net.Stream.ReadResult {
            var slices = [_][]u8{buf};
            return try (try i.operate(.{ .net_read = .{ .socket_handle = s.socket.handle, .data = &slices } })).net_read;
        }
    };
    var buf: [2]Outcome = undefined;
    var sel = std.Io.Select(Outcome).init(io, &buf);
    defer sel.cancelDiscard();
    sel.concurrent(.done, H.run, .{ stream, io, dst }) catch return error.SystemResources;
    sel.concurrent(.timed_out, sleepMs, .{ io, ms }) catch return error.SystemResources;
    return switch (try sel.await()) {
        .done => |res| (try res).data_len,
        .timed_out => error.Timeout,
    };
}

/// Windows-safe single write bounded by `ms` via `Io.Select` + `io.operate(.net_write)` (`NtCancelIoFileEx`).
pub fn writeOnceSelect(stream: std.Io.net.Stream, io: std.Io, src: []const u8, ms: u32) !usize {
    const Outcome = union(enum) { done: (std.Io.Cancelable || std.Io.net.Stream.Writer.Error)!usize, timed_out: std.Io.Cancelable!void };
    const H = struct {
        fn run(s: std.Io.net.Stream, i: std.Io, buf: []const u8) (std.Io.Cancelable || std.Io.net.Stream.Writer.Error)!usize {
            const slices = [_][]const u8{buf};
            return try (try i.operate(.{ .net_write = .{ .socket_handle = s.socket.handle, .data = &slices } })).net_write;
        }
    };
    var buf: [2]Outcome = undefined;
    var sel = std.Io.Select(Outcome).init(io, &buf);
    defer sel.cancelDiscard();
    sel.concurrent(.done, H.run, .{ stream, io, src }) catch return error.SystemResources;
    sel.concurrent(.timed_out, sleepMs, .{ io, ms }) catch return error.SystemResources;
    return switch (try sel.await()) {
        .done => |res| try res,
        .timed_out => error.Timeout,
    };
}

fn readExactDeadline(stream: std.Io.net.Stream, io: std.Io, dst: []u8, deadline: std.Io.Timeout) !void {
    var off: usize = 0;
    while (off < dst.len) {
        const rem = remainingMs(io, deadline) orelse return error.Timeout;
        const n = if (comptime builtin.os.tag == .windows)
            try readOnceSelect(stream, io, dst[off..], rem)
        else blk: {
            var slices = [_][]u8{dst[off..]};
            const res = try (try io.operateTimeout(.{ .net_read = .{ .socket_handle = stream.socket.handle, .data = &slices } }, deadline)).net_read;
            break :blk res.data_len;
        };
        if (n == 0) return error.EndOfStream;
        off += n;
    }
}

fn writeAllDeadline(stream: std.Io.net.Stream, io: std.Io, src: []const u8, deadline: std.Io.Timeout) !void {
    var off: usize = 0;
    while (off < src.len) {
        const rem = remainingMs(io, deadline) orelse return error.Timeout;
        const n = if (comptime builtin.os.tag == .windows)
            try writeOnceSelect(stream, io, src[off..], rem)
        else blk: {
            const slices = [_][]const u8{src[off..]};
            break :blk try (try io.operateTimeout(.{ .net_write = .{ .socket_handle = stream.socket.handle, .data = &slices } }, deadline)).net_write;
        };
        if (n == 0) return error.EndOfStream;
        off += n;
    }
}

fn writeStatusDeadline(stream: std.Io.net.Stream, io: std.Io, st: Status, deadline: std.Io.Timeout) std.Io.Cancelable!bool {
    const byte = [_]u8{@backingInt(st)};
    writeAllDeadline(stream, io, &byte, deadline) catch |e| return if (e == error.Canceled) error.Canceled else false;
    return true;
}

fn failStatus(stream: std.Io.net.Stream, io: std.Io, st: Status, deadline: std.Io.Timeout) std.Io.Cancelable!bool {
    _ = try writeStatusDeadline(stream, io, st, deadline);
    return false;
}

fn readExactOrFalse(stream: std.Io.net.Stream, io: std.Io, dst: []u8, deadline: std.Io.Timeout) std.Io.Cancelable!bool {
    readExactDeadline(stream, io, dst, deadline) catch |e| return if (e == error.Canceled) error.Canceled else false;
    return true;
}

fn writeAllOrFalse(stream: std.Io.net.Stream, io: std.Io, src: []const u8, deadline: std.Io.Timeout) std.Io.Cancelable!bool {
    writeAllDeadline(stream, io, src, deadline) catch |e| return if (e == error.Canceled) error.Canceled else false;
    return true;
}

pub const ResolverFn = *const fn (?*anyopaque, std.Io, []const u8, u16, *[max_resolved_addrs]std.Io.net.IpAddress) usize;

fn defaultLookup(_: ?*anyopaque, io: std.Io, host: []const u8, port: u16, out: *[max_resolved_addrs]std.Io.net.IpAddress) usize {
    const hn = std.Io.net.HostName.init(host) catch return 0;
    var q_buf: [32]std.Io.net.HostName.LookupResult = undefined;
    var queue: std.Io.Queue(std.Io.net.HostName.LookupResult) = .init(&q_buf);
    hn.lookup(io, &queue, .{ .port = port }) catch return 0;
    var v6_buf: [max_resolved_addrs]std.Io.net.IpAddress = undefined;
    var v4_n: usize = 0;
    var v6_n: usize = 0;
    while (queue.getOneUncancelable(io)) |item| {
        switch (item) {
            .address => |addr| switch (addr) {
                .ip4 => if (v4_n < max_resolved_addrs) {
                    out[v4_n] = addr;
                    v4_n += 1;
                },
                .ip6 => if (v6_n < max_resolved_addrs) {
                    v6_buf[v6_n] = addr;
                    v6_n += 1;
                },
            },
            .canonical_name => {},
        }
    } else |_| {}
    var i: usize = 0;
    while (i < v6_n and v4_n + i < max_resolved_addrs) : (i += 1) out[v4_n + i] = v6_buf[i];
    return v4_n + i;
}

const LookupJob = struct {
    host_buf: [std.Io.net.HostName.max_len]u8 = undefined,
    host_len: usize = 0,
    port: u16 = 0,
    addrs: [max_resolved_addrs]std.Io.net.IpAddress = undefined,
    addr_count: usize = 0,
    resolver: ResolverFn = defaultLookup,
    resolver_ctx: ?*anyopaque = null,
    state: std.atomic.Value(u32) = .init(0),
    refs: std.atomic.Value(u32) = .init(2),
};

fn runLookupJob(job: *LookupJob) void {
    var threaded: std.Io.Threaded = .init_single_threaded;
    const worker_io = threaded.io();
    job.addr_count = job.resolver(job.resolver_ctx, worker_io, job.host_buf[0..job.host_len], job.port, &job.addrs);
    job.state.store(1, .release);
    worker_io.futexWake(u32, &job.state.raw, 1);
    if (job.refs.fetchSub(1, .acq_rel) == 1) std.heap.page_allocator.destroy(job);
}

/// Resolves numeric literals, scoped IPv6, or DNS names via a detachable worker bounded by `timeout_ms`.
pub fn resolveCandidatesWith(io: std.Io, host: []const u8, port: u16, timeout_ms: u32, out: *[max_resolved_addrs]std.Io.net.IpAddress, resolver: ResolverFn, resolver_ctx: ?*anyopaque, worker_started: ?*bool) std.Io.Cancelable!usize {
    if (worker_started) |ws| ws.* = false;
    try io.checkCancel();
    if (std.Io.net.IpAddress.parse(host, port)) |ip| {
        out[0] = ip;
        return 1;
    } else |_| {}
    if (std.Io.net.IpAddress.resolve(io, host, port)) |ip| {
        out[0] = ip;
        return 1;
    } else |e| if (e == error.Canceled) return error.Canceled;
    const trimmed = std.mem.trimEnd(u8, host, ".");
    _ = std.Io.net.HostName.init(trimmed) catch return 0;

    const job = std.heap.page_allocator.create(LookupJob) catch return 0;
    job.* = .{ .host_len = trimmed.len, .port = port, .resolver = resolver, .resolver_ctx = resolver_ctx };
    @memcpy(job.host_buf[0..trimmed.len], trimmed);
    const thr = std.Thread.spawn(.{}, runLookupJob, .{job}) catch {
        std.heap.page_allocator.destroy(job);
        return 0;
    };
    if (worker_started) |ws| ws.* = true;
    thr.detach();
    defer if (job.refs.fetchSub(1, .acq_rel) == 1) std.heap.page_allocator.destroy(job);

    const deadline = makeDeadline(io, timeout_ms);
    while (job.state.load(.acquire) == 0) {
        if (remainingMs(io, deadline) == null) break;
        try io.futexWaitTimeout(u32, &job.state.raw, 0, deadline);
    }
    try io.checkCancel();
    if (job.state.load(.acquire) != 1) return 0;
    const count = @min(job.addr_count, max_resolved_addrs);
    @memcpy(out[0..count], job.addrs[0..count]);
    return count;
}

/// Resolves numeric IPv4/IPv6 literals, scoped IPv6, or DNS hostnames into `out` under `timeout_ms`.
pub fn resolveCandidates(io: std.Io, host: []const u8, port: u16, timeout_ms: u32, out: *[max_resolved_addrs]std.Io.net.IpAddress) std.Io.Cancelable!usize {
    return resolveCandidatesWith(io, host, port, timeout_ms, out, defaultLookup, null, null);
}

/// Resolves a numeric IPv4/IPv6 literal, scoped IPv6 address, or DNS hostname under the default deadline.
pub fn resolveHost(io: std.Io, host: []const u8, port: u16) std.Io.Cancelable!?std.Io.net.IpAddress {
    var addrs: [max_resolved_addrs]std.Io.net.IpAddress = undefined;
    const count = try resolveCandidates(io, host, port, default_handshake_timeout_ms, &addrs);
    return if (count > 0) addrs[0] else null;
}

fn connectPosixTimeout(addr: std.Io.net.IpAddress, ms: u32) !std.Io.net.Stream {
    const c = std.c;
    var storage: c.sockaddr.storage = undefined;
    var len: c.socklen_t = undefined;
    switch (addr) {
        .ip4 => |v| {
            const sa: *c.sockaddr.in = @ptrCast(@alignCast(&storage));
            sa.* = std.mem.zeroes(c.sockaddr.in);
            sa.family = c.AF.INET;
            sa.port = std.mem.nativeToBig(u16, v.port);
            sa.addr = @bitCast(v.bytes);
            len = @sizeOf(c.sockaddr.in);
        },
        .ip6 => |v| {
            const sa: *c.sockaddr.in6 = @ptrCast(@alignCast(&storage));
            sa.* = std.mem.zeroes(c.sockaddr.in6);
            sa.family = c.AF.INET6;
            sa.port = std.mem.nativeToBig(u16, v.port);
            sa.addr = v.bytes;
            sa.scope_id = v.interface.index;
            len = @sizeOf(c.sockaddr.in6);
        },
    }
    const fd = c.socket(@as(c_uint, storage.family), c.SOCK.STREAM, 0);
    if (fd < 0) return error.PeerUnavailable;
    errdefer _ = c.close(fd);
    _ = c.fcntl(fd, c.F.SETFD, @as(c_int, c.FD_CLOEXEC));
    const flags = c.fcntl(fd, c.F.GETFL);
    const nonblock: c_int = @bitCast(@as(u32, @bitCast(c.O{ .NONBLOCK = true })));
    if (flags < 0 or c.fcntl(fd, c.F.SETFL, flags | nonblock) < 0) return error.PeerUnavailable;
    if (c.connect(fd, @ptrCast(&storage), len) != 0) {
        if (c.errno(@as(c_int, -1)) != .INPROGRESS) return error.PeerUnavailable;
        var pfd = [_]c.pollfd{.{ .fd = fd, .events = c.POLL.OUT, .revents = 0 }};
        const poll_ms: c_int = @intCast(@min(ms, @as(u32, std.math.maxInt(c_int))));
        if (c.poll(&pfd, 1, poll_ms) != 1) return error.PeerUnavailable;
        var err_code: c_int = 0;
        var err_len: c.socklen_t = @sizeOf(c_int);
        if (c.getsockopt(fd, c.SOL.SOCKET, c.SO.ERROR, &err_code, &err_len) != 0 or err_code != 0) return error.PeerUnavailable;
    }
    if (c.fcntl(fd, c.F.SETFL, flags) < 0) return error.PeerUnavailable;
    const stream: std.Io.net.Stream = .{ .socket = .{ .handle = fd, .address = addr } };
    applySocketTimeouts(stream, ms);
    return stream;
}

fn connectWindowsTimeout(io: std.Io, addr: std.Io.net.IpAddress, ms: u32) !std.Io.net.Stream {
    const Outcome = union(enum) { connected: std.Io.net.IpAddress.ConnectError!std.Io.net.Stream, timed_out: std.Io.Cancelable!void };
    const H = struct {
        fn dial(a: std.Io.net.IpAddress, i: std.Io) std.Io.net.IpAddress.ConnectError!std.Io.net.Stream {
            return a.connect(i, .{ .mode = .stream });
        }
    };
    var buf: [2]Outcome = undefined;
    var sel = std.Io.Select(Outcome).init(io, &buf);
    defer while (sel.cancel()) |rem| {
        if (rem == .connected) if (rem.connected) |s| s.close(io) else |_| {};
    };
    sel.concurrent(.connected, H.dial, .{ addr, io }) catch return error.PeerUnavailable;
    sel.concurrent(.timed_out, sleepMs, .{ io, ms }) catch return error.PeerUnavailable;
    return switch (sel.await() catch return error.PeerUnavailable) {
        .connected => |res| res catch error.PeerUnavailable,
        .timed_out => error.PeerUnavailable,
    };
}

fn connectHost(io: std.Io, host: []const u8, port: u16, deadline: std.Io.Timeout) !std.Io.net.Stream {
    const dns_rem = remainingMs(io, deadline) orelse return error.PeerUnavailable;
    var addrs: [max_resolved_addrs]std.Io.net.IpAddress = undefined;
    const count = try resolveCandidates(io, host, port, dns_rem, &addrs);
    if (count == 0) return error.PeerUnavailable;
    for (addrs[0..count]) |addr| {
        const rem = remainingMs(io, deadline) orelse return error.PeerUnavailable;
        if (comptime builtin.os.tag == .windows) {
            if (connectWindowsTimeout(io, addr, rem)) |stream| return stream else |_| {}
        } else {
            if (connectPosixTimeout(addr, rem)) |stream| return stream else |_| {}
        }
    }
    return error.PeerUnavailable;
}

/// Deadline-bounded TCP client implementation of `cluster_wizard.PeerExchange`.
pub const TcpPeerExchange = struct {
    io: std.Io,
    host: []const u8,
    port: u16,
    timeout_ms: u32 = default_handshake_timeout_ms,
    deadline: std.Io.Timeout = .none,
    stream: ?std.Io.net.Stream = null,

    pub fn deinit(self: *TcpPeerExchange) void {
        if (self.stream) |s| s.close(self.io);
        self.stream = null;
    }

    pub fn exchange(self: *TcpPeerExchange) cluster_wizard.PeerExchange {
        const Adapter = struct {
            fn b(ctx: *anyopaque, hello: cluster_wizard.PeerHello) anyerror!cluster_wizard.PeerChallenge {
                return @as(*TcpPeerExchange, @ptrCast(@alignCast(ctx))).begin(hello);
            }
            fn f(ctx: *anyopaque, confirm: cluster_wizard.PeerConfirm) anyerror!void {
                return @as(*TcpPeerExchange, @ptrCast(@alignCast(ctx))).finish(confirm);
            }
        };
        return .{ .ctx = self, .begin = Adapter.b, .finish = Adapter.f };
    }

    fn begin(self: *TcpPeerExchange, hello: cluster_wizard.PeerHello) !cluster_wizard.PeerChallenge {
        self.deinit();
        if (hello.joiner_name.len > max_name_len or hello.joiner_endpoint.len > max_ep_len) return error.InvalidEndpoint;
        self.deadline = makeDeadline(self.io, self.timeout_ms);
        const stream = connectHost(self.io, self.host, self.port, self.deadline) catch return error.PeerUnavailable;
        self.stream = stream;
        errdefer self.deinit();

        var frame: [5 + 8 + 1 + 32 + 2 + max_name_len + 2 + max_ep_len]u8 = undefined;
        defer std.crypto.secureZero(u8, &frame);
        var pos: usize = 0;
        @memcpy(frame[pos .. pos + 4], wire_magic);
        pos += 4;
        frame[pos] = wire_version;
        pos += 1;
        @memcpy(frame[pos .. pos + 8], &hello.cluster_id);
        pos += 8;
        frame[pos] = @backingInt(hello.requested_transport);
        pos += 1;
        @memcpy(frame[pos .. pos + 32], &hello.joiner_nonce);
        pos += 32;
        std.mem.writeInt(u16, frame[pos..][0..2], @intCast(hello.joiner_name.len), .little);
        pos += 2;
        @memcpy(frame[pos .. pos + hello.joiner_name.len], hello.joiner_name);
        pos += hello.joiner_name.len;
        std.mem.writeInt(u16, frame[pos..][0..2], @intCast(hello.joiner_endpoint.len), .little);
        pos += 2;
        @memcpy(frame[pos .. pos + hello.joiner_endpoint.len], hello.joiner_endpoint);
        pos += hello.joiner_endpoint.len;

        writeAllDeadline(stream, self.io, frame[0..pos], self.deadline) catch return error.PeerUnavailable;

        var status_b: [1]u8 = undefined;
        readExactDeadline(stream, self.io, &status_b, self.deadline) catch return error.PeerUnavailable;
        if (status_b[0] != @backingInt(Status.ok)) return errorFromStatus(status_b[0]);

        var ch: cluster_wizard.PeerChallenge = undefined;
        readExactDeadline(stream, self.io, &ch.coordinator_nonce, self.deadline) catch return error.PeerUnavailable;
        readExactDeadline(stream, self.io, &ch.coordinator_proof, self.deadline) catch return error.PeerUnavailable;
        return ch;
    }

    fn finish(self: *TcpPeerExchange, confirm: cluster_wizard.PeerConfirm) !void {
        const stream = self.stream orelse return error.PeerUnavailable;
        defer self.deinit();

        writeAllDeadline(stream, self.io, &confirm.joiner_proof, self.deadline) catch return error.PeerUnavailable;
        var ack: [1]u8 = undefined;
        readExactDeadline(stream, self.io, &ack, self.deadline) catch return error.PeerUnavailable;
        if (ack[0] != @backingInt(Status.ok)) return errorFromStatus(ack[0]);
    }
};

fn rollbackMembership(a: Allocator, state: *cluster_wizard.ClusterState, prev_peer_count: usize, prev_session_key: ?cluster_wizard.Secret) void {
    while (state.peers.items.len > prev_peer_count) {
        var popped = state.peers.pop().?;
        popped.deinit(a);
    }
    if (state.session_key) |*sk| std.crypto.secureZero(u8, sk);
    state.session_key = prev_session_key;
}

fn acceptOnceSelect(server: *std.Io.net.Server, io: std.Io, ms: u32) std.Io.Cancelable!?std.Io.net.Stream {
    const Outcome = union(enum) { accepted: std.Io.net.Server.AcceptError!std.Io.net.Stream, timed_out: std.Io.Cancelable!void };
    const H = struct {
        fn acc(s: *std.Io.net.Server, i: std.Io) std.Io.net.Server.AcceptError!std.Io.net.Stream {
            return s.accept(i);
        }
    };
    var buf: [2]Outcome = undefined;
    var sel = std.Io.Select(Outcome).init(io, &buf);
    defer while (sel.cancel()) |rem| {
        if (rem == .accepted) if (rem.accepted) |s| s.close(io) else |_| {};
    };
    sel.concurrent(.accepted, H.acc, .{ server, io }) catch return null;
    sel.concurrent(.timed_out, sleepMs, .{ io, ms }) catch return null;
    return switch (try sel.await()) {
        .accepted => |res| res catch |e| if (e == error.Canceled) error.Canceled else null,
        .timed_out => null,
    };
}

/// Accepts one connection under `timeout_ms`, checking optional `stop` between short slices.
pub fn acceptBounded(server: *std.Io.net.Server, io: std.Io, timeout_ms: u32, stop: ?*const std.atomic.Value(bool)) ?std.Io.net.Stream {
    const deadline = makeDeadline(io, timeout_ms);
    while (true) {
        if (stop) |s| if (s.load(.acquire)) return null;
        const rem = remainingMs(io, deadline) orelse return null;
        const maybe = acceptOnceSelect(server, io, @min(rem, @as(u32, 50))) catch return null;
        if (maybe) |stream| return stream;
    }
}

fn serveStream(a: Allocator, io: std.Io, stream: std.Io.net.Stream, state: *cluster_wizard.ClusterState, state_path: ?[]const u8, timeout_ms: u32, now_unix_s: ?i64) !bool {
    defer stream.close(io);
    const deadline = makeDeadline(io, timeout_ms);
    applySocketTimeouts(stream, timeout_ms);

    var hdr: [5]u8 = undefined;
    if (!(try readExactOrFalse(stream, io, &hdr, deadline))) return false;
    if (!std.mem.eql(u8, hdr[0..4], wire_magic) or hdr[4] != wire_version) return failStatus(stream, io, .bad_request, deadline);

    var cid: cluster_wizard.ClusterId = undefined;
    var tr_b: [1]u8 = undefined;
    var j_nonce: cluster_wizard.Nonce = undefined;
    defer std.crypto.secureZero(u8, &j_nonce);
    var len_b: [2]u8 = undefined;

    if (!(try readExactOrFalse(stream, io, &cid, deadline))) return false;
    if (!(try readExactOrFalse(stream, io, &tr_b, deadline))) return false;
    if (!(try readExactOrFalse(stream, io, &j_nonce, deadline))) return false;
    const req_tr = transportFromByte(tr_b[0]) catch return failStatus(stream, io, .transport_mismatch, deadline);

    if (!(try readExactOrFalse(stream, io, &len_b, deadline))) return false;
    const name_len = std.mem.readInt(u16, &len_b, .little);
    if (name_len == 0 or name_len > max_name_len) return failStatus(stream, io, .bad_request, deadline);
    var name_buf: [max_name_len]u8 = undefined;
    if (!(try readExactOrFalse(stream, io, name_buf[0..name_len], deadline))) return false;

    if (!(try readExactOrFalse(stream, io, &len_b, deadline))) return false;
    const ep_len = std.mem.readInt(u16, &len_b, .little);
    if (ep_len == 0 or ep_len > max_ep_len) return failStatus(stream, io, .bad_request, deadline);
    var ep_buf: [max_ep_len]u8 = undefined;
    if (!(try readExactOrFalse(stream, io, ep_buf[0..ep_len], deadline))) return false;

    if (state.peers.items.len >= cluster_state_store.max_peers) return failStatus(stream, io, .capacity_full, deadline);

    var acceptor: cluster_wizard.CoordinatorAcceptor = .{ .a = a, .io = io, .state = state, .now_unix_s = now_unix_s };
    defer acceptor.deinit();

    var ch = acceptor.begin(.{ .cluster_id = cid, .requested_transport = req_tr, .joiner_nonce = j_nonce, .joiner_name = name_buf[0..name_len], .joiner_endpoint = ep_buf[0..ep_len] }) catch |e| {
        if (e == error.Canceled) return error.Canceled;
        return failStatus(stream, io, statusFromError(e), deadline);
    };
    defer std.crypto.secureZero(u8, std.mem.asBytes(&ch));

    var ch_frame: [1 + 32 + 32]u8 = undefined;
    defer std.crypto.secureZero(u8, &ch_frame);
    ch_frame[0] = @backingInt(Status.ok);
    @memcpy(ch_frame[1..33], &ch.coordinator_nonce);
    @memcpy(ch_frame[33..65], &ch.coordinator_proof);
    if (!(try writeAllOrFalse(stream, io, &ch_frame, deadline))) return false;

    var j_proof: cluster_wizard.Mac = undefined;
    defer std.crypto.secureZero(u8, &j_proof);
    if (!(try readExactOrFalse(stream, io, &j_proof, deadline))) return false;

    if (state.peers.items.len >= cluster_state_store.max_peers) return failStatus(stream, io, .capacity_full, deadline);
    const prev_peers = state.peers.items.len;
    const prev_sk = state.session_key;

    acceptor.finish(.{ .joiner_proof = j_proof }) catch |e| return failStatus(stream, io, statusFromError(e), deadline);

    if (state_path) |path| {
        cluster_state_store.save(a, io, path, state) catch |e| {
            rollbackMembership(a, state, prev_peers, prev_sk);
            if (e == error.Canceled) return error.Canceled;
            try io.checkCancel();
            return failStatus(stream, io, .persist_failed, deadline);
        };
    }
    return writeStatusDeadline(stream, io, .ok, deadline);
}

/// Accepts one join handshake under `timeout_ms`, persisting coordinator state before sending ack.
pub fn serveOne(a: Allocator, io: std.Io, server: *std.Io.net.Server, state: *cluster_wizard.ClusterState, state_path: ?[]const u8, timeout_ms: u32, now_unix_s: ?i64) !bool {
    const stream = try server.accept(io);
    return serveStream(a, io, stream, state, state_path, timeout_ms, now_unix_s);
}

/// Accepts one join handshake within `accept_timeout_ms` (cancelable via `stop`) and `timeout_ms` I/O budget.
pub fn serveOneBounded(a: Allocator, io: std.Io, server: *std.Io.net.Server, state: *cluster_wizard.ClusterState, state_path: ?[]const u8, accept_timeout_ms: u32, timeout_ms: u32, now_unix_s: ?i64, stop: ?*const std.atomic.Value(bool)) !bool {
    const stream = acceptBounded(server, io, accept_timeout_ms, stop) orelse return false;
    return serveStream(a, io, stream, state, state_path, timeout_ms, now_unix_s);
}

/// Runs coordinator accept loop up to `max_accepts`, optional `max_attempts`, and optional accept timeout.
pub fn acceptLoopBounded(a: Allocator, io: std.Io, server: *std.Io.net.Server, state: *cluster_wizard.ClusterState, state_path: ?[]const u8, max_accepts: usize, max_attempts: usize, accept_timeout_ms: ?u32, timeout_ms: u32, now_unix_s: ?i64, stop: ?*const std.atomic.Value(bool)) !usize {
    var accepted: usize = 0;
    var attempts: usize = 0;
    while ((max_accepts == 0 or accepted < max_accepts) and (max_attempts == 0 or attempts < max_attempts)) {
        if (stop) |s| if (s.load(.acquire)) break;
        attempts += 1;
        const stream = if (accept_timeout_ms) |ams|
            acceptBounded(server, io, ams, stop) orelse break
        else
            try server.accept(io);
        if (try serveStream(a, io, stream, state, state_path, timeout_ms, now_unix_s)) accepted += 1;
    }
    return accepted;
}

/// Runs the coordinator TCP accept loop; stalled or failed peers do not wedge subsequent joins.
pub fn acceptLoop(a: Allocator, io: std.Io, server: *std.Io.net.Server, state: *cluster_wizard.ClusterState, state_path: ?[]const u8, max_accepts: usize, timeout_ms: u32, now_unix_s: ?i64) !usize {
    return acceptLoopBounded(a, io, server, state, state_path, max_accepts, 0, null, timeout_ms, now_unix_s, null);
}
