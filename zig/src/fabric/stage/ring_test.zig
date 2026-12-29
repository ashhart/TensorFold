//! Rings of 2 and 3 ranks on loopback threads: rows go round exact and in order, and every refusal fires as planted.
const std = @import("std");
const ring = @import("ring.zig");
const net = @import("net.zig");
const t = std.testing;

const most = 3;
const fp_a: [32]u8 = @splat(0xA5);
const key_a: [32]u8 = @splat(0x3C);

/// Every rank's listener first (kernel-picked ports), then their options.
const Setup = struct {
    peers: [most]ring.Peer,
    listeners: [most]net.Fd,
    opts: [most]ring.Options,

    fn init(s: *Setup, world: u32) !void {
        for (0..world) |i| {
            s.listeners[i] = try net.listen("127.0.0.1", 0);
            s.peers[i] = .{ .host = "127.0.0.1", .port = try net.port(s.listeners[i]) };
        }
        for (0..world) |i| s.opts[i] = .{ .rank = @intCast(i), .world = world, .peers = s.peers[0..world], .fingerprint = fp_a, .key = key_a, .timeout_ns = 5 * std.time.ns_per_s };
    }
};

const Joined = struct { r: ?ring.Ring = null, err: ?anyerror = null };

fn isErr(got: ?anyerror, want: anyerror) bool {
    return if (got) |e| e == want else false;
}

fn joinOne(o: ring.Options, l: net.Fd, out: *Joined) void {
    out.r = ring.Ring.join(o, l) catch |e| {
        out.err = e;
        return;
    };
}

/// Joins `world` ranks at once; each slot holds its ring or its error.
fn joinAll(s: *Setup, world: u32, out: []Joined) !void {
    var th: [most]std.Thread = undefined;
    for (0..world) |i| th[i] = try std.Thread.spawn(.{}, joinOne, .{ s.opts[i], s.listeners[i], &out[i] });
    for (th[0..world]) |x| x.join();
}

/// One round on rank `rank` of the ring: rank 0 sends `rows` and receives what the last rank sends back.
fn stage(r: *ring.Ring, round: u64, rows: []const u8, out: []u8, delay_ms: u64) !void {
    if (r.rank == 0) {
        try r.send(.plan, round, 0, &.{std.mem.asBytes(&round)});
        try r.send(.rows, round, @intCast(rows.len / 8), &.{ rows[0 .. rows.len / 2], rows[rows.len / 2 ..] });
        _ = try r.recv(.rows, round, out);
        return;
    }
    var plan: [8]u8 = undefined;
    _ = try r.recv(.plan, round, &plan);
    const h = try r.recv(.rows, round, out);
    if (delay_ms > 0) net.sleepNs(delay_ms * std.time.ns_per_ms);
    for (out[0..@intCast(h.bytes)]) |*b| b.* +%= 1; // a stage's work: every byte plus one
    if (r.rank + 1 < r.world) try r.send(.plan, round, 0, &.{&plan});
    try r.send(.rows, round, h.rows, &.{out[0..@intCast(h.bytes)]});
}

fn follower(r: *ring.Ring, rounds: u64, bytes: usize, delay_ms: u64, err: *?anyerror) void {
    var buf: [4096]u8 = undefined;
    var round: u64 = 1;
    while (round <= rounds) : (round += 1) stage(r, round, buf[0..bytes], &buf, delay_ms) catch |e| {
        err.* = e;
        r.close();
        return;
    };
}

fn roundTrip(world: u32, delay_ms: u64) !void {
    var s: Setup = undefined;
    try s.init(world);
    var j: [most]Joined = @splat(.{});
    try joinAll(&s, world, &j);
    for (j[0..world]) |x| try t.expect(x.err == null);
    defer for (j[0..world]) |*x| x.r.?.close();
    var errs: [most]?anyerror = @splat(null);
    var th: [most]std.Thread = undefined;
    for (1..world) |i| th[i] = try std.Thread.spawn(.{}, follower, .{ &j[i].r.?, 3, 0, delay_ms, &errs[i] });
    var rows: [4096]u8 = undefined;
    var back: [4096]u8 = undefined;
    for (1..4) |round| {
        for (&rows, 0..) |*b, i| b.* = @truncate(i * 7 + round);
        try stage(&j[0].r.?, round, &rows, &back, 0);
        for (rows, back) |a, b| try t.expectEqual(a +% @as(u8, @intCast(world - 1)), b);
    }
    for (th[1..world]) |x| x.join();
    for (errs[1..world]) |e| try t.expect(e == null);
}

test "stage ring: two and three ranks carry a plan and split rows round in order, every byte exact" {
    try roundTrip(2, 0);
    try roundTrip(3, 0);
}

test "stage ring: a slow middle stage only delays the ring, the bytes are the same" {
    try roundTrip(3, 30);
}

test "stage ring: another fingerprint or another world is refused at the hello" {
    var s: Setup = undefined;
    try s.init(2);
    s.opts[1].fingerprint[0] ^= 1;
    var j: [most]Joined = @splat(.{});
    try joinAll(&s, 2, &j);
    for (j[0..2]) |*x| if (x.r) |*r| r.close();
    try t.expect(isErr(j[0].err, error.OtherFingerprint) or isErr(j[1].err, error.OtherFingerprint));
    try s.init(2);
    s.opts[0].world = 3;
    s.opts[0].peers = &.{ s.peers[0], s.peers[1], s.peers[1] };
    j = @splat(.{});
    try joinAll(&s, 2, &j);
    for (j[0..2]) |*x| if (x.r) |*r| r.close();
    try t.expect(j[0].err != null or j[1].err != null);
}

/// Two joined ranks on loopback.
fn pair(j: *[most]Joined) !void {
    var s: Setup = undefined;
    try s.init(2);
    j.* = @splat(.{});
    try joinAll(&s, 2, j);
    for (j[0..2]) |x| try t.expect(x.err == null);
}

fn closePair(j: *[most]Joined) void {
    j[0].r.?.close();
    j[1].r.?.close();
}

test "stage ring: a rank without the key is refused by both its neighbours, in a ring of two and of three" {
    for ([_]u32{ 2, 3 }) |world| {
        var s: Setup = undefined;
        try s.init(world);
        s.opts[1].key[0] ^= 1;
        var j: [most]Joined = @splat(.{});
        try joinAll(&s, world, &j);
        for (j[0..world]) |*x| if (x.r) |*r| r.close();
        try t.expect(isErr(j[0].err, error.BadSecret) or isErr(j[0].err, error.Closed));
        try t.expect(isErr(j[1].err, error.BadSecret) or isErr(j[1].err, error.Closed));
        try t.expect(for (j[0..world]) |x| {
            if (isErr(x.err, error.BadSecret)) break true;
        } else false);
        if (world == 3) try t.expect(isErr(j[2].err, error.BadSecret) or isErr(j[2].err, error.Closed));
    }
}

test "stage ring: a stranger that connects and talks first is dropped with no secret byte sent" {
    var s: Setup = undefined;
    try s.init(2);
    const stranger = try net.connect("127.0.0.1", s.peers[1].port, net.nowNs() + std.time.ns_per_s);
    defer net.close(stranger);
    try net.sendAll(stranger, "GET / HTTP/1.1\r\nHost: stage-ring\r\n\r\nxxxxxxxx", net.nowNs() + std.time.ns_per_s);
    defer net.close(s.listeners[0]); // rank 0's backlog takes rank 1's connect, so rank 1 reaches its accept
    var o = s.opts[1];
    o.timeout_ns = 500 * std.time.ns_per_ms;
    try t.expectError(error.Timeout, ring.Ring.join(o, s.listeners[1]));
    var leaked: [1]u8 = undefined;
    try t.expectError(error.Closed, net.recvExact(stranger, &leaked, net.nowNs() + std.time.ns_per_s));
}

test "stage ring: a stray closed, junk or silent connection before the neighbour does not stop the ring" {
    const Kind = enum { close, junk, silent };
    for ([_]Kind{ .close, .junk, .silent }) |kind| {
        var s: Setup = undefined;
        try s.init(2);
        const deadline = net.nowNs() + 2 * std.time.ns_per_s;
        const stranger = try net.connect("127.0.0.1", s.peers[1].port, deadline);
        var close_stranger = true;
        defer if (close_stranger) net.close(stranger);
        switch (kind) {
            .close => {
                net.close(stranger);
                close_stranger = false;
            },
            .junk => try net.sendAll(stranger, "GET / HTTP/1.1\r\nHost: stage-ring\r\n\r\nxxxxxxxx", deadline),
            .silent => {},
        }
        var j: [most]Joined = @splat(.{});
        try joinAll(&s, 2, &j);
        for (j[0..2]) |*x| try t.expect(x.err == null);
        defer closePair(&j);
        var buf: [16]u8 = undefined;
        try j[0].r.?.send(.rows, 1, 1, &.{"ok"});
        const h = try j[1].r.?.recv(.rows, 1, &buf);
        try t.expectEqualStrings("ok", buf[0..@intCast(h.bytes)]);
    }
}

test "stage ring: silent strangers that connect first do not delay the neighbour's proof" {
    var s: Setup = undefined;
    try s.init(2);
    const deadline = net.nowNs() + 2 * std.time.ns_per_s;
    var strangers: [3]net.Fd = undefined;
    for (&strangers) |*fd| fd.* = try net.connect("127.0.0.1", s.peers[1].port, deadline);
    defer for (strangers) |fd| net.close(fd);
    const t0 = net.nowNs();
    var j: [most]Joined = @splat(.{});
    try joinAll(&s, 2, &j);
    for (j[0..2]) |x| try t.expect(x.err == null);
    defer closePair(&j);
    // each stranger's own hello window is 2 s: an acceptor that served them in turn would not have formed yet
    try t.expect(net.nowNs() - t0 < std.time.ns_per_s);
}

test "stage ring: a peer that sends a wrong proof reads zero proof bytes before the rank closes" {
    var s: Setup = undefined;
    try s.init(2);
    const deadline = net.nowNs() + 2 * std.time.ns_per_s;
    const NextHelper = struct {
        listener: net.Fd,
        deadline: u64,
        fn run(self: @This()) void {
            const fd = net.accept(self.listener, self.deadline) catch return;
            defer net.close(fd);
            const frame = @import("frame.zig");
            var h: [frame.size + 40]u8 = undefined;
            net.recvExact(fd, &h, self.deadline) catch return;
            var their_n: [32]u8 = undefined;
            net.recvExact(fd, &their_n, self.deadline) catch return;
            const my_n: [32]u8 = @splat(0x22);
            net.sendAll(fd, &my_n, self.deadline) catch return;
            var buf: [64]u8 = undefined;
            _ = net.recvExact(fd, &buf, self.deadline) catch {};
        }
    };
    const next_th = try std.Thread.spawn(.{}, NextHelper.run, .{NextHelper{ .listener = s.listeners[0], .deadline = deadline }});
    defer {
        net.close(s.listeners[0]);
        next_th.join();
    }
    var o = s.opts[1];
    o.timeout_ns = 1500 * std.time.ns_per_ms;
    var joined: Joined = .{};
    const rank1 = try std.Thread.spawn(.{}, joinOne, .{ o, s.listeners[1], &joined });

    const fake_prev = try net.connect("127.0.0.1", s.peers[1].port, deadline);
    defer net.close(fake_prev);
    const frame = @import("frame.zig");
    var hello_body: [40]u8 = undefined;
    std.mem.writeInt(u32, hello_body[0..4], 0, .little);
    std.mem.writeInt(u32, hello_body[4..8], 2, .little);
    hello_body[8..40].* = fp_a;
    const head = frame.encode(.{ .kind = .hello, .round = 0, .rows = 0, .bytes = 40 });
    try net.sendAll(fake_prev, &head, deadline);
    try net.sendAll(fake_prev, &hello_body, deadline);
    var their_nonce: [32]u8 = undefined;
    try net.recvExact(fake_prev, &their_nonce, deadline);
    const my_nonce: [32]u8 = @splat(0x11);
    try net.sendAll(fake_prev, &my_nonce, deadline);
    const bad_proof: [32]u8 = @splat(0xFF);
    try net.sendAll(fake_prev, &bad_proof, deadline);
    var leaked: [1]u8 = undefined;
    try t.expectError(error.Closed, net.recvExact(fake_prev, &leaked, deadline));

    rank1.join();
    if (joined.r) |*r| r.close();
    try t.expect(joined.err != null);
}

test "stage ring: outgoing handshake failure closes the accepted peer" {
    var s: Setup = undefined;
    try s.init(2);
    defer net.close(s.listeners[0]);
    const deadline = net.nowNs() + 3 * std.time.ns_per_s;
    const prev = try net.connect("127.0.0.1", s.peers[1].port, deadline);
    defer net.close(prev);
    var joined: Joined = .{};
    {
        const rank1 = try std.Thread.spawn(.{}, joinOne, .{ s.opts[1], s.listeners[1], &joined });
        defer rank1.join();
        const next = try net.accept(s.listeners[0], deadline);
        defer net.close(next);
        const frame = @import("frame.zig");
        var outgoing: [frame.size + 40 + 32]u8 = undefined;
        try net.recvExact(next, &outgoing, deadline);
        var hello: [40]u8 = undefined;
        std.mem.writeInt(u32, hello[0..4], 0, .little);
        std.mem.writeInt(u32, hello[4..8], 2, .little);
        hello[8..40].* = fp_a;
        const head = frame.encode(.{ .kind = .hello, .round = 0, .rows = 0, .bytes = hello.len });
        try net.sendAll(prev, &head, deadline);
        try net.sendAll(prev, &hello, deadline);
        var challenge: [32]u8 = undefined;
        try net.recvExact(prev, &challenge, deadline);
        const nonce: [32]u8 = @splat(0x11);
        try net.sendAll(prev, &nonce, deadline);
        net.hangUp(next);
    }
    if (joined.r) |*r| r.close();
    try t.expect(isErr(joined.err, error.Closed));
    var byte: [1]u8 = undefined;
    try t.expectError(error.Closed, net.recvExact(prev, &byte, deadline));
}

test "stage ring: a frame out of round or of another kind is refused, and the link is broken after it" {
    var buf: [16]u8 = undefined;
    var j: [most]Joined = undefined;
    try pair(&j);
    try t.expectError(error.OutOfOrder, j[0].r.?.send(.rows, 5, 0, &.{}));
    try t.expectError(error.Broken, j[0].r.?.send(.rows, 1, 0, &.{}));
    closePair(&j);
    try pair(&j);
    try j[0].r.?.send(.rows, 1, 0, &.{"abc"});
    try t.expectError(error.OutOfOrder, j[1].r.?.recv(.rows, 2, &buf));
    try t.expectError(error.Broken, j[1].r.?.recv(.rows, 1, &buf));
    closePair(&j);
    try pair(&j);
    try j[0].r.?.send(.plan, 1, 0, &.{"x"});
    try t.expectError(error.WrongKind, j[1].r.?.recv(.rows, 1, &buf));
    closePair(&j);
}

test "stage ring: a stop ends the next rank's wait, and that rank passes it on round the ring" {
    var buf: [16]u8 = undefined;
    var j: [most]Joined = undefined;
    try pair(&j);
    defer closePair(&j);
    try j[0].r.?.send(.rows, 1, 2, &.{"ab"});
    _ = try j[1].r.?.recv(.rows, 1, &buf);
    j[0].r.?.stop();
    try t.expectError(error.Stopped, j[1].r.?.recv(.rows, 2, &buf));
    j[1].r.?.stop();
    try t.expectError(error.Stopped, j[0].r.?.recv(.rows, 2, &buf));
}

test "stage ring: a stop after a send that failed mid-payload hangs up, so the next rank never sees a whole frame" {
    const big = 64 << 20; // past loopback's socket buffers, so the send times out partway
    const rows = try t.allocator.alloc(u8, big);
    defer t.allocator.free(rows);
    @memset(rows, 0x5A);
    const out = try t.allocator.alloc(u8, big);
    defer t.allocator.free(out);
    var j: [most]Joined = undefined;
    try pair(&j);
    defer closePair(&j);
    j[0].r.?.timeout_ns = 200 * std.time.ns_per_ms;
    try t.expectError(error.Timeout, j[0].r.?.send(.rows, 1, 1, &.{rows}));
    j[0].r.?.stop();
    try t.expectError(error.Closed, j[1].r.?.recv(.rows, 1, out));
}

test "stage ring: a frame past the receiver's buffer is refused before its payload is read" {
    var s: Setup = undefined;
    try s.init(2);
    var j: [most]Joined = @splat(.{});
    try joinAll(&s, 2, &j);
    defer j[0].r.?.close();
    defer j[1].r.?.close();
    try j[0].r.?.send(.rows, 1, 1, &.{"0123456789"});
    var small: [4]u8 = undefined;
    try t.expectError(error.TooLarge, j[1].r.?.recv(.rows, 1, &small));
}

test "stage ring: a rank that fails closes its links, and both neighbours of a three-ring see it" {
    var s: Setup = undefined;
    try s.init(3);
    var j: [most]Joined = @splat(.{});
    try joinAll(&s, 3, &j);
    defer j[0].r.?.close();
    defer j[2].r.?.close();
    j[1].r.?.close(); // rank 1 dies
    var buf: [16]u8 = undefined;
    try t.expectError(error.Closed, j[2].r.?.recv(.rows, 1, &buf));
    var closed = false;
    for (0..50) |_| {
        j[0].r.?.send(.rows, 1, 0, &.{"xxxxxxxxxxxxxxxx"}) catch |e| {
            closed = isErr(e, error.Closed);
            break;
        };
    }
    try t.expect(closed);
}

test "stage ring: a ring needs two ranks, a rank inside it and one address a rank" {
    const p = [_]ring.Peer{.{ .host = "127.0.0.1", .port = 1 }};
    try t.expectError(error.BadRing, ring.Ring.bind(.{ .rank = 0, .world = 1, .peers = &p, .fingerprint = fp_a, .key = key_a }));
    try t.expectError(error.BadRing, ring.Ring.bind(.{ .rank = 2, .world = 2, .peers = &.{ p[0], p[0] }, .fingerprint = fp_a, .key = key_a }));
    try t.expectError(error.BadRing, ring.Ring.bind(.{ .rank = 0, .world = 2, .peers = &p, .fingerprint = fp_a, .key = key_a }));
}
