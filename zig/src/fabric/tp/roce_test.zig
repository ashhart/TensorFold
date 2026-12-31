//! The RoCE protocol end to end on host threads: two ranks, TCP bootstrap, proxy, shm or verbs (TF_TP_ROCE_TEST_HCA).
const std = @import("std");
const roce = @import("roce.zig");
const rv = @import("roce_verbs.zig");
const shm = @import("roce_shm.zig");
const guard = @import("roce_guard.zig");
const bootstrap = @import("bootstrap.zig");
const sock = @import("sock.zig");
const reference = @import("reference.zig");
const Bootstrap = bootstrap.Bootstrap;
const auth = @import("sys").rank_auth;
const config = @import("config.zig");

const Run = struct {
    port: u16,
    wire: roce.WireKind,
    devs: [2][]const u8 = .{ "", "" },
    ops: u32,
    timeout_ns: u64 = 10 * std.time.ns_per_s,
    /// Rank 1 stops after this many ops (rank 0 must then fail its next wait, by timeout or abort).
    stop_after: ?u32 = null,
    abort_after_ms: ?u64 = null,
    errs: [2]?anyerror = .{ null, null },
    done: [2]u32 = .{ 0, 0 },
    max_bytes: usize = 16 * 1024,
    /// Variable lengths (`Roce.allGatherV`'s contract): each op's lens[r] bytes of rank r's n, 0 and n included.
    var_lens: bool = false,
    /// Strides up to four slots through `hostGatherVChunked` (variable lengths, slot-sized ops).
    chunked: bool = false,
    /// The shm wire's stripes (2: the verbs wire's split over two HCAs).
    stripes: u32 = 1,
    /// --encrypt-link: a keyed group, every slot sealed.
    encrypt: bool = false,
    /// Rank 0 alters the last sealed byte of this post on its way.
    corrupt: ?u32 = null,
    /// Each rank's shm posts as the tap saw them: how many, and how many left their slot or the region.
    taps: [2]Tap = .{ .{}, .{} },
};

/// Counts an shm wire's posts and any stripe outside its slot, its flag words or the region.
const Tap = struct {
    posts: u32 = 0,
    outside: u32 = 0,
    tap: shm.PostTap = undefined,
    /// The rank's sealed region and the post to alter in it.
    local: []u8 = &.{},
    corrupt: ?u32 = null,
    /// Posts whose plain bytes showed in the sealed region.
    plain_seen: u32 = 0,

    fn seen(ctx: *anyopaque, l: guard.Layout, slot: u32, padded: u32, s: []const guard.Stripe) void {
        const t: *Tap = @ptrCast(@alignCast(ctx));
        t.posts += 1;
        if (t.corrupt) |k| if (k == t.posts) {
            const x = s[s.len - 1];
            t.local[x.local + x.len - 1] ^= 1;
        };
        var sum: u64 = 0;
        for (s) |x| {
            sum += x.len;
            const in_slot = x.local >= l.send + slot * l.slot and x.local + x.len <= l.send + (slot + 1) * l.slot;
            const in_peer = x.remote >= l.recv + slot * l.slot and x.remote + x.len <= l.recv + (slot + 1) * l.slot;
            if (!in_slot or !in_peer or x.remote + x.len > l.len or x.flag < l.flags or x.flag + 4 > l.send) t.outside += 1;
        }
        if (sum != padded) t.outside += 1;
    }
};

fn rank(run: *Run, me: u32, lfd: sock.Fd) void {
    run.errs[me] = body(run, me, lfd);
}

fn body(run: *Run, me: u32, lfd: sock.Fd) ?anyerror {
    const key: auth.Secret = if (run.encrypt) auth.Secret.fromBytes("a fictional group key of 32 bytes!!") catch |e| return e else .none;
    var b = (if (me == 0) Bootstrap.acceptWith(lfd, 2, 5 * std.time.ns_per_s, key) else Bootstrap.open(.{ .world = 2, .rank = 1, .link_port = run.port, .connect_timeout_ns = 5 * std.time.ns_per_s, .secret = key })) catch |e| return e;
    defer b.close();
    var spec: [1]rv.HcaSpec = .{.{}};
    if (run.wire == .verbs) _ = rv.parseSpecs(run.devs[me], @ptrCast(&spec)) catch |e| return e;
    const mine = &run.taps[me];
    mine.tap = .{ .ctx = mine, .seen = Tap.seen };
    const r = roce.Roce.init(null, &b, "", .{ .wire = run.wire, .hcas = if (run.wire == .verbs) &spec else &.{}, .max_bytes = run.max_bytes, .timeout_ns = run.timeout_ns, .shm_stripes = run.stripes, .tap = &mine.tap, .encrypt = run.encrypt }) catch |e| return e;
    defer r.deinit();
    mine.local = r.sealed;
    if (me == 0) mine.corrupt = run.corrupt;
    var abort_thread: ?std.Thread = null;
    defer if (abort_thread) |t| t.join();
    var in: [64 * 1024]u8 = undefined;
    var peer: [64 * 1024]u8 = undefined;
    var out: [128 * 1024]u8 = undefined;
    for (0..run.ops) |k| {
        if (run.stop_after) |s| if (k == s) {
            // rank 1 skips op s; rank 0 waits in it until its timeout, or until the abort armed now
            if (me == 1) {
                sock.sleepNs(300 * std.time.ns_per_ms);
                return null;
            }
            if (run.abort_after_ms) |ms| abort_thread = std.Thread.spawn(.{}, abortLater, .{ r, ms }) catch null;
        };
        // sizes from 1 byte to the slot, odd ones included, both slots and wrap-arounds
        const n = 1 + (k * 7919) % (if (run.chunked) 4 * run.max_bytes else run.max_bytes);
        reference.fill(in[0..n], .u8, me, k);
        reference.fill(peer[0..n], .u8, 1 - me, k);
        const lens: [2]u32 = if (k % 5 == 0) .{ 0, @intCast(n) } else .{ @intCast((k * 31) % (n + 1)), @intCast((k * 17 + 5) % (n + 1)) };
        const l: [2]usize = if (run.var_lens or run.chunked) .{ lens[0], lens[1] } else .{ n, n };
        if (run.chunked) {
            r.hostGatherVChunked(in[0..n], out[0 .. 2 * n], lens) catch |e| return e;
        } else r.hostGatherV(in[0..n], out[0 .. 2 * n], if (run.var_lens) lens else null) catch |e| return e;
        const r0 = if (me == 0) in[0..n] else peer[0..n];
        const r1 = if (me == 1) in[0..n] else peer[0..n];
        if (!std.mem.eql(u8, out[0..l[0]], r0[0..l[0]]) or !std.mem.eql(u8, out[n..][0..l[1]], r1[0..l[1]])) return error.WrongBytes;
        run.done[me] += 1;
    }
    r.check() catch |e| return e;
    // both ranks finish before either tears down (the peer may still read a flag this rank's wire writes)
    b.agree("done", "test end") catch |e| return e;
    return null;
}

fn abortLater(r: *roce.Roce, ms: u64) void {
    sock.sleepNs(ms * std.time.ns_per_ms);
    r.abort();
}

fn twoRanks(run: *Run) !void {
    const l = try bootstrap.testListener();
    defer sock.close(l.fd);
    run.port = l.port;
    const t1 = try std.Thread.spawn(.{}, rank, .{ run, 1, l.fd });
    rank(run, 0, l.fd);
    t1.join();
}

test "the RoCE protocol over the shm wire: 2,000 gathers of every size, bit for bit" {
    var run: Run = .{ .port = 0, .wire = .shm, .ops = 2000 };
    try twoRanks(&run);
    for (run.errs) |e| if (e) |err| return err;
    try std.testing.expectEqual([2]u32{ 2000, 2000 }, run.done);
}

test "the RoCE protocol with variable lengths over the shm wire: each rank posts its own padded count, empty shards included" {
    var run: Run = .{ .port = 0, .wire = .shm, .ops = 2000, .var_lens = true };
    try twoRanks(&run);
    for (run.errs) |e| if (e) |err| return err;
    try std.testing.expectEqual([2]u32{ 2000, 2000 }, run.done);
}

test "the shm wire striped as over two HCAs: every post inside its slot and the region, bytes and lengths exact" {
    var run: Run = .{ .port = 0, .wire = .shm, .ops = 2000, .var_lens = true, .stripes = 2 };
    try twoRanks(&run);
    for (run.errs) |e| if (e) |err| return err;
    try std.testing.expectEqual([2]u32{ 2000, 2000 }, run.done);
    for (run.taps) |t| {
        try std.testing.expectEqual(@as(u32, 2000), t.posts);
        try std.testing.expectEqual(@as(u32, 0), t.outside);
    }
}

test "chunked gathers over the shm wire: strides up to four slots in slot-sized ops, tails empty on both ranks skipped" {
    var run: Run = .{ .port = 0, .wire = .shm, .ops = 2000, .chunked = true, .stripes = 2 };
    try twoRanks(&run);
    for (run.errs) |e| if (e) |err| return err;
    try std.testing.expectEqual([2]u32{ 2000, 2000 }, run.done);
    for (run.taps) |t| {
        try std.testing.expect(t.posts > 2000);
        try std.testing.expectEqual(@as(u32, 0), t.outside);
    }
}

test "--encrypt-link over the shm wire: 2,000 gathers of every size up to two segments, striped, bit for bit" {
    var run: Run = .{ .port = 0, .wire = .shm, .ops = 2000, .var_lens = true, .stripes = 2, .encrypt = true, .max_bytes = 64 * 1024 };
    try twoRanks(&run);
    for (run.errs) |e| if (e) |err| return err;
    try std.testing.expectEqual([2]u32{ 2000, 2000 }, run.done);
    for (run.taps) |t| {
        try std.testing.expectEqual(@as(u32, 2000), t.posts);
        try std.testing.expectEqual(@as(u32, 0), t.outside);
    }
}

test "--encrypt-link chunked gathers over the shm wire: four slots a shard, sealed one op at a time" {
    var run: Run = .{ .port = 0, .wire = .shm, .ops = 2000, .chunked = true, .stripes = 2, .encrypt = true };
    try twoRanks(&run);
    for (run.errs) |e| if (e) |err| return err;
    try std.testing.expectEqual([2]u32{ 2000, 2000 }, run.done);
}

test "--encrypt-link security: a sealed byte altered on the wire aborts the receiving rank before its GPU flag" {
    var run: Run = .{ .port = 0, .wire = .shm, .ops = 50, .stripes = 2, .encrypt = true, .corrupt = 20, .timeout_ns = 500 * std.time.ns_per_ms };
    try twoRanks(&run);
    try std.testing.expectEqual(@as(?anyerror, error.Aborted), run.errs[1]);
    try std.testing.expectEqual(@as(u32, 19), run.done[1]);
    try std.testing.expect(run.errs[0] != null);
}

test "a peer that stops makes the waiting rank time out, and abort ends a wait at once" {
    var run: Run = .{ .port = 0, .wire = .shm, .ops = 50, .stop_after = 20, .timeout_ns = 100 * std.time.ns_per_ms };
    try twoRanks(&run);
    try std.testing.expectEqual(@as(?anyerror, error.Timeout), run.errs[0]);
    try std.testing.expectEqual(@as(u32, 20), run.done[0]);
    var run2: Run = .{ .port = 0, .wire = .shm, .ops = 50, .stop_after = 20, .abort_after_ms = 50 };
    const kept = roce.Roce.kept.load(.monotonic);
    try twoRanks(&run2);
    // the aborted rank keeps its region until exit, the other frees it
    try std.testing.expectEqual(kept + 1, roce.Roce.kept.load(.monotonic));
    try std.testing.expectEqual(@as(?anyerror, error.Aborted), run2.errs[0]);
    try std.testing.expectEqual(@as(?anyerror, null), run2.errs[1]);
}

test "the RoCE protocol over verbs (TF_TP_ROCE_TEST_HCA=dev0,dev1: soft-RoCE or real HCAs)" {
    const raw = std.c.getenv("TF_TP_ROCE_TEST_HCA") orelse return error.SkipZigTest;
    var it = std.mem.splitScalar(u8, std.mem.span(raw), ',');
    var run: Run = .{ .port = 0, .wire = .verbs, .ops = 2000 };
    run.devs = .{ it.next() orelse return error.SkipZigTest, it.next() orelse return error.SkipZigTest };
    try twoRanks(&run);
    for (run.errs) |e| if (e) |err| return err;
    try std.testing.expectEqual([2]u32{ 2000, 2000 }, run.done);
}

test "--encrypt-link forces the sealed path, refuses what it cannot seal, and both ranks must ask for it" {
    const t = std.testing;
    const key = try auth.Secret.fromBytes("a fictional group key of 32 bytes!!");
    const asked: config.Config = .{ .encrypt_link = true, .secret = key, .failfast = false };
    // `hardware: true` here stands in for a CPU built with AES instructions, so this test exercises the
    // sealed success path on every CI shard, including `-Dfixed-cpu` builds that have no real AES support.
    const c = try asked.sealedLink(true, false, true);
    try t.expectEqual(config.Backend.roce, c.backend);
    try t.expectEqual(config.Fallback.@"error", c.roce_fallback);
    try t.expectEqual(@as(usize, std.math.maxInt(usize)), c.roce_chunked_bytes);
    try t.expect(c.failfast and c.encrypt_link);
    var other = asked;
    other.world = 4;
    try t.expectError(error.BadSetting, other.sealedLink(true, false, true));
    other = asked;
    other.secret = .none;
    other.own_key = true;
    try t.expectError(error.BadSetting, other.sealedLink(true, false, true));
    try t.expectError(error.BadSetting, asked.sealedLink(false, false, true));
    try t.expectError(error.BadSetting, asked.sealedLink(true, true, true));
    // hardware=false refuses even when every other fact is satisfied: a build without AES never seals the link.
    try t.expectError(error.BadSetting, asked.sealedLink(true, false, false));
    var plain = asked;
    plain.encrypt_link = false;
    try t.expect(!std.mem.eql(u8, &asked.digest(), &plain.digest()));
}
