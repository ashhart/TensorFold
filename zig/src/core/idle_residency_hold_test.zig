//! The idle residency hold on a recording backend: reuse across gaps, expiry, pressure, leases, shutdown and faults.
const std = @import("std");
const hold = @import("idle_residency_hold.zig");
const t = std.testing;

const sets = 4;
const MiB: u64 = 1 << 20;
const sizes = [sets]u64{ 300 * MiB, 200 * MiB, 120 * MiB, 80 * MiB };

/// Weight sets as host bytes at fixed addresses; residency is a flag; planted faults by call or by set.
const Fake = struct {
    bytes: [sets][256]u8 = undefined,
    address: [sets]u64 = .{ 0x1_0000_0000, 0x2_0000_0000, 0x3_0000_0000, 0x4_0000_0000 },
    resident: [sets]bool = @splat(false),
    /// Sets a live encoder is reading right now: releasing one is the misuse the hold must never commit.
    encoding: [sets]bool = @splat(false),
    residents: usize = 0,
    releases: usize = 0,
    fail_resident: ?usize = null,
    fail_release: ?usize = null,
    stuck: ?usize = null,
    moved: ?usize = null,
    misuse: bool = false,

    fn init() Fake {
        var f: Fake = .{};
        for (&f.bytes, 0..) |*b, s| for (b, 0..) |*x, i| {
            x.* = @truncate((s *% 0x9e37) ^ (i *% 131) ^ (i >> 3));
        };
        return f;
    }

    fn hit(count: *usize, fail: ?usize) bool {
        defer count.* += 1;
        return fail == count.*;
    }

    /// What a decode step computes from a set: a fold over its bytes, read through its address.
    fn infer(f: *const Fake, s: usize) u64 {
        var h = std.hash.Wyhash.init(f.address[s]);
        h.update(&f.bytes[s]);
        return h.final();
    }
};

const Backend = struct {
    f: *Fake,
    pub const Set = usize;
    pub fn resident(b: Backend, s: usize) bool {
        b.f.resident[s] = true; // a refused request too: Metal may have committed the set before it reports a shortfall
        return !Fake.hit(&b.f.residents, b.f.fail_resident);
    }
    pub fn release(b: Backend, s: usize) bool {
        if (b.f.encoding[s] or !b.f.resident[s]) b.f.misuse = true;
        if (Fake.hit(&b.f.releases, b.f.fail_release) or b.f.stuck == s) return false;
        b.f.resident[s] = false;
        return true;
    }
    pub fn layout(b: Backend, s: usize) u64 {
        return b.f.address[s] +% @as(u64, @intFromBool(b.f.moved == s)) * 4096;
    }
};

const H = hold.Hold(Backend);
const window: u32 = 1500;
const watermark: u64 = 512 * MiB;

const Rig = struct {
    fake: Fake,
    h: H,
    golden: [sets][256]u8 = undefined,

    fn setup(r: *Rig, o: hold.Options) !void {
        r.fake = .init();
        r.golden = r.fake.bytes;
        r.h = try H.init(t.allocator, .{ .f = &r.fake }, o);
        errdefer r.h.deinit();
        for (sizes, 0..) |n, s| try t.expectEqual(s, try r.h.register(s, n));
    }

    /// A burst on set `s`: lease, every decode step reading it while encoding, give back.
    fn burst(r: *Rig, s: usize, now: u64) !u64 {
        const lease = try r.h.acquire(s, now);
        try t.expect(r.fake.resident[s]);
        r.fake.encoding[s] = true;
        const out = r.fake.infer(s);
        r.fake.encoding[s] = false;
        try r.h.giveBack(lease, now + 40);
        return out;
    }

    /// No byte, address or residency flag drifted from the books, and no release ever touched a leased set.
    fn expectClean(r: *Rig) !void {
        for (r.fake.bytes, r.golden) |got, want| try t.expectEqualSlices(u8, &want, &got);
        for (0..sets) |s| try t.expectEqual(r.h.state(s) != .released, r.fake.resident[s]);
        try t.expect(!r.fake.misuse);
    }

    fn close(r: *Rig) !void {
        defer r.h.deinit();
        try r.h.shutdown();
        try t.expectEqual(@as(u64, 0), r.h.residentBytes());
        for (r.fake.resident) |on| try t.expect(!on);
        try r.expectClean();
    }
};

const opts: hold.Options = .{ .hold_ms = window, .watermark_bytes = watermark };

/// An agent loop: bursts on set 0 and 1 with tool-call pauses shorter than the window, then one longer pause.
const gaps = [_]u64{ 0, 300, 900, 1499, 200, 1200, 2000, 150 };

test "idle residency hold: bursts across short agent-loop pauses reuse resident sets with identical outputs" {
    var base: Rig = undefined;
    try base.setup(opts);
    var outs_base: [gaps.len * 2]u64 = undefined;
    var now: u64 = 0;
    for (gaps, 0..) |gap, i| {
        now += gap;
        for (0..2) |s| {
            outs_base[i * 2 + s] = base.fake.infer(s);
            try t.expect(Backend.resident(.{ .f = &base.fake }, s));
            try t.expect(Backend.release(.{ .f = &base.fake }, s));
        }
    }
    try base.h.shutdown();
    base.h.deinit();

    var rig: Rig = undefined;
    try rig.setup(opts);
    now = 0;
    for (gaps, 0..) |gap, i| {
        now += gap;
        try rig.h.tick(now, 4096 * MiB);
        for (0..2) |s| try t.expectEqual(outs_base[i * 2 + s], try rig.burst(s, now + 50 * s));
        try rig.expectClean();
        try t.expectEqual(hold.State.held, rig.h.state(0));
    }
    try t.expectEqual(@as(usize, 4), rig.h.stats.colds); // first touch of each, and both again after the 2000 ms pause
    try t.expectEqual(@as(usize, gaps.len * 2 - 4), rig.h.stats.hits);
    try t.expectEqual(@as(usize, 2), rig.h.stats.expired);
    try t.expectEqual(hold.State.released, rig.h.state(2));
    try rig.close();
}

test "idle residency hold: a hold ends exactly at its deadline and the next burst reloads cold" {
    var rig: Rig = undefined;
    try rig.setup(opts);
    _ = try rig.burst(1, 1000);
    const idle = 1000 + 40;
    try rig.h.tick(idle + window - 1, 4096 * MiB);
    try t.expectEqual(hold.State.held, rig.h.state(1));
    try rig.h.tick(idle + window, 4096 * MiB);
    try t.expectEqual(hold.State.released, rig.h.state(1));
    try rig.expectClean();
    _ = try rig.burst(1, idle + window + 1);
    try t.expectEqual(@as(usize, 2), rig.h.stats.colds);
    try t.expectEqual(@as(usize, 0), rig.h.stats.hits);
    try rig.close();
}

test "idle residency hold: memory pressure evicts every idle set at once and never a leased one" {
    var rig: Rig = undefined;
    try rig.setup(opts);
    for (0..3) |s| _ = try rig.burst(s, 100 * s);
    const lease = try rig.h.acquire(3, 300);
    rig.fake.encoding[3] = true;
    try rig.h.tick(300, watermark); // exactly at the watermark: no pressure yet
    for (0..3) |s| try t.expectEqual(hold.State.held, rig.h.state(s));
    try rig.h.tick(301, watermark - 1);
    for (0..3) |s| try t.expectEqual(hold.State.released, rig.h.state(s));
    try t.expectEqual(hold.State.active, rig.h.state(3));
    try t.expectEqual(@as(usize, 3), rig.h.stats.pressured);
    try rig.expectClean();
    try t.expectError(error.Borrowed, rig.h.shutdown());
    try t.expect(rig.fake.resident[3]);
    rig.fake.encoding[3] = false;
    try rig.h.giveBack(lease, 310);
    try rig.close();
}

test "idle residency hold: a request is admitted by evicting the oldest idle sets only as far as it needs" {
    var rig: Rig = undefined;
    try rig.setup(opts);
    for ([_]usize{ 2, 0, 1 }, 1..) |s, i| _ = try rig.burst(s, 100 * i);
    const lease = try rig.h.acquire(3, 400);
    try rig.h.reclaim(64 * MiB, watermark + 64 * MiB);
    try t.expectEqual(@as(usize, 0), rig.h.stats.reclaimed);
    try rig.h.reclaim(250 * MiB, watermark + 64 * MiB); // 186 MiB short: set 2 (idle first) and then set 0
    try t.expectEqual(hold.State.released, rig.h.state(2));
    try t.expectEqual(hold.State.released, rig.h.state(0));
    try t.expectEqual(hold.State.held, rig.h.state(1));
    try t.expectEqual(@as(usize, 2), rig.h.stats.reclaimed);
    try t.expectError(error.WouldOom, rig.h.reclaim(4096 * MiB, watermark));
    try t.expectEqual(hold.State.held, rig.h.state(1)); // a doomed request ends no hold
    try t.expectEqual(hold.State.active, rig.h.state(3));
    try rig.expectClean();
    try rig.h.giveBack(lease, 500);
    try rig.close();
}

test "idle residency hold: idle bytes past the cap end the oldest holds first" {
    var rig: Rig = undefined;
    try rig.setup(.{ .hold_ms = window, .watermark_bytes = watermark, .max_held_bytes = 400 * MiB });
    _ = try rig.burst(0, 0);
    _ = try rig.burst(1, 100);
    try t.expectEqual(hold.State.released, rig.h.state(0));
    try t.expectEqual(hold.State.held, rig.h.state(1));
    _ = try rig.burst(2, 200);
    _ = try rig.burst(3, 300);
    try t.expectEqual(hold.State.held, rig.h.state(1));
    try t.expectEqual(@as(u64, 400 * MiB), rig.h.idleBytes());
    try t.expectEqual(@as(usize, 1), rig.h.stats.capped);
    try rig.expectClean();
    try rig.close();
}

test "idle residency hold: shutdown reclaims every set, retrying one whose release failed" {
    var rig: Rig = undefined;
    try rig.setup(opts);
    for (0..sets) |s| _ = try rig.burst(s, 100 * s);
    rig.fake.stuck = 2;
    try t.expectError(error.ReleaseFailed, rig.h.shutdown());
    try t.expectEqual(hold.State.stuck, rig.h.state(2));
    try t.expectEqual(sizes[2], rig.h.residentBytes());
    try rig.expectClean();
    try t.expectError(error.ReleaseFailed, rig.h.shutdown());
    const residents = rig.fake.residents;
    const again = try rig.h.acquire(2, 400); // a stuck set is re-requested whole before it is leased
    try t.expectEqual(residents + 1, rig.fake.residents);
    try t.expectEqual(hold.State.active, rig.h.state(2));
    try rig.h.giveBack(again, 410);
    try t.expectError(error.ReleaseFailed, rig.h.shutdown());
    rig.fake.stuck = null;
    try rig.h.shutdown();
    try t.expectError(error.ShutDown, rig.h.acquire(0, 999));
    try t.expectError(error.ShutDown, rig.h.register(0, 1));
    try rig.close();
}

test "idle residency hold: a refused cold request that committed its set is released at once, nothing off the books" {
    var rig: Rig = undefined;
    try rig.setup(opts);
    rig.fake.fail_resident = rig.fake.residents;
    try t.expectError(error.ResidentFailed, rig.h.acquire(1, 5));
    try t.expect(!rig.fake.resident[1]);
    try t.expectEqual(hold.State.released, rig.h.state(1));
    try t.expectEqual(@as(u64, 0), rig.h.residentBytes());
    try t.expectEqual(@as(usize, 1), rig.fake.releases);
    try t.expectEqual(@as(usize, 0), rig.h.stats.colds);
    try rig.expectClean();
    _ = try rig.burst(1, 10);
    try t.expectEqual(@as(usize, 1), rig.h.stats.colds);
    try rig.close();
}

test "idle residency hold: a refused cold request whose cleanup fails stays stuck at full size until a release lands" {
    var rig: Rig = undefined;
    try rig.setup(opts);
    rig.fake.fail_resident = rig.fake.residents;
    rig.fake.stuck = 2;
    try t.expectError(error.ResidentFailed, rig.h.acquire(2, 5));
    try t.expectEqual(hold.State.stuck, rig.h.state(2));
    try t.expect(rig.fake.resident[2]);
    try t.expectEqual(sizes[2], rig.h.residentBytes());
    try t.expectEqual(sizes[2], rig.h.idleBytes());
    try t.expectEqual(@as(usize, 1), rig.h.stats.release_failures);
    try rig.expectClean();
    try t.expectError(error.ReleaseFailed, rig.h.tick(10, 4096 * MiB));
    try t.expectError(error.ReleaseFailed, rig.h.shutdown());
    try t.expectEqual(hold.State.stuck, rig.h.state(2));
    rig.fake.stuck = null;
    try rig.close();
}

test "idle residency hold: reclaim credits a partly committed set nothing, and ends no hold it cannot use" {
    var rig: Rig = undefined;
    try rig.setup(opts);
    _ = try rig.burst(0, 5);
    _ = try rig.burst(3, 50);
    rig.fake.fail_resident = rig.fake.residents;
    rig.fake.stuck = 2;
    try t.expectError(error.ResidentFailed, rig.h.acquire(2, 100));
    try t.expectError(error.WouldOom, rig.h.reclaim(sizes[0] + sizes[3] + MiB, watermark)); // set 2 may hold nothing
    try t.expectEqual(hold.State.held, rig.h.state(0));
    try t.expectEqual(hold.State.held, rig.h.state(3));
    rig.fake.stuck = null;
    try rig.h.reclaim(100 * MiB, watermark);
    try t.expectEqual(hold.State.released, rig.h.state(2));
    try t.expectEqual(hold.State.released, rig.h.state(0)); // the oldest hold paid for the request
    try t.expectEqual(hold.State.held, rig.h.state(3));
    try rig.expectClean();
    try rig.close();
}

test "idle residency hold: a whole request clears the doubt, so a later stuck set alone can pay for a request" {
    var rig: Rig = undefined;
    try rig.setup(opts);
    rig.fake.fail_resident = rig.fake.residents;
    rig.fake.stuck = 2;
    try t.expectError(error.ResidentFailed, rig.h.acquire(2, 50));
    rig.fake.stuck = null;
    _ = try rig.burst(2, 60);
    rig.fake.stuck = 2;
    try t.expectError(error.ReleaseFailed, rig.h.tick(60 + 40 + window, 4096 * MiB));
    try t.expectEqual(hold.State.stuck, rig.h.state(2));
    rig.fake.stuck = null;
    try rig.h.reclaim(100 * MiB, watermark); // no hold left: only set 2's bytes can pay
    try t.expectEqual(hold.State.released, rig.h.state(2));
    try t.expectEqual(@as(usize, 1), rig.h.stats.reclaimed);
    try rig.expectClean();
    try rig.close();
}

const Fault = struct {
    name: []const u8,
    err: anyerror,
    run: *const fn (*Rig) anyerror!void,
};

fn residentFails(r: *Rig) !void {
    r.fake.fail_resident = r.fake.residents;
    defer r.fake.fail_resident = null;
    _ = try r.h.acquire(0, 5);
}
fn releaseFails(r: *Rig) !void {
    _ = try r.burst(0, 5);
    r.fake.fail_release = r.fake.releases;
    try r.h.tick(5 + 40 + window, 4096 * MiB);
}
fn layoutMoved(r: *Rig) !void {
    _ = try r.burst(1, 5);
    r.fake.moved = 1;
    defer r.fake.moved = null;
    _ = try r.h.acquire(1, 100);
}
fn doubleGiveBack(r: *Rig) !void {
    const a = try r.h.acquire(0, 5);
    const b = try r.h.acquire(0, 5);
    try r.h.giveBack(a, 6);
    defer r.h.giveBack(b, 7) catch {};
    try r.h.giveBack(a, 6);
}
fn foreignLease(r: *Rig) !void {
    const a = try r.h.acquire(0, 5);
    defer r.h.giveBack(a, 6) catch {};
    try r.h.giveBack(.{ .id = a.id, .set = 1 }, 6);
}
fn shutdownBorrowed(r: *Rig) !void {
    const a = try r.h.acquire(2, 5);
    defer r.h.giveBack(a, 6) catch {};
    try r.h.shutdown();
}
fn clockBack(r: *Rig) !void {
    _ = try r.burst(0, 100);
    try r.h.tick(99, 4096 * MiB);
}
fn deadlineOverflow(r: *Rig) !void {
    _ = try r.h.acquire(0, std.math.maxInt(u64) - 10);
}
fn unknownSet(r: *Rig) !void {
    _ = try r.h.acquire(sets, 5);
}
fn duplicateSet(r: *Rig) !void {
    _ = try r.h.register(3, 1);
}
fn wouldOom(r: *Rig) !void {
    _ = try r.burst(0, 5);
    try r.h.reclaim(sizes[0] + 1, watermark);
}
fn reclaimOverflow(r: *Rig) !void {
    try r.h.reclaim(std.math.maxInt(u64), 0);
}

const faults = [_]Fault{
    .{ .name = "cold residency request refused by the driver", .err = error.ResidentFailed, .run = residentFails },
    .{ .name = "expiry release refused by the driver", .err = error.ReleaseFailed, .run = releaseFails },
    .{ .name = "a held set's buffers moved", .err = error.LayoutChanged, .run = layoutMoved },
    .{ .name = "one lease given back twice beside a live one", .err = error.NotBorrowed, .run = doubleGiveBack },
    .{ .name = "a lease given back against another set", .err = error.NotBorrowed, .run = foreignLease },
    .{ .name = "shutdown while a lease is out", .err = error.Borrowed, .run = shutdownBorrowed },
    .{ .name = "the clock stepping backwards", .err = error.ClockWentBack, .run = clockBack },
    .{ .name = "a hold deadline past the clock's range", .err = error.Overflow, .run = deadlineOverflow },
    .{ .name = "a set index never registered", .err = error.UnknownSet, .run = unknownSet },
    .{ .name = "the same buffers registered twice", .err = error.DuplicateSet, .run = duplicateSet },
    .{ .name = "a request no idle eviction can fit", .err = error.WouldOom, .run = wouldOom },
    .{ .name = "a request size past the byte range", .err = error.Overflow, .run = reclaimOverflow },
};

test "idle residency hold: every planted fault is caught by name and leaves the books matching the driver" {
    for (faults) |f| {
        var rig: Rig = undefined;
        try rig.setup(opts);
        f.run(&rig) catch |err| {
            if (err != f.err) {
                std.debug.print("planted fault {s}: {s}, wanted {s}\n", .{ f.name, @errorName(err), @errorName(f.err) });
                return err;
            }
            try rig.expectClean();
            rig.fake.stuck = null;
            try rig.h.tick(rig.h.now, 0);
            try rig.close();
            continue;
        };
        std.debug.print("planted fault not caught: {s}\n", .{f.name});
        return error.TestUnexpectedResult;
    }
    try t.expect(faults.len >= 10);
}

test "idle residency hold: options outside the window or with no idle room are refused" {
    var fake: Fake = .init();
    const b: Backend = .{ .f = &fake };
    try t.expectError(error.BadOptions, H.init(t.allocator, b, .{ .hold_ms = 0, .watermark_bytes = 0 }));
    try t.expectError(error.BadOptions, H.init(t.allocator, b, .{ .hold_ms = hold.max_hold_ms + 1, .watermark_bytes = 0 }));
    try t.expectError(error.BadOptions, H.init(t.allocator, b, .{ .hold_ms = 1, .watermark_bytes = 0, .max_held_bytes = 0 }));
    var h = try H.init(t.allocator, b, .{ .hold_ms = hold.max_hold_ms, .watermark_bytes = 0 });
    try h.shutdown();
    h.deinit();
}
