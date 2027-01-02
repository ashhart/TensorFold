//! Parity, hot-cold policy, paused-session cooling, decay, and OOM tests for `kv_tier.Tier`.
const std = @import("std");
const kt = @import("kv_tier.zig");
const Tier = kt.Tier;
const Lease = kt.Lease;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const gpa = std.testing.allocator;

const page_bytes = 8;

/// Independent linear-scan `main` LRU oracle to prove O(1) `.lru` mode is frame-for-frame identical.
const LinearLruOracle = struct {
    frame_of: []u32,
    page_of: []u32,
    gen: []u32,
    stamp: []u64,
    pinned: []u32,
    dirty: []bool,
    free_frames: []u32,
    lent_mark: []bool,
    nfree: usize,
    clock: u64 = 0,

    fn init(npages: usize, frames: usize) !LinearLruOracle {
        const frame_of = try gpa.alloc(u32, npages);
        errdefer gpa.free(frame_of);
        const page_of = try gpa.alloc(u32, frames);
        errdefer gpa.free(page_of);
        const gen = try gpa.alloc(u32, frames);
        errdefer gpa.free(gen);
        const stamp = try gpa.alloc(u64, frames);
        errdefer gpa.free(stamp);
        const pinned = try gpa.alloc(u32, frames);
        errdefer gpa.free(pinned);
        const dirty = try gpa.alloc(bool, npages);
        errdefer gpa.free(dirty);
        const free_frames = try gpa.alloc(u32, frames);
        errdefer gpa.free(free_frames);
        const lent_mark = try gpa.alloc(bool, frames);
        @memset(frame_of, kt.none);
        @memset(page_of, kt.none);
        @memset(gen, 0);
        @memset(stamp, 0);
        @memset(pinned, 0);
        @memset(dirty, false);
        @memset(lent_mark, false);
        for (free_frames, 0..) |*f, i| f.* = @intCast(frames - 1 - i);
        return .{
            .frame_of = frame_of,
            .page_of = page_of,
            .gen = gen,
            .stamp = stamp,
            .pinned = pinned,
            .dirty = dirty,
            .free_frames = free_frames,
            .lent_mark = lent_mark,
            .nfree = frames,
        };
    }

    fn deinit(o: *LinearLruOracle) void {
        gpa.free(o.frame_of);
        gpa.free(o.page_of);
        gpa.free(o.gen);
        gpa.free(o.stamp);
        gpa.free(o.pinned);
        gpa.free(o.dirty);
        gpa.free(o.free_frames);
        gpa.free(o.lent_mark);
    }

    fn victim(o: *const LinearLruOracle) ?u32 {
        var best: ?u32 = null;
        for (o.page_of, 0..) |p, f| {
            if (p == kt.none or o.pinned[f] > 0 or o.dirty[p]) continue;
            if (best == null or o.stamp[f] < o.stamp[best.?]) best = @intCast(f);
        }
        return best;
    }

    fn unmap(o: *LinearLruOracle, f: u32) void {
        const p = o.page_of[f];
        o.frame_of[p] = kt.none;
        o.dirty[p] = false;
        o.page_of[f] = kt.none;
        o.gen[f] +%= 1;
    }

    fn pin(o: *LinearLruOracle, id: u32) ?kt.Fill {
        var miss = false;
        if (o.frame_of[id] == kt.none) {
            const f = if (o.nfree > 0) blk: {
                o.nfree -= 1;
                break :blk o.free_frames[o.nfree];
            } else blk: {
                const v = o.victim() orelse return null;
                o.unmap(v);
                break :blk v;
            };
            o.page_of[f] = id;
            o.frame_of[id] = f;
            miss = true;
        }
        const f = o.frame_of[id];
        o.pinned[f] += 1;
        o.touch(id);
        return .{ .page = id, .frame = f, .gen = o.gen[f], .miss = miss };
    }

    fn touch(o: *LinearLruOracle, id: u32) void {
        const f = o.frame_of[id];
        if (f == kt.none) return;
        o.clock += 1;
        o.stamp[f] = o.clock;
    }

    fn unpin(o: *LinearLruOracle, id: u32) void {
        o.pinned[o.frame_of[id]] -= 1;
    }

    fn evictOne(o: *LinearLruOracle) bool {
        const f = o.victim() orelse return false;
        o.unmap(f);
        o.free_frames[o.nfree] = f;
        o.nfree += 1;
        return true;
    }
};

const TestRig = struct {
    host: []u8,
    dev: []u8,
    tier: Tier,

    fn open(r: *TestRig, pages: usize, frames: usize, opts: kt.Options) !void {
        r.host = try gpa.alloc(u8, pages * page_bytes);
        errdefer gpa.free(r.host);
        for (0..pages) |p| @memset(r.host[p * page_bytes ..][0..page_bytes], @truncate(p +% 1));
        r.dev = try gpa.alloc(u8, frames * page_bytes);
        errdefer gpa.free(r.dev);
        @memset(r.dev, 0);
        try r.tier.initWithOptions(gpa, r.host, frames, page_bytes, opts);
    }

    fn close(r: *TestRig) void {
        r.tier.deinit();
        gpa.free(r.host);
        gpa.free(r.dev);
    }

    fn pinRead(r: *TestRig, l: *Lease, id: u32) !kt.Fill {
        const f = try r.tier.pin(l, id);
        if (f.miss) @memcpy(r.dev[f.frame * page_bytes ..][0..page_bytes], r.tier.host_page(id));
        try std.testing.expectEqualSlices(u8, r.tier.host_page(id), r.dev[f.frame * page_bytes ..][0..page_bytes]);
        return f;
    }
};

test "hot_cold lru parity: O(1) lru queue matches independent linear-scan oracle frame-for-frame" {
    const npages = 48;
    const frames = 12;
    var r: TestRig = undefined;
    try r.open(npages, frames, .{ .policy = .lru });
    defer r.close();
    var oracle = try LinearLruOracle.init(npages, frames);
    defer oracle.deinit();
    var l: Lease = .{};
    defer r.tier.finish(&l);
    try r.tier.reserve(&l, npages, 6);
    try r.tier.cover(&l, npages, null);

    var rng = std.Random.DefaultPrng.init(0x5eed_cafe);
    const rnd = rng.random();
    for (0..10_000) |_| {
        const op = rnd.uintLessThan(u32, 100);
        const id = l.pages.ids.items[rnd.uintLessThan(usize, npages)];
        if (op < 45 and l.pins.items.len < l.frames) {
            const got = try r.pinRead(&l, id);
            const want = oracle.pin(id).?;
            try expectEqual(want, got);
        } else if (op < 65) {
            r.tier.touch(id);
            oracle.touch(id);
        } else if (op < 75 and l.pins.items.len > 0) {
            const p = l.pins.items[rnd.uintLessThan(usize, l.pins.items.len)];
            if (!r.tier.dirty[p]) {
                try r.tier.markDirty(&l, p);
                oracle.dirty[p] = true;
            } else {
                r.tier.sync(p);
                oracle.dirty[p] = false;
            }
        } else if (op < 92 and l.pins.items.len > 0) {
            const p = l.pins.items[rnd.uintLessThan(usize, l.pins.items.len)];
            if (r.tier.dirty[p]) {
                r.tier.sync(p);
                oracle.dirty[p] = false;
            }
            try r.tier.unpin(&l, p);
            oracle.unpin(p);
        } else {
            const got = r.tier.evict(1);
            const want: usize = @intFromBool(oracle.evictOne());
            try expectEqual(want, got);
        }
        try r.tier.audit();
        try std.testing.expectEqualSlices(u32, oracle.page_of, r.tier.page_of);
        try std.testing.expectEqualSlices(u32, oracle.frame_of, r.tier.frame_of);
        try std.testing.expectEqualSlices(u32, oracle.gen, r.tier.gen);
    }
}

fn hotScanMisses(opts: kt.Options) !usize {
    const frames = 32;
    const hot_n = 20;
    const cold_n = 128;
    var r: TestRig = undefined;
    try r.open(hot_n + cold_n, frames, opts);
    defer r.close();
    var hot_l: Lease = .{};
    defer r.tier.finish(&hot_l);
    var scan_l: Lease = .{};
    defer r.tier.finish(&scan_l);
    try r.tier.reserve(&hot_l, hot_n, 2);
    try r.tier.cover(&hot_l, hot_n, null);
    try r.tier.reserve(&scan_l, cold_n, 2);
    try r.tier.cover(&scan_l, cold_n, null);

    // Warm the active session's hot working set (2 decode steps -> promoted to hot).
    for (0..2) |_| for (hot_l.pages.ids.items) |id| {
        _ = try r.pinRead(&hot_l, id);
        try r.tier.unpin(&hot_l, id);
    };
    // Stream a 4x-frame cold one-off burst through the tier.
    for (scan_l.pages.ids.items) |id| {
        _ = try r.pinRead(&scan_l, id);
        try r.tier.unpin(&scan_l, id);
    }
    var misses: usize = 0;
    for (hot_l.pages.ids.items) |id| {
        const f = try r.pinRead(&hot_l, id);
        misses += @intFromBool(f.miss);
        try r.tier.unpin(&hot_l, id);
    }
    try r.tier.audit();
    return misses;
}

test "hot_cold scan resistance: active hot set survives 4x cold burst; lru and hot_cap=0 control thrash 100%" {
    try expectEqual(@as(usize, 0), try hotScanMisses(.{ .policy = .hot_cold }));
    try expectEqual(@as(usize, 20), try hotScanMisses(.{ .policy = .lru }));
    try expectEqual(@as(usize, 20), try hotScanMisses(.{ .policy = .hot_cold, .hot_cap = 0 }));
}

test "hot_cold paused session: coolLease demotes private pages to cold_head while keeping shared prefixes hot" {
    var r: TestRig = undefined;
    try r.open(32, 10, .{ .policy = .hot_cold, .hot_cap = 7 });
    defer r.close();
    const t = &r.tier;
    var active: Lease = .{};
    defer t.finish(&active);
    var paused: Lease = .{};
    defer t.finish(&paused);
    var burst: Lease = .{};
    defer t.finish(&burst);
    try t.reserve(&active, 6, 2);
    try t.cover(&active, 6, null);
    try t.reserve(&paused, 4, 2);
    try t.cover(&paused, 4, null);
    try t.reserve(&burst, 4, 2);
    try t.cover(&burst, 4, null);

    // Mark paused's first two pages as shared system prefixes (refs == 2).
    const shared0 = paused.pages.ids.items[0];
    const shared1 = paused.pages.ids.items[1];
    const priv0 = paused.pages.ids.items[2];
    const priv1 = paused.pages.ids.items[3];
    t.pool.retain(shared0);
    t.pool.retain(shared1);
    defer {
        t.pool.drop(shared0) catch unreachable;
        t.pool.drop(shared1) catch unreachable;
    }

    // Make paused's pages (shared + private) and active's first 3 pages hot (2 accesses each).
    for (0..2) |_| {
        for (active.pages.ids.items[0..3]) |id| {
            _ = try r.pinRead(&active, id);
            try t.unpin(&active, id);
        }
        for (paused.pages.ids.items) |id| {
            _ = try r.pinRead(&paused, id);
            try t.unpin(&paused, id);
        }
    }
    try expectEqual(kt.Zone.hot, t.zoneOf(shared0));
    try expectEqual(kt.Zone.hot, t.zoneOf(priv0));
    try expectEqual(kt.Zone.hot, t.zoneOf(priv1));

    // Pinned and dirty pages must refuse cooling.
    _ = try r.pinRead(&paused, priv0);
    try expect(!t.cool(priv0));
    try t.markDirty(&paused, priv0);
    try expect(!t.cool(priv0));
    t.sync(priv0);
    try t.unpin(&paused, priv0);

    // Pausing cools only private unshared pages (2), leaving shared0/shared1 hot.
    try expectEqual(@as(usize, 2), t.coolLease(&paused));
    try expectEqual(kt.Zone.hot, t.zoneOf(shared0));
    try expectEqual(kt.Zone.hot, t.zoneOf(shared1));
    try expectEqual(kt.Zone.cold, t.zoneOf(priv0));
    try expectEqual(kt.Zone.cold, t.zoneOf(priv1));
    try expectEqual(@as(u8, 0), t.hitsOf(priv0));
    try expect(t.resident(priv0) != null and t.resident(priv1) != null);

    // Under zero pressure, resuming cooled pages is a 0-miss hit; re-cool then apply pressure.
    const f_no_pressure = try r.pinRead(&paused, priv0);
    try expect(!f_no_pressure.miss);
    try t.unpin(&paused, priv0);
    try expectEqual(@as(usize, 2), t.coolLease(&paused));

    // Fill remaining 3 free frames, then allocate 2 more -> cooled priv0/priv1 are evicted first!
    for (active.pages.ids.items[3..6]) |id| {
        _ = try r.pinRead(&active, id);
        try t.unpin(&active, id);
    }
    for (burst.pages.ids.items[0..2]) |id| {
        _ = try r.pinRead(&burst, id);
        try t.unpin(&burst, id);
    }
    try expect(t.resident(priv0) == null and t.resident(priv1) == null);
    try expect(t.resident(shared0) != null and t.resident(shared1) != null);
    for (active.pages.ids.items[0..3]) |id| try expect(t.resident(id) != null);
    try t.audit();
}

test "hot_cold evictCold: reclaims only cold frames and preserves every hot frame" {
    var r: TestRig = undefined;
    try r.open(16, 8, .{ .policy = .hot_cold, .hot_cap = 5 });
    defer r.close();
    const t = &r.tier;
    var l: Lease = .{};
    defer t.finish(&l);
    try t.reserve(&l, 8, 2);
    try t.cover(&l, 8, null);
    const ids = l.pages.ids.items;
    for (ids[0..5]) |id| {
        for (0..2) |_| {
            _ = try r.pinRead(&l, id);
            try t.unpin(&l, id);
        }
    }
    for (ids[5..8]) |id| {
        _ = try r.pinRead(&l, id);
        try t.unpin(&l, id);
    }
    try expectEqual(@as(usize, 5), t.census().hot);
    try expectEqual(@as(usize, 3), t.census().cold);
    try expectEqual(@as(usize, 3), t.evictCold(10));
    try expectEqual(@as(usize, 5), t.census().hot);
    try expectEqual(@as(usize, 0), t.census().cold);
    for (ids[0..5]) |id| try expect(t.resident(id) != null);
    try t.audit();
}

test "hot_cold cohort shift and epoch decay: new cohort replaces idle hot cohort without lock-in" {
    var r: TestRig = undefined;
    try r.open(32, 12, .{ .policy = .hot_cold, .hot_cap = 8, .decay_period = 16 });
    defer r.close();
    const t = &r.tier;
    var cohort_a: Lease = .{};
    defer t.finish(&cohort_a);
    var cohort_b: Lease = .{};
    defer t.finish(&cohort_b);
    try t.reserve(&cohort_a, 8, 2);
    try t.cover(&cohort_a, 8, null);
    try t.reserve(&cohort_b, 8, 2);
    try t.cover(&cohort_b, 8, null);

    // Cohort A gets very hot (16 accesses each).
    for (0..16) |_| for (cohort_a.pages.ids.items) |id| {
        _ = try r.pinRead(&cohort_a, id);
        try t.unpin(&cohort_a, id);
    };
    for (cohort_a.pages.ids.items) |id| try expectEqual(kt.Zone.hot, t.zoneOf(id));

    // Cohort A goes idle and Cohort B becomes active: ghost hits reclaim stale A frames without cannibalizing B.
    var b_round2_misses: usize = 0;
    for (0..4) |round| for (cohort_b.pages.ids.items) |id| {
        const f = try r.pinRead(&cohort_b, id);
        if (round == 1) b_round2_misses += @intFromBool(f.miss);
        try t.unpin(&cohort_b, id);
    };
    try expectEqual(@as(usize, 4), b_round2_misses);
    for (cohort_b.pages.ids.items) |id| try expectEqual(kt.Zone.hot, t.zoneOf(id));
    for (cohort_a.pages.ids.items) |id| try expect(t.zoneOf(id) != .hot);

    // Advance enough accesses for 8+ epochs: Cohort A's decayed hits must reach 0.
    for (0..24) |_| for (cohort_b.pages.ids.items) |id| t.touch(id);
    for (cohort_a.pages.ids.items) |id| try expectEqual(@as(u8, 0), t.hitsOf(id));
    try t.audit();
}

test "hot_cold ghost readmission and pool free clear: returning page promotes within epoch, freed page resets" {
    var r: TestRig = undefined;
    try r.open(16, 4, .{ .policy = .hot_cold, .hot_cap = 2, .decay_period = 64 });
    defer r.close();
    const t = &r.tier;
    var l: Lease = .{};
    try t.reserve(&l, 6, 1);
    try t.cover(&l, 6, null);
    const ids = l.pages.ids.items;

    // Pin ids[0..4] once each (all cold), then ids[4] evicts ids[0] while ids[0] still has ghost hits == 1.
    for (ids[0..5]) |id| {
        _ = try r.pinRead(&l, id);
        try t.unpin(&l, id);
    }
    try expect(t.resident(ids[0]) == null);
    try expectEqual(@as(u8, 1), t.hitsOf(ids[0]));
    // Re-pinning ids[0] within the same epoch promotes it to hot immediately on its 2nd total access.
    _ = try r.pinRead(&l, ids[0]);
    try expectEqual(kt.Zone.hot, t.zoneOf(ids[0]));
    try t.unpin(&l, ids[0]);

    // Finishing the lease frees all pages -> ghost frequency must reset to 0 for future conversations.
    const old0 = ids[0];
    t.finish(&l);
    try expectEqual(@as(u8, 0), t.hitsOf(old0));
    try expect(t.idle());
    try t.audit();
}

test "hot_cold lend and policy switch: lending rebalances hot cap and setPolicy(.lru) restores stamp order" {
    var r: TestRig = undefined;
    try r.open(16, 6, .{ .policy = .hot_cold, .hot_cap = 4 });
    defer r.close();
    const t = &r.tier;
    var l: Lease = .{};
    defer t.finish(&l);
    try t.reserve(&l, 8, 5);
    try t.cover(&l, 8, null);
    for (l.pages.ids.items[0..4]) |id| {
        for (0..2) |_| {
            _ = try r.pinRead(&l, id);
            try t.unpin(&l, id);
        }
    }
    try expectEqual(@as(usize, 4), t.census().hot);
    // Lend 3 frames: only 3 cache frames remain -> effectiveHotCap drops to 2, demoting 2 hot frames cleanly.
    try t.lend(&l, 3);
    try expect(t.census().hot <= 2);
    try t.audit();
    t.giveBack(&l);

    // Cool one hot frame so cold queue is non-monotonic in stamp, then switch to .lru and verify exact stamp order.
    _ = t.cool(l.pages.ids.items[3]);
    t.setPolicy(.lru);
    try expectEqual(@as(usize, 0), t.census().hot);
    try t.audit();
    var prev_stamp: u64 = 0;
    var f = t.queues.cold_head;
    while (f != kt.none) : (f = t.queues.next[f]) {
        try expect(t.stamp[f] >= prev_stamp);
        prev_stamp = t.stamp[f];
    }
}

test "hot_cold lockstep digest: catches single-rank cool, evictCold, and policy drift immediately" {
    var a: TestRig = undefined;
    var b: TestRig = undefined;
    try a.open(16, 6, .{ .policy = .hot_cold });
    defer a.close();
    try b.open(16, 6, .{ .policy = .hot_cold });
    defer b.close();
    var la: Lease = .{};
    defer a.tier.finish(&la);
    var lb: Lease = .{};
    defer b.tier.finish(&lb);
    try a.tier.reserve(&la, 8, 2);
    try a.tier.cover(&la, 8, null);
    try b.tier.reserve(&lb, 8, 2);
    try b.tier.cover(&lb, 8, null);
    for (0..2) |_| for (0..5) |i| {
        _ = try a.pinRead(&la, la.pages.ids.items[i]);
        try a.tier.unpin(&la, la.pages.ids.items[i]);
        _ = try b.pinRead(&lb, lb.pages.ids.items[i]);
        try b.tier.unpin(&lb, lb.pages.ids.items[i]);
    };
    try expectEqual(a.tier.digest(), b.tier.digest());
    try expect(a.tier.cool(la.pages.ids.items[0]));
    try expect(a.tier.digest() != b.tier.digest());
    try expect(b.tier.cool(lb.pages.ids.items[0]));
    try expectEqual(a.tier.digest(), b.tier.digest());
    a.tier.setPolicy(.lru);
    try expect(a.tier.digest() != b.tier.digest());
}

test "hot_cold options and OOM: promote_hits=0 refuses before alloc and initWithOptions leaks zero on OOM" {
    var host: [64]u8 = @splat(0);
    var fail0 = std.testing.FailingAllocator.init(gpa, .{ .fail_index = 0 });
    var bad: Tier = undefined;
    try std.testing.expectError(error.BadTierGeometry, bad.initWithOptions(fail0.allocator(), &host, 4, page_bytes, .{ .promote_hits = 0 }));
    try expect(!fail0.has_induced_failure);

    var fail_idx: usize = 0;
    while (fail_idx < 32) : (fail_idx += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        var tier: Tier = undefined;
        if (tier.initWithOptions(failing.allocator(), &host, 4, page_bytes, .{ .policy = .hot_cold })) {
            tier.deinit();
            break;
        } else |err| {
            try expectEqual(error.OutOfMemory, err);
        }
    }
    try expect(fail_idx >= 12);
}
