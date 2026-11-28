//! The page pool's own tests: the layout's arithmetic, the load plan, leases, and cleanup after every injected failure.
const std = @import("std");
const kv = @import("kv_pool.zig");
const Pool = kv.Pool;
const Lease = kv.Lease;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;

const mib: u64 = 1 << 20;

/// Nemotron 3.5 Lightning on CUDA: 6 attention layers and the MTP head's, 2 KV heads of 128, Mamba states in a slot.
const nemotron: kv.Layout = .{ .fixed_bytes = 64 * mib, .token_bytes = 7 << 10, .page_tokens = 512, .snap_bytes = 48 * mib };

test {
    _ = @import("kv_pool_band_test.zig");
}

test "a 2,048-token prompt with 4,096 reply tokens and a 16-row window reserves 13 pages of 512 rows, 45.5 MiB" {
    try expectEqual(@as(u64, 3584 * 1024), nemotron.pageBytes());
    try expectEqual(@as(usize, 13), nemotron.need(2048, 4096, 16));
    try expectEqual(@as(u64, 45 * mib + mib / 2), 13 * nemotron.pageBytes());
    try expectEqual(@as(usize, 12), nemotron.need(2000, 4096, 16));
    try expectEqual(@as(usize, 1), nemotron.need(1, 0, 16));
    try expectEqual(@as(usize, 2), nemotron.need(497, 0, 16)); // one row past a page edge takes the next page
    try expectEqual(@as(usize, 1), nemotron.need(496, 0, 16));
}

test "the plan: the room pays the engine's own sequence, the other streams' fixed parts, slots and copied KV, then pages" {
    const g: u64 = 1 << 30;
    const p = try kv.plan(nemotron, .{ .room = 40 * g, .engine = g, .lanes = 4, .cache = 2 * g });
    try expectEqual(@as(u32, 4), p.lanes);
    try expectEqual(@as(usize, 21), p.snaps); // half the cache in 48 MiB slots
    try expectEqual(2 * g - 21 * 48 * mib, p.copied);
    try expectEqual(@as(usize, @intCast((40 * g - g - 3 * 64 * mib - 2 * g) / nemotron.pageBytes())), p.pages);
    const named = try kv.plan(nemotron, .{ .room = 40 * g, .engine = g, .lanes = 1, .cache = 2 * g, .snaps = 4 });
    try expectEqual(@as(usize, 4), named.snaps);
    try expectEqual(2 * g - 4 * 48 * mib, named.copied);
    const none = try kv.plan(nemotron, .{ .room = 40 * g, .engine = g, .lanes = 2 });
    try expectEqual(@as(usize, 0), none.snaps);
    try expectEqual(@as(u64, 0), none.copied);
    try expectEqual(@as(usize, @intCast((39 * g - 64 * mib) / nemotron.pageBytes())), none.pages);
    // streams beside the engine's: each its fixed part and a page, or fewer are served (a named count refuses)
    const small = 2 * g + 2 * (64 * mib + nemotron.pageBytes()) + mib;
    try expectEqual(@as(u32, 3), (try kv.plan(nemotron, .{ .room = small, .engine = 2 * g, .lanes = 8 })).lanes);
    try std.testing.expectError(error.TooMany, kv.plan(nemotron, .{ .room = small, .engine = 2 * g, .lanes = 8, .fixed = true }));
    try std.testing.expectError(error.NoStream, kv.plan(nemotron, .{ .room = g, .engine = 2 * g, .lanes = 1 }));
    // the cache gets what the streams leave: a page each comes first
    const tight = try kv.plan(nemotron, .{ .room = small - mib + 200 * mib, .engine = 2 * g, .lanes = 3, .cache = 16 * g });
    try expectEqual(@as(usize, 2), tight.pages);
    try expectEqual(@as(usize, 2), tight.snaps);
    try expectEqual(@as(u64, 104 * mib), tight.copied);
    // no more pages than the streams beside the engine's hold at once, each at its window
    const bounded = try kv.plan(nemotron, .{ .room = 40 * g, .engine = g, .lanes = 4, .window = 16384 + 16 });
    try expectEqual(@as(usize, 3 * 33), bounded.pages);
    try expectEqual(kv.split(2 * g, 48 * mib, null).snaps, p.snaps);
    try expectEqual(@as(usize, kv.most_snaps), kv.split(16 * g, 48 * mib, 1000).snaps);
}

test "a family without snapshot slots (snap_bytes 0) keeps its whole cache as copied rows beside the pages" {
    const g: u64 = 1 << 30;
    // GLM-5.3-Flash on CUDA at TP=2: KDA states and rings fixed a stream, 13,056 bytes a token, kept states copied
    const copies: kv.Layout = .{ .fixed_bytes = 180 * mib, .token_bytes = 13_056, .page_tokens = 512, .snap_bytes = 0 };
    const s = kv.split(16 * g, 0, null);
    try expectEqual(@as(usize, 0), s.snaps);
    try expectEqual(16 * g, s.copied);
    try expectEqual(16 * g, kv.split(16 * g, 0, 4).copied); // --keep names no slots here
    const p = try kv.plan(copies, .{ .room = 60 * g, .engine = 0, .lanes = 4, .cache = 16 * g });
    try expectEqual(@as(usize, 0), p.snaps);
    try expectEqual(16 * g, p.copied);
    try expectEqual(@as(usize, @intCast((44 * g - 3 * 180 * mib) / copies.pageBytes())), p.pages);
}

test "a cache whose family declares no slots reserves none: the whole ask is copies and the pages are unchanged" {
    const g: u64 = 1 << 30;
    // Flash Next at the 262,144-token window: a state's fixed part 115,642,400 B, the served 6 GiB ask
    const fnx: kv.Layout = .{ .fixed_bytes = 0, .token_bytes = 18_880, .page_tokens = 4096, .snap_bytes = 115_642_368 };
    const s = kv.split(6 * g, fnx.snap_bytes, 0); // a family that declares no snap_slots passes zero slots
    try expectEqual(@as(usize, 0), s.snaps);
    try expectEqual(6 * g, s.copied);
    // the half a null still names for a family that declares slots: 27 of them at this size, 2,977.65 MiB
    try expectEqual(@as(usize, 27), kv.split(6 * g, fnx.snap_bytes, null).snaps);
    try expectEqual(6 * g - 27 * fnx.snap_bytes, kv.split(6 * g, fnx.snap_bytes, null).copied);
    // the same pages either way: the slot half was never pages, so only the store's share of the cache changes hands
    const none = try kv.plan(fnx, .{ .room = 31 * g, .engine = 5 * g, .lanes = 8, .cache = 6 * g, .snaps = 0, .asked = true });
    const half = try kv.plan(fnx, .{ .room = 31 * g, .engine = 5 * g, .lanes = 8, .cache = 6 * g, .snaps = null, .asked = true });
    try expectEqual(none.pages, half.pages);
    try expectEqual(@as(usize, 0), none.snaps);
    try expectEqual(6 * g, none.copied);
    try expectEqual(@as(usize, 27), half.snaps);
    try expectEqual(3_320_107_008, half.copied); // the budget the shipped store's /stats reported before this fix
}

test "the engine's own sequence on pages: a window of them comes first, then the others' fixed parts, the cache, the rest" {
    const g: u64 = 1 << 30;
    // GLM-5.3-Flash on CUDA at TP=3, a 1M window and a verify window; the engine's own fixed part is in the model
    const glm: kv.Layout = .{ .fixed_bytes = 180 * mib, .token_bytes = 13_056, .page_tokens = 512, .snap_bytes = 0 };
    const window: u64 = 1_048_576 + 8;
    const floor = glm.pages(window) * glm.pageBytes();
    try expectEqual(@as(usize, 2049), glm.pages(window)); // one request at --context
    // a room under two windows' pages: only the engine's own window is set aside before the cache
    const p = try kv.plan(glm, .{ .room = 24 * g, .engine = 0, .lanes = 4, .cache = 8 * g, .window = window, .engine_paged = true });
    try expectEqual(@as(u32, 4), p.lanes);
    try expectEqual(8 * g, p.copied);
    try expectEqual(@as(usize, @intCast((16 * g - 3 * 180 * mib) / glm.pageBytes())), p.pages);
    // the window's pages before the cache: the cache gets what they and a page a stream leave
    const each = 180 * mib + glm.pageBytes();
    const tight = try kv.plan(glm, .{ .room = floor + 3 * each + g, .engine = 0, .lanes = 4, .cache = 16 * g, .window = window, .engine_paged = true });
    try expectEqual(g, tight.copied);
    try expectEqual(@as(usize, 2049 + 3), tight.pages);
    // a room under one window's pages serves no stream; at it, the engine's own alone
    try std.testing.expectError(error.NoStream, kv.plan(glm, .{ .room = floor - 1, .engine = 0, .lanes = 4, .window = window, .engine_paged = true }));
    const alone = try kv.plan(glm, .{ .room = floor + each - 1, .engine = 0, .lanes = 4, .window = window, .engine_paged = true });
    try expectEqual(@as(u32, 1), alone.lanes);
    try expectEqual(@as(usize, 2049), alone.pages);
    try std.testing.expectError(error.TooMany, kv.plan(glm, .{ .room = floor + each - 1, .engine = 0, .lanes = 4, .fixed = true, .window = window, .engine_paged = true }));
    // no more pages than every stream holds at once, the engine's own among them
    const bounded = try kv.plan(glm, .{ .room = 100 * g, .engine = 0, .lanes = 2, .window = 8192 + 8, .engine_paged = true });
    try expectEqual(@as(usize, 2 * 17), bounded.pages);
    // what holds is what plan gives the cache whole, past the window's pages
    const room = floor + 3 * each + 8 * g;
    try expect(kv.holds(glm, .{ .room = room, .engine = 0, .lanes = 4, .cache = 8 * g, .window = window, .engine_paged = true }));
    try expect(!kv.holds(glm, .{ .room = room - 1, .engine = 0, .lanes = 4, .cache = 8 * g, .window = window, .engine_paged = true }));
    try expect(!kv.holds(glm, .{ .room = floor - 1, .engine = 0, .lanes = 1, .window = window, .engine_paged = true }));
    try expectEqual(8 * g, (try kv.plan(glm, .{ .room = room, .engine = 0, .lanes = 4, .cache = 8 * g, .window = window, .engine_paged = true })).copied);
}

test "the engine's own sequence on pages: the windows the room would hold come before the cache" {
    const g: u64 = 1 << 30;
    // GLM-5.3-Flash on CUDA at TP=2 (180 MiB fixed) and TP=3 (131 MiB); the cache asked is the default 16 GiB
    const tp2: kv.Layout = .{ .fixed_bytes = 180 * mib, .token_bytes = 13_056, .page_tokens = 512, .snap_bytes = 0 };
    const tp3: kv.Layout = .{ .fixed_bytes = 131 * mib, .token_bytes = 13_056, .page_tokens = 512, .snap_bytes = 0 };
    const page = tp2.pageBytes();
    // a 128k window, four streams: the room holds four windows, so the pool holds their rows and the cache the rest
    const short: u64 = 131_072 + 8;
    const room2 = 9 * g + g / 2;
    const p = try kv.plan(tp2, .{ .room = room2, .engine = 0, .lanes = 4, .cache = 16 * g, .window = short, .engine_paged = true });
    try expectEqual(@as(u32, 4), p.lanes);
    try expectEqual(@as(usize, 4 * 257), p.pages);
    try expectEqual(room2 - 4 * 257 * page - 3 * 180 * mib, p.copied);
    try expect(kv.holds(tp2, .{ .room = room2, .engine = 0, .lanes = 4, .cache = p.copied, .window = short, .engine_paged = true }));
    try expect(!kv.holds(tp2, .{ .room = room2, .engine = 0, .lanes = 4, .cache = p.copied + 1, .window = short, .engine_paged = true }));
    // a 1M window, eight streams, a room for one window: as before, the window's pages, a page a stream, the cache
    const long: u64 = 1_048_576 + 8;
    const each = 180 * mib + page;
    const one = try kv.plan(tp2, .{ .room = 2049 * page + 7 * each + g, .engine = 0, .lanes = 8, .cache = 16 * g, .window = long, .engine_paged = true });
    try expectEqual(@as(u32, 8), one.lanes);
    try expectEqual(@as(usize, 2049 + 7), one.pages);
    try expectEqual(g, one.copied);
    // TP=3, a 1M window, eight streams: the room holds two windows, so two windows' pages come before the cache
    const room3 = 38 * g;
    const t = try kv.plan(tp3, .{ .room = room3, .engine = 0, .lanes = 8, .cache = 16 * g, .window = long, .engine_paged = true });
    try expectEqual(@as(u32, 8), t.lanes);
    try expectEqual(@as(usize, 2 * 2049), t.pages);
    try expectEqual(room3 - 2 * 2049 * page - 7 * 131 * mib, t.copied);
}

test "the engine's own sequence on pages: an asked cache comes before every window but the engine's own" {
    const g: u64 = 1 << 30;
    // GLM-5.3-Flash on CUDA at TP=3 with a drafter (291 MiB fixed), a 1M window, four streams: the room holds three
    const tp3: kv.Layout = .{ .fixed_bytes = 291 * mib, .token_bytes = 13_056, .page_tokens = 512, .snap_bytes = 0 };
    const page = tp3.pageBytes();
    const long: u64 = 1_048_576 + 8;
    const room = 40 * g;
    // unasked, the three windows come first and leave the cache 0.88 GiB of its 16
    const unasked = try kv.plan(tp3, .{ .room = room, .engine = 0, .lanes = 4, .cache = 16 * g, .window = long, .engine_paged = true });
    try expectEqual(@as(usize, 3 * 2049), unasked.pages);
    try expectEqual(room - 3 * 2049 * page - 3 * 291 * mib, unasked.copied);
    try expectEqual(16 * g - unasked.copied, unasked.taken);
    // asked, the cache comes after the engine's own window and a fixed part and page each; the pool takes the rest
    const asked = try kv.plan(tp3, .{ .room = room, .engine = 0, .lanes = 4, .cache = 4 * g, .window = long, .engine_paged = true, .asked = true });
    try expectEqual(@as(u32, 4), asked.lanes);
    try expectEqual(4 * g, asked.copied);
    try expectEqual(@as(u64, 0), asked.taken);
    try expectEqual(@as(usize, @intCast((room - 3 * 291 * mib - 4 * g) / page)), asked.pages);
    // TF_KV_SHARE: the cache is the pool's kept pages, so the pages are the same and the kept budget is the asked one
    const shared = try kv.plan(tp3, .{ .room = room, .engine = 0, .lanes = 4, .cache = 4 * g, .window = long, .engine_paged = true, .kept_ppm = 1_000_000, .asked = true });
    try expectEqual(4 * g, shared.kept);
    try expectEqual((try kv.plan(tp3, .{ .room = room, .engine = 0, .lanes = 4, .cache = 16 * g, .window = long, .engine_paged = true, .kept_ppm = 1_000_000 })).pages, shared.pages);
    // past the room every stream's fixed part and page take, an asked cache never falls as the room grows
    var last: u64 = 0;
    var r: u64 = 14 * g;
    while (r <= 64 * g) : (r += 64 * mib) {
        const p = try kv.plan(tp3, .{ .room = r, .engine = 0, .lanes = 4, .cache = 4 * g, .window = long, .engine_paged = true, .asked = true });
        try expect(p.copied >= last);
        last = p.copied;
    }
    // holds counts the same way: the asked cache whole past the window and a fixed part and page each, not a byte less
    const edge = 2049 * page + 3 * (291 * mib + page) + 4 * g;
    try expect(kv.holds(tp3, .{ .room = edge, .engine = 0, .lanes = 4, .cache = 4 * g, .window = long, .engine_paged = true, .asked = true }));
    try expect(!kv.holds(tp3, .{ .room = edge - 1, .engine = 0, .lanes = 4, .cache = 4 * g, .window = long, .engine_paged = true, .asked = true }));
    try expectEqual(4 * g, (try kv.plan(tp3, .{ .room = edge, .engine = 0, .lanes = 4, .cache = 4 * g, .window = long, .engine_paged = true, .asked = true })).copied);
}

test "a cache holds when the room past the engine and every stream's fixed part and page is at least its bytes" {
    const g: u64 = 1 << 30;
    const streams = 3 * (64 * mib + nemotron.pageBytes());
    try expect(kv.holds(nemotron, .{ .room = g + streams + 16 * g, .engine = g, .lanes = 4, .cache = 16 * g }));
    try expect(!kv.holds(nemotron, .{ .room = g + streams + 16 * g - 1, .engine = g, .lanes = 4, .cache = 16 * g }));
    const p = try kv.plan(nemotron, .{ .room = g + streams + 16 * g, .engine = g, .lanes = 4, .cache = 16 * g });
    try expectEqual(16 * g, p.snaps * nemotron.snap_bytes + p.copied); // what holds is what plan gives the cache whole
    try expect(!kv.holds(nemotron, .{ .room = g, .engine = 2 * g, .lanes = 4, .cache = 0 }));
}

test "a promise holds pages from every other lease, take turns it into pages, finish gives all of it back" {
    var p = try Pool.init(std.testing.allocator, 8, 100);
    defer p.deinit();
    var a: Lease = .{};
    var b: Lease = .{};
    try p.promise(&a, 5);
    try expectEqual(@as(usize, 3), p.available());
    try std.testing.expectError(error.LaneMemory, p.promise(&b, 4)); // the second waits
    try expectEqual(@as(usize, 0), b.promised);
    try p.cover(&a, 3, null);
    try expectEqual(@as(usize, 2), a.promised);
    try expectEqual(@as(usize, 3), p.available());
    try std.testing.expectError(error.PastReservation, p.cover(&a, 6, null)); // never past the reservation
    try expectEqual(@as(usize, 3), a.ids.items.len);
    try expectEqual(@as(usize, 2), a.promised);
    p.finish(&a);
    try p.promise(&b, 8); // then it runs
    try p.cover(&b, 8, null);
    try expectEqual(@as(usize, 0), p.available());
    p.finish(&b);
    try expect(p.idle());
    try expectEqual(@as(usize, 8), p.nfree);
}

test "a page released with no holder is refused, and so is a store's release of a page only a stream holds" {
    var p = try Pool.init(std.testing.allocator, 4, 100);
    defer p.deinit();
    try std.testing.expectError(error.NotHeld, p.drop(2));
    var a: Lease = .{};
    try p.promise(&a, 1);
    const id = (try p.take(&a));
    try std.testing.expectError(error.NotHeld, p.drop(id)); // the store never held it
    p.retain(id); // the store keeps it now
    try p.drop(id);
    try std.testing.expectError(error.NotHeld, p.drop(id));
    p.finish(&a);
    try std.testing.expectError(error.NotHeld, p.drop(id));
    try expect(p.idle());
}

/// The device page tables of a test's streams: the `fail_at`-th write of any fails, as a failed upload does.
const Tables = struct {
    writes: usize = 0,
    fail_at: ?usize = null,
    entries: [4][64]u32 = @splat(@splat(std.math.maxInt(u32))),
    at: [4]Slot = undefined,

    const Slot = struct { t: *Tables, k: usize };

    fn table(t: *Tables, k: usize) kv.Table {
        t.at[k] = .{ .t = t, .k = k };
        return .{ .ctx = &t.at[k], .write = write };
    }

    fn write(ctx: *anyopaque, ids: []const u32, from: usize) anyerror!void {
        const slot: *Slot = @ptrCast(@alignCast(ctx));
        const t = slot.t;
        defer t.writes += 1;
        if (t.fail_at == t.writes) return error.UploadFailed;
        @memcpy(t.entries[slot.k][from..ids.len], ids[from..]);
    }
};

/// Three streams growing in turn, a fourth adopting a page; the first error stops it, the pool left as it was.
fn growth(p: *Pool, t: *Tables, leases: *[4]Lease) !void {
    for (leases[0..3], 0..) |*l, i| try p.promise(l, 4 + i);
    for (1..5) |n| for (leases[0..3], 0..) |*l, k| {
        const before = .{ l.ids.items.len, l.promised, p.nfree, p.promised };
        p.cover(l, n, t.table(k)) catch |e| {
            try expectEqual(before, .{ l.ids.items.len, l.promised, p.nfree, p.promised }); // rolled back whole
            return e;
        };
    };
    p.retain(leases[0].ids.items[0]); // a store's resume retains a page of the first for the fourth
    try p.adopt(&leases[3], leases[0].ids.items[0..1]);
}

/// Every lease's covered pages are its device table's entries; then every lease ends and the pool is whole again.
fn settle(p: *Pool, t: *const Tables, leases: *[4]Lease) !void {
    for (leases, 0..) |*l, k| {
        const covered = if (k < 3) l.ids.items.len else 0;
        try std.testing.expectEqualSlices(u32, l.ids.items[0..covered], t.entries[k][0..covered]);
        p.finish(l);
    }
    try expect(p.idle());
    try expectEqual(p.total(), p.nfree);
}

test "every table upload failure in turn rolls back what it took: nothing leaked, nothing freed twice" {
    var k: usize = 0;
    while (true) : (k += 1) {
        var p = try Pool.init(std.testing.allocator, 16, 100);
        defer p.deinit();
        var t: Tables = .{ .fail_at = k };
        var leases: [4]Lease = .{ .{}, .{}, .{}, .{} };
        const failed = if (growth(&p, &t, &leases)) |_| false else |e| blk: {
            try expectEqual(error.UploadFailed, e);
            break :blk true;
        };
        try settle(&p, &t, &leases);
        if (!failed) break;
    }
    try expectEqual(@as(usize, 12), k); // one failure for each write the run makes
}

test "every allocation failure in turn: the pool and its leases free what they hold" {
    var i: usize = 0;
    while (true) : (i += 1) {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = i });
        const gpa = failing.allocator();
        var t: Tables = .{};
        var p = Pool.init(gpa, 16, 100) catch continue;
        defer p.deinit();
        var leases: [4]Lease = .{ .{}, .{}, .{}, .{} };
        growth(&p, &t, &leases) catch |e| try expectEqual(error.OutOfMemory, e);
        try settle(&p, &t, &leases);
        if (!failing.has_induced_failure) break;
    }
    try expect(i > 3);
}

test "a promise that does not fit asks the store to reclaim first, and fails only when it still does not fit" {
    var p = try Pool.init(std.testing.allocator, 4, 100);
    defer p.deinit();
    const Kept = struct {
        pool: *Pool,
        held: std.ArrayList(u32) = .empty,
        fn call(ctx: *anyopaque, want: usize) bool {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            while (s.pool.available() < want) s.pool.release(s.held.pop() orelse return false);
            return true;
        }
    };
    var store: Kept = .{ .pool = &p };
    defer store.held.deinit(std.testing.allocator);
    var a: Lease = .{};
    try p.promise(&a, 3);
    try p.cover(&a, 3, null);
    for (a.ids.items) |id| {
        p.retain(id);
        try store.held.append(std.testing.allocator, id);
    }
    p.finish(&a); // the store alone holds three pages
    try expectEqual(@as(usize, 1), p.available());
    try expectEqual(@as(usize, 3), p.reclaimable());
    try expect(p.fits(4) and !p.fits(5));
    try p.joinReclaim(.{ .ctx = &store, .call = Kept.call });
    var b: Lease = .{};
    try std.testing.expectError(error.LaneMemory, p.promise(&b, 5));
    try expectEqual(@as(usize, 0), b.promised);
    try p.promise(&b, 4);
    p.finish(&b);
    try expect(p.idle());
}

test "a run: consecutive pages from the top, from the stream's promise, back whole; KV pages fill from the bottom" {
    const a = std.testing.allocator;
    var p = try Pool.init(a, 10, 1);
    defer p.deinit();
    const l: kv.Layout = .{ .fixed_bytes = 0, .token_bytes = 1, .page_tokens = 4, .snap_bytes = 0, .run_bytes = 9 };
    try expectEqual(@as(usize, 3), l.runPages());
    try expectEqual(@as(usize, 1 + 3), l.need(1, 0, 0));
    var x: Lease = .{};
    try p.promise(&x, l.need(5, 0, 0)); // two KV pages and a run of three
    try expectEqual(@as(?u32, 7), p.claimRun(&x, 3));
    try expectEqual(@as(usize, 2), x.promised);
    try p.cover(&x, 2, null);
    try expectEqual(@as(u32, 0), x.ids.items[0]); // KV from the bottom
    try expectEqual(@as(u32, 1), x.ids.items[1]);
    try expectEqual(@as(usize, 5), p.available());
    try expectEqual(@as(usize, 0), p.reclaimable()); // a run is never the store's
    // a second stream: the next run below the first, the promise checked first
    var y: Lease = .{};
    try expectEqual(@as(?u32, null), p.claimRun(&y, 3));
    try p.promise(&y, 4);
    try expectEqual(@as(?u32, 4), p.claimRun(&y, 3));
    // fragmentation: a run that is not free waits, even with pages to spare
    var z: Lease = .{};
    try p.promise(&z, 1);
    try p.cover(&z, 1, null); // page 2
    try expectEqual(@as(?u32, null), p.findRun(2)); // only page 3 is free
    p.releaseRun(7, 3);
    try expectEqual(@as(?u32, 7), p.findRun(3));
    p.releaseRun(4, 3);
    p.finish(&x);
    p.finish(&y);
    p.finish(&z);
    try expect(p.idle());
    try expectEqual(@as(usize, 10), p.available());
}

test "coverRun: a lease's pages as one run from a multiple of the alignment while one is free, else scattered" {
    const a = std.testing.allocator;
    var p = try Pool.init(a, 10, 1);
    defer p.deinit();
    var x: Lease = .{};
    try p.promise(&x, 3);
    try p.coverRun(&x, 3, 4, null);
    try expect(std.mem.eql(u32, x.ids.items, &.{ 4, 5, 6 })); // 8 + 3 is past the pool: the window at 4
    try expectEqual(@as(usize, 0), x.promised);
    var y: Lease = .{};
    try p.promise(&y, 2);
    try p.coverRun(&y, 2, 4, null);
    try expect(std.mem.eql(u32, y.ids.items, &.{ 8, 9 }));
    var z: Lease = .{};
    try p.promise(&z, 1);
    try p.cover(&z, 1, null); // page 0: no window of 4 is free now
    var w: Lease = .{};
    try p.promise(&w, 2);
    try p.coverRun(&w, 2, 4, null);
    try expect(std.mem.eql(u32, w.ids.items, &.{ 1, 2 })); // from the free stack
    p.finish(&w);
    p.finish(&x);
    try p.promise(&w, 4);
    try p.coverRun(&w, 4, 1, null); // align 1: any run, the highest
    try expect(std.mem.eql(u32, w.ids.items, &.{ 4, 5, 6, 7 }));
    p.finish(&w);
    p.finish(&y);
    p.finish(&z);
    try expect(p.idle());
    try expectEqual(@as(usize, 10), p.available());
}

test "the plan with a run: each stream pays its run's pages beside its first page, the window bound adds them" {
    const g: u64 = 1 << 30;
    var l = nemotron;
    l.run_bytes = 10 * l.pageBytes() - 1;
    const p = try kv.plan(l, .{ .room = 40 * g, .engine = g, .lanes = 4, .window = 16384 + 16 });
    try expectEqual(@as(usize, 3 * (33 + 10)), p.pages);
    const small = 2 * g + 2 * (64 * mib + 11 * l.pageBytes()) + mib;
    try expectEqual(@as(u32, 3), (try kv.plan(l, .{ .room = small, .engine = 2 * g, .lanes = 8 })).lanes);
    try expectEqual(nemotron.need(2048, 4096, 16) + 10, l.need(2048, 4096, 16));
}

test "combined page plan: the engine window comes before extra streams and their recurrent runs" {
    const l: kv.Layout = .{ .fixed_bytes = 10, .token_bytes = 3, .page_tokens = 4, .snap_bytes = 0, .run_bytes = 13 };
    const b: kv.Budget = .{ .room = 152, .engine = 5, .lanes = 3, .fixed = true, .cache = 19, .window = 9, .engine_paged = true };
    const p = try kv.plan(l, b);
    try expectEqual(@as(u32, 3), p.lanes);
    try expectEqual(@as(usize, 9), p.pages);
    try expectEqual(@as(u64, 19), p.copied);
    try expect(kv.holds(l, b));
    var tight = b;
    tight.room -= 1;
    try expectEqual(@as(u64, 18), (try kv.plan(l, tight)).copied);
    try expect(!kv.holds(l, tight));
    tight.room = 132;
    try std.testing.expectError(error.TooMany, kv.plan(l, tight));
    tight.room = 40;
    try std.testing.expectError(error.NoStream, kv.plan(l, tight));
    try expect(!kv.holds(l, tight));
}

test "combined page cap: all three windows and only the two extra streams' recurrent runs" {
    const l: kv.Layout = .{ .fixed_bytes = 10, .token_bytes = 3, .page_tokens = 4, .snap_bytes = 0, .run_bytes = 13 };
    var b: kv.Budget = .{ .room = 1000, .engine = 5, .lanes = 3, .window = 9, .engine_paged = true };
    // Three windows of three pages and two recurrent runs of two pages; the engine's states are already loaded.
    try expectEqual(@as(usize, 13), (try kv.plan(l, b)).pages);
    b.lanes = 1;
    try expectEqual(@as(usize, 3), (try kv.plan(l, b)).pages);
    b.lanes = 3;
    b.engine_paged = false;
    try expectEqual(@as(usize, 10), (try kv.plan(l, b)).pages);
}

test "TF_KV_SHARE's plan: the cache's kept share becomes pool pages past the windows, the rest stays copies" {
    const l: kv.Layout = .{ .fixed_bytes = 10, .token_bytes = 3, .page_tokens = 4, .snap_bytes = 0 };
    const b: kv.Budget = .{ .room = 10_000, .engine = 5, .lanes = 3, .cache = 120, .window = 9, .engine_paged = true };
    const copies = try kv.plan(l, b);
    var shared = b;
    shared.kept_ppm = 500_000; // half the cache's bytes are kept states' pages
    const pages = try kv.plan(l, shared);
    try expectEqual(copies.lanes, pages.lanes);
    try expectEqual(copies.copied - 60, pages.copied);
    try expectEqual(copies.pages + 60 / l.pageBytes(), pages.pages);
    try expectEqual(@as(u64, 60), pages.kept);
    shared.kept_ppm = 0;
    try expectEqual(copies, try kv.plan(l, shared));
}

test "the store holds free pages itself: never promised ones, released back to the free list" {
    var p = try kv.Pool.init(std.testing.allocator, 4, 1);
    defer p.deinit();
    var l: kv.Lease = .{};
    try p.promise(&l, 2);
    var ids: [2]u32 = undefined;
    try expect(p.hold(&ids)); // two free past the promise
    try expect(!p.hold(ids[0..1])); // none left unpromised
    try expectEqual(@as(usize, 2), p.census().kept);
    for (ids) |id| p.release(id);
    p.finish(&l);
    try expect(p.idle());
    try expectEqual(@as(usize, 4), p.available());
}

const Shed = struct {
    pool: *kv.Pool,
    kept: []const u32,
    calls: usize = 0,
    fn call(ctx: *anyopaque, want: usize) bool {
        const x: *Shed = @ptrCast(@alignCast(ctx));
        x.calls += 1;
        for (x.kept) |id| x.pool.release(id);
        return x.pool.available() >= want;
    }
};

test "a hold past the free pages asks the store to reclaim first, as a promise does" {
    var p = try kv.Pool.init(std.testing.allocator, 3, 1);
    defer p.deinit();
    var old: [3]u32 = undefined;
    try expect(p.hold(&old)); // the store's own pages fill the pool
    var shed: Shed = .{ .pool = &p, .kept = &old };
    try p.joinReclaim(.{ .ctx = &shed, .call = Shed.call });
    var ids: [2]u32 = undefined;
    try expect(p.hold(&ids));
    try expectEqual(@as(usize, 1), shed.calls);
    for (ids) |id| p.release(id);
    try expect(p.idle());
}

test "TF_KV_SHARE's slots alone (GLM): the cache keeps the slots it holds, the named count at most, and the rest is pages" {
    const g: u64 = 1 << 30;
    const glm: kv.Layout = .{ .fixed_bytes = 180 * mib, .token_bytes = 13_056, .page_tokens = 512, .snap_bytes = 180 * mib };
    const b: kv.Budget = .{ .room = 80 * g, .engine = 0, .lanes = 4, .cache = g, .snaps = 16, .window = 262_144 + 8, .engine_paged = true, .slots_only = true };
    const p = try kv.plan(glm, b);
    try expectEqual(@as(usize, 5), p.snaps); // a GiB holds five of the sixteen named
    try expectEqual(@as(u64, 0), p.copied);
    try expectEqual(g - 5 * 180 * mib, p.kept);
    var two = b;
    two.snaps = 2;
    const q = try kv.plan(glm, two);
    try expectEqual(@as(usize, 2), q.snaps);
    try expectEqual(g - 2 * 180 * mib, q.kept);
    var copies = two; // the split without the flag: the slots' rest stays copied rows
    copies.slots_only = false;
    const r = try kv.plan(glm, copies);
    try expectEqual(@as(usize, 2), r.snaps);
    try expectEqual(g - 2 * 180 * mib, r.copied);
    try expectEqual(@as(u64, 0), r.kept);
    try expect(q.pages > r.pages and q.pages > p.pages); // what the slots leave is pages, past the windows' bound
    var many = b;
    many.snaps = 100;
    many.cache = 16 * g;
    try expectEqual(@as(usize, kv.most_snaps), (try kv.plan(glm, many)).snaps);
}

test "kv safety: Qwen flag-unset plan keeps main's window and run figures at one and eight streams" {
    const l: kv.Layout = .{ .fixed_bytes = 32, .token_bytes = 2, .page_tokens = 16, .snap_bytes = 0, .run_bytes = 64 };
    for ([_]u32{ 1, 8 }) |lanes| for ([_]bool{ false, true }) |all| {
        const p = try kv.plan(l, .{ .room = 10000, .engine = 0, .lanes = lanes, .fixed = true, .window = 128, .engine_paged = all });
        const expected: usize = if (lanes == 1) (if (all) 8 else 0) else (if (all) 78 else 70);
        try expectEqual(kv.Plan{ .lanes = lanes, .snaps = 0, .copied = 0, .pages = expected }, p);
    };
}
