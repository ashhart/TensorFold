//! The session store on a host pool and a real NVMe tier: chats, evictions, resumes bit for bit, deltas, two ranks.

const std = @import("std");
const testing = std.testing;
const pool_mod = @import("pool.zig");
const Pool = pool_mod.Pool;
const Slot = pool_mod.Slot;
const Family = pool_mod.Family;
const HostPool = @import("pagestore.zig").HostPool;
const disk_mod = @import("disk.zig");
const store_mod = @import("store.zig");
const Store = store_mod.Store;
const Bounded = store_mod.Bounded;

const page = 64;
const fams = [_]Family{
    .{ .name = "comp.2", .ratio = 2, .row_bytes = 584, .split = true },
    .{ .name = "index_k.2", .ratio = 2, .row_bytes = 132 },
    .{ .name = "comp.20", .ratio = 1, .row_bytes = 584, .split = true },
};

/// Bounded state in host memory: one blob naming its chat and length.
const HostBounded = struct {
    gpa: std.mem.Allocator,
    bytes: []u8,

    fn make(gpa: std.mem.Allocator, chat: u32, pos: u64) !Bounded {
        const h = try gpa.create(HostBounded);
        h.* = .{ .gpa = gpa, .bytes = try gpa.alloc(u8, 3000) };
        for (h.bytes, 0..) |*b, i| b.* = @truncate(i +% chat *% 17 +% pos);
        return .{ .ptr = h, .vtable = &vt, .logical_bytes = 3000 };
    }
    const vt: Bounded.VTable = .{ .nbytes = nbytes, .blobs = blobs, .release = release };
    fn nbytes(p: *anyopaque) u64 {
        const h: *HostBounded = @ptrCast(@alignCast(p));
        return h.bytes.len;
    }
    fn blobs(p: *anyopaque, gpa: std.mem.Allocator) anyerror![]disk_mod.Blob {
        const h: *HostBounded = @ptrCast(@alignCast(p));
        const out = try gpa.alloc(disk_mod.Blob, 1);
        out[0] = .{ .name = try gpa.dupe(u8, "rings"), .bytes = try gpa.dupe(u8, h.bytes) };
        return out;
    }
    fn release(p: *anyopaque) void {
        const h: *HostBounded = @ptrCast(@alignCast(p));
        h.gpa.free(h.bytes);
        h.gpa.destroy(h);
    }
};

/// One rank: its pool, host pages and store, plus what each chat's slot wrote (the reference rows by logical page).
const Rank = struct {
    pool: Pool,
    host: HostPool,
    disk: *disk_mod.Disk,
    store: Store,

    fn init(r: *Rank, gpa: std.mem.Allocator, root: []const u8, world: u32, rank: u32, policy: store_mod.Policy) !void {
        r.pool = try Pool.init(gpa, .{ .families = &fams, .page = page }, 96 * page, world, rank);
        r.host = try HostPool.init(gpa, &r.pool);
        r.disk = try disk_mod.Disk.open(gpa, testing.io, .{ .root = root, .compat = @splat(7), .rank = rank, .world = world, .chunk = 64 << 10, .staging = 4, .lanes = 2, .min_tokens = 1 });
        r.store = try Store.init(gpa, testing.io, &r.pool, r.host.store(), r.disk, policy);
    }

    fn deinit(r: *Rank) void {
        r.store.deinit();
        r.disk.close();
        r.host.deinit();
        r.pool.deinit();
    }

    /// The rows a chat's slot writes at a logical page: a function of (chat, logical page, family) alone.
    fn write(r: *Rank, s: *const Slot, chat: u32, from_page: u32) void {
        for (s.mapped()[from_page..], from_page..) |pg, k| for (fams, 0..) |f, fi| {
            if (f.split and !r.pool.owns(pg)) continue;
            const v = r.host.pageOf(@intCast(fi), r.pool.familyPage(f, pg));
            for (v, 0..) |*b, i| b.* = @truncate(i *% 13 +% k *% 101 +% chat *% 7 +% fi);
        };
    }

    /// Every stored row of the slot's pages below pos equals what write() put there.
    fn check(r: *Rank, s: *const Slot, chat: u32, pos: u64) !void {
        const n = pool_mod.pagesFor(pos, page);
        var want: std.ArrayList(u8) = .empty;
        defer want.deinit(r.host.gpa);
        for (s.mapped()[0..n], 0..) |pg, k| for (fams, 0..) |f, fi| {
            if (f.split and !r.pool.owns(pg)) continue;
            const v = r.host.pageOf(@intCast(fi), r.pool.familyPage(f, pg));
            const rows: usize = if (k + 1 == n and pos % page != 0) (pos % page) / f.ratio * f.row_bytes else v.len;
            // a slice at a time, not an expect a byte: loaded CI hosts get through this in memory order
            try want.resize(r.host.gpa, rows);
            for (want.items, 0..) |*b, i| b.* = @truncate(i *% 13 +% k *% 101 +% chat *% 7 +% fi);
            try testing.expectEqualSlices(u8, want.items, v[0..rows]);
        };
    }
};

fn chatIds(gpa: std.mem.Allocator, chat: u32, n: usize) ![]i32 {
    const v = try gpa.alloc(i32, n);
    for (v, 0..) |*t, i| t.* = @intCast(chat * 100_000 + i);
    return v;
}

/// Prefill or resume a chat to len(ids) in slot s, save it, free the slot, enforce residency; returns the resume point.
fn turn(gpa: std.mem.Allocator, r: *Rank, s: *Slot, chat: u32, ids: []const i32) ![]const u8 {
    var tier: []const u8 = "fresh";
    var from: u32 = 0;
    if (try r.store.find(1, ids)) |hit| {
        if (hit.ram) {
            const b = try r.store.restoreRam(hit.id, s);
            try testing.expectEqual(@as(u64, 3000), b.vtable.nbytes(b.ptr));
            tier = "ram";
        } else {
            const j = try r.store.beginRestore(hit.id, s);
            var got = (try r.store.settle(j)).?;
            defer got.deinit(gpa);
            try testing.expectEqual(@as(u8, @truncate(chat *% 17 +% hit.pos)), got.blobs[0].bytes[0]);
            tier = "disk";
        }
        try r.check(s, chat, hit.pos);
        from = @intCast(hit.pos / page);
    }
    try s.ensure(ids.len);
    r.write(s, chat, from);
    _ = try r.store.save(s, try HostBounded.make(gpa, chat, ids.len), ids, 1, 0);
    _ = try s.releaseAll();
    _ = try r.store.enforce();
    try r.store.settleAll(); // the plan's settle point (async parks finish here)
    return tier;
}

/// The scenario on one rank; returns a trace of its decisions (stats and page ids) to compare ranks.
fn scenario(gpa: std.mem.Allocator, root: []const u8, world: u32, rank: u32, async_io: bool, trace: *std.ArrayList(u64)) !void {
    var r: Rank = undefined;
    try r.init(gpa, root, world, rank, .{ .chats = 1, .async_io = async_io });
    defer r.deinit();
    const s = try r.pool.newSlot(64 * page);
    const a = try chatIds(gpa, 1, 20 * page);
    defer gpa.free(a);
    const b = try chatIds(gpa, 2, 20 * page);
    defer gpa.free(b);
    const st = &r.store.stats;
    try testing.expectEqualStrings("fresh", try turn(gpa, &r, s, 1, a[0 .. 5 * page + 10]));
    try testing.expectEqualStrings("ram", try turn(gpa, &r, s, 1, a[0 .. 8 * page + 3]));
    try testing.expectEqual(@as(u64, 0), st.parks);
    // a second idle chat: chat 1 (least recent) parked whole, its older turn dropped (not written)
    try testing.expectEqualStrings("fresh", try turn(gpa, &r, s, 2, b[0 .. 6 * page]));
    try testing.expectEqual(@as(u64, 1), st.parks);
    try testing.expectEqual(@as(u64, 1), st.drops);
    try testing.expectEqual(@as(u32, 1), r.store.resident().chats);
    const whole = r.disk.used;
    // chat 1 resumes from NVMe bit for bit; chat 2 goes
    try testing.expectEqualStrings("disk", try turn(gpa, &r, s, 1, a[0 .. 12 * page + 40]));
    try testing.expectEqual(@as(u64, 2), st.parks);
    const before = r.disk.used;
    // chat 2 resumes; chat 1 goes again, written as a delta on its first file (pages 8..12 of 13)
    try testing.expectEqualStrings("disk", try turn(gpa, &r, s, 2, b[0 .. 9 * page]));
    try testing.expectEqual(@as(u64, 3), st.parks);
    try testing.expectEqual(@as(u64, 1), st.delta_parks);
    // the delta holds 5 of the entry's 13 pages: less than chat 1's first whole file of 9 pages
    try testing.expect(r.disk.used - before < whole);
    // chat 1's newest turn restores through its two files, bit for bit
    try testing.expectEqualStrings("disk", try turn(gpa, &r, s, 1, a[0 .. 15 * page]));
    try testing.expectEqual(@as(u64, 3), st.hits_disk);
    try trace.appendSlice(gpa, &.{ st.parks, st.delta_parks, st.drops, st.covered_drops, st.hits_ram, st.hits_disk, r.pool.freePages(), r.pool.entry_only });
    var id = r.store.oldest;
    while (id != store_mod.none) : (id = r.store.entry(id).extra.newer) for (r.store.entry(id).extra.pages) |pg| try trace.append(gpa, pg);
}

/// After the scenario: a new process on the same tier finds every file and resumes chat 1 through its delta chain.
fn restart(gpa: std.mem.Allocator, root: []const u8, world: u32, rank: u32) !void {
    var r: Rank = undefined;
    try r.init(gpa, root, world, rank, .{ .chats = 1 });
    defer r.deinit();
    if (world > 1) {
        try testing.expectError(error.SplitReconcileRequiresPeer, r.store.reconcile());
        return;
    }
    try testing.expectEqual(@as(u32, 4), try r.store.reconcile());
    const s = try r.pool.newSlot(64 * page);
    const a = try chatIds(gpa, 1, 20 * page);
    defer gpa.free(a);
    try testing.expectEqualStrings("disk", try turn(gpa, &r, s, 1, a[0 .. 16 * page]));
    try testing.expectEqual(@as(u64, 1), r.store.stats.hits_disk);
}

fn tmpRoot(gpa: std.mem.Allocator, tmp: *std.testing.TmpDir, sub: []const u8) ![:0]u8 {
    try tmp.dir.createDirPath(testing.io, sub);
    return tmp.dir.realPathFileAlloc(testing.io, sub, gpa);
}

// About 0.5 s on a quiet host; every wait is signalled or a bounded syscall, so a timeout means a frozen host.
test "chats over turns: residency to NVMe, bit-identical resumes, deltas, older turns dropped (sync and async)" {
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var t0: std.ArrayList(u64) = .empty;
    defer t0.deinit(gpa);
    var t1: std.ArrayList(u64) = .empty;
    defer t1.deinit(gpa);
    const r0 = try tmpRoot(gpa, &tmp, "sync");
    defer gpa.free(r0);
    try scenario(gpa, r0, 1, 0, false, &t0);
    try restart(gpa, r0, 1, 0);
    const r1 = try tmpRoot(gpa, &tmp, "async");
    defer gpa.free(r1);
    try scenario(gpa, r1, 1, 0, true, &t1);
    try testing.expectEqualSlices(u64, t0.items, t1.items); // the tier thread changes when bytes move, not what is decided
}

test "two split ranks make the same decisions on the same calls and each restores its own rows" {
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var t0: std.ArrayList(u64) = .empty;
    defer t0.deinit(gpa);
    var t1: std.ArrayList(u64) = .empty;
    defer t1.deinit(gpa);
    const root = try tmpRoot(gpa, &tmp, "tier");
    defer gpa.free(root);
    try scenario(gpa, root, 2, 0, false, &t0);
    try scenario(gpa, root, 2, 1, true, &t1);
    try restart(gpa, root, 2, 0);
    try restart(gpa, root, 2, 1);
    try restartSplit(gpa, root, 2);
    try testing.expectEqualSlices(u64, t0.items, t1.items);
}

/// Restarts all `world` split ranks together with rank agreement and verifies bit-identical restore and dropped shards.
fn restartSplit(gpa: std.mem.Allocator, root: []const u8, comptime world: u32) !void {
    const rs = @import("reconcile_split.zig");
    var ranks: [world]Rank = undefined;
    var opened: usize = 0;
    errdefer for (ranks[0..opened]) |*rk| rk.deinit();
    for (0..world) |i| {
        try ranks[i].init(gpa, root, world, @intCast(i), .{ .chats = 1 });
        opened += 1;
    }
    // First reconcile cleanly with all shards present, then verify bit-identical restore on every rank.
    var hub: rs.TestHub = .{ .world = world };
    var slots: [world]rs.TestHub.Slot = undefined;
    var counts: [world]u32 = @splat(0);
    var errs: [world]?anyerror = @splat(null);
    var threads: [world]std.Thread = undefined;
    const Rec = struct {
        fn run(rk: *Rank, slot: *rs.TestHub.Slot, out: *u32, err: *?anyerror) void {
            out.* = rk.store.reconcileSplit(rs.TestHub.peer(slot)) catch |e| {
                err.* = e;
                return;
            };
        }
    };
    for (0..world) |i| {
        slots[i] = .{ .hub = &hub, .rank = @intCast(i) };
        threads[i] = try std.Thread.spawn(.{}, Rec.run, .{ &ranks[i], &slots[i], &counts[i], &errs[i] });
    }
    for (threads) |t| t.join();
    for (0..world) |i| {
        try testing.expectEqual(@as(?anyerror, null), errs[i]);
        try testing.expectEqual(@as(u32, 4), counts[i]);
        try testing.expectEqual(ranks[0].disk.used, ranks[i].disk.used);
    }
    const a = try chatIds(gpa, 1, 20 * page);
    defer gpa.free(a);
    for (0..world) |i| {
        const s = try ranks[i].pool.newSlot(64 * page);
        try testing.expectEqualStrings("disk", try turn(gpa, &ranks[i], s, 1, a[0 .. 16 * page]));
        try testing.expectEqual(@as(u64, 1), ranks[i].store.stats.hits_disk);
    }
    for (&ranks) |*rk| rk.deinit();
    // Delete one shard on rank 1 only; next restart must drop it (and any dependent delta) on every rank.
    var r2: [world]Rank = undefined;
    for (0..world) |i| try r2[i].init(gpa, root, world, @intCast(i), .{ .chats = 1 });
    defer for (&r2) |*rk| rk.deinit();
    var it = r2[1].disk.dir.iterate();
    while (try it.next(testing.io)) |ent| if (std.mem.endsWith(u8, ent.name, ".tfs")) {
        try r2[1].disk.dir.deleteFile(testing.io, ent.name);
        break;
    };
    hub = .{ .world = world };
    for (0..world) |i| {
        slots[i] = .{ .hub = &hub, .rank = @intCast(i) };
        threads[i] = try std.Thread.spawn(.{}, Rec.run, .{ &r2[i], &slots[i], &counts[i], &errs[i] });
    }
    for (threads) |t| t.join();
    for (0..world) |i| {
        try testing.expectEqual(@as(?anyerror, null), errs[i]);
        try testing.expect(counts[i] < 4);
        try testing.expectEqual(counts[0], counts[i]);
        try testing.expectEqual(r2[0].disk.used, r2[i].disk.used);
    }
    return;
}

test "historyOf: a RAM entry's ids come from the index, an NVMe entry's only from the prompt that names it" {
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(gpa, &tmp, "history");
    defer gpa.free(root);
    var r: Rank = undefined;
    try r.init(gpa, root, 1, 0, .{ .chats = 1 });
    defer r.deinit();
    const s = try r.pool.newSlot(64 * page);
    const a = try chatIds(gpa, 1, 8 * page);
    defer gpa.free(a);
    const b = try chatIds(gpa, 2, 8 * page);
    defer gpa.free(b);
    const n = 5 * page + 10;
    try testing.expectEqualStrings("fresh", try turn(gpa, &r, s, 1, a[0..n]));
    const hit = (try r.store.find(1, a[0 .. n + 1])).?;
    try testing.expect(hit.ram and hit.pos == n);
    var out: [n]i32 = undefined;
    try r.store.historyOf(hit.id, null, &out);
    try testing.expectEqualSlices(i32, a[0..n], &out);
    try testing.expectError(error.BadLength, r.store.historyOf(hit.id, null, out[0 .. n - 1]));
    // a second idle chat parks chat 1 on NVMe: its ids leave the index with its RAM
    try testing.expectEqualStrings("fresh", try turn(gpa, &r, s, 2, b[0 .. 6 * page]));
    const parked = (try r.store.find(1, a[0 .. n + 1])).?;
    try testing.expect(!parked.ram and parked.pos == n);
    try testing.expectError(error.NotInRam, r.store.historyOf(parked.id, null, &out));
    @memset(&out, 0);
    try r.store.historyOf(parked.id, a, &out); // a longer prompt: its first pos ids, checked against the entry's key
    try testing.expectEqualSlices(i32, a[0..n], &out);
    // another chat's ids, or these with the partial page's last id changed, are not this entry
    try testing.expectError(error.NotTheEntry, r.store.historyOf(parked.id, b[0..n], &out));
    const edited = try gpa.dupe(i32, a[0..n]);
    defer gpa.free(edited);
    edited[n - 1] += 1;
    try testing.expectError(error.NotTheEntry, r.store.historyOf(parked.id, edited, &out));
    try testing.expectError(error.BadLength, r.store.historyOf(parked.id, a[0 .. n - 1], &out));
}

test "zero chat or byte budgets evict idle residency while null remains unlimited" {
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(gpa, &tmp, "zero-budget");
    defer gpa.free(root);
    var r: Rank = undefined;
    try r.init(gpa, root, 1, 0, .{});
    defer r.deinit();
    const slot = try r.pool.newSlot(64 * page);
    const ids = try chatIds(gpa, 1, 5 * page);
    defer gpa.free(ids);
    _ = try turn(gpa, &r, slot, 1, ids);
    try testing.expectEqual(@as(u32, 1), r.store.resident().chats);
    r.store.policy.chats = 0;
    try testing.expectEqual(@as(u32, 1), try r.store.enforce());
    try testing.expectEqual(@as(u32, 0), r.store.resident().chats);
    r.store.policy.chats = null;
    _ = try turn(gpa, &r, slot, 1, ids);
    try testing.expect(r.store.resident().bytes > 0);
    r.store.policy.resident_bytes = 0;
    try testing.expectEqual(@as(u32, 1), try r.store.enforce());
    try testing.expectEqual(@as(u64, 0), r.store.resident().bytes);
}

/// One rank of the trim scenario: chats of 3, 5 and 7 pages through a small tier (odd counts: the ranks' files differ).
fn trimScenario(gpa: std.mem.Allocator, root: []const u8, world: u32, rank: u32, trace: *std.ArrayList(u64)) !void {
    var r: Rank = undefined;
    try r.init(gpa, root, world, rank, .{ .chats = 1, .skip_covered = false, .delta = false });
    defer r.deinit();
    r.disk.opts.budget = 400 << 10; // two or three of these files
    const s = try r.pool.newSlot(64 * page);
    var chat: u32 = 1;
    while (chat <= 16) : (chat += 1) {
        const ids = try chatIds(gpa, chat, (3 + 2 * (chat % 3)) * page); // 3, 5 or 7 pages
        defer gpa.free(ids);
        try testing.expectEqualStrings("fresh", try turn(gpa, &r, s, chat, ids));
        try trace.appendSlice(gpa, &.{ chat, r.disk.used, r.disk.stats.evicted, r.store.stats.parks });
        var id = r.disk.oldest;
        while (id != disk_mod.none) : (id = r.disk.recs.items[id].newer) try trace.append(gpa, std.mem.readInt(u64, r.disk.recs.items[id].key[0..8], .little));
        var e: u32 = 0;
        while (e < r.store.index.entries.items.len) : (e += 1) {
            const x = r.store.entry(e);
            if (x.live) try trace.appendSlice(gpa, &.{ e, x.pos, @intFromBool(x.ram), @intFromBool(x.extra.file) });
        }
    }
    try testing.expect(r.disk.stats.evicted >= 8); // the budget did trim, many times
    try testing.expect(r.disk.used <= r.disk.opts.budget);
}

test "two split ranks trim the same NVMe files: the budget counts a file alike on every rank" {
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var t0: std.ArrayList(u64) = .empty;
    defer t0.deinit(gpa);
    var t1: std.ArrayList(u64) = .empty;
    defer t1.deinit(gpa);
    const root = try tmpRoot(gpa, &tmp, "trim");
    defer gpa.free(root);
    try trimScenario(gpa, root, 2, 0, &t0);
    try trimScenario(gpa, root, 2, 1, &t1);
    try testing.expectEqualSlices(u64, t0.items, t1.items);
}

test "holds: an entry by its id, position and key" {
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(gpa, &tmp, "holds");
    defer gpa.free(root);
    var r: Rank = undefined;
    try r.init(gpa, root, 1, 0, .{});
    defer r.deinit();
    const s = try r.pool.newSlot(64 * page);
    const a = try chatIds(gpa, 1, 4 * page);
    defer gpa.free(a);
    try s.ensure(a.len);
    r.write(s, 1, 0);
    const id = (try r.store.save(s, try HostBounded.make(gpa, 1, a.len), a, 1, 0)).?;
    _ = try s.releaseAll();
    const e = r.store.entry(id);
    var other = e.key;
    other[0] +%= 1;
    try testing.expect(r.store.index.holds(id, e.pos, e.key));
    try testing.expect(!r.store.index.holds(id, e.pos - 1, e.key));
    try testing.expect(!r.store.index.holds(id, e.pos, other));
    try testing.expect(!r.store.index.has(id + 1000) and !r.store.index.holds(id + 1000, e.pos, e.key));
    const pos = e.pos;
    const key = e.key;
    try r.store.drop(id); // out of RAM with no file: out of the index
    try testing.expect(!r.store.index.holds(id, pos, key));
}

test "wrong same-length RAM entry and absent id are refused before slot mutation" {
    const Want = @import("restore.zig").Want;
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(gpa, &tmp, "wrong-ram");
    defer gpa.free(root);
    var r: Rank = undefined;
    try r.init(gpa, root, 1, 0, .{});
    defer r.deinit();
    const slot = try r.pool.newSlot(64 * page);
    const a = try chatIds(gpa, 1, 4 * page + 1);
    defer gpa.free(a);
    const b = try chatIds(gpa, 2, a.len);
    defer gpa.free(b);
    _ = try turn(gpa, &r, slot, 1, a[0 .. a.len - 1]);
    const hit = (try r.store.find(1, a)).?;
    const want: Want = .{ .pos = hit.pos, .key = r.store.entry(hit.id).key };
    _ = try turn(gpa, &r, slot, 2, b[0 .. b.len - 1]);
    const other = (try r.store.find(1, b)).?;
    try testing.expect(other.ram and other.pos == hit.pos);
    try testing.expectError(error.NotTheEntry, want.check(&r.store.index, other.id));
    const original = r.store.entry(hit.id).key;
    r.store.entry(hit.id).key = r.store.entry(other.id).key;
    try testing.expectError(error.NotTheEntry, want.check(&r.store.index, hit.id));
    r.store.entry(hit.id).key = original;
    try testing.expectError(error.NotTheEntry, want.check(&r.store.index, other.id + 1000));
    try testing.expectEqual(@as(u32, 0), slot.len);
    try want.check(&r.store.index, hit.id);
    _ = try r.store.restoreRam(hit.id, slot);
    try r.check(slot, 1, hit.pos);
    _ = try slot.releaseAll();
}

test "split parking refuses a physical-only bounded measure before submitting work" {
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(gpa, &tmp, "missing-logical");
    defer gpa.free(root);
    var r: Rank = undefined;
    try r.init(gpa, root, 2, 0, .{});
    defer r.deinit();
    const slot = try r.pool.newSlot(64 * page);
    const ids = try chatIds(gpa, 1, 5 * page + 1);
    defer gpa.free(ids);
    _ = try turn(gpa, &r, slot, 1, ids[0 .. ids.len - 1]);
    const hit = (try r.store.find(1, ids)).?;
    r.store.entry(hit.id).extra.bounded.?.logical_bytes = null;
    try testing.expectError(error.MissingLogicalCharge, r.store.beginPark(hit.id));
    try testing.expect(r.store.entry(hit.id).ram);
    try testing.expectEqual(@as(usize, 0), r.store.pending.items.len);
    r.store.entry(hit.id).extra.bounded.?.logical_bytes = 3000;
    const job = (try r.store.beginPark(hit.id)).?;
    _ = try r.store.settle(job);
    try testing.expect(!r.store.entry(hit.id).ram);
}

test "find names its miss: cold, prompt_changed, ends_inside, between_marks, and removed entries" {
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(gpa, &tmp, "miss-reasons");
    defer gpa.free(root);
    var r: Rank = undefined;
    try r.init(gpa, root, 1, 0, .{});
    defer r.deinit();
    const slot = try r.pool.newSlot(64 * page);
    const a = try chatIds(gpa, 1, 10 * page);
    defer gpa.free(a);
    const b = try chatIds(gpa, 2, 300);
    defer gpa.free(b);
    const last = &r.store.last;

    // cold: nothing stored shares the prompt
    try testing.expect(try r.store.find(1, a[0 .. 4 * page + 40]) == null);
    try testing.expect(last.reason == .cold and last.shared == 0 and last.resumed == 0);

    // a kept entry at 300: another chat still reads cold
    _ = try turn(gpa, &r, slot, 1, a[0..300]);
    try testing.expect(try r.store.find(1, b) == null);
    try testing.expect(last.reason == .cold);

    // none: a strict-prefix hit resumes as deep as any stored path shares
    try testing.expectEqual(@as(u64, 300), (try r.store.find(1, a[0..350])).?.pos);
    try testing.expect(last.reason == .none and last.shared == 300 and last.resumed == 300);

    // ends_inside: the kept 300-entry already holds the whole prompt
    try testing.expect(try r.store.find(1, a[0..280]) == null);
    try testing.expect(last.reason == .ends_inside and last.shared == 280);

    // prompt_changed: the prompt parts from the stored path inside a page
    var p = try gpa.dupe(i32, a[0..350]);
    defer gpa.free(p);
    p[200] = -1;
    try testing.expect(try r.store.find(1, p) == null);
    try testing.expect(last.reason == .prompt_changed and last.shared == 3 * page and last.resumed == 0);

    // between_marks: a deeper kept path shares 448 tokens past the 300-resume
    _ = try turn(gpa, &r, slot, 1, a[0..600]);
    try testing.expectEqual(@as(u64, 300), (try r.store.find(1, a[0..500])).?.pos);
    try testing.expect(last.reason == .between_marks and last.shared == 7 * page and last.resumed == 300);

    // evicted: dropping the fileless 600-entry names it on a prompt that extends past it
    const e600 = (try r.store.find(1, a[0..620])).?;
    try r.store.drop(e600.id);
    try testing.expectEqual(@as(u64, 300), (try r.store.find(1, a[0..640])).?.pos);
    try testing.expect(last.reason == .evicted and last.shared == 600 and last.resumed == 300);

    // not_kept: an entry the 300 covers is dropped under skip_covered, and a prompt past it names it
    _ = try turn(gpa, &r, slot, 1, a[0..280]);
    const e1 = (try r.store.find(1, a[0..281])).?;
    _ = try r.store.evict(e1.id);
    try testing.expectEqual(@as(u64, 1), r.store.stats.covered_drops);
    const e2 = (try r.store.find(1, a[0..301])).?;
    try r.store.drop(e2.id);
    var pd = try gpa.dupe(i32, a[0..320]);
    defer gpa.free(pd);
    pd[280] = -1; // parts inside page 4, past where the covered entry sat
    try testing.expect(try r.store.find(1, pd) == null);
    try testing.expect(last.reason == .not_kept and last.shared == 280 and last.resumed == 0);

    // expired: a file-backed entry dropped on an unreadable file names it
    _ = try turn(gpa, &r, slot, 1, a[0..600]);
    const e3 = (try r.store.find(1, a[0..601])).?;
    const job = (try r.store.beginPark(e3.id)).?;
    _ = try r.store.settle(job);
    try r.store.forget(e3.id);
    try testing.expect(try r.store.find(1, a[0..640]) == null);
    try testing.expect(last.reason == .expired and last.shared == 600 and last.resumed == 0);
}

test "find names its miss: a hit under a kept entry that holds the whole prompt is ends_inside" {
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(gpa, &tmp, "miss-inside-over-hit");
    defer gpa.free(root);
    var r: Rank = undefined;
    try r.init(gpa, root, 1, 0, .{});
    defer r.deinit();
    const slot = try r.pool.newSlot(64 * page);
    const a = try chatIds(gpa, 1, 10 * page);
    defer gpa.free(a);
    const last = &r.store.last;

    // entries at 300 and 310: a 305-token prompt hits the first and ends inside the second
    _ = try turn(gpa, &r, slot, 1, a[0..300]);
    _ = try turn(gpa, &r, slot, 1, a[0..310]);
    try testing.expectEqual(@as(u64, 300), (try r.store.find(1, a[0..305])).?.pos);
    try testing.expect(last.reason == .ends_inside and last.shared == 305 and last.resumed == 300);
}
