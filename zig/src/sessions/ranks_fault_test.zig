//! Two session stores as two ranks: identity spills and restores, a disk that refuses a file, residue-aware plans.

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
const restore = @import("restore.zig");
const Spill = restore.Spill;
const Admission = restore.Admission;

const page = 64;
const fams = [_]Family{
    .{ .name = "comp.2", .ratio = 2, .row_bytes = 584, .split = true },
    .{ .name = "index_k.2", .ratio = 2, .row_bytes = 132 },
};

/// Bounded state in host memory: one blob.
const HostBounded = struct {
    gpa: std.mem.Allocator,
    bytes: []u8,

    fn make(gpa: std.mem.Allocator) !Bounded {
        const h = try gpa.create(HostBounded);
        h.* = .{ .gpa = gpa, .bytes = try gpa.alloc(u8, 512) };
        @memset(h.bytes, 3);
        return .{ .ptr = h, .vtable = &vt, .logical_bytes = 512 };
    }
    const vt: Bounded.VTable = .{ .nbytes = nbytes, .blobs = blobs, .release = release };
    fn nbytes(p: *anyopaque) u64 {
        return @as(*HostBounded, @ptrCast(@alignCast(p))).bytes.len;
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

const Rank = struct {
    pool: Pool,
    host: HostPool,
    disk: ?*disk_mod.Disk,
    store: Store,

    fn init(r: *Rank, gpa: std.mem.Allocator, root: ?[]const u8, world: u32, rank: u32, pages: u64) !void {
        r.pool = try Pool.init(gpa, .{ .families = &fams, .page = page }, pages * page, world, rank);
        errdefer r.pool.deinit();
        r.host = try HostPool.init(gpa, &r.pool);
        errdefer r.host.deinit();
        r.disk = null;
        if (root) |x| {
            const o: disk_mod.Options = .{ .root = x, .compat = @splat(7), .rank = rank, .world = world, .chunk = 64 << 10, .staging = 4, .lanes = 2, .min_tokens = 1 };
            r.disk = try disk_mod.Disk.open(gpa, testing.io, o);
        }
        r.store = try Store.init(gpa, testing.io, &r.pool, r.host.store(), r.disk, .{});
    }

    fn deinit(r: *Rank) void {
        r.store.deinit();
        if (r.disk) |d| d.close();
        r.host.deinit();
        r.pool.deinit();
    }

    /// Saves `ids` from a fresh slot into the RAM tier; returns the entry id.
    fn save(r: *Rank, gpa: std.mem.Allocator, ids: []const i32) !u32 {
        const s = try r.pool.newSlot(64 * page);
        try s.ensure(ids.len);
        const id = (try r.store.save(s, try HostBounded.make(gpa), ids, 1, 0)) orelse return error.Duplicate;
        _ = try s.releaseAll();
        return id;
    }
};

fn chatIds(gpa: std.mem.Allocator, chat: u32, n: usize) ![]i32 {
    const v = try gpa.alloc(i32, n);
    for (v, 0..) |*t, i| t.* = @intCast(chat * 100_000 + i);
    return v;
}

fn named(s: *Store, id: u32) Spill {
    return .{ .id = id, .want = .{ .pos = s.entry(id).pos, .key = s.entry(id).key } };
}

fn tmpRoot(gpa: std.mem.Allocator, tmp: *std.testing.TmpDir, sub: []const u8) ![:0]u8 {
    try tmp.dir.createDirPath(testing.io, sub);
    return tmp.dir.realPathFileAlloc(testing.io, sub, gpa);
}

test "diverged indexes: a spill by identity takes the named entry, not the one at the leader's id" {
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(gpa, &tmp, "identity");
    defer gpa.free(root);
    var ranks: [2]Rank = undefined;
    for (&ranks, 0..) |*r, i| try r.init(gpa, root, 2, @intCast(i), 96);
    defer for (&ranks) |*r| r.deinit();
    var ids: [4][]i32 = undefined;
    for (&ids, 0..) |*x, c| x.* = try chatIds(gpa, @intCast(c + 1), 2 * page);
    defer for (ids) |x| gpa.free(x);

    var lead: [3]u32 = undefined;
    var follow: [3]u32 = undefined;
    for (0..3) |c| {
        lead[c] = try ranks[0].save(gpa, ids[c]);
        follow[c] = try ranks[1].save(gpa, ids[c]);
    }
    // rank 0 alone lets go of its coldest entry and reuses that id for the next chat: the indexes diverge
    try ranks[0].store.drop(lead[0]);
    const lead3 = try ranks[0].save(gpa, ids[3]);
    const follow3 = try ranks[1].save(gpa, ids[3]);
    try testing.expect(lead3 != follow3);
    try testing.expectEqual(follow[0], lead3); // the leader's id of chat 4 is chat 1's id on rank 1

    // the leader spills chat 4 (its newest): on rank 1 that id names another chat, which must stay in RAM
    const spill = named(&ranks[0].store, lead3);
    const at_leaders_id = spill.id;
    const other_here = ranks[1].store.index.has(at_leaders_id) and ranks[1].store.entry(at_leaders_id).live and
        !ranks[1].store.index.holds(at_leaders_id, spill.want.pos, spill.want.key);
    try ranks[0].store.evictNamed(spill.id, spill.want);
    try ranks[1].store.evictNamed(spill.id, spill.want);
    if (other_here) try testing.expect(ranks[1].store.entry(at_leaders_id).ram);
    try testing.expect(ranks[1].store.entry(follow[1]).ram and ranks[1].store.entry(follow[2]).ram);
    const c4 = ranks[1].store.index.lookup(spill.want.key).?;
    try testing.expectEqual(follow3, c4);
    try testing.expect(!ranks[1].store.entry(c4).ram);
    try testing.expect(ranks[0].store.index.lookup(spill.want.key) != null);

    // the leader spills chat 2, which rank 1 no longer holds in RAM under any id: a clean no-op, not NotParkable
    try ranks[1].store.drop(follow[1]);
    const gone = named(&ranks[0].store, lead[1]);
    try ranks[1].store.evictNamed(gone.id, gone.want);
    // an id past this rank's index is a no-op too
    try ranks[1].store.evictNamed(9999, gone.want);

    // a restore finds the entry by identity where the leader's id names another entry here
    const want = named(&ranks[0].store, lead[2]).want;
    try testing.expectEqual(follow[2], want.resolve(&ranks[1].store.index, lead3).?);
    try testing.expectEqual(follow[2], want.resolve(&ranks[1].store.index, lead[2]).?);
    try testing.expect(gone.want.resolve(&ranks[1].store.index, gone.id) == null);
}

test "a disk that refuses a parked file drops that entry and the rank goes on (sync and async parks)" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    for ([_]bool{ false, true }) |async_io| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const root = try tmpRoot(gpa, &tmp, if (async_io) "refuse-async" else "refuse-sync");
        defer gpa.free(root);
        var ranks: [2]Rank = undefined;
        for (&ranks, 0..) |*r, i| try r.init(gpa, root, 2, @intCast(i), 96);
        defer for (&ranks) |*r| r.deinit();
        for (&ranks) |*r| r.store.policy.async_io = async_io;
        const ids = try chatIds(gpa, 1, 2 * page);
        defer gpa.free(ids);
        const a = try ranks[0].save(gpa, ids);
        const b = try ranks[1].save(gpa, ids);
        const key = ranks[0].store.entry(a).key;
        const pos = ranks[0].store.entry(a).pos;

        // rank 1's tier directory stops taking new files
        const dir = try std.fmt.allocPrintSentinel(gpa, "{s}/0707070707070707/rank1", .{root}, 0);
        defer gpa.free(dir);
        try testing.expectEqual(std.os.linux.E.SUCCESS, std.os.linux.errno(std.os.linux.chmod(dir, 0o500)));
        defer _ = std.os.linux.chmod(dir, 0o700);

        _ = try ranks[0].store.evict(a);
        _ = try ranks[1].store.evict(b);
        try ranks[0].store.settleAll();
        try ranks[1].store.settleAll();
        const still = ranks[1].store.index.holds(b, pos, key) and ranks[1].store.entry(b).ram;
        try testing.expect(!still); // dropped here: a refused file costs the cache entry, not the rank
        try testing.expect(ranks[0].store.index.lookup(key) != null); // rank 0 parked it to its tier

        // the tier takes files again: the next park on rank 1 lands
        _ = std.os.linux.chmod(dir, 0o700);
        const more = try chatIds(gpa, 2, 2 * page);
        defer gpa.free(more);
        const c = try ranks[1].save(gpa, more);
        _ = try ranks[1].store.evict(c);
        try ranks[1].store.settleAll();
        try testing.expect(ranks[1].store.entry(c).extra.file);
    }
}

test "planSpill counts freed pages per residue: a plan it accepts leaves every residue the pages it promised" {
    const gpa = testing.allocator;
    var r: Rank = undefined;
    try r.init(gpa, null, 2, 0, 32);
    defer r.deinit();
    const short = try chatIds(gpa, 1, page);
    defer gpa.free(short);
    const long = try chatIds(gpa, 1, 2 * page);
    defer gpa.free(long);

    // entry A: one page (residue 0)
    const slot = try r.pool.newSlot(64 * page);
    try slot.ensure(short.len);
    const a = (try r.store.save(slot, try HostBounded.make(gpa), short, 1, 0)).?;
    _ = try slot.releaseAll();
    // entry B: the same chat one page longer; its first page is A's
    _ = try r.store.restoreRam(a, slot);
    try slot.ensure(long.len);
    const b = (try r.store.save(slot, try HostBounded.make(gpa), long, 1, 0)).?;
    _ = try slot.releaseAll();
    try testing.expect(a != b);

    // one-page slots take residue 0 until none is free
    var held: std.ArrayList(*Slot) = .empty;
    defer held.deinit(gpa);
    while (r.pool.free[0].count() > 0) {
        const s = try r.pool.newSlot(page);
        try s.ensure(1);
        try held.append(gpa, s);
    }
    try testing.expectEqual(@as(u32, 0), r.pool.available());

    var spills: std.ArrayList(u32) = .empty;
    defer spills.deinit(gpa);
    const ok = try r.store.planSpill(1, &.{a}, &spills); // A stays: B alone frees its second page only
    for (spills.items) |id| try r.store.drop(id);
    // letting go of A and B frees B's second page only (residue 1): residue 0 stays empty
    if (ok) try testing.expect(r.pool.available() >= 1);
    try testing.expect(!ok);
}

test "a full disk tier: an admission's spills trim another file, not the one its request restores next" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    for ([_]bool{ false, true }) |named_next| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const root = try tmpRoot(gpa, &tmp, "full-tier");
        defer gpa.free(root);
        var ranks: [2]Rank = undefined;
        for (&ranks, 0..) |*r, i| try r.init(gpa, root, 2, @intCast(i), 96);
        defer for (&ranks) |*r| r.deinit();
        var chats: [3][2]u32 = undefined;
        for (&chats, 1..) |*c, n| {
            const ids = try chatIds(gpa, @intCast(n), 2 * page);
            defer gpa.free(ids);
            for (&ranks, c) |*r, *id| id.* = try r.save(gpa, ids);
        }
        // the first two chats on disk, oldest first, and the tier full with them
        for (chats[0..2]) |c| for (&ranks, c) |*r, id| {
            _ = try r.store.evict(id);
            try r.store.settleAll();
        };
        for (&ranks) |*r| r.disk.?.opts.budget = r.disk.?.used;

        // the first chat's next request needs the third chat's pages: both ranks run the leader's message
        const back = named(&ranks[0].store, chats[0][0]).want;
        const other = named(&ranks[0].store, chats[1][0]).want;
        const spills = [_]Spill{named(&ranks[0].store, chats[2][0])};
        var msg: std.ArrayList(i64) = .empty;
        defer msg.deinit(gpa);
        try (Admission{ .need = 2, .spills = &spills, .next = if (named_next) back else null }).encode(gpa, &msg);
        for (&ranks) |*r| {
            const a = try Admission.decode(gpa, msg.items);
            defer gpa.free(a.spills);
            try r.store.makeRoom(a);
            try testing.expectEqual(named_next, r.disk.?.get(back.key) != null);
            try testing.expectEqual(!named_next, r.disk.?.get(other.key) != null);
            const id = back.resolve(&r.store.index, chats[0][0]);
            try testing.expectEqual(named_next, id != null);
            if (id) |own| {
                const slot = try r.pool.newSlot(64 * page);
                var got = (try r.store.settle(try r.store.beginRestore(own, slot))).?;
                got.deinit(gpa);
                try testing.expectEqual(@as(u32, 2), slot.len);
                _ = try slot.releaseAll();
            }
        }
    }
}
