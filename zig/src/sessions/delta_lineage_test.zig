//! Delta-lineage tests: RAM-adopted parents, in-flight parent parks, sibling reps, failure cascades, and bit-exactness.

const std = @import("std");
const builtin = @import("builtin");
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
const split = @import("reconcile_split.zig");

const page = 64;
const fams = [_]Family{
    .{ .name = "comp.2", .ratio = 2, .row_bytes = 584, .split = true },
    .{ .name = "index_k.2", .ratio = 2, .row_bytes = 132 },
    .{ .name = "comp.20", .ratio = 1, .row_bytes = 584, .split = true },
};

const HostBounded = struct {
    gpa: std.mem.Allocator,
    bytes: []u8,

    fn make(gpa: std.mem.Allocator, tag: u32, pos: u64) !Bounded {
        const h = try gpa.create(HostBounded);
        h.* = .{ .gpa = gpa, .bytes = try gpa.alloc(u8, 2048) };
        for (h.bytes, 0..) |*b, i| b.* = @truncate(i *% 3 +% tag *% 19 +% pos);
        return .{ .ptr = h, .vtable = &vt, .logical_bytes = 2048 };
    }
    const vt: Bounded.VTable = .{ .nbytes = nbytes, .blobs = blobs, .release = release };
    fn nbytes(p: *anyopaque) u64 {
        const h: *HostBounded = @ptrCast(@alignCast(p));
        return h.bytes.len;
    }
    fn blobs(p: *anyopaque, gpa: std.mem.Allocator) anyerror![]disk_mod.Blob {
        const h: *HostBounded = @ptrCast(@alignCast(p));
        const out = try gpa.alloc(disk_mod.Blob, 1);
        out[0] = .{ .name = try gpa.dupe(u8, "state"), .bytes = try gpa.dupe(u8, h.bytes) };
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
    disk: *disk_mod.Disk,
    store: Store,

    fn init(r: *Rank, gpa: std.mem.Allocator, root: []const u8, world: u32, rank: u32, policy: store_mod.Policy, budget: u64) !void {
        r.pool = try Pool.init(gpa, .{ .families = &fams, .page = page }, 128 * page, world, rank);
        r.host = try HostPool.init(gpa, &r.pool);
        r.disk = try disk_mod.Disk.open(gpa, testing.io, .{ .root = root, .compat = @splat(9), .rank = rank, .world = world, .budget = budget, .chunk = 64 << 10, .staging = 4, .lanes = 2, .min_tokens = 1 });
        r.store = try Store.init(gpa, testing.io, &r.pool, r.host.store(), r.disk, policy);
    }

    fn deinit(r: *Rank) void {
        r.store.deinit();
        r.disk.close();
        r.host.deinit();
        r.pool.deinit();
    }

    fn fillRange(r: *Rank, s: *const Slot, seed: u32, from_page: u32) void {
        for (s.mapped()[from_page..], from_page..) |pg, k| for (fams, 0..) |f, fi| {
            if (f.split and !r.pool.owns(pg)) continue;
            const v = r.host.pageOf(@intCast(fi), r.pool.familyPage(f, pg));
            for (v, 0..) |*b, i| b.* = @truncate(i *% 11 +% k *% 97 +% seed *% 29 +% fi);
        };
    }

    fn expectPages(r: *Rank, s: *const Slot, prefix_pages: u32, prefix_seed: u32, tail_seed: u32, pos: u64) !void {
        const n = pool_mod.pagesFor(pos, page);
        var want: std.ArrayList(u8) = .empty;
        defer want.deinit(r.host.gpa);
        for (s.mapped()[0..n], 0..) |pg, k| for (fams, 0..) |f, fi| {
            if (f.split and !r.pool.owns(pg)) continue;
            const v = r.host.pageOf(@intCast(fi), r.pool.familyPage(f, pg));
            const rows: usize = if (k + 1 == n and pos % page != 0) (pos % page) / f.ratio * f.row_bytes else v.len;
            const seed = if (k < prefix_pages) prefix_seed else tail_seed;
            try want.resize(r.host.gpa, rows);
            for (want.items, 0..) |*b, i| b.* = @truncate(i *% 11 +% k *% 97 +% seed *% 29 +% fi);
            try testing.expectEqualSlices(u8, want.items, v[0..rows]);
        };
    }
};

fn tmpRoot(gpa: std.mem.Allocator, tmp: *std.testing.TmpDir, sub: []const u8) ![:0]u8 {
    try tmp.dir.createDirPath(testing.io, sub);
    return tmp.dir.realPathFileAlloc(testing.io, sub, gpa);
}

fn makeForkIds(gpa: std.mem.Allocator, shared_len: usize, extra_len: usize, branch: i32) ![]i32 {
    const out = try gpa.alloc(i32, shared_len + extra_len);
    for (0..shared_len) |i| out[i] = @intCast(1000 + i);
    for (0..extra_len) |i| out[shared_len + i] = branch * 100_000 + @as(i32, @intCast(i));
    return out;
}

fn saveRamEntry(gpa: std.mem.Allocator, r: *Rank, s: *Slot, parent_id: ?u32, from_page: u32, seed: u32, ids: []const i32) !u32 {
    if (parent_id) |pid| _ = try r.store.restoreRam(pid, s);
    try s.ensure(ids.len);
    r.fillRange(s, seed, from_page);
    const id = (try r.store.save(s, try HostBounded.make(gpa, seed, ids.len), ids, 1, 0)).?;
    _ = try s.releaseAll();
    return id;
}

fn checkRestoreDisk(gpa: std.mem.Allocator, r: *Rank, s: *Slot, ids: []const i32, blob_tag: u32, prefix_pages: u32, prefix_seed: u32, tail_seed: u32) !void {
    var probe = try gpa.alloc(i32, ids.len + 1);
    defer gpa.free(probe);
    @memcpy(probe[0..ids.len], ids);
    probe[ids.len] = 999_999;
    const hit = (try r.store.find(1, probe)).?;
    try testing.expect(!hit.ram);
    try testing.expectEqual(@as(u64, ids.len), hit.pos);
    const j = try r.store.beginRestore(hit.id, s);
    var got = (try r.store.settle(j)).?;
    defer got.deinit(gpa);
    try testing.expectEqual(@as(u8, @truncate(blob_tag *% 19 +% ids.len)), got.blobs[0].bytes[0]);
    try r.expectPages(s, prefix_pages, prefix_seed, tail_seed, ids.len);
    _ = try s.releaseAll();
}

test "RAM-resumed multi-turn lineage chains as a delta once the parent parks" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    for ([_]bool{ false, true }) |async_io| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const root = try tmpRoot(gpa, &tmp, "ram_lineage");
        defer gpa.free(root);
        const t1_ids = try makeForkIds(gpa, 8 * page + 12, 0, 0);
        defer gpa.free(t1_ids);
        const t2_ids = try makeForkIds(gpa, 8 * page + 12, 4 * page + 5, 1);
        defer gpa.free(t2_ids);

        {
            var r: Rank = undefined;
            try r.init(gpa, root, 1, 0, .{ .skip_covered = false, .delta = true, .async_io = async_io }, 64 << 20);
            defer r.deinit();
            const s = try r.pool.newSlot(32 * page);
            const id1 = try saveRamEntry(gpa, &r, s, null, 0, 1, t1_ids);
            // Turn 2 adopts Turn 1's 8 full pages from RAM while Turn 1 is not yet on disk.
            const id2 = try saveRamEntry(gpa, &r, s, id1, 8, 2, t2_ids);

            _ = try r.store.beginPark(id1);
            try r.store.settleAll();
            const first_bytes = r.disk.stats.bytes_written;
            _ = try r.store.beginPark(id2);
            try r.store.settleAll();
            const delta_bytes = r.disk.stats.bytes_written - first_bytes;

            try testing.expectEqual(@as(u64, 2), r.store.stats.parks);
            try testing.expectEqual(@as(u64, 1), r.store.stats.delta_parks);
            try testing.expectEqual(@as(u32, 8), r.disk.get(r.store.entry(id2).key).?.first_page);
            try testing.expect(delta_bytes < first_bytes);
            try checkRestoreDisk(gpa, &r, s, t2_ids, 2, 8, 1, 2);
        }
        var r2: Rank = undefined;
        try r2.init(gpa, root, 1, 0, .{ .delta = true }, 64 << 20);
        defer r2.deinit();
        try testing.expectEqual(@as(u32, 2), try r2.store.reconcile());
        const s2 = try r2.pool.newSlot(32 * page);
        try checkRestoreDisk(gpa, &r2, s2, t2_ids, 2, 8, 1, 2);
    }
}

test "in-flight parent park chains forked children and handles out-of-order settle" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(gpa, &tmp, "inflight_fork");
    defer gpa.free(root);
    const p_ids = try makeForkIds(gpa, 12 * page, 0, 0);
    defer gpa.free(p_ids);
    var c_ids: [3][]i32 = undefined;
    for (0..3) |i| c_ids[i] = try makeForkIds(gpa, 12 * page, 4 * page, @intCast(i + 1));
    defer for (c_ids) |x| gpa.free(x);

    {
        var r: Rank = undefined;
        try r.init(gpa, root, 1, 0, .{ .skip_covered = false, .delta = true, .async_io = true }, 64 << 20);
        defer r.deinit();
        const s = try r.pool.newSlot(32 * page);
        const pid = try saveRamEntry(gpa, &r, s, null, 0, 10, p_ids);
        var cids: [3]u32 = undefined;
        for (0..3) |i| cids[i] = try saveRamEntry(gpa, &r, s, pid, 12, @intCast(20 + i), c_ids[i]);

        // Queue parent and all 3 children before settling any of them.
        _ = (try r.store.beginPark(pid)).?;
        const jc0 = (try r.store.beginPark(cids[0])).?;
        const jc1 = (try r.store.beginPark(cids[1])).?;
        const jc2 = (try r.store.beginPark(cids[2])).?;
        try testing.expect(jc0.base_pending and jc1.base_pending and jc2.base_pending);

        // Settle child 1 first: settle() must settle the in-flight parent before registering child 1.
        _ = try r.store.settle(jc1);
        try r.store.settleAll();

        try testing.expectEqual(@as(u64, 4), r.store.stats.parks);
        try testing.expectEqual(@as(u64, 3), r.store.stats.delta_parks);
        const p_size = r.disk.get(r.store.entry(pid).key).?.size;
        try testing.expect(r.disk.stats.bytes_written < p_size * 3);
        for (cids) |cid| {
            const rec = r.disk.get(r.store.entry(cid).key).?;
            try testing.expectEqual(@as(u32, 12), rec.first_page);
            try testing.expectEqual(@as(u32, 2), rec.depth);
        }
        for (0..3) |i| try checkRestoreDisk(gpa, &r, s, c_ids[i], @intCast(20 + i), 12, 10, @intCast(20 + i));
    }
    var r2: Rank = undefined;
    try r2.init(gpa, root, 1, 0, .{ .delta = true }, 64 << 20);
    defer r2.deinit();
    try testing.expectEqual(@as(u32, 4), try r2.store.reconcile());
    const s2 = try r2.pool.newSlot(32 * page);
    for (0..3) |i| try checkRestoreDisk(gpa, &r2, s2, c_ids[i], @intCast(20 + i), 12, 10, @intCast(20 + i));
}

test "forked children share a sibling base after skip_covered drops the parent and respect the pinning guard" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    for ([_]bool{ false, true }) |async_io| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const root = try tmpRoot(gpa, &tmp, "sibling_rep");
        defer gpa.free(root);
        const p_ids = try makeForkIds(gpa, 12 * page, 0, 0);
        defer gpa.free(p_ids);
        var c_ids: [4][]i32 = undefined;
        for (0..4) |i| c_ids[i] = try makeForkIds(gpa, 12 * page, 4 * page, @intCast(i + 1));
        defer for (c_ids) |x| gpa.free(x);

        {
            var r: Rank = undefined;
            try r.init(gpa, root, 1, 0, .{ .skip_covered = true, .delta = true, .async_io = async_io }, 64 << 20);
            defer r.deinit();
            const s = try r.pool.newSlot(32 * page);
            const pid = try saveRamEntry(gpa, &r, s, null, 0, 30, p_ids);
            var cids: [4]u32 = undefined;
            for (0..4) |i| cids[i] = try saveRamEntry(gpa, &r, s, pid, 12, @intCast(40 + i), c_ids[i]);

            // Parent is evicted first and dropped by skip_covered before any child parks.
            _ = try r.store.evict(pid);
            try testing.expectEqual(@as(u64, 1), r.store.stats.covered_drops);
            for (cids) |cid| _ = try r.store.evict(cid);
            try r.store.settleAll();

            try testing.expectEqual(@as(u64, 4), r.store.stats.parks);
            try testing.expectEqual(@as(u64, 3), r.store.stats.delta_parks);
            try testing.expectEqual(@as(u32, 0), r.disk.get(r.store.entry(cids[0]).key).?.first_page);
            for (cids[1..]) |cid| {
                const rec = r.disk.get(r.store.entry(cid).key).?;
                try testing.expectEqual(@as(u32, 12), rec.first_page);
                try testing.expectEqual(@as(u32, 2), rec.depth);
            }
            for (0..4) |i| try checkRestoreDisk(gpa, &r, s, c_ids[i], @intCast(40 + i), 12, 30, @intCast(40 + i));
        }
        var r2: Rank = undefined;
        try r2.init(gpa, root, 1, 0, .{ .delta = true }, 64 << 20);
        defer r2.deinit();
        try testing.expectEqual(@as(u32, 4), try r2.store.reconcile());
        const s2 = try r2.pool.newSlot(32 * page);
        for (0..4) |i| try checkRestoreDisk(gpa, &r2, s2, c_ids[i], @intCast(40 + i), 12, 30, @intCast(40 + i));
    }

    // Eviction-pinning guard: tiny 2-page shared prefix under a 10-page sibling must not pin the 10-page sibling.
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(gpa, &tmp, "pin_guard");
    defer gpa.free(root);
    var r: Rank = undefined;
    try r.init(gpa, root, 1, 0, .{ .skip_covered = true, .delta = true, .async_io = false }, 64 << 20);
    defer r.deinit();
    const s = try r.pool.newSlot(32 * page);
    const small_p = try makeForkIds(gpa, 2 * page, 0, 0);
    defer gpa.free(small_p);
    const long_c1 = try makeForkIds(gpa, 2 * page, 8 * page, 1);
    defer gpa.free(long_c1);
    const short_c2 = try makeForkIds(gpa, 2 * page, 1 * page, 2);
    defer gpa.free(short_c2);
    const pid = try saveRamEntry(gpa, &r, s, null, 0, 50, small_p);
    const cid1 = try saveRamEntry(gpa, &r, s, pid, 2, 51, long_c1);
    const cid2 = try saveRamEntry(gpa, &r, s, pid, 2, 52, short_c2);
    _ = try r.store.evict(pid);
    _ = try r.store.evict(cid1);
    _ = try r.store.evict(cid2);
    try testing.expectEqual(@as(u64, 2), r.store.stats.parks);
    try testing.expectEqual(@as(u64, 0), r.store.stats.delta_parks);
}

test "tight NVMe budget pins a freshly registered base before trimDisk runs for pending children" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(gpa, &tmp, "tight_budget");
    defer gpa.free(root);

    var r: Rank = undefined;
    try r.init(gpa, root, 1, 0, .{ .skip_covered = false, .delta = true, .async_io = true }, 1);
    defer r.deinit();
    const s = try r.pool.newSlot(32 * page);
    const p_ids = try makeForkIds(gpa, 8 * page, 0, 0);
    defer gpa.free(p_ids);
    const c_ids = try makeForkIds(gpa, 8 * page, 4 * page, 1);
    defer gpa.free(c_ids);

    const pid = try saveRamEntry(gpa, &r, s, null, 0, 60, p_ids);
    const cid = try saveRamEntry(gpa, &r, s, pid, 8, 61, c_ids);
    const jp = (try r.store.beginPark(pid)).?;
    const jc = (try r.store.beginPark(cid)).?;
    try testing.expect(jc.base_pending);

    // Even with budget = 1 byte, settling P must pin P for pending child C before trimDisk runs.
    _ = try r.store.settle(jp);
    try testing.expectEqual(@as(u32, 1), r.disk.get(r.store.entry(pid).key).?.refs);
    try testing.expect(!jc.base_pending);

    r.disk.opts.budget = 64 << 20;
    _ = try r.store.settle(jc);
    try testing.expectEqual(@as(u32, 1), r.disk.get(r.store.entry(pid).key).?.refs);
    try testing.expectEqual(@as(u64, 2), r.store.stats.parks);
    try testing.expectEqual(@as(u64, 1), r.store.stats.delta_parks);
    try checkRestoreDisk(gpa, &r, s, c_ids, 61, 8, 60, 61);
    try r.disk.remove(r.store.entry(cid).key);
    try testing.expectEqual(@as(u32, 0), r.disk.get(r.store.entry(pid).key).?.refs);
}

test "cascaded in-flight parent park failure drops child deltas with zero orphan files" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(gpa, &tmp, "fail_cascade");
    defer gpa.free(root);

    var r: Rank = undefined;
    try r.init(gpa, root, 1, 0, .{ .skip_covered = false, .delta = true, .async_io = true }, 64 << 20);
    defer r.deinit();
    const s = try r.pool.newSlot(32 * page);

    const p_ids = try makeForkIds(gpa, 6 * page, 0, 0);
    defer gpa.free(p_ids);
    const c_ids = try makeForkIds(gpa, 6 * page, 4 * page, 1);
    defer gpa.free(c_ids);
    const g_ids = try makeForkIds(gpa, 10 * page, 4 * page, 2);
    defer gpa.free(g_ids);
    @memcpy(g_ids[0..c_ids.len], c_ids);

    const pid = try saveRamEntry(gpa, &r, s, null, 0, 70, p_ids);
    const cid = try saveRamEntry(gpa, &r, s, pid, 6, 71, c_ids);
    const gid = try saveRamEntry(gpa, &r, s, cid, 10, 72, g_ids);

    // Place a directory at P's target .tfs path so renameat fails with EISDIR even under UID 0.
    const p_key = r.store.entry(pid).key;
    var nb: [48]u8 = undefined;
    const nlen = (std.fmt.bufPrint(nb[0..47], "{x}.tfs", .{&p_key}) catch unreachable).len;
    nb[nlen] = 0;
    const p_name: [:0]const u8 = nb[0..nlen :0];
    try testing.expectEqual(std.os.linux.E.SUCCESS, std.os.linux.errno(std.os.linux.mkdirat(r.disk.dir.handle, p_name, 0o700)));
    var blocked = true;
    defer if (blocked) {
        _ = std.os.linux.unlinkat(r.disk.dir.handle, p_name, std.os.linux.AT.REMOVEDIR);
    };

    _ = (try r.store.beginPark(pid)).?;
    _ = (try r.store.beginPark(cid)).?;
    _ = (try r.store.beginPark(gid)).?;
    try r.store.settleAll();

    try testing.expectEqual(@as(u64, 0), r.store.stats.parks);
    try testing.expectEqual(@as(u64, 3), r.store.refused_parks);
    try testing.expectEqual(@as(usize, 0), r.disk.by_key.count());

    try testing.expectEqual(std.os.linux.E.SUCCESS, std.os.linux.errno(std.os.linux.unlinkat(r.disk.dir.handle, p_name, std.os.linux.AT.REMOVEDIR)));
    blocked = false;
    var files: usize = 0;
    var it = r.disk.dir.iterate();
    while (try it.next(testing.io)) |_| files += 1;
    try testing.expectEqual(@as(usize, 0), files);

    const retry = try saveRamEntry(gpa, &r, s, null, 0, 70, p_ids);
    _ = (try r.store.beginPark(retry)).?;
    try r.store.settleAll();
    try testing.expectEqual(@as(u64, 1), r.store.stats.parks);
}

test "failed-base child does not underflow refs when a same-key base registers later" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    for ([_]bool{ true, false }) |settle_child| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const root = try tmpRoot(gpa, &tmp, "failed_base_refs");
        defer gpa.free(root);
        var r: Rank = undefined;
        try r.init(gpa, root, 1, 0, .{ .skip_covered = false, .delta = true, .async_io = true }, 64 << 20);
        defer r.deinit();
        const s = try r.pool.newSlot(32 * page);
        const p_ids = try makeForkIds(gpa, 6 * page, 0, 0);
        defer gpa.free(p_ids);
        const c_ids = try makeForkIds(gpa, 6 * page, 4 * page, 1);
        defer gpa.free(c_ids);

        const pid = try saveRamEntry(gpa, &r, s, null, 0, 75, p_ids);
        const cid = try saveRamEntry(gpa, &r, s, pid, 6, 76, c_ids);
        const p_key = r.store.entry(pid).key;
        var nb: [48]u8 = undefined;
        const nlen = (std.fmt.bufPrint(nb[0..47], "{x}.tfs", .{&p_key}) catch unreachable).len;
        nb[nlen] = 0;
        const p_name: [:0]const u8 = nb[0..nlen :0];
        try testing.expectEqual(std.os.linux.E.SUCCESS, std.os.linux.errno(std.os.linux.mkdirat(r.disk.dir.handle, p_name, 0o700)));

        const jp = (try r.store.beginPark(pid)).?;
        const jc = (try r.store.beginPark(cid)).?;
        try testing.expect(jc.base_pending and !jc.holds_base);
        _ = try r.store.settle(jp);
        try testing.expect(!jc.holds_base and jc.base_failed.load(.acquire));

        try testing.expectEqual(std.os.linux.E.SUCCESS, std.os.linux.errno(std.os.linux.unlinkat(r.disk.dir.handle, p_name, std.os.linux.AT.REMOVEDIR)));
        const retry = try saveRamEntry(gpa, &r, s, null, 0, 75, p_ids);
        _ = try r.store.settle((try r.store.beginPark(retry)).?);
        try testing.expectEqual(@as(u32, 0), r.disk.get(p_key).?.refs);

        if (settle_child) {
            _ = try r.store.settle(jc);
            try testing.expectEqual(@as(u32, 0), r.disk.get(p_key).?.refs);
            try testing.expectEqual(@as(u64, 2), r.store.refused_parks);
            try checkRestoreDisk(gpa, &r, s, p_ids, 75, 6, 75, 75);
        }
    }
}

test "custom runner loop refuses base_failed parks without invoking handler and cascades failure" {
    const jobs = @import("jobs.zig");
    const Ctx = struct {
        calls: std.atomic.Value(usize) = .init(0),
        fn run(ptr: *anyopaque, _: *jobs.Job) ?anyerror {
            const c: *@This() = @ptrCast(@alignCast(ptr));
            _ = c.calls.fetchAdd(1, .acq_rel);
            return error.WriteFailed;
        }
    };
    var ctx: Ctx = .{};
    var runner = jobs.Runner.init(testing.allocator, testing.io, undefined);
    defer runner.deinit();
    try runner.startCustom(.{ .ctx = &ctx, .run = Ctx.run });
    const kp: [16]u8 = @splat(0xa1);
    const kc: [16]u8 = @splat(0xa2);
    const kg: [16]u8 = @splat(0xa3);
    var jp: jobs.Job = .{ .kind = .park, .entry = 0, .src = .{ .key = kp, .tag = 1, .page = page, .pos = page, .npages = 1, .ids = &.{}, .store = undefined, .families = &.{}, .pages = &.{} } };
    var jc: jobs.Job = .{ .kind = .park, .entry = 1, .base_pending = true, .src = .{ .key = kc, .base = kp, .tag = 1, .page = page, .pos = page, .npages = 1, .ids = &.{}, .store = undefined, .families = &.{}, .pages = &.{} } };
    var jg: jobs.Job = .{ .kind = .park, .entry = 2, .base_pending = true, .src = .{ .key = kg, .base = kc, .tag = 1, .page = page, .pos = page, .npages = 1, .ids = &.{}, .store = undefined, .families = &.{}, .pages = &.{} } };
    try runner.submitAfter(&jp, null);
    try runner.submitAfter(&jc, &jp);
    try runner.submitAfter(&jg, &jc);
    runner.wait(&jp);
    runner.wait(&jc);
    runner.wait(&jg);
    try testing.expectEqual(@as(?anyerror, error.WriteFailed), jp.err);
    try testing.expectEqual(@as(?anyerror, error.NoBase), jc.err);
    try testing.expectEqual(@as(?anyerror, error.NoBase), jg.err);
    try testing.expect(jc.base_failed.load(.acquire) and jg.base_failed.load(.acquire));
    try testing.expectEqual(@as(usize, 1), ctx.calls.load(.acquire));
}

test "skipped-parent fallback preserves disk origin and cross-generation guard enforces bit-exactness" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(gpa, &tmp, "skip_and_gen");
    defer gpa.free(root);

    var r: Rank = undefined;
    try r.init(gpa, root, 1, 0, .{ .skip_covered = false, .delta = true, .async_io = false }, 64 << 20);
    defer r.deinit();
    const s = try r.pool.newSlot(32 * page);

    // 1) Skipped-parent fallback: G on disk -> P in RAM (dropped) -> C in RAM still deltas off G.
    const g_ids = try makeForkIds(gpa, 6 * page, 0, 0);
    defer gpa.free(g_ids);
    const p_ids = try makeForkIds(gpa, 6 * page, 4 * page, 1);
    defer gpa.free(p_ids);
    const c_ids = try makeForkIds(gpa, 10 * page, 4 * page, 2);
    defer gpa.free(c_ids);
    @memcpy(c_ids[0..p_ids.len], p_ids);

    const gid = try saveRamEntry(gpa, &r, s, null, 0, 80, g_ids);
    _ = try r.store.evict(gid);

    const jr = try r.store.beginRestore(gid, s);
    var rb = (try r.store.settle(jr)).?;
    rb.deinit(gpa);
    try s.ensure(p_ids.len);
    r.fillRange(s, 81, 6);
    const pid = (try r.store.save(s, try HostBounded.make(gpa, 81, p_ids.len), p_ids, 1, 0)).?;
    _ = try s.releaseAll();

    const cid = try saveRamEntry(gpa, &r, s, pid, 10, 82, c_ids);
    try r.store.drop(pid);
    _ = try r.store.evict(cid);
    try testing.expectEqual(@as(u64, 1), r.store.stats.delta_parks);
    try testing.expectEqual(@as(u32, 6), r.disk.get(r.store.entry(cid).key).?.first_page);

    // 2) Cross-generation guard: fresh prefill (seed 99) must not let its child chain off G's older seed-80 file.
    const c2_ids = try makeForkIds(gpa, 6 * page, 4 * page, 9);
    defer gpa.free(c2_ids);
    const g_re = try saveRamEntry(gpa, &r, s, null, 0, 99, g_ids);
    const c2_id = try saveRamEntry(gpa, &r, s, g_re, 6, 100, c2_ids);
    _ = try r.store.evict(c2_id);
    try checkRestoreDisk(gpa, &r, s, c2_ids, 100, 6, 99, 100);
}

test "split ranks make identical delta-lineage decisions and pass reconcileSplit" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmpRoot(gpa, &tmp, "split_lineage");
    defer gpa.free(root);

    const p_ids = try makeForkIds(gpa, 10 * page, 0, 0);
    defer gpa.free(p_ids);
    var c_ids: [3][]i32 = undefined;
    for (0..3) |i| c_ids[i] = try makeForkIds(gpa, 10 * page, 4 * page, @intCast(i + 1));
    defer for (c_ids) |x| gpa.free(x);

    var stats: [2][2]u64 = undefined;
    var charges: [2]u64 = undefined;
    for (0..2) |rank| {
        var r: Rank = undefined;
        try r.init(gpa, root, 2, @intCast(rank), .{ .skip_covered = true, .delta = true, .async_io = true }, 64 << 20);
        defer r.deinit();
        const s = try r.pool.newSlot(32 * page);
        const pid = try saveRamEntry(gpa, &r, s, null, 0, 110, p_ids);
        var cids: [3]u32 = undefined;
        for (0..3) |i| cids[i] = try saveRamEntry(gpa, &r, s, pid, 10, @intCast(120 + i), c_ids[i]);
        _ = try r.store.evict(pid);
        for (cids) |cid| _ = try r.store.evict(cid);
        try r.store.settleAll();
        stats[rank] = .{ r.store.stats.parks, r.store.stats.delta_parks };
        charges[rank] = r.disk.used;
        for (0..3) |i| try checkRestoreDisk(gpa, &r, s, c_ids[i], @intCast(120 + i), 10, 110, @intCast(120 + i));
    }
    try testing.expectEqual(stats[0], stats[1]);
    try testing.expectEqual(charges[0], charges[1]);
    try testing.expectEqual(@as(u64, 3), stats[0][0]);
    try testing.expectEqual(@as(u64, 2), stats[0][1]);

    var r0: Rank = undefined;
    try r0.init(gpa, root, 2, 0, .{ .delta = true }, 64 << 20);
    defer r0.deinit();
    var r1: Rank = undefined;
    try r1.init(gpa, root, 2, 1, .{ .delta = true }, 64 << 20);
    defer r1.deinit();

    var hub: split.TestHub = .{ .world = 2 };
    var hs = [2]split.TestHub.Slot{ .{ .hub = &hub, .rank = 0 }, .{ .hub = &hub, .rank = 1 } };
    var counts: [2]u32 = .{ 0, 0 };
    var errs: [2]?anyerror = .{ null, null };
    const Work = struct {
        fn run(st: *Store, sl: *split.TestHub.Slot, out: *u32, err: *?anyerror) void {
            out.* = st.reconcileSplit(split.TestHub.peer(sl)) catch |e| {
                err.* = e;
                return;
            };
        }
    };
    const t0 = try std.Thread.spawn(.{}, Work.run, .{ &r0.store, &hs[0], &counts[0], &errs[0] });
    const t1 = try std.Thread.spawn(.{}, Work.run, .{ &r1.store, &hs[1], &counts[1], &errs[1] });
    t0.join();
    t1.join();
    try testing.expectEqual(@as(?anyerror, null), errs[0]);
    try testing.expectEqual(@as(?anyerror, null), errs[1]);
    try testing.expectEqual(@as(u32, 3), counts[0]);
    try testing.expectEqual(@as(u32, 3), counts[1]);
    const s0 = try r0.pool.newSlot(32 * page);
    const s1 = try r1.pool.newSlot(32 * page);
    for (0..3) |i| {
        try checkRestoreDisk(gpa, &r0, s0, c_ids[i], @intCast(120 + i), 10, 110, @intCast(120 + i));
        try checkRestoreDisk(gpa, &r1, s1, c_ids[i], @intCast(120 + i), 10, 110, @intCast(120 + i));
    }
}
