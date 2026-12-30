//! I/O scheduling tests for sessions NVMe tier: read/write separation, read priority, concurrent restores, and pinning.

const std = @import("std");
const testing = std.testing;
const Io = std.Io;
const pool_mod = @import("pool.zig");
const Pool = pool_mod.Pool;
const Slot = pool_mod.Slot;
const Family = pool_mod.Family;
const pagestore = @import("pagestore.zig");
const HostPool = pagestore.HostPool;
const PageStore = pagestore.PageStore;
const lanes_mod = @import("lanes.zig");
const disk_mod = @import("disk.zig");
const store_mod = @import("store.zig");
const Store = store_mod.Store;
const Bounded = store_mod.Bounded;

const page: u32 = 64;
const fams = [_]Family{
    .{ .name = "comp.2", .ratio = 2, .row_bytes = 584 },
    .{ .name = "index_k.2", .ratio = 2, .row_bytes = 132 },
};

const TestBounded = struct {
    gpa: std.mem.Allocator,
    bytes: []u8,

    fn make(gpa: std.mem.Allocator, chat: u32, pos: u64) !Bounded {
        const h = try gpa.create(TestBounded);
        h.* = .{ .gpa = gpa, .bytes = try gpa.alloc(u8, 2048) };
        for (h.bytes, 0..) |*b, i| b.* = @truncate(i +% chat *% 29 +% pos);
        return .{ .ptr = h, .vtable = &vt, .logical_bytes = 2048 };
    }
    const vt: Bounded.VTable = .{ .nbytes = nbytes, .blobs = blobs, .release = release };
    fn nbytes(p: *anyopaque) u64 {
        const h: *TestBounded = @ptrCast(@alignCast(p));
        return h.bytes.len;
    }
    fn blobs(p: *anyopaque, gpa: std.mem.Allocator) anyerror![]disk_mod.Blob {
        const h: *TestBounded = @ptrCast(@alignCast(p));
        const out = try gpa.alloc(disk_mod.Blob, 1);
        out[0] = .{ .name = try gpa.dupe(u8, "state"), .bytes = try gpa.dupe(u8, h.bytes) };
        return out;
    }
    fn release(p: *anyopaque) void {
        const h: *TestBounded = @ptrCast(@alignCast(p));
        h.gpa.free(h.bytes);
        h.gpa.destroy(h);
    }
};

/// Wraps HostPool to detect concurrent PageStore access and optionally gate park waitFence calls.
const GuardedPool = struct {
    inner: *HostPool,
    io: Io,
    in_use: std.atomic.Value(u32) = .init(0),
    overlap_detected: std.atomic.Value(bool) = .init(false),
    block_fence: std.atomic.Value(bool) = .init(false),
    fence_entered: Io.Event = .unset,
    fence_release: Io.Event = .unset,
    write_calls: std.atomic.Value(u32) = .init(0),

    fn store(g: *GuardedPool) PageStore {
        return .{ .ptr = g, .vtable = &vt };
    }
    const vt: PageStore.VTable = .{ .read = read, .write = write, .copyPage = copyPage, .fence = fence, .waitFence = waitFence, .publish = publish };

    fn enter(g: *GuardedPool) !void {
        if (g.in_use.fetchAdd(1, .acq_rel) != 0) {
            g.overlap_detected.store(true, .release);
            return error.ConcurrentPageStore;
        }
    }
    fn leave(g: *GuardedPool) void {
        _ = g.in_use.fetchSub(1, .acq_rel);
    }
    fn read(ptr: *anyopaque, fam: u32, pages: []const u32, dst: []u8) anyerror!void {
        const g: *GuardedPool = @ptrCast(@alignCast(ptr));
        try g.enter();
        defer g.leave();
        return g.inner.store().read(fam, pages, dst);
    }
    fn write(ptr: *anyopaque, fam: u32, pages: []const u32, src: []const u8) anyerror!void {
        const g: *GuardedPool = @ptrCast(@alignCast(ptr));
        try g.enter();
        defer g.leave();
        _ = g.write_calls.fetchAdd(1, .monotonic);
        return g.inner.store().write(fam, pages, src);
    }
    fn copyPage(ptr: *anyopaque, fam: u32, src: u32, dst: u32) anyerror!void {
        const g: *GuardedPool = @ptrCast(@alignCast(ptr));
        return g.inner.store().copyPage(fam, src, dst);
    }
    fn fence(_: *anyopaque) anyerror!u64 {
        return 1;
    }
    fn waitFence(ptr: *anyopaque, _: u64) anyerror!void {
        const g: *GuardedPool = @ptrCast(@alignCast(ptr));
        if (g.block_fence.load(.acquire)) {
            g.fence_entered.set(g.io);
            g.fence_release.waitUncancelable(g.io);
        }
    }
    fn publish(ptr: *anyopaque) anyerror!void {
        const g: *GuardedPool = @ptrCast(@alignCast(ptr));
        try g.enter();
        defer g.leave();
        return g.inner.store().publish();
    }
};

fn fillSlot(host: *HostPool, pool: *const Pool, slot: *const Slot, chat: u32) void {
    for (slot.mapped(), 0..) |pg, k| for (fams, 0..) |f, fi| {
        const v = host.pageOf(@intCast(fi), pool.familyPage(f, pg));
        for (v, 0..) |*b, i| b.* = @truncate(i *% 17 +% k *% 97 +% chat *% 13 +% fi);
    };
}

fn checkSlot(gpa: std.mem.Allocator, host: *HostPool, pool: *const Pool, slot: *const Slot, chat: u32, pos: u64) !void {
    const n = pool_mod.pagesFor(pos, page);
    var want: std.ArrayList(u8) = .empty;
    defer want.deinit(gpa);
    for (slot.mapped()[0..n], 0..) |pg, k| for (fams, 0..) |f, fi| {
        const v = host.pageOf(@intCast(fi), pool.familyPage(f, pg));
        const rows: usize = if (k + 1 == n and pos % page != 0) (pos % page) / f.ratio * f.row_bytes else v.len;
        try want.resize(gpa, rows);
        for (want.items, 0..) |*b, i| b.* = @truncate(i *% 17 +% k *% 97 +% chat *% 13 +% fi);
        try testing.expectEqualSlices(u8, want.items, v[0..rows]);
    };
}

fn makeIds(gpa: std.mem.Allocator, chat: u32, n: usize) ![]i32 {
    const out = try gpa.alloc(i32, n);
    for (out, 0..) |*t, i| t.* = @intCast(chat * 100_000 + i + 1);
    return out;
}

test "sessions io: staging write cap always preserves read_reserve buffers" {
    const gpa = testing.allocator;
    const io = testing.io;
    var st = try lanes_mod.Staging.init(gpa, io, 6, lanes_mod.block);
    defer st.deinit();
    try testing.expectEqual(@as(u32, 3), st.read_reserve);
    var held_w: [3]u32 = undefined;
    for (&held_w) |*i| i.* = try st.getWrite();
    try testing.expectEqual(@as(u32, 3), st.write_in_use);
    // All 3 reserved read buffers remain immediately obtainable via tryGet without waiting for writes.
    var held_r: [3]u32 = undefined;
    for (&held_r) |*i| i.* = (try st.tryGet()).?;
    try testing.expectEqual(@as(?u32, null), try st.tryGet());
    for (held_r) |i| st.put(i);
    for (held_w) |i| st.put(i);
    try testing.expectEqual(@as(u32, 0), st.write_in_use);
}

test "sessions io: restore bypasses a blocked background park write and restores bit for bit" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);

    var pool = try Pool.init(gpa, .{ .families = &fams, .page = page }, 128 * page, 1, 0);
    defer pool.deinit();
    var host = try HostPool.init(gpa, &pool);
    defer host.deinit();
    var guarded: GuardedPool = .{ .inner = &host, .io = io };

    const disk = try disk_mod.Disk.open(gpa, io, .{ .root = root, .compat = @splat(11), .chunk = 64 << 10, .staging = 8, .lanes = 4, .min_tokens = 1 });
    defer disk.close();
    var st = try Store.init(gpa, io, &pool, guarded.store(), disk, .{ .async_io = true, .ram_bytes = 64 << 20 });
    defer st.deinit();
    try testing.expectEqual(@as(usize, 4), st.runner.?.read_workers);

    // Park chat 1 onto NVMe first.
    const pos: u64 = 6 * page;
    const ids1 = try makeIds(gpa, 1, pos);
    defer gpa.free(ids1);
    const s1 = try pool.newSlot(16 * page);
    try s1.ensure(pos);
    fillSlot(&host, &pool, s1, 1);
    const id1 = (try st.save(s1, try TestBounded.make(gpa, 1, pos), ids1, 1, 0)).?;
    _ = try s1.releaseAll();
    const p1 = (try st.beginPark(id1)).?;
    _ = try st.settle(p1);

    // Save chat 2 in RAM, then block its background park write inside waitFence.
    const ids2 = try makeIds(gpa, 2, pos);
    defer gpa.free(ids2);
    const s2 = try pool.newSlot(16 * page);
    try s2.ensure(pos);
    fillSlot(&host, &pool, s2, 2);
    const id2 = (try st.save(s2, try TestBounded.make(gpa, 2, pos), ids2, 1, 0)).?;
    _ = try s2.releaseAll();

    guarded.block_fence.store(true, .release);
    defer guarded.fence_release.set(io);
    const p2 = (try st.beginPark(id2)).?;
    const timeout: Io.Timeout = .{ .duration = .{ .raw = .fromSeconds(5), .clock = .awake } };
    try guarded.fence_entered.waitTimeout(io, timeout);

    // While p2 is stalled on the write lane, a restore of chat 1 must complete immediately on the read pool.
    const rslot = try pool.newSlot(16 * page);
    const rj = try st.beginRestore(id1, rslot);
    var restored = (try st.settle(rj)).?;
    defer restored.deinit(gpa);
    try testing.expect(!p2.done()); // write is still blocked; restore did not wait behind it
    try checkSlot(gpa, &host, &pool, rslot, 1, pos);
    _ = try rslot.releaseAll();

    // Release the blocked write and confirm clean completion + zero PageStore concurrency violations.
    guarded.fence_release.set(io);
    _ = try st.settle(p2);
    try testing.expect(!guarded.overlap_detected.load(.acquire));
}

test "sessions io: 4 concurrent restores and concurrent parks complete deadlock-free and bit-identical" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = testing.io;
    // Test both default-like staging=16 (4 read workers) and tight staging=4 (2 read workers, minimal buffers).
    for ([_]u32{ 16, 4 }) |stg| {
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
        defer gpa.free(root);

        var pool = try Pool.init(gpa, .{ .families = &fams, .page = page }, 256 * page, 1, 0);
        defer pool.deinit();
        var host = try HostPool.init(gpa, &pool);
        defer host.deinit();
        var guarded: GuardedPool = .{ .inner = &host, .io = io };

        const disk = try disk_mod.Disk.open(gpa, io, .{ .root = root, .compat = @splat(13), .chunk = 64 << 10, .staging = stg, .lanes = 4, .min_tokens = 1 });
        defer disk.close();
        var st = try Store.init(gpa, io, &pool, guarded.store(), disk, .{ .async_io = true, .ram_bytes = 64 << 20 });
        defer st.deinit();

        const pos: u64 = 8 * page + 17;
        var parked_ids: [4]u32 = undefined;
        const prep = try pool.newSlot(16 * page);
        for (0..4) |k| {
            const ids = try makeIds(gpa, @intCast(k + 1), pos);
            defer gpa.free(ids);
            try prep.ensure(pos);
            fillSlot(&host, &pool, prep, @intCast(k + 1));
            parked_ids[k] = (try st.save(prep, try TestBounded.make(gpa, @intCast(k + 1), pos), ids, 1, 0)).?;
            _ = try prep.releaseAll();
            _ = try st.beginPark(parked_ids[k]);
        }
        try st.settleAll();

        // Prepare 2 new RAM chats to park concurrently with 4 simultaneous cold restores.
        var bg_ids: [2]u32 = undefined;
        for (0..2) |k| {
            const ids = try makeIds(gpa, @intCast(10 + k), pos);
            defer gpa.free(ids);
            try prep.ensure(pos);
            fillSlot(&host, &pool, prep, @intCast(10 + k));
            bg_ids[k] = (try st.save(prep, try TestBounded.make(gpa, @intCast(10 + k), pos), ids, 1, 0)).?;
            _ = try prep.releaseAll();
        }

        var rslots: [4]*Slot = undefined;
        var pjobs: [2]*@import("jobs.zig").Job = undefined;
        for (0..2) |k| pjobs[k] = (try st.beginPark(bg_ids[k])).?;
        var restores: [4]*@import("jobs.zig").Job = undefined;
        for (0..4) |k| {
            rslots[k] = try pool.newSlot(16 * page);
            restores[k] = try st.beginRestore(parked_ids[k], rslots[k]);
        }

        // Settle all 4 restores and verify bit-exact pages and bounded blobs.
        for (0..4) |k| {
            var got = (try st.settle(restores[k])).?;
            defer got.deinit(gpa);
            try checkSlot(gpa, &host, &pool, rslots[k], @intCast(k + 1), pos);
            for (got.blobs[0].bytes, 0..) |b, i| {
                const want: u8 = @truncate(i +% (@as(u32, @intCast(k + 1))) *% 29 +% pos);
                try testing.expectEqual(want, b);
            }
            _ = try rslots[k].releaseAll();
        }
        for (pjobs) |pj| _ = try st.settle(pj);
        try testing.expect(!guarded.overlap_detected.load(.acquire));
    }
}

test "sessions io: in-flight restore pins its extents against concurrent park trimDisk" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", gpa);
    defer gpa.free(root);

    var pool = try Pool.init(gpa, .{ .families = &fams, .page = page }, 128 * page, 1, 0);
    defer pool.deinit();
    var host = try HostPool.init(gpa, &pool);
    defer host.deinit();

    const disk = try disk_mod.Disk.open(gpa, io, .{ .root = root, .compat = @splat(19), .chunk = 64 << 10, .staging = 8, .lanes = 2, .min_tokens = 1 });
    defer disk.close();
    var st = try Store.init(gpa, io, &pool, host.store(), disk, .{ .async_io = true, .ram_bytes = 64 << 20 });
    defer st.deinit();

    const pos: u64 = 4 * page;
    const s = try pool.newSlot(16 * page);
    var ids_arr: [3]u32 = undefined;
    for (0..3) |k| {
        const ids = try makeIds(gpa, @intCast(k + 1), pos);
        defer gpa.free(ids);
        try s.ensure(pos);
        fillSlot(&host, &pool, s, @intCast(k + 1));
        ids_arr[k] = (try st.save(s, try TestBounded.make(gpa, @intCast(k + 1), pos), ids, 1, 0)).?;
        _ = try s.releaseAll();
    }
    // Park chats 1 and 2 (chat 1 is oldest on disk), then cap budget right at current used bytes.
    _ = try st.settle((try st.beginPark(ids_arr[0])).?);
    _ = try st.settle((try st.beginPark(ids_arr[1])).?);
    disk.opts.budget = disk.used;

    // Begin restoring oldest chat 1 while settling park of chat 3 (which triggers trimDisk).
    const rslot = try pool.newSlot(16 * page);
    const rj = try st.beginRestore(ids_arr[0], rslot);
    const pj = (try st.beginPark(ids_arr[2])).?;
    _ = try st.settle(pj);

    // Chat 1's extent was pinned during the in-flight restore, so trimDisk evicted chat 2 instead.
    try testing.expect(disk.get(st.entry(ids_arr[0]).key) != null);
    var got = (try st.settle(rj)).?;
    defer got.deinit(gpa);
    try checkSlot(gpa, &host, &pool, rslot, 1, pos);
    _ = try rslot.releaseAll();
}
