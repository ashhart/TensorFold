//! Physical KV pages with exact reference and snapshot-pin counts, zeroed through a hook before reuse.

const std = @import("std");

/// One fixed-size physical KV page in the backing store.
pub const PageId = enum(u32) { _ };

pub const Error = error{ PoolExhausted, RefcountOverflow };

/// Backing-store hooks: the pool decides when, the store moves the bytes.
pub const PageOps = struct {
    ctx: *anyopaque,
    /// Writes zeros over every byte of `page`; called on reclaim, before the page can be handed out again.
    zero_page: *const fn (ctx: *anyopaque, page: PageId) void,
    /// Copies `src` into `dst` byte for byte; called by copy-on-write before the writer touches `dst`.
    copy_page: *const fn (ctx: *anyopaque, src: PageId, dst: PageId) void,
};

pub const Meta = struct {
    refcount: u32 = 0,
    pinned_snapshots: u32 = 0,
    live: bool = false,
};

pub const Stats = struct {
    acquired: u64 = 0,
    reclaimed: u64 = 0,
    copied: u64 = 0,
};

/// Not thread-safe: one scheduler thread serializes every call.
pub const PagePool = struct {
    meta: []Meta,
    free_stack: []PageId,
    free_len: u32,
    ops: PageOps,
    stats: Stats = .{},

    /// Backing memory must start zeroed; from then on, `zero_page` keeps every free page zeroed.
    pub fn init(gpa: std.mem.Allocator, pages: u32, ops: PageOps) std.mem.Allocator.Error!PagePool {
        const meta = try gpa.alloc(Meta, pages);
        errdefer gpa.free(meta);
        const free_stack = try gpa.alloc(PageId, pages);
        @memset(meta, .{});
        for (free_stack, 0..) |*slot, i| slot.* = @fromBackingInt(@intCast(pages - 1 - @as(u32, @intCast(i))));
        return .{ .meta = meta, .free_stack = free_stack, .free_len = pages, .ops = ops };
    }

    pub fn deinit(pool: *PagePool, gpa: std.mem.Allocator) void {
        gpa.free(pool.meta);
        gpa.free(pool.free_stack);
        pool.* = undefined;
    }

    pub fn capacity(pool: *const PagePool) u32 {
        return @intCast(pool.meta.len);
    }

    pub fn freePages(pool: *const PagePool) u32 {
        return pool.free_len;
    }

    pub fn usedPages(pool: *const PagePool) u32 {
        return pool.capacity() - pool.free_len;
    }

    pub fn info(pool: *const PagePool, page: PageId) Meta {
        return pool.meta[@backingInt(page)];
    }

    pub fn refcount(pool: *const PagePool, page: PageId) u32 {
        return pool.liveMeta(page).refcount;
    }

    pub fn pinnedSnapshots(pool: *const PagePool, page: PageId) u32 {
        return pool.liveMeta(page).pinned_snapshots;
    }

    /// A zeroed private page with refcount 1.
    pub fn acquire(pool: *PagePool) Error!PageId {
        if (pool.free_len == 0) return error.PoolExhausted;
        pool.free_len -= 1;
        const page = pool.free_stack[pool.free_len];
        const m = &pool.meta[@backingInt(page)];
        std.debug.assert(!m.live and m.refcount == 0 and m.pinned_snapshots == 0);
        m.* = .{ .refcount = 1, .live = true };
        pool.stats.acquired += 1;
        return page;
    }

    /// True when one more `retain` cannot overflow the count.
    pub fn canRetain(pool: *const PagePool, page: PageId) bool {
        return pool.liveMeta(page).refcount < std.math.maxInt(u32);
    }

    pub fn retain(pool: *PagePool, page: PageId) Error!void {
        if (!pool.canRetain(page)) return error.RefcountOverflow;
        pool.liveMetaMut(page).refcount += 1;
    }

    pub fn release(pool: *PagePool, page: PageId) void {
        const m = pool.liveMetaMut(page);
        std.debug.assert(m.refcount > 0);
        m.refcount -= 1;
        pool.reclaimIfIdle(page);
    }

    pub fn pin(pool: *PagePool, page: PageId) Error!void {
        const m = pool.liveMetaMut(page);
        if (m.pinned_snapshots == std.math.maxInt(u32)) return error.RefcountOverflow;
        m.pinned_snapshots += 1;
    }

    pub fn unpin(pool: *PagePool, page: PageId) void {
        const m = pool.liveMetaMut(page);
        std.debug.assert(m.pinned_snapshots > 0);
        m.pinned_snapshots -= 1;
        pool.reclaimIfIdle(page);
    }

    /// Writers must copy unless they are the sole holder and no snapshot pins the bytes.
    pub fn isShared(pool: *const PagePool, page: PageId) bool {
        const m = pool.liveMeta(page);
        return m.refcount > 1 or m.pinned_snapshots > 0;
    }

    /// A fresh page holding a byte-exact copy of `src`; `src` keeps its holders.
    pub fn duplicate(pool: *PagePool, src: PageId) Error!PageId {
        _ = pool.liveMeta(src);
        const dst = try pool.acquire();
        pool.ops.copy_page(pool.ops.ctx, src, dst);
        pool.stats.copied += 1;
        return dst;
    }

    /// The only path back to the free list: zeroed first, and only with no holder and no pin left.
    fn reclaimIfIdle(pool: *PagePool, page: PageId) void {
        const m = &pool.meta[@backingInt(page)];
        if (m.refcount != 0 or m.pinned_snapshots != 0) return;
        pool.ops.zero_page(pool.ops.ctx, page);
        m.live = false;
        pool.free_stack[pool.free_len] = page;
        pool.free_len += 1;
        pool.stats.reclaimed += 1;
    }

    fn liveMeta(pool: *const PagePool, page: PageId) *const Meta {
        const m = &pool.meta[@backingInt(page)];
        std.debug.assert(m.live);
        return m;
    }

    fn liveMetaMut(pool: *PagePool, page: PageId) *Meta {
        const m = &pool.meta[@backingInt(page)];
        std.debug.assert(m.live);
        return m;
    }
};

test "a page comes back only after its last holder and pin are gone, zeroed first" {
    const Probe = struct {
        zeroed: u32 = 0,
        fn zero(ctx: *anyopaque, _: PageId) void {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            p.zeroed += 1;
        }
        fn copy(_: *anyopaque, _: PageId, _: PageId) void {}
    };
    var probe: Probe = .{};
    const ops: PageOps = .{ .ctx = &probe, .zero_page = Probe.zero, .copy_page = Probe.copy };
    var pool = try PagePool.init(std.testing.allocator, 2, ops);
    defer pool.deinit(std.testing.allocator);
    const a = try pool.acquire();
    try pool.retain(a);
    try pool.pin(a);
    pool.release(a);
    pool.release(a);
    try std.testing.expectEqual(@as(u32, 0), probe.zeroed);
    try std.testing.expectEqual(@as(u32, 1), pool.usedPages());
    pool.unpin(a);
    try std.testing.expectEqual(@as(u32, 1), probe.zeroed);
    try std.testing.expectEqual(@as(u32, 0), pool.usedPages());
    try std.testing.expectEqual(a, try pool.acquire());
    _ = try pool.acquire();
    try std.testing.expectError(error.PoolExhausted, pool.acquire());
}
