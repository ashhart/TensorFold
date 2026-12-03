//! Requested live/peak host allocation bytes, excluding allocator bookkeeping and the filesystem page cache.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Alignment = std.mem.Alignment;

/// One per use, never copied; counters move under `mutex`, so read them through `snapshot` when threads run.
pub const Peak = struct {
    child: Allocator,
    mutex: std.atomic.Mutex = .unlocked,
    live: usize = 0,
    peak: usize = 0,

    pub fn allocator(p: *Peak) Allocator {
        return .{ .ptr = p, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }

    pub const Snapshot = struct { live: usize, peak: usize };

    /// The counters, read under the mutex `change` holds: coherent while another thread allocates or frees.
    pub fn snapshot(p: *Peak) Snapshot {
        while (!p.mutex.tryLock()) std.Thread.yield() catch {};
        defer p.mutex.unlock();
        return .{ .live = p.live, .peak = p.peak };
    }

    fn of(ctx: *anyopaque) *Peak {
        return @ptrCast(@alignCast(ctx));
    }

    fn change(p: *Peak, old: usize, new: usize) void {
        while (!p.mutex.tryLock()) std.Thread.yield() catch {};
        defer p.mutex.unlock();
        p.live = p.live - old + new;
        p.peak = @max(p.peak, p.live);
    }

    fn alloc(ctx: *anyopaque, n: usize, alignment: Alignment, ra: usize) ?[*]u8 {
        const p = of(ctx);
        const out = p.child.rawAlloc(n, alignment, ra) orelse return null;
        p.change(0, n);
        return out;
    }

    fn resize(ctx: *anyopaque, old: []u8, alignment: Alignment, n: usize, ra: usize) bool {
        const p = of(ctx);
        if (!p.child.rawResize(old, alignment, n, ra)) return false;
        p.change(old.len, n);
        return true;
    }

    fn remap(ctx: *anyopaque, old: []u8, alignment: Alignment, n: usize, ra: usize) ?[*]u8 {
        const p = of(ctx);
        const out = p.child.rawRemap(old, alignment, n, ra) orelse return null;
        p.change(old.len, n);
        return out;
    }

    fn free(ctx: *anyopaque, old: []u8, alignment: Alignment, ra: usize) void {
        const p = of(ctx);
        p.child.rawFree(old, alignment, ra);
        p.change(old.len, 0);
    }
};

const SnapshotWorker = struct {
    peak: *Peak,
    block: []u8 = &.{},
    allocated: std.atomic.Value(bool) = .init(false),
    release: std.atomic.Value(bool) = .init(false),

    fn run(h: *SnapshotWorker) void {
        h.block = h.peak.allocator().alloc(u8, 4096) catch &.{};
        h.allocated.store(true, .release);
        // The test's deferred release always runs, so the held payload cannot be freed before the snapshot.
        while (!h.release.load(.acquire)) std.Thread.yield() catch {};
        if (h.block.len > 0) h.peak.allocator().free(h.block);
    }

    /// A bound that fails a broken handoff instead of hanging; the allocator's mutex, not this wait, synchronizes.
    fn wait(flag: *const std.atomic.Value(bool)) bool {
        var spins: usize = 0;
        while (!flag.load(.acquire)) : (spins += 1) {
            if (spins == 1 << 20) return false;
            std.Thread.yield() catch {};
        }
        return true;
    }
};

test "rows peak: a snapshot taken while a worker thread holds a payload sees it and the free returns to zero" {
    const t = std.testing;
    var peak: Peak = .{ .child = std.heap.page_allocator };
    var handoff: SnapshotWorker = .{ .peak = &peak };
    const thread = try std.Thread.spawn(.{}, SnapshotWorker.run, .{&handoff});
    var joined = false;
    defer if (!joined) {
        handoff.release.store(true, .release);
        thread.join();
    };
    try t.expect(SnapshotWorker.wait(&handoff.allocated));
    try t.expectEqual(@as(usize, 4096), handoff.block.len);
    const held = peak.snapshot();
    try t.expectEqual(@as(usize, 4096), held.live);
    try t.expect(held.peak >= held.live);
    handoff.release.store(true, .release);
    thread.join();
    joined = true;
    try t.expectEqual(@as(usize, 0), peak.snapshot().live);
    try t.expectEqual(@as(usize, 4096), peak.snapshot().peak);
}
