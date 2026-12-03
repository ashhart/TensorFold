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

test "rows peak: a snapshot taken while a worker thread holds a payload sees it and the free returns to zero" {
    const t = std.testing;
    var peak: Peak = .{ .child = std.heap.page_allocator };
    const Worker = struct {
        var p: *Peak = undefined;
        var ready: std.atomic.Value(bool) = .init(false);
        var release: std.atomic.Value(bool) = .init(false);
        fn run() void {
            const block = p.allocator().alloc(u8, 4096) catch @panic("peak alloc failed");
            ready.store(true, .release);
            while (!release.load(.acquire)) std.Thread.yield() catch {};
            p.allocator().free(block);
        }
    };
    Worker.p = &peak;
    const thread = try std.Thread.spawn(.{}, Worker.run, .{});
    while (!Worker.ready.load(.acquire)) std.Thread.yield() catch {};
    const held = peak.snapshot();
    try t.expectEqual(@as(usize, 4096), held.live);
    try t.expect(held.peak >= held.live);
    Worker.release.store(true, .release);
    thread.join();
    try t.expectEqual(@as(usize, 0), peak.snapshot().live);
    try t.expectEqual(@as(usize, 4096), peak.snapshot().peak);
}
