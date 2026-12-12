//! Production pool transitions over real row stores, snapshot bytes, file locks and an admission waiter.
const std = @import("std");
const t = std.testing;
const pc = @import("prompt_cache.zig");
const Pool = @import("cache_elastic.zig").Pool;
const Fixture = @import("rows_async_fixture.zig").Fixture;
const credits_test = @import("cache_credits_test.zig");
const mib = 1 << 20;
const Queue = struct { items: []const u8 = &.{} };

const Host = struct {
    const Core = struct {
        active: usize = 0,
        pub fn activeCount(c: *const @This()) usize {
            return c.active;
        }
    };
    gpa: std.mem.Allocator = t.allocator,
    io: std.Io = t.io,
    cache: ?*pc.Store,
    elastic: ?*Pool = null,
    info_: struct { context_window: usize = 100000 } = .{},
    mutex: std.Io.Mutex = .init,
    closing: std.atomic.Value(bool) = .init(false),
    core: Core = .{},
    queued: Queue = .{},
    admitted: Queue = .{},
    filling: Queue = .{},
    cancels: Queue = .{},
    lessons: Queue = .{},
    lesson_open: bool = false,
    scores: struct { asks: Queue = .{} } = .{},
    mem_ops: struct { asks: Queue = .{} } = .{},
    scoped: struct { slots: Queue = .{} } = .{},

    fn idle(h: *Host) void {
        h.mutex.lockUncancelable(h.io);
        defer h.mutex.unlock(h.io);
        h.elastic.?.last_check = null;
        h.elastic.?.idle(h);
    }
};

fn prepare(h: *Host, tokens: usize) void {
    h.elastic.?.prepare(h, tokens);
}

test "cache pool: real borrower guards, disk-backed idle reclamation, a waiting peer and exact recovery" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try credits_test.setup(tmp.dir);
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);
    const first = try Fixture.open("pool-owner", .off, true, 9 * mib);
    var peer_store: ?*Fixture = null;
    var h: Host = .{ .cache = &first.s };
    var peer: Host = .{ .cache = null };
    defer {
        first.close();
        if (peer_store) |store| store.close();
        if (h.elastic) |p| p.destroy(t.allocator);
        if (peer.elastic) |p| p.destroy(t.allocator);
    }
    const second = try Fixture.open("pool-peer", .off, true, 9 * mib);
    peer_store = second;
    peer.cache = &second.s;
    first.s.budget = 3 * mib;
    second.s.budget = 3 * mib;
    try Pool.attach(&h, path);
    try Pool.attach(&peer, path);
    try t.expectEqual(@as(u64, mib), first.s.budget);
    try t.expectEqual(@as(u64, mib), second.s.budget);
    first.f.padding = mib;
    second.f.padding = mib;
    const prompt = @import("rows_async_fixture.zig").prompt(92);
    h.elastic.?.prepare(&h, prompt.len);
    try t.expectEqual(@as(u64, 2 * mib), first.s.budget);
    try first.keep(&prompt, 600);
    try first.idle(1);
    const entry = first.s.entries.items[0];
    const held = first.s.held;
    try t.expect(held > mib and held < 2 * mib);
    try t.expect(try peer.elastic.?.credits.demand.tryLock(t.io, .exclusive));
    entry.borrowers += 1;
    h.idle();
    try t.expectEqual(held, first.s.held);
    entry.borrowers -= 1;
    entry.spill_pins += 1;
    h.idle();
    try t.expectEqual(held, first.s.held);
    entry.spill_pins -= 1;
    for ([_]*bool{ &first.s.confidential_keep, &first.s.keep_others }) |guard| {
        guard.* = true;
        h.idle();
        try t.expectEqual(held, first.s.held);
        guard.* = false;
    }
    peer.elastic.?.credits.demand.unlock(t.io);
    h.core.active = 1;
    h.idle();
    peer.elastic.?.prepare(&peer, prompt.len);
    try t.expectEqual(held, first.s.held);
    try t.expectEqual(@as(u64, mib), second.s.budget);
    h.core.active = 0;
    const thread = try std.Thread.spawn(.{}, prepare, .{ &peer, prompt.len });
    var joined = false;
    defer if (!joined) thread.join();
    const start = std.Io.Clock.awake.now(t.io);
    while (!try h.elastic.?.credits.wanted()) {
        if (start.durationTo(std.Io.Clock.awake.now(t.io)).toNanoseconds() > 2 * std.time.ns_per_s) {
            return error.PeerDidNotAsk;
        }
        try std.Io.sleep(t.io, .fromMilliseconds(1), .awake);
    }
    h.idle();
    thread.join();
    joined = true;
    try t.expectEqual(@as(u64, 0), first.s.held);
    try t.expectEqual(@as(usize, 0), first.f.live);
    try t.expectEqual(@as(u64, mib), first.s.budget);
    try t.expectEqual(@as(u64, 2 * mib), second.s.budget);
    try t.expectEqual(@as(u64, 3 * mib), h.elastic.?.credits.bytes() + peer.elastic.?.credits.bytes());
    peer.idle();
    try t.expectEqual(@as(u64, mib), second.s.budget);
    h.elastic.?.prepare(&h, prompt.len);
    const hit = try first.s.lookup(t.allocator, &prompt, 0, &.{}, &.{}, &.{});
    defer t.allocator.free(hit.marks);
    const restored = hit.entry orelse return error.MissingRestoredState;
    defer first.s.release(restored);
    try first.s.family.vtable.restore(first.s.family.ptr, null, restored.saved);
    try t.expect(first.f.restored_ok and restored.at == 600);
}

test "cache pool: attach refusals leave original budget and no published owner or credits" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    const x = try Fixture.open("pool-refusal", .off, true, 9 * mib);
    defer x.close();
    var h: Host = .{ .cache = &x.s };
    const before = x.s.budget;
    try t.expectError(error.AbsolutePoolPathRequired, Pool.attach(&h, "relative"));
    try t.expect(h.elastic == null and x.s.budget == before);
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try credits_test.setup(tmp.dir);
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);
    x.s.budget = mib - 1;
    try t.expectError(error.LocalCeilingTooSmall, Pool.attach(&h, path));
    try t.expect(h.elastic == null and x.s.budget == mib - 1);
    var credits = try @import("cache_credits.zig").Credits.open(t.io, tmp.dir);
    defer credits.close();
    try t.expect(try credits.obtain(3, 0));
    x.s.budget = 3 * mib;
    try t.expectError(error.InsufficientPool, Pool.attach(&h, path));
    try t.expect(h.elastic == null and x.s.budget == 3 * mib);
    h.cache = null;
    try t.expectError(error.CacheDisabled, Pool.attach(&h, path));
}
