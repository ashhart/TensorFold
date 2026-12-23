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

const Waiter = struct {
    peer: *Host,
    tokens: usize,
    target: u64,
    done: std.atomic.Value(bool) = .init(false),
    stop: std.atomic.Value(bool) = .init(false),
};

fn prepareUntil(w: *Waiter) void {
    while (!w.stop.load(.acquire) and w.peer.cache.?.budget < w.target) prepare(w.peer, w.tokens);
    w.done.store(true, .release);
}

/// Poll the owner while prepare retries until `target` is granted; an expired window must not lose the handshake.
fn awaitPeerGrant(h: *Host, peer: *Host, tokens: usize, target: u64) !void {
    var waiter: Waiter = .{ .peer = peer, .tokens = tokens, .target = target };
    const thread = try std.Thread.spawn(.{}, prepareUntil, .{&waiter});
    defer {
        waiter.stop.store(true, .release);
        thread.join();
    }
    const start = std.Io.Clock.awake.now(t.io);
    while (!waiter.done.load(.acquire)) {
        h.idle();
        if (start.durationTo(std.Io.Clock.awake.now(t.io)).toNanoseconds() > 30 * std.time.ns_per_s)
            return error.PeerDidNotAsk;
        try std.Io.sleep(t.io, .fromMilliseconds(1), .awake);
    }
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
    try awaitPeerGrant(&h, &peer, prompt.len, 2 * mib);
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

test "cache pool: unbacked first victim cannot hide backed capacity under either policy" {
    if (comptime @import("builtin").os.tag == .windows) return error.SkipZigTest;
    for ([_]@import("prompt_cache_decay.zig").Policy{ .main, .decayed_resume }) |policy| {
        for ([_]bool{ false, true }) |backed_second| {
            var tmp = t.tmpDir(.{});
            defer tmp.cleanup();
            try credits_test.setup(tmp.dir);
            const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
            defer t.allocator.free(path);
            const first = try Fixture.open("eligible-owner", .off, true, 9 * mib);
            var other: ?*Fixture = null;
            var h: Host = .{ .cache = &first.s };
            var peer: Host = .{ .cache = null };
            defer {
                first.close();
                if (other) |x| x.close();
                if (h.elastic) |p| p.destroy(t.allocator);
                if (peer.elastic) |p| p.destroy(t.allocator);
            }
            const second = try Fixture.open("eligible-peer", .off, true, 9 * mib);
            other = second;
            peer.cache = &second.s;
            first.s.budget = 3 * mib;
            second.s.budget = 3 * mib;
            first.s.eviction = policy;
            first.r.cadence.policy.min_tokens = 512;
            first.f.padding = mib / 2;
            second.f.padding = mib;
            try Pool.attach(&h, path);
            try Pool.attach(&peer, path);
            const a = @import("rows_async_fixture.zig").prompt(71);
            const b = @import("rows_async_fixture.zig").prompt(93);
            try first.keep(&a, 32);
            const unbacked = first.s.entries.items[0];
            try t.expectEqual(@as(usize, 0), first.r.states.items.len);
            h.elastic.?.prepare(&h, b.len);
            try t.expectEqual(@as(u64, 2 * mib), first.s.budget);
            const at: u32 = if (backed_second) 600 else 64;
            try first.keep(&b, at);
            if (backed_second) try first.idle(1);
            try t.expect(!pc.rows.write.pending(first.r));
            try t.expectEqual(@as(usize, if (backed_second) 1 else 0), first.r.states.items.len);
            try t.expectEqual(@as(usize, 2), first.s.entries.items.len);
            try t.expect(first.s.held > mib and first.s.held < 2 * mib);
            const before = first.s.held;
            const small = unbacked.bytes;
            const selected = @import("prompt_cache_policy.zig").victimBut(&first.s, null, &.{}, 0).?;
            try t.expect(first.s.entries.items[selected] == unbacked);
            if (!backed_second) {
                try t.expect(try peer.elastic.?.credits.demand.tryLock(t.io, .exclusive));
                for (0..3) |_| h.idle();
                peer.elastic.?.credits.demand.unlock(t.io);
                peer.elastic.?.prepare(&peer, b.len);
                try t.expectEqual(before, first.s.held);
                try t.expectEqual(@as(usize, 2), first.f.live);
                try t.expectEqual(@as(u64, 0), first.s.counts.evicted);
                try t.expectEqual(@as(u64, 2 * mib), first.s.budget);
                try t.expectEqual(@as(u64, mib), second.s.budget);
                continue;
            }
            try awaitPeerGrant(&h, &peer, b.len, 2 * mib);
            try t.expectEqual(@as(usize, 1), first.s.entries.items.len);
            try t.expect(first.s.entries.items[0] == unbacked);
            try t.expectEqual(small, first.s.held);
            try t.expectEqual(@as(usize, 1), first.f.live);
            try t.expectEqual(@as(u64, 1), first.s.counts.evicted);
            try t.expectEqual(@as(u64, mib), first.s.budget);
            try t.expectEqual(@as(u64, 2 * mib), second.s.budget);
            try t.expectEqual(@as(u64, 3 * mib), h.elastic.?.credits.bytes() + peer.elastic.?.credits.bytes());
            for (0..3) |_| h.idle();
            try t.expectEqual(@as(u64, 1), first.s.counts.evicted);
            peer.idle();
            try t.expectEqual(@as(u64, mib), second.s.budget);
            h.elastic.?.prepare(&h, b.len);
            const hit = try first.s.lookup(t.allocator, &b, 0, &.{}, &.{}, &.{});
            defer t.allocator.free(hit.marks);
            const restored = hit.entry orelse return error.MissingRestoredState;
            defer first.s.release(restored);
            try first.s.family.vtable.restore(first.s.family.ptr, null, restored.saved);
            const image: *@import("rows_fake.zig").Kept = @ptrCast(@alignCast(restored.saved));
            const fresh: @import("rows_fake.zig").Fake = .{ .gpa = t.allocator, .padding = mib / 2, .prompt = &b };
            const expected = try t.allocator.alloc(u8, image.img.len);
            defer t.allocator.free(expected);
            fresh.build(at, expected);
            try t.expectEqualSlices(u8, expected, image.img);
            try t.expect(first.f.restored_ok and restored.at == at);
        }
    }
}
