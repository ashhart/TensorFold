const std = @import("std");
const pc = @import("prompt_cache.zig");
const Credits = @import("cache_credits.zig").Credits;
const Io = std.Io;

pub const Pool = struct {
    credits: Credits,
    ceiling: u64,
    last_check: ?i96 = null,

    pub fn attach(h: anytype, path: []const u8) !void {
        if (!std.fs.path.isAbsolute(path)) return error.AbsolutePoolPathRequired;
        const s = h.cache orelse return error.CacheDisabled;
        const disk = s.disk orelse return error.ConversationStoreRequired;
        if (disk.spill != .off or s.held != 0 or s.spare() != 0) return error.UnsupportedStore;
        var dir = try Io.Dir.openDirAbsolute(h.io, path, .{ .follow_symlinks = false });
        defer dir.close(h.io);
        const p = try h.gpa.create(Pool);
        errdefer h.gpa.destroy(p);
        p.* = .{ .credits = try Credits.open(h.io, dir), .ceiling = s.budget };
        errdefer p.credits.close();
        const l = p.credits.layout;
        if (s.budget < l.minimum * l.unit) return error.LocalCeilingTooSmall;
        if (!try p.credits.obtain(l.minimum, 600)) return error.InsufficientPool;
        h.elastic = p;
        s.budget = p.credits.bytes();
        std.log.info("cache pool: opened total={d} minimum={d} ceiling={d}", .{ l.units * l.unit, s.budget, p.ceiling });
    }

    pub fn destroy(p: *Pool, a: std.mem.Allocator) void {
        p.credits.close();
        a.destroy(p);
    }

    fn resize(p: *Pool, s: *pc.Store, before: u64, released: u64) void {
        s.budget = @min(p.ceiling, p.credits.bytes());
        std.debug.assert(s.held + s.spare() <= s.budget);
        if (s.budget != before or released != 0) std.log.info("cache pool: before={d} budget={d} granted={d} held={d} dropped={d}", .{
            before, s.budget, p.credits.bytes(), s.held + s.spare(), released,
        });
    }

    pub fn prepare(p: *Pool, h: anytype, tokens: usize) void {
        const s = h.cache orelse return;
        if (tokens < 2 or tokens > h.info_.context_window or s.hold or s.disk == null or s.reservation_guard != null or h.scoped.slots.items.len != 0) return;
        const previous = s.budget;
        if (previous >= p.ceiling) return;
        const image = s.family.vtable.bytes(s.family.ptr, @intCast(tokens - 1));
        const l = p.credits.layout;
        const ceiling = @min(p.ceiling, l.units * l.unit);
        const desired = target(ceiling, image, s.held);
        if (desired <= previous) return;
        const wait: u32 = if (image > previous and image <= ceiling and h.core.activeCount() == 0 and h.filling.items.len == 0) 160 else 0;
        const ready = p.credits.obtain(l.count(desired), wait) catch |err| state: {
            std.log.warn("cache pool: grant failed ({s})", .{@errorName(err)});
            break :state false;
        };
        p.resize(s, previous, 0);
        if (!ready and wait > 0) std.log.info("cache pool: limited wanted={d} granted={d}", .{ desired, p.credits.bytes() });
    }

    // The host mutex excludes new arrivals until the chosen entry has actually dropped its Metal buffer.
    pub fn idle(p: *Pool, h: anytype) void {
        if (p.credits.held <= p.credits.layout.minimum or !quiet(h)) return;
        const s = h.cache orelse return;
        if (s.reservation_guard != null or s.confidential_keep or s.keep_others) return;
        const now = Io.Clock.awake.now(h.io).nanoseconds;
        if (p.last_check) |last| if (now >= last and now - last < 25 * std.time.ns_per_ms) return;
        p.last_check = now;
        const before = s.budget;
        const previous = s.held;
        const l = p.credits.layout;
        const required = @max(l.minimum, l.count(s.held + s.spare()));
        if (required >= p.credits.held and (p.credits.wanted() catch false)) _ = shed(s);
        p.credits.trim(@max(l.minimum, l.count(s.held + s.spare())));
        p.resize(s, before, previous -| s.held);
    }
};

fn target(ceiling: u64, image: u64, held: u64) u64 {
    if (image <= ceiling -| held) return held +| image;
    return @min(ceiling, image);
}

test "cache pool: do not reserve a second copy that cannot fit" {
    try std.testing.expectEqual(111, target(128, 111, 111));
    try std.testing.expectEqual(128, target(128, 160, 111));
    try std.testing.expectEqual(125, target(128, 14, 111));
}

fn quiet(h: anytype) bool {
    return !h.closing.load(.acquire) and h.core.activeCount() == 0 and
        h.queued.items.len == 0 and h.admitted.items.len == 0 and h.filling.items.len == 0 and
        !@import("lane_host_end.zig").hasPendingCancels(h) and h.scores.asks.items.len == 0 and h.mem_ops.asks.items.len == 0 and
        h.lessons.items.len == 0 and !h.lesson_open and h.scoped.slots.items.len == 0;
}

fn backed(r: *const pc.rows.Rows, e: *const pc.Entry) bool {
    if (e.remote or e.salt != null or e.images.len != 0 or e.image_frame != 0 or e.expired) return false;
    for (r.states.items) |st| {
        if (st.at != e.at or !std.mem.eql(u32, st.tokens, e.tokens)) continue;
        if (@import("cache_modes.zig").equal(st.spans, e.decode_spans, e.at)) return true;
    }
    return false;
}

fn eligible(ctx: *const anyopaque, entry: *const pc.Entry) bool {
    const r: *const pc.rows.Rows = @ptrCast(@alignCast(ctx));
    return backed(r, entry);
}

fn shed(s: *pc.Store) bool {
    const r = s.disk orelse return false;
    if (r.stopped or r.spill != .off or pc.rows.write.pending(r) or s.reservation_guard != null) return false;
    const index = @import("prompt_cache_policy.zig").victimEligible(s, null, &.{}, 0, false, .{ .ctx = r, .allows = eligible }) orelse return false;
    const entry = s.entries.items[index];
    if (entry.borrowers != 0 or entry.spill_pins != 0 or !backed(r, entry)) return false;
    entry.removed_as = .shed;
    entry.gone = .shed;
    s.remove(index);
    s.counts.evicted += 1;
    return true;
}

test {
    _ = @import("cache_credits.zig");
}

test "cache pool: idle release requires a completed backing state and no live references" {
    const t = std.testing;
    const fixtures = @import("rows_async_fixture.zig");
    const x = try fixtures.Fixture.open("elastic", .off, true, 9 << 20);
    defer x.close();
    const prompt = fixtures.prompt(92);
    try x.keep(&prompt, 600);
    try t.expect(!shed(&x.s));
    try x.idle(1);
    const entry = x.s.entries.items[0];
    const size = x.s.held;
    entry.borrowers += 1;
    try t.expect(!shed(&x.s));
    entry.borrowers -= 1;
    entry.spill_pins += 1;
    try t.expect(!shed(&x.s));
    entry.spill_pins -= 1;
    entry.remote = true;
    try t.expect(!shed(&x.s));
    entry.remote = false;
    entry.salt = 43;
    try t.expect(!shed(&x.s));
    entry.salt = null;
    x.r.states.items[0].tokens[0] ^= 1;
    try t.expect(!shed(&x.s));
    x.r.states.items[0].tokens[0] ^= 1;
    try t.expectEqual(size, x.s.held);
    try t.expect(shed(&x.s));
    try t.expectEqual(0, x.s.held);
    try t.expectEqual(0, x.f.live);
    try t.expectEqual(1, x.s.counts.evicted);
    const hit = try x.s.lookup(t.allocator, &prompt, 0, &.{}, &.{}, &.{});
    defer t.allocator.free(hit.marks);
    const restored = hit.entry orelse return error.MissingState;
    defer x.s.release(restored);
    try x.s.family.vtable.restore(x.s.family.ptr, null, restored.saved);
    try t.expect(x.f.restored_ok and restored.at == 600);
}

test "cache pool: waiting work and handover reservations protect an idle host" {
    const t = std.testing;
    const Queue = struct { items: []const u8 = &.{} };
    const Host = struct {
        const Core = struct {
            active: usize = 0,
            fn activeCount(c: *const @This()) usize {
                return c.active;
            }
        };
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
    };
    var h: Host = .{};
    try t.expect(quiet(&h));
    for ([_]*Queue{ &h.queued, &h.admitted, &h.filling, &h.cancels, &h.lessons, &h.scores.asks, &h.mem_ops.asks, &h.scoped.slots }) |q| {
        q.items = "x";
        try t.expect(!quiet(&h));
        q.items = &.{};
    }
    h.core.active = 1;
    try t.expect(!quiet(&h));
    h.core.active = 0;
    h.closing.store(true, .release);
    try t.expect(!quiet(&h));
}

test {
    _ = @import("cache_elastic_host_test.zig");
}
