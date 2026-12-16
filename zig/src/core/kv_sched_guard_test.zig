//! The paged KV schedule fuzzer and guard: seeded schedules on the real pool, solo parity, planted faults.
const std = @import("std");
const guard = @import("kv_sched_guard.zig");
const fuzz = @import("kv_sched_fuzz.zig");
const t = std.testing;

/// Streams and a step's batch slots, from one stream to sixteen.
const shapes = [_][2]u8{ .{ 1, 1 }, .{ 2, 1 }, .{ 3, 2 }, .{ 5, 4 }, .{ 8, 3 }, .{ 12, 12 }, .{ 16, 5 }, .{ 16, 16 } };
const seeds = [_]u64{ 0x5eed_0001, 0x9e37_79b9, 0xc0ff_ee42 };

test "kv sched fuzz guard: 10,000-step schedules over 1 to 16 streams hold every invariant and match solo replays" {
    var sum: fuzz.Report = .{};
    for (seeds) |seed| for (shapes) |sh| {
        const r = try fuzz.run(t.allocator, .{ .seed = seed, .streams = sh[0], .slots = sh[1] }, null, 0);
        try t.expectEqual(@as(usize, 10_000), r.steps);
        try t.expectEqual(r.lifetimes, r.replayed);
        try t.expectEqual(r.lifetimes, r.cancels + r.finishes);
        try t.expect(r.most_live <= sh[0] and r.most_slots <= sh[1]);
        try t.expect(r.lifetimes > 0 and r.rollbacks > 0 and r.shrinks > 0 and r.keeps > 0);
        if (sh[0] >= 4) try t.expect(r.most_live >= 3 and r.most_slots >= @min(sh[1], 3));
        inline for (comptime std.meta.fieldNames(fuzz.Report)) |name| {
            if (comptime !std.mem.eql(u8, name, "digest")) @field(sum, name) += @field(r, name);
        }
    };
    try t.expect(sum.cancels > 0 and sum.finishes > 0 and sum.grows > 0 and sum.refused > 0);
    try t.expect(sum.evictions > 0 and sum.copies > 0 and sum.rolled_back_pages > 0);
}

test "kv sched fuzz guard: a seed's schedule is the same every run, and another seed's is not" {
    const cfg: fuzz.Config = .{ .seed = 77, .streams = 7, .slots = 3, .steps = 4000 };
    const a = try fuzz.run(t.allocator, cfg, null, 0);
    const b = try fuzz.run(t.allocator, cfg, null, 0);
    try t.expectEqualDeep(a, b);
    var other = cfg;
    other.seed = 78;
    const c = try fuzz.run(t.allocator, other, null, 0);
    try t.expect(c.digest != a.digest);
}

test "kv sched fuzz guard: every planted corruption, leak, aliasing and order fault is caught by name" {
    const faults = std.enums.values(fuzz.Plant);
    try t.expect(faults.len >= 12);
    for (faults) |f| for ([_]u64{ 3, 4 }) |seed| {
        const cfg: fuzz.Config = .{ .seed = seed, .streams = 6, .slots = 4, .steps = 3000 };
        const from: usize = if (f == .commit_reorder) 2900 else 400;
        try t.expectError(f.expected(), fuzz.run(t.allocator, cfg, f, from));
    };
}

test "kv sched fuzz guard: a schedule refuses an impossible shape" {
    for ([_]fuzz.Config{
        .{ .seed = 1, .streams = 0, .slots = 1 },
        .{ .seed = 1, .streams = 17, .slots = 1 },
        .{ .seed = 1, .streams = 2, .slots = 0 },
        .{ .seed = 1, .streams = 2, .slots = 17 },
        .{ .seed = 1, .streams = 2, .slots = 2, .most_budget = 0 },
        .{ .seed = 1, .streams = 2, .slots = 2, .pages = 8, .most_budget = 9 },
    }) |cfg| try t.expectError(error.BadConfig, fuzz.run(t.allocator, cfg, null, 0));
}

/// Two streams on an 8-page pool of 4-token pages, as a scheduler would drive them by hand.
const Pair = struct {
    w: guard.World,
    s: [2]guard.Stream = @splat(.{}),
    slots: guard.StepSlots = .{ .n = 2 },

    fn census(p: *Pair) !guard.Census {
        return guard.check(&p.w, &p.s, &p.slots, .in_step);
    }

    fn deinit(p: *Pair) void {
        for (&p.s) |*s| s.deinit(t.allocator);
        p.w.deinit();
    }
};

test "kv sched guard: drafted pages roll back, a kept page is copied before a write, a cancel returns every page" {
    var p: Pair = .{ .w = try .init(t.allocator, 8, 4) };
    defer p.deinit();
    try t.expect(p.s[0].open(&p.w, 1, 4) and p.s[1].open(&p.w, 2, 3));
    _ = p.slots.lease(0);
    _ = p.slots.lease(1);
    try t.expectEqual(guard.Census{ .total = 8, .free = 8, .leased = 0, .reserved = 0, .promised = 7 }, try p.census());
    try t.expect(try p.s[0].write(&p.w, 6, false));
    try t.expect(try p.s[0].write(&p.w, 5, true));
    try t.expectEqual(@as(usize, 3), p.s[0].ids.items.len);
    try p.s[0].resolve(&p.w, 1);
    try t.expectEqual(@as(usize, 2), p.s[0].ids.items.len);
    try t.expectEqual(guard.Census{ .total = 8, .free = 6, .leased = 2, .reserved = 0, .promised = 5 }, try p.census());
    try t.expect(!try p.s[1].write(&p.w, 13, false));
    try t.expect(try p.s[1].write(&p.w, 12, false));
    try p.s[0].keepFull(&p.w);
    const kept = p.s[0].ids.items[0];
    p.s[0].shrink(&p.w, 5);
    try t.expectEqual(@as(usize, 1), p.s[0].ids.items.len);
    try t.expect(try p.s[0].write(&p.w, 1, false));
    try t.expect(p.s[0].ids.items[0] != kept and p.s[0].copies == 1);
    try t.expectEqual(guard.Census{ .total = 8, .free = 3, .leased = 4, .reserved = 1, .promised = 3 }, try p.census());
    p.s[1].end(&p.w);
    p.slots.release(1);
    _ = try p.census();
    p.s[0].end(&p.w);
    p.slots.releaseAll();
    try t.expectEqual(guard.Census{ .total = 8, .free = 7, .leased = 0, .reserved = 1, .promised = 0 }, try guard.check(&p.w, &p.s, &p.slots, .between));
    p.w.evictAll();
    try t.expect(p.w.pool.idle());
}

test "kv sched guard: a stream past its budget grows, and a pool that cannot promise refuses without holding anything" {
    var p: Pair = .{ .w = try .init(t.allocator, 8, 4) };
    defer p.deinit();
    try t.expect(p.s[0].open(&p.w, 1, 6));
    try t.expect(!p.s[1].open(&p.w, 2, 3));
    try t.expect(!p.s[1].live and p.s[1].lease.promised == 0);
    try t.expect(p.s[0].grow(&p.w, 2) and !p.s[0].grow(&p.w, 1));
    try t.expect(try p.s[0].write(&p.w, 32, false));
    try t.expectEqual(guard.Census{ .total = 8, .free = 0, .leased = 8, .reserved = 0, .promised = 0 }, try guard.check(&p.w, &p.s, &p.slots, .between));
    var back: [32]u64 = undefined;
    p.s[0].readBack(&p.w, &back);
    for (back, 0..) |v, i| try t.expectEqual(guard.Stream.value(1, i), v);
}

test "kv sched guard: trimming a page the store shares over-promises the pool, and the guard names it" {
    var p: Pair = .{ .w = try .init(t.allocator, 4, 4) };
    defer p.deinit();
    try t.expect(p.s[0].open(&p.w, 1, 2) and p.s[1].open(&p.w, 2, 2));
    try t.expect(try p.s[0].write(&p.w, 8, false));
    try p.s[0].keepFull(&p.w);
    try t.expectEqual(guard.Census{ .total = 4, .free = 2, .leased = 2, .reserved = 0, .promised = 2 }, try p.census());
    p.s[0].committed.shrinkRetainingCapacity(4);
    p.s[0].ids.shrinkRetainingCapacity(1);
    p.w.pool.trim(&p.s[0].lease, 1);
    try t.expect(p.w.pool.promised > p.w.pool.nfree);
    try t.expectError(error.PromiseDrift, p.census());
}

test "kv sched guard: a shared page is never trimmed; its copy waits for an unpromised page" {
    var p: Pair = .{ .w = try .init(t.allocator, 4, 4) };
    defer p.deinit();
    try t.expect(p.s[0].open(&p.w, 1, 2) and p.s[1].open(&p.w, 2, 2));
    try t.expect(try p.s[0].write(&p.w, 8, false));
    try p.s[0].keepFull(&p.w);
    try t.expectEqual(@as(usize, 3), p.s[0].droppable(&p.w, 6));
    p.s[0].shrink(&p.w, 3);
    try t.expectEqual(@as(usize, 2), p.s[0].ids.items.len);
    try t.expect(!try p.s[0].write(&p.w, 1, false));
    try t.expectEqual(@as(usize, 5), p.s[0].tokens());
    p.s[1].end(&p.w);
    const kept = p.s[0].ids.items[1];
    try t.expect(try p.s[0].write(&p.w, 1, false));
    try t.expect(p.s[0].ids.items[1] != kept and p.s[0].copies == 1);
    try t.expectEqual(guard.Census{ .total = 4, .free = 1, .leased = 2, .reserved = 1, .promised = 0 }, try p.census());
    p.w.evictAll();
    try t.expectEqual(guard.Census{ .total = 4, .free = 2, .leased = 2, .reserved = 0, .promised = 0 }, try p.census());
}
