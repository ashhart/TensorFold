//! Host program eviction on the real row emitter, without a driver.

const std = @import("std");
const t = std.testing;
const graphs = @import("graphs.zig");
const fixture = @import("slot_drafts_fixture.zig");
const program = @import("batch_graph.zig").program;

test "row mode: a hit protects the row program and an evicted key rebuilds the same calls and taps" {
    var fx: fixture.Fixture = .{ .arena = undefined };
    try fx.init();
    defer fx.arena.deinit();
    fx.o.pool = .{ .comp_pages = 17, .ik_pages = 17, .pts = 16 };
    var f = @import("forward.zig").Forward.init(t.allocator, &fx.cfg, &fx.w, fx.o, undefined, undefined);
    defer f.arena.deinit();
    var slot: @import("kv").sessions.Slot = undefined;
    slot.max_pages = 16;
    var kv: @import("cuda_kv.zig").Kv = undefined;
    kv.slot = &slot;
    f.kv = &kv;
    var ss: @import("slots.zig").SlotSet = undefined;
    ss.n = 4;
    const s: graphs.Settings = .{ .programs_max = 2 };
    var b: @import("batch.zig").Batch = .{ .gpa = t.allocator, .f = &f, .ss = &ss, .cap = 16, .settings = s, .tab = undefined, .pend = undefined };
    defer b.programs.deinit(b.gpa);
    const a: graphs.Key = .{ .rows = 1, .ctx = 0 };
    const cold: graphs.Key = .{ .rows = 4, .ctx = 2 };
    const next: graphs.Key = .{ .rows = 4, .ctx = 3 };
    const hot = try program(&b, a, s);
    const first = try program(&b, cold, s);
    const taps_at = first.taps_at;
    const alloc = fx.arena.allocator();
    const names = try alloc.alloc([]const u8, first.calls.len);
    for (first.calls, names) |c, *name| name.* = try alloc.dupe(u8, c.name);
    try t.expect(taps_at != null);
    try t.expect(hot.calls.ptr == (try program(&b, a, s)).calls.ptr);
    _ = try program(&b, next, s);
    try t.expectEqual(@as(usize, 2), b.programs.entries.count());
    try t.expect(b.programs.entries.contains(a) and !b.programs.entries.contains(cold));
    const rebuilt = try program(&b, cold, s);
    try t.expectEqual(@as(usize, 2), b.programs.entries.count());
    try t.expectEqual(@as(u64, 2), b.programs.evicted);
    try t.expectEqual(@as(u64, 4), b.stats.builds);
    try t.expectEqual(@as(usize, 0), f.arena.queryCapacity());
    try t.expectEqual(taps_at, rebuilt.taps_at);
    try t.expectEqual(names.len, rebuilt.calls.len);
    for (names, rebuilt.calls) |name, c| try t.expectEqualStrings(name, c.name);
}

test "row mode: a zero program limit keeps every key" {
    var cache: graphs.Programs(@import("batch_graph.zig").Program) = .{};
    defer cache.deinit(t.allocator);
    for (0..129) |i| {
        const key: graphs.Key = .{ .rows = 1, .ctx = @intCast(i) };
        try t.expect(cache.lookup(key, 0, "row") == null);
        try cache.put(t.allocator, key, .init(t.allocator), .{ .calls = &.{}, .taps_at = null });
    }
    try t.expectEqual(@as(usize, 129), cache.entries.count());
    try t.expectEqual(@as(u64, 0), cache.evicted);
}
