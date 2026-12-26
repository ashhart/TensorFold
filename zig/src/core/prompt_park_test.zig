//! prompt cache park: a session's own states leave RAM as expiries; shared and other sessions' states stay exact.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const park = @import("prompt_park.zig");
const Ask = @import("rows_ask.zig").Ask;
const Fake = @import("prompt_cache_test.zig").Fake;
const fresh = @import("prompt_cache_test.zig").fresh;
const t = std.testing;
const gpa = t.allocator;

const Cells = struct {
    fn bytes(_: *anyopaque, _: u32) u64 {
        return 4;
    }
    fn save(_: *anyopaque, _: ?*anyopaque, at: u32) anyerror!pc.Saved {
        const state = try gpa.create(u32);
        state.* = at;
        return state;
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {}
    fn drop(_: *anyopaque, state: pc.Saved) void {
        gpa.destroy(@as(*u32, @ptrCast(@alignCast(state))));
    }
    fn store(c: *Cells) pc.Store {
        return pc.Store.init(gpa, .{ .ptr = c, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop } }, .{ .min_prompt = 0, .min_gap = 1 }, 1 << 20);
    }
};

const system = [_]u32{ 1, 2, 3, 4 };
const a_short = [_]u32{ 1, 2, 3, 4, 5, 6 };
const a_long = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8 };
const b_long = [_]u32{ 1, 2, 3, 4, 9, 9, 9, 9 };
const a_key = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 10, 11 };

fn ats(s: *const pc.Store) [8]u32 {
    var out: [8]u32 = @splat(0);
    for (s.entries.items, 0..) |e, i| out[i] = e.at;
    return out;
}

test "prompt cache park: only the key's own states above the shared floor leave RAM" {
    var c: Cells = .{};
    var s = c.store();
    defer s.deinit();
    try t.expect(s.keep(&system, 3, null, &.{}, &.{}));
    try t.expect(s.keep(&a_short, 5, null, &.{}, &.{}));
    try t.expect(s.keep(&a_long, 7, null, &.{}, &.{}));
    try t.expect(s.keep(&b_long, 7, null, &.{}, &.{}));
    try t.expectEqual(@as(u32, 4), park.floor(&s, &a_key, null));
    const got = park.park(&s, &a_key, null);
    try t.expectEqual(@as(u32, 2), got.states);
    try t.expectEqual(@as(u64, 8), got.bytes);
    try t.expectEqual(@as(usize, 2), s.entries.items.len);
    try t.expectEqualSlices(u32, &.{ 3, 7, 0, 0, 0, 0, 0, 0 }, &ats(&s));
    try t.expectEqual(@as(u32, 3), s.find(&a_key, &.{}, &.{}).?.at);
    try t.expectEqual(@as(u32, 7), s.find(&(b_long ++ [_]u32{12}), &.{}, &.{}).?.at);
    try t.expectEqual(@as(u32, 0), park.park(&s, &a_key, null).states);
}

test "prompt cache park: another salt's states and an unrelated key are never touched" {
    var c: Cells = .{};
    var s = c.store();
    defer s.deinit();
    s.salt = 7;
    try t.expect(s.keep(&a_long, 7, null, &.{}, &.{}));
    s.salt = null;
    try t.expect(s.keep(&b_long, 7, null, &.{}, &.{}));
    try t.expectEqual(@as(u32, 0), park.park(&s, &a_key, null).states);
    try t.expectEqual(@as(u32, 0), park.park(&s, &[_]u32{ 8, 8, 8 }, 7).states);
    try t.expectEqual(@as(usize, 2), s.entries.items.len);
    try t.expectEqual(@as(u32, 1), park.park(&s, &a_key, 7).states);
    try t.expectEqual(@as(usize, 1), s.entries.items.len);
}

test "prompt cache park: a borrowed state stays valid as a spillable expiry until its last release" {
    var c: Cells = .{};
    var s = c.store();
    defer s.deinit();
    try t.expect(s.keep(&a_long, 7, null, &.{}, &.{}));
    const e = s.entries.items[0];
    e.borrowers += 1;
    try t.expectEqual(@as(u32, 1), park.park(&s, &a_key, null).states);
    try t.expectEqual(@as(usize, 1), s.entries.items.len);
    try t.expect(e.expired);
    try t.expectEqual(@TypeOf(e.removed_as).expired, e.removed_as);
    try t.expectEqual(@as(u32, 7), @as(*u32, @ptrCast(@alignCast(e.saved))).*);
    s.release(e);
    try t.expectEqual(@as(usize, 0), s.entries.items.len);
}

test "prompt cache park: the ask answers with what it released; an empty key or no store parks nothing" {
    var c: Cells = .{};
    var s = c.store();
    defer s.deinit();
    try t.expect(s.keep(&a_long, 7, null, &.{}, &.{}));
    var ask: Ask = .{ .op = .park_one, .prompt = &a_key };
    ask.answer(&s, .{});
    try t.expect(ask.done.load(.acquire));
    try t.expect(ask.failed == null);
    try t.expectEqual(@as(u32, 1), ask.dropped);
    try t.expectEqual(@as(u64, 4), ask.ram_freed);
    var empty: Ask = .{ .op = .park_one };
    empty.answer(&s, .{});
    try t.expectEqual(@as(?anyerror, error.EmptyPrefix), empty.failed);
    var none: Ask = .{ .op = .park_one, .prompt = &a_key };
    none.answer(null, .{});
    try t.expect(none.done.load(.acquire) and none.failed != null);
    try t.expect(!@import("rows_ask.zig").Op.park_one.quiescent());
}

test "prompt cache park: a parked conversation's next turn recomputes to exactly a fresh pass" {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), .{ .lookahead = 1, .min_prompt = 0 }, 1 << 20);
    defer s.deinit();
    const t1 = [_]u32{ 1, 2, 3, 4, 5, 9, 9 };
    const other = [_]u32{ 1, 2, 3, 7, 7, 9, 9 };
    _ = f.pass(&s, &t1, try s.begin(a, &t1, 5, &.{}, &.{}, null, &.{}));
    _ = f.pass(&s, &other, try s.begin(a, &other, 5, &.{}, &.{}, null, &.{}));
    const t2 = [_]u32{ 1, 2, 3, 4, 5, 9, 7, 7, 6, 6, 9, 9 };
    try t.expectEqual(@as(u32, 5), s.find(&t2, &.{}, &.{}).?.at);
    try t.expect(park.park(&s, &t1, null).states > 0);
    const p = try s.begin(a, &t2, 10, &.{}, &.{}, null, &.{});
    try t.expect(p.from < 5);
    try t.expectEqual(fresh(&t2), f.pass(&s, &t2, p));
    const q = try s.begin(a, &other, 5, &.{}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 5), q.from);
    try t.expectEqual(fresh(&other), f.pass(&s, &other, q));
}
