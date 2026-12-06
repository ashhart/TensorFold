//! The paged store reports its actual misses without changing the lookup, page ownership, or reply policy.
const std = @import("std");
const t = std.testing;
const r = @import("prompt_radix.zig");
const why = @import("lanes").paged_why;
const Fake = struct {
    refs: [64]u32 = @splat(0),
    states: [32]u32 = undefined,
    count: usize = 0,
    fail_save: bool = false,
    fail_restore: bool = false,
    fn of(p: *anyopaque) *Fake {
        return @ptrCast(@alignCast(p));
    }
    fn retain(p: *anyopaque, id: u32) void {
        of(p).refs[id] += 1;
    }
    fn release(p: *anyopaque, id: u32) void {
        of(p).refs[id] -= 1;
    }
    fn holders(p: *anyopaque, id: u32) u32 {
        return of(p).refs[id];
    }
    fn available(p: *anyopaque) usize {
        var n: usize = 0;
        for (of(p).refs) |v| n += @intFromBool(v == 0);
        return n;
    }
    fn bytes(_: *anyopaque, _: u32) u64 {
        return 4;
    }
    fn save(p: *anyopaque, _: ?*anyopaque, at: u32) anyerror!r.Saved {
        const f = of(p);
        if (f.fail_save) return error.PlantedSave;
        f.states[f.count] = at;
        f.count += 1;
        return @ptrCast(&f.states[f.count - 1]);
    }
    fn restore(p: *anyopaque, _: ?*anyopaque, _: r.Saved) anyerror!void {
        if (of(p).fail_restore) return error.PlantedRestore;
    }
    fn drop(_: *anyopaque, _: r.Saved) void {}
    fn store(f: *Fake) !r.Store {
        const pages: r.Pages = .{ .ptr = f, .bytes = 4, .vtable = &.{ .retain = retain, .release = release, .holders = holders, .available = available } };
        const snapshots: r.Snapshots = .{ .ptr = f, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop } };
        var s = try r.Store.init(t.allocator, snapshots, pages, .{ .page = 4, .min_gap = 4, .min_prompt = 0 });
        s.limit(.{ .pages = 64, .snaps = 16 });
        return s;
    }
};
fn sequence(comptime n: usize) [n]u32 {
    var out: [n]u32 = undefined;
    for (&out, 0..) |*v, i| v.* = @intCast(i + 1);
    return out;
}
fn keep(s: *r.Store, q: r.Query, at: u32) bool {
    var ids: [64]u32 = undefined;
    var path: [64]u32 = undefined;
    for (&ids, 0..) |*v, i| v.* = @intCast(i);
    return s.keep(q, at, null, ids[0 .. at / 4], path[0 .. at / 4]).held;
}
fn begin(s: *r.Store, q: r.Query) !why.Why {
    var adopt: std.ArrayList(u32) = .empty;
    defer adopt.deinit(t.allocator);
    const p = try s.begin(t.allocator, q, 0, &.{}, null, &adopt);
    defer p.deinit(t.allocator);
    defer for (adopt.items) |id| s.tree.pages.vtable.release(s.tree.pages.ptr, id);
    return p.why;
}
test "paged miss why: cold none prompt_changed ends_inside between_marks and read-only diagnosis" {
    var f: Fake = .{};
    var s = try f.store();
    defer s.deinit();
    const prompt = sequence(96);
    const q: r.Query = .of(&prompt);
    try t.expectEqual(why.Reason.cold, (try begin(&s, q)).reason);
    try t.expect(keep(&s, q, 48));
    var changed = prompt;
    changed[88] = 500;
    try t.expectEqual(why.Reason.prompt_changed, (try begin(&s, .of(&changed))).reason);
    try t.expectEqual(why.Reason.ends_inside, (try begin(&s, .of(prompt[0..24]))).reason);
    _ = try begin(&s, q);
    const longer = sequence(128);
    try t.expectEqual(why.Reason.between_marks, (try begin(&s, .of(&longer))).reason);
    try t.expectEqual(why.Reason.none, (try begin(&s, .of(prompt[0..49]))).reason);
    const before = s.tree.counts;
    const found = s.find(q);
    _ = why.diagnose(&s, q, if (found) |hit| hit.at() else 0);
    try t.expectEqual(before, s.tree.counts);
    try t.expectEqual(found.?.at(), s.find(q).?.at());
}
test "paged miss why: evicted expired not_kept and restore_failed retain their real causes" {
    const prompt = sequence(96);
    const q: r.Query = .of(&prompt);
    var f: Fake = .{};
    var s = try f.store();
    defer s.deinit();
    try t.expect(keep(&s, q, 48));
    try t.expect(s.reclaim(64));
    try t.expectEqual(why.Reason.evicted, (try begin(&s, q)).reason);
    try t.expect(keep(&s, q, 48));
    s.forget(q, 48);
    try t.expectEqual(why.Reason.expired, (try begin(&s, q)).reason);
    try t.expect(keep(&s, q, 48));
    var refused: Fake = .{ .fail_save = true };
    var empty = try refused.store();
    defer empty.deinit();
    try t.expect(!keep(&empty, q, 80));
    try t.expectEqual(why.Reason.not_kept, (try begin(&empty, q)).reason);
    f.fail_restore = true;
    try t.expectEqual(why.Reason.restore_failed, (try begin(&s, .of(prompt[0..49]))).reason);
}
test "paged miss why: bounded removal history includes namespace salt and image identity" {
    var gone: why.Gone = .{};
    const prompt = sequence(96);
    var q: r.Query = .of(&prompt);
    var f: Fake = .{};
    var s = try f.store();
    defer s.deinit();
    why.refused(&s, q, 48);
    gone = s.tree.gone;
    try t.expect(gone.match(why.query(q), 0) != null);
    q.salt = 0;
    try t.expect(gone.match(why.query(q), 0) == null);
    q.salt = null;
    q.namespace = 1;
    try t.expect(gone.match(why.query(q), 0) == null);
    q.namespace = 0;
    q.images = &.{.{ .at = 0, .tokens = 4, .gh = 1, .gw = 1, .hash = 7 }};
    try t.expect(gone.match(why.query(q), 0) == null);
    for (0..128) |i| gone.note(i + 1, 4, 4, .evicted);
    try t.expectEqual(@as(usize, 64), gone.recs.len);
}

test "paged miss why: a shorter refused mark cannot hide a deeper live mismatch" {
    var f: Fake = .{};
    var s = try f.store();
    defer s.deinit();
    const prompt = sequence(96);
    why.refused(&s, r.Query.of(&prompt), 48);
    try t.expect(keep(&s, .of(&prompt), 80));
    var changed = prompt;
    changed[70] = 500;
    const got = try begin(&s, .of(&changed));
    try t.expectEqual(why.Reason.prompt_changed, got.reason);
    try t.expectEqual(@as(u32, 70), got.shared);
}

test "paged miss why: frame row and chunk identities explain refusals, and clear remembers its cause" {
    const prompt = sequence(96);
    var f: Fake = .{};
    var s = try f.store();
    defer s.deinit();
    s.rules.planned = true;
    s.rules.grid = 8;
    try t.expect(keep(&s, .of(&prompt), 48));
    var q: r.Query = .of(&prompt);
    q.frame = 1;
    try t.expectEqual(why.Reason.frame_changed, (try begin(&s, q)).reason);
    q.frame = 0;
    q.namespace = 1;
    try t.expectEqual(why.Reason.rows_changed, (try begin(&s, q)).reason);
    q.namespace = 0;
    q.starts = &.{ 40, 56 };
    try t.expectEqual(why.Reason.off_grid, (try begin(&s, q)).reason);
    q.starts = &.{};
    q.images = &.{.{ .at = 0, .tokens = 4, .gh = 1, .gw = 1, .hash = 7 }};
    try t.expectEqual(why.Reason.image_changed, (try begin(&s, q)).reason);
    _ = s.clear();
    try t.expectEqual(why.Reason.cleared, (try begin(&s, .of(&prompt))).reason);
}
