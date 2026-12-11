//! Confidential keeps zero each owned host token copy before its one free, and keep no raw token ids on removal.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const Fake = @import("prompt_cache_fake.zig").Fake;
const t = std.testing;
const a = t.allocator;

/// The testing allocator, with each free's address, length and whether every byte was zero recorded first.
const Recorder = struct {
    frees: [256]Freed = undefined,
    n: usize = 0,
    const Freed = struct { addr: usize, len: usize, zero: bool };

    fn allocator(r: *Recorder) std.mem.Allocator {
        return .{ .ptr = r, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn alloc(_: *anyopaque, n: usize, al: std.mem.Alignment, ra: usize) ?[*]u8 {
        return a.rawAlloc(n, al, ra);
    }
    fn resize(_: *anyopaque, m: []u8, al: std.mem.Alignment, n: usize, ra: usize) bool {
        return a.rawResize(m, al, n, ra);
    }
    fn remap(_: *anyopaque, m: []u8, al: std.mem.Alignment, n: usize, ra: usize) ?[*]u8 {
        return a.rawRemap(m, al, n, ra);
    }
    fn free(ctx: *anyopaque, m: []u8, al: std.mem.Alignment, ra: usize) void {
        const r: *Recorder = @ptrCast(@alignCast(ctx));
        if (r.n < r.frees.len) r.frees[r.n] = .{ .addr = @intFromPtr(m.ptr), .len = m.len, .zero = std.mem.allEqual(u8, m, 0) };
        r.n += 1;
        a.rawFree(m, al, ra);
    }

    /// `tokens`' allocation was freed exactly once since the last reset, all zero exactly when `zero`.
    fn freedOnce(r: *const Recorder, tokens: []const u32, zero: bool) !void {
        try t.expect(r.n <= r.frees.len);
        var count: usize = 0;
        for (r.frees[0..r.n]) |f| if (f.addr == @intFromPtr(tokens.ptr)) {
            count += 1;
            try t.expectEqual(tokens.len * @sizeOf(u32), f.len);
            try t.expectEqual(zero, f.zero);
        };
        try t.expectEqual(@as(usize, 1), count);
    }

    /// `tokens`' allocation was not freed since the last reset.
    fn kept(r: *const Recorder, tokens: []const u32) !void {
        for (r.frees[0..@min(r.n, r.frees.len)]) |f| try t.expect(f.addr != @intFromPtr(tokens.ptr));
    }
};

const p1 = [_]u32{ 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 };
const p2 = [_]u32{ 11, 12, 13, 14, 25, 26, 27, 28, 29, 30 };
const p3 = [_]u32{ 11, 12, 13, 14, 35, 36, 37, 38, 39, 40 };
const q = [_]u32{ 51, 52, 53, 54, 55, 56, 57, 58, 59, 60 };

/// No record in the removal ring holds a token id.
fn ringEmpty(s: *const pc.Store) !void {
    for (s.gone.recs) |r| try t.expect(r.n == 0 and r.last == 0 and r.mid == 0 and r.key == 0);
}

/// Resume `e` from `prompt` (a borrowed request buffer): its `last` becomes a fresh copy of `prompt`.
fn resumeFrom(s: *pc.Store, arena: std.mem.Allocator, prompt: []const u32) !*pc.Entry {
    const e = (try s.lookup(arena, prompt, 4, &.{}, &.{}, &.{})).entry.?;
    s.resumed(e, prompt, true);
    return e;
}

test "prompt_cache wipe: confidential expiry, replacement, eviction, clear and deinit zero each token copy once" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var rec: Recorder = .{};
    var f: Fake = .{ .gpa = a, .at = 4 }; // every keep below is at 4 tokens
    var s = pc.Store.init(rec.allocator(), f.snapshots(), .{ .min_prompt = 0 }, 1000);
    var open = true;
    errdefer if (open) s.deinit();
    s.confide();
    var request = p2; // a request's own buffer: the store copies it and must never wipe it
    // expiry: a deadline past due, collected at the next boundary
    try t.expect(s.keep(&p1, 4, null, &.{}, &.{}));
    const expiring = s.entries.items[0].own;
    try t.expect(s.entries.items[0].last.ptr == expiring.ptr);
    s.entries.items[0].deadline_ms = 1;
    rec.n = 0;
    s.collectExpired();
    try t.expectEqual(@as(usize, 0), s.entries.items.len);
    try rec.freedOnce(expiring, true);
    // replacement: the first resume keeps `own`; the second frees the first separate `last`
    try t.expect(s.keep(&p1, 4, null, &.{}, &.{}));
    const own = s.entries.items[0].own;
    rec.n = 0;
    const e = try resumeFrom(&s, arena.allocator(), &request);
    try rec.kept(own);
    const first = e.last;
    try t.expect(first.ptr != own.ptr);
    rec.n = 0;
    _ = try resumeFrom(&s, arena.allocator(), &p3);
    try rec.freedOnce(first, true);
    try rec.kept(own);
    const second = e.last;
    // eviction: one slot, so another prompt's keep evicts the entry and both of its copies
    s.most = 1;
    rec.n = 0;
    try t.expect(s.keep(&q, 4, null, &.{}, &.{}));
    try rec.freedOnce(own, true);
    try rec.freedOnce(second, true);
    // clear
    const cleared = s.entries.items[0].own;
    rec.n = 0;
    s.clear();
    try t.expectEqual(@as(usize, 0), s.entries.items.len);
    try rec.freedOnce(cleared, true);
    // a refused keep notes no token ids either
    s.hold = true;
    try t.expect(!s.keep(&p1, 4, null, &.{}, &.{}));
    s.hold = false;
    // deinit: an entry with a separate `last` frees both copies zeroed
    try t.expect(s.keep(&p1, 4, null, &.{}, &.{}));
    const kept_own = s.entries.items[0].own;
    const d = try resumeFrom(&s, arena.allocator(), &request);
    const kept_last = d.last;
    try ringEmpty(&s);
    rec.n = 0;
    open = false;
    s.deinit();
    try rec.freedOnce(kept_own, true);
    try rec.freedOnce(kept_last, true);
    try ringEmpty(&s);
    try t.expectEqualSlices(u32, &p2, &request); // the borrowed request buffer is untouched
    try t.expectEqual(@as(usize, 0), f.live);
}

test "prompt_cache wipe: the default store frees token copies as before and names a removal; confide wipes it" {
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    var rec: Recorder = .{};
    var f: Fake = .{ .gpa = a, .at = 4 }; // every keep below is at 4 tokens
    var s = pc.Store.init(rec.allocator(), f.snapshots(), .{ .min_prompt = 0 }, 1000);
    defer s.deinit();
    try t.expect(s.keep(&p1, 4, null, &.{}, &.{}));
    const own = s.entries.items[0].own;
    const e = try resumeFrom(&s, arena.allocator(), &p2);
    const last = e.last;
    rec.n = 0;
    s.clear();
    try rec.freedOnce(own, false); // unchanged default: no wipe
    try rec.freedOnce(last, false);
    var named = false;
    for (s.gone.recs) |r| named = named or (r.n == 4 and r.last == p1[3] and r.mid == p1[2]);
    try t.expect(named); // the default ring still names the removed prefix by two token ids
    s.confide();
    try ringEmpty(&s);
}
