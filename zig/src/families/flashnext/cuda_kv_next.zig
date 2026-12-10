//! The page ids a Flash Next lane open takes: its state ids first (a run, or pieces), then the free stack's next.
const std = @import("std");
const kv = @import("core").kv_pool;

/// Free ids in [from, to): those an open takes for its state before its pages.
pub const Held = struct {
    from: u32,
    to: u32,

    pub fn has(h: Held, id: u32) bool {
        return id >= h.from and id < h.to;
    }
};

/// Free ids an open of `k` state pages takes first: its run, or takeState's k highest; empty: none.
pub fn stateIds(pool: *const kv.Pool, k: usize, pieced: bool) Held {
    if (k == 0) return .{ .from = 0, .to = 0 };
    if (pieced) return .{ .from = kv.pieces.nthHighest(pool.free[0..pool.nfree], k), .to = std.math.maxInt(u32) };
    const r = pool.findRun(k) orelse return .{ .from = 0, .to = 0 };
    return .{ .from = r, .to = r + @as(u32, @intCast(k)) };
}

/// The page ids the free stack hands an open out next, past the state ids `held` it takes first, into `out`.
pub fn nextPages(pool: *const kv.Pool, held: Held, out: []u32) []u32 {
    var n: usize = 0;
    var i = pool.nfree;
    while (i > 0 and n < out.len) {
        i -= 1;
        const id = pool.free[i];
        if (held.has(id)) continue;
        out[n] = id;
        n += 1;
    }
    return out[0..n];
}

test "mapped ahead: the pages the free stack hands out next, page 0 first, then past the ones held" {
    var pool = try kv.Pool.init(std.testing.allocator, 64, 4096);
    defer pool.deinit();
    var out: [100]u32 = undefined;
    const none = stateIds(&pool, 0, false);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3 }, nextPages(&pool, none, out[0..4]));
    var held: [5]u32 = undefined;
    try std.testing.expect(pool.hold(&held));
    // what a keep leaves next
    try std.testing.expectEqualSlices(u32, &.{ 5, 6, 7, 8 }, nextPages(&pool, none, out[0..4]));
    for (held) |id| pool.release(id);
    try std.testing.expectEqual(@as(usize, 64), nextPages(&pool, none, &out).len);
    try std.testing.expect(pool.idle());
}

test "mapped ahead: after a close the next pages are the freed and fresh ones, never the run the next open claims" {
    var pool = try kv.Pool.init(std.testing.allocator, 64, 4096);
    defer pool.deinit();
    var l: kv.Lease = .{};
    try pool.promise(&l, 4 + 5);
    const run = pool.claimRun(&l, 4).?;
    for (0..5) |_| _ = try pool.take(&l);
    var held: [3]u32 = undefined;
    try std.testing.expect(pool.hold(&held)); // a keep's pages
    pool.releaseRun(run, 4); // close: the run back, then the lane's pages
    pool.finish(&l);
    var out: [8]u32 = undefined;
    const next = nextPages(&pool, stateIds(&pool, 4, false), &out);
    for (next) |id| try std.testing.expect(id < run); // the run the next open claims again is no page it is handed
    try std.testing.expect(std.mem.indexOfScalar(u32, next, 8) != null); // the first fresh page past the keep's
    for (held) |id| pool.release(id);
}
