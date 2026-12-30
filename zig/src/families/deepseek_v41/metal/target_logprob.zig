//! Raw-logit rows for the Metal target: the head's f32 logits are already on the host, so rows run CPU top-k.
const std = @import("std");
const c = std.c;
const host = @import("dsv41");
const lanes = host.lanes;
const Row = lanes.logprob.Row;
const iface = host.iface;

pub const max_workers: usize = 15;
pub const parallel_min_vocab: usize = 4096;

const Batch = struct {
    lg: []const f32,
    r0: usize,
    v: usize,
    picks: []const u32,
    k: u8,
    ranked: bool = false,
    out: []Row,
    next: usize = 1,
    inflight: usize = 0,
};

/// Persistent worker pool for multi-row decode and prompt-scoring `f32Row` / `rankedF32Row` evaluations.
pub const Pool = struct {
    mutex: c.pthread_mutex_t = .{},
    work_cond: c.pthread_cond_t = .{},
    done_cond: c.pthread_cond_t = .{},
    batch: ?*Batch = null,
    stop: bool = false,
    count: usize = 0,
    threads: [max_workers]?std.Thread = @splat(null),

    pub fn init(a: std.mem.Allocator) !*Pool {
        const p = try a.create(Pool);
        p.* = .{};
        const cpus = std.Thread.getCpuCount() catch 4;
        const want = @min(max_workers, cpus -| 1);
        for (0..want) |i| {
            if (std.Thread.spawn(.{ .stack_size = 256 * 1024 }, workerMain, .{p})) |th| {
                p.threads[i] = th;
                p.count += 1;
            } else |_| break;
        }
        return p;
    }

    pub fn deinit(p: *Pool, a: std.mem.Allocator) void {
        _ = c.pthread_mutex_lock(&p.mutex);
        p.stop = true;
        _ = c.pthread_cond_broadcast(&p.work_cond);
        _ = c.pthread_mutex_unlock(&p.mutex);
        for (&p.threads) |*th| if (th.*) |t| {
            t.join();
            th.* = null;
        };
        a.destroy(p);
    }

    fn computeOne(b: *const Batch, r: usize) void {
        const slice = b.lg[(b.r0 + r) * b.v ..][0..b.v];
        b.out[r] = if (b.ranked)
            lanes.logprob.rankedF32Row(slice, b.picks[r], b.k)
        else
            lanes.logprob.f32Row(slice, b.picks[r], b.k);
    }

    fn workerMain(p: *Pool) void {
        while (true) {
            _ = c.pthread_mutex_lock(&p.mutex);
            while (!p.stop and (p.batch == null or p.batch.?.next >= p.batch.?.picks.len)) {
                _ = c.pthread_cond_wait(&p.work_cond, &p.mutex);
            }
            if (p.stop) {
                _ = c.pthread_mutex_unlock(&p.mutex);
                return;
            }
            const b = p.batch.?;
            const r = b.next;
            b.next += 1;
            b.inflight += 1;
            _ = c.pthread_mutex_unlock(&p.mutex);
            computeOne(b, r);
            _ = c.pthread_mutex_lock(&p.mutex);
            b.inflight -= 1;
            if (b.inflight == 0 and b.next >= b.picks.len) _ = c.pthread_cond_broadcast(&p.done_cond);
            _ = c.pthread_mutex_unlock(&p.mutex);
        }
    }

    pub fn run(p: *Pool, lg: []const f32, r0: usize, V: usize, picks: []const u32, k: u8, ranked: bool, out: []Row) void {
        std.debug.assert(out.len == picks.len);
        if (picks.len == 0) return;
        var b = Batch{ .lg = lg, .r0 = r0, .v = V, .picks = picks, .k = k, .ranked = ranked, .out = out };
        if (picks.len == 1 or p.count == 0 or V < parallel_min_vocab) {
            for (0..picks.len) |r| computeOne(&b, r);
            return;
        }
        _ = c.pthread_mutex_lock(&p.mutex);
        while (p.batch != null) _ = c.pthread_cond_wait(&p.done_cond, &p.mutex);
        p.batch = &b;
        if (picks.len - 1 <= 4) {
            for (0..picks.len - 1) |_| _ = c.pthread_cond_signal(&p.work_cond);
        } else _ = c.pthread_cond_broadcast(&p.work_cond);
        _ = c.pthread_mutex_unlock(&p.mutex);

        computeOne(&b, 0);

        _ = c.pthread_mutex_lock(&p.mutex);
        while (b.next < b.picks.len) {
            const r = b.next;
            b.next += 1;
            _ = c.pthread_mutex_unlock(&p.mutex);
            computeOne(&b, r);
            _ = c.pthread_mutex_lock(&p.mutex);
        }
        while (b.inflight > 0) _ = c.pthread_cond_wait(&p.done_cond, &p.mutex);
        p.batch = null;
        _ = c.pthread_cond_broadcast(&p.done_cond);
        _ = c.pthread_mutex_unlock(&p.mutex);
    }
};

fn getOrInitPool(a: std.mem.Allocator, slot: *?*Pool) ?*Pool {
    if (slot.*) |p| return p;
    slot.* = Pool.init(a) catch return null;
    return slot.*;
}

/// Fill `row` with the logits' row for `choice`; a missing head snapshot is the generic target's own error.
pub fn promptRow(row: ?*Row, k: u8, logits: []const f32, choice: u32) !void {
    const r = row orelse return;
    if (logits.len == 0) return error.LogprobsNoHeadSnapshot;
    r.* = lanes.logprob.f32Row(logits, choice, k);
}

/// One row a decode step: `picks[r]`'s row from the window's logits at row `r0 + r`, `V` a row.
pub fn fill(lg: []const f32, r0: usize, V: usize, picks: []const u32, k: u8, out: []Row) void {
    for (picks, 0..) |pick, r| out[r] = lanes.logprob.f32Row(lg[(r0 + r) * V ..][0..V], pick, k);
}

/// `fill` over `Target`'s lazily-started persistent worker pool (`0`-ULP identical to `lanes.logprob.f32Row`).
pub fn fillPool(a: std.mem.Allocator, slot: *?*Pool, lg: []const f32, r0: usize, V: usize, picks: []const u32, k: u8, out: []Row) void {
    if (picks.len >= 2 and V >= parallel_min_vocab) {
        if (getOrInitPool(a, slot)) |p| return p.run(lg, r0, V, picks, k, false, out);
    }
    fill(lg, r0, V, picks, k, out);
}

/// Ranked prompt-scoring rows (`lanes.logprob.rankedF32Row`) evaluated in parallel over `Target`'s worker pool.
pub fn rankedRowsPool(a: std.mem.Allocator, slot: *?*Pool, lg: []const f32, r0: usize, V: usize, picks: []const u32, k: u8, out: []Row) void {
    if (picks.len >= 2 and V >= parallel_min_vocab) {
        if (getOrInitPool(a, slot)) |p| return p.run(lg, r0, V, picks, k, true, out);
    }
    for (picks, 0..) |pick, r| out[r] = lanes.logprob.rankedF32Row(lg[(r0 + r) * V ..][0..V], pick, k);
}

/// A window segment's rows: the host gives one a token when it asks for rows, and none when it does not.
pub fn windowRows(lg: []const f32, r0: usize, V: usize, g: iface.Segment, picks: []const u32) !void {
    if (g.logrows.len != (if (g.logprobs != null) g.tokens.len else 0)) return error.LogprobRow;
    const k = g.logprobs orelse return;
    fill(lg, r0, V, picks, k, g.logrows);
}

/// `windowRows` accelerated across `Target`'s lazily-started persistent worker pool when `n >= 2` and `V >= 4096`.
pub fn windowRowsPool(a: std.mem.Allocator, slot: *?*Pool, lg: []const f32, r0: usize, V: usize, g: iface.Segment, picks: []const u32) !void {
    if (g.logrows.len != (if (g.logprobs != null) g.tokens.len else 0)) return error.LogprobRow;
    const k = g.logprobs orelse return;
    fillPool(a, slot, lg, r0, V, picks, k, g.logrows);
}

test "a prompt row is the f32 top-k of the head's logits, and an empty head is refused" {
    var l: [24]f32 = undefined;
    for (&l, 0..) |*w, i| w.* = @floatFromInt(i % 5);
    var row: Row = undefined;
    try promptRow(&row, 20, &l, 3);
    const want = lanes.logprob.f32Row(&l, 3, 20);
    try std.testing.expectEqual(want.logprob, row.logprob);
    try std.testing.expectEqual(want.count, row.count);
    try std.testing.expectEqualSlices(u32, want.ids[0..want.count], row.ids[0..row.count]);
    try std.testing.expectError(error.LogprobsNoHeadSnapshot, promptRow(&row, 20, &.{}, 0));
    try promptRow(null, 20, &l, 0); // no row asked for: nothing to do
}

test "window rows and persistent parallel Pool match serial f32Row and rankedF32Row bit-for-bit" {
    const a = std.testing.allocator;
    var lg_small: [4 * 32]f32 = undefined;
    for (&lg_small, 0..) |*w, i| w.* = @floatFromInt((i * 3) % 7);
    var out_small: [4]Row = undefined;
    const picks_small = [_]u32{ 2, 5, 9, 14 };
    fill(&lg_small, 0, 32, &picks_small, 20, &out_small);
    for (out_small, 0..) |r, i| {
        const want = lanes.logprob.f32Row(lg_small[i * 32 ..][0..32], picks_small[i], 20);
        try std.testing.expectEqual(@as(u32, @bitCast(want.logprob)), @as(u32, @bitCast(r.logprob)));
        try std.testing.expectEqualSlices(u32, want.ids[0..want.count], r.ids[0..r.count]);
    }

    const V: usize = 4352;
    const R: usize = 16;
    const lg = try a.alloc(f32, R * V);
    defer a.free(lg);
    var rng = std.Random.DefaultPrng.init(0x5150);
    for (lg, 0..) |*w, i| w.* = if (i % 257 == 0) 7.5 else (rng.random().float(f32) - 0.5) * 24.0;
    lg[3 * V + 17] = -0.0;
    lg[3 * V + 18] = 0.0;
    var picks: [R]u32 = undefined;
    for (&picks, 0..) |*p, i| p.* = @intCast((i * 313 + 7) % V);

    var pool_slot: ?*Pool = null;
    defer if (pool_slot) |p| p.deinit(a);
    for ([_]usize{ 1, 2, 5, 8, 16 }) |rows| {
        var want: [R]Row = undefined;
        var got: [R]Row = undefined;
        fill(lg, 0, V, picks[0..rows], 5, want[0..rows]);
        fillPool(a, &pool_slot, lg, 0, V, picks[0..rows], 5, got[0..rows]);
        for (0..rows) |r| {
            try std.testing.expectEqual(want[r].token, got[r].token);
            try std.testing.expectEqual(want[r].count, got[r].count);
            try std.testing.expectEqual(@as(u32, @bitCast(want[r].logprob)), @as(u32, @bitCast(got[r].logprob)));
            try std.testing.expectEqualSlices(u32, want[r].ids[0..want[r].count], got[r].ids[0..got[r].count]);
            for (0..want[r].count) |j| {
                try std.testing.expectEqual(@as(u32, @bitCast(want[r].logprobs[j])), @as(u32, @bitCast(got[r].logprobs[j])));
            }
        }
        rankedRowsPool(a, &pool_slot, lg, 0, V, picks[0..rows], 5, got[0..rows]);
        for (0..rows) |r| {
            const rw = lanes.logprob.rankedF32Row(lg[r * V ..][0..V], picks[r], 5);
            try std.testing.expectEqual(rw.rank, got[r].rank);
            try std.testing.expectEqual(@as(u32, @bitCast(rw.logprob)), @as(u32, @bitCast(got[r].logprob)));
            try std.testing.expectEqualSlices(u32, rw.ids[0..rw.count], got[r].ids[0..got[r].count]);
        }
    }
    try std.testing.expect(pool_slot != null);
}
