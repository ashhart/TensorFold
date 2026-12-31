//! Whole-prompt unique-row coalescing planner, per-request prefetch tickets, and single-flight dedup state.
const std = @import("std");
const c = std.c;

/// Coalesced pread span cap in rows (64 * 256 B = 16 KiB weights, 64 * 8 B = 512 B scales).
pub const max_run_rows: u64 = 64;
/// Worker pop batch aligned to max_run_rows so contiguous runs are not split across threads.
pub const pop_batch: usize = @intCast(max_run_rows);

/// One coalesced ascending SSD read extent over [min_id, max_id] covering unique_ids[first_unique..][0..count].
pub const Extent = struct {
    first_unique: u32,
    count: u16,
    min_id: i64,
    max_id: i64,
    earliest_pos: u32,
};

/// Whole-prompt deduplicated, extent-coalesced Engram read plan with bit-exact gather mapping.
pub const WholePromptPlan = struct {
    unique_ids: []i64,
    gather_map: []u32,
    extents: []Extent,

    pub fn deinit(self: *WholePromptPlan, gpa: std.mem.Allocator) void {
        gpa.free(self.extents);
        gpa.free(self.gather_map);
        gpa.free(self.unique_ids);
        self.* = .{ .unique_ids = &.{}, .gather_map = &.{}, .extents = &.{} };
    }

    /// Deduplicates all IDs in `idx`, coalesces runs within `run_cap` rows, and orders extents by earliest use.
    pub fn build(gpa: std.mem.Allocator, idx: []const i64, num_rows: u64, run_cap: u64) !WholePromptPlan {
        if (run_cap == 0 or run_cap > max_run_rows) return error.BadEngramPlan;
        for (idx) |raw_id| {
            if (raw_id < 0 or @as(u64, @intCast(raw_id)) >= num_rows) return error.EngramRowOutsideShard;
        }
        if (idx.len == 0) return .{ .unique_ids = &.{}, .gather_map = &.{}, .extents = &.{} };
        if (idx.len > std.math.maxInt(u32)) return error.BadEngramPlan;

        const Pair = struct { id: i64, pos: u32 };
        const pairs = try gpa.alloc(Pair, idx.len);
        defer gpa.free(pairs);
        for (idx, 0..) |raw_id, k| pairs[k] = .{ .id = raw_id, .pos = @intCast(k) };
        std.mem.sortUnstable(Pair, pairs, {}, struct {
            fn less(_: void, a: Pair, b: Pair) bool {
                return if (a.id != b.id) a.id < b.id else a.pos < b.pos;
            }
        }.less);

        var uniq_count: usize = 0;
        for (pairs, 0..) |p, k| if (k == 0 or p.id != pairs[k - 1].id) {
            uniq_count += 1;
        };
        const unique_ids = try gpa.alloc(i64, uniq_count);
        errdefer gpa.free(unique_ids);
        const gather_map = try gpa.alloc(u32, idx.len);
        errdefer gpa.free(gather_map);
        const first_pos = try gpa.alloc(u32, uniq_count);
        defer gpa.free(first_pos);

        var u: usize = 0;
        for (pairs, 0..) |p, k| {
            if (k == 0 or p.id != pairs[k - 1].id) {
                unique_ids[u] = p.id;
                first_pos[u] = p.pos;
                u += 1;
            }
            gather_map[p.pos] = @intCast(u - 1);
        }

        var ext_list: std.ArrayList(Extent) = .empty;
        errdefer ext_list.deinit(gpa);
        var i: usize = 0;
        while (i < unique_ids.len) {
            const id0 = unique_ids[i];
            var max_id = id0;
            var earliest = first_pos[i];
            var j = i + 1;
            while (j < unique_ids.len and (j - i) < run_cap) : (j += 1) {
                const id = unique_ids[j];
                if (@as(u64, @intCast(id - id0)) >= run_cap) break;
                max_id = id;
                if (first_pos[j] < earliest) earliest = first_pos[j];
            }
            try ext_list.append(gpa, .{
                .first_unique = @intCast(i),
                .count = @intCast(j - i),
                .min_id = id0,
                .max_id = max_id,
                .earliest_pos = earliest,
            });
            i = j;
        }
        std.mem.sortUnstable(Extent, ext_list.items, {}, struct {
            fn less(_: void, a: Extent, b: Extent) bool {
                return if (a.earliest_pos != b.earliest_pos) a.earliest_pos < b.earliest_pos else a.min_id < b.min_id;
            }
        }.less);
        return .{
            .unique_ids = unique_ids,
            .gather_map = gather_map,
            .extents = try ext_list.toOwnedSlice(gpa),
        };
    }

    /// Scatters decoded unique rows into `out` in original token order (bit-exact against direct lookup).
    pub fn gatherRows(self: *const WholePromptPlan, unique_rows: []const u16, dim: usize, out: []u16) !void {
        if (dim == 0) return error.BadEngramPlan;
        if (unique_rows.len != (std.math.mul(usize, self.unique_ids.len, dim) catch return error.BadEngramPlan))
            return error.BadEngramPlan;
        if (out.len != (std.math.mul(usize, self.gather_map.len, dim) catch return error.BadEngramPlan))
            return error.BadEngramPlan;
        for (self.gather_map, 0..) |uidx, pos| {
            @memcpy(out[pos * dim ..][0..dim], unique_rows[@as(usize, uidx) * dim ..][0..dim]);
        }
    }
};

/// Per-request prefetch ticket table: completing Request B never cancels Request A queued prefetches.
pub const PrefetchTickets = struct {
    pub const max_active: usize = 64;

    mu: c.pthread_mutex_t = .{},
    next_id: u64 = 1,
    active: [max_active]u64 = @splat(0),

    /// Acquires a unique active ticket (> 0), or 0 when all `max_active` slots are occupied.
    pub fn acquire(self: *PrefetchTickets) u64 {
        _ = c.pthread_mutex_lock(&self.mu);
        defer _ = c.pthread_mutex_unlock(&self.mu);
        for (&self.active) |*slot| {
            if (slot.* == 0) {
                const id = self.next_id;
                self.next_id +%= 1;
                if (self.next_id == 0) self.next_id = 1;
                slot.* = id;
                return id;
            }
        }
        return 0;
    }

    /// Retires only `ticket`; leaves every other active request ticket untouched.
    pub fn complete(self: *PrefetchTickets, ticket: u64) void {
        if (ticket == 0) return;
        _ = c.pthread_mutex_lock(&self.mu);
        defer _ = c.pthread_mutex_unlock(&self.mu);
        for (&self.active) |*slot| {
            if (slot.* == ticket) {
                slot.* = 0;
                return;
            }
        }
    }

    /// True iff `ticket` is a non-zero request ticket that has already been completed.
    pub fn isCanceled(self: *PrefetchTickets, ticket: u64) bool {
        if (ticket == 0) return false;
        _ = c.pthread_mutex_lock(&self.mu);
        defer _ = c.pthread_mutex_unlock(&self.mu);
        for (self.active) |slot| {
            if (slot == ticket) return false;
        }
        return true;
    }

    pub fn activeCount(self: *PrefetchTickets) usize {
        _ = c.pthread_mutex_lock(&self.mu);
        defer _ = c.pthread_mutex_unlock(&self.mu);
        var n: usize = 0;
        for (self.active) |slot| if (slot != 0) {
            n += 1;
        };
        return n;
    }
};

/// Single-flight in-flight SSD row deduplication table: EMPTY -> IN_FLIGHT -> READY / FAILED.
pub const InFlightTable = struct {
    pub const cap: usize = 512;
    const mask: usize = cap - 1;

    pub const State = enum(u8) { empty, in_flight, ready, failed };
    pub const Claim = union(enum) { owner: u64, wait_ready: u64, bypass };

    const Slot = struct {
        state: State = .empty,
        li: u8 = 0,
        waiters: u16 = 0,
        raw_id: i64 = -1,
        epoch: u64 = 0,
    };

    mu: c.pthread_mutex_t = .{},
    cond: c.pthread_cond_t = .{},
    next_epoch: u64 = 1,
    slots: [cap]Slot = @splat(.{}),

    fn hash(li: u8, raw_id: i64) usize {
        const key: u64 = (@as(u64, li) << 48) ^ @as(u64, @bitCast(raw_id));
        return @intCast((key *% 0x9E3779B97F4A7C15) >> (64 - 9));
    }

    /// Claims `(li, raw_id)` as single-flight owner, joins as waiter if in-flight, or bypasses when full.
    pub fn claim(self: *InFlightTable, li: u8, raw_id: i64) Claim {
        _ = c.pthread_mutex_lock(&self.mu);
        defer _ = c.pthread_mutex_unlock(&self.mu);
        const h = hash(li, raw_id);
        var first_empty: ?usize = null;
        for (0..cap) |step| {
            const idx = (h + step) & mask;
            const s = &self.slots[idx];
            if (s.state == .in_flight and s.li == li and s.raw_id == raw_id) {
                s.waiters +|= 1;
                return .{ .wait_ready = s.epoch };
            }
            if (s.state == .empty and first_empty == null) first_empty = idx;
        }
        const dst = first_empty orelse return .bypass;
        const ep = self.next_epoch;
        self.next_epoch +%= 1;
        if (self.next_epoch == 0) self.next_epoch = 1;
        self.slots[dst] = .{ .state = .in_flight, .li = li, .waiters = 0, .raw_id = raw_id, .epoch = ep };
        return .{ .owner = ep };
    }

    /// Completes an owned single-flight read, waking all waiters; reclaims slot when no waiters remain.
    pub fn finish(self: *InFlightTable, li: u8, raw_id: i64, epoch: u64, ok: bool) void {
        _ = c.pthread_mutex_lock(&self.mu);
        defer _ = c.pthread_mutex_unlock(&self.mu);
        const h = hash(li, raw_id);
        for (0..cap) |step| {
            const idx = (h + step) & mask;
            const s = &self.slots[idx];
            if (s.state == .in_flight and s.li == li and s.raw_id == raw_id and s.epoch == epoch) {
                if (s.waiters == 0) {
                    s.* = .{};
                } else {
                    s.state = if (ok) .ready else .failed;
                    _ = c.pthread_cond_broadcast(&self.cond);
                }
                return;
            }
        }
    }

    /// Waits for `(li, raw_id, epoch)` claimed via `.wait_ready`; returns true on READY, false on FAILED.
    pub fn waitDone(self: *InFlightTable, li: u8, raw_id: i64, epoch: u64) bool {
        _ = c.pthread_mutex_lock(&self.mu);
        defer _ = c.pthread_mutex_unlock(&self.mu);
        const h = hash(li, raw_id);
        while (true) {
            for (0..cap) |step| {
                const idx = (h + step) & mask;
                const s = &self.slots[idx];
                if (s.state != .empty and s.li == li and s.raw_id == raw_id and s.epoch == epoch) {
                    if (s.state == .in_flight) {
                        _ = c.pthread_cond_wait(&self.cond, &self.mu);
                        break;
                    }
                    const ok = s.state == .ready;
                    if (s.waiters > 0) s.waiters -= 1;
                    if (s.waiters == 0) s.* = .{};
                    return ok;
                }
            } else return true;
        }
    }

    pub fn activeCount(self: *InFlightTable) usize {
        _ = c.pthread_mutex_lock(&self.mu);
        defer _ = c.pthread_mutex_unlock(&self.mu);
        var n: usize = 0;
        for (self.slots) |s| if (s.state != .empty) {
            n += 1;
        };
        return n;
    }
};

test "dsv41 engram safetensors: whole-prompt plan coalesces <=64-row runs and gathers bit-exact rows" {
    const a = std.testing.allocator;
    // Two chunks with cross-chunk duplicates and adjacent IDs spanning [10..73] (64 rows) and [200..260].
    const idx = [_]i64{ 205, 10, 260, 73, 10, 200, 12, 74, 205, 75 };
    var plan = try WholePromptPlan.build(a, &idx, 512, max_run_rows);
    defer plan.deinit(a);

    try std.testing.expectEqual(@as(usize, 64), pop_batch);
    try std.testing.expectEqual(@as(usize, 8), plan.unique_ids.len);
    // Extents: [200,205,260] (earliest 0), [10,12,73] (span 64 rows, earliest 1), [74,75] (earliest 7).
    try std.testing.expectEqual(@as(usize, 3), plan.extents.len);
    try std.testing.expectEqual(@as(i64, 200), plan.extents[0].min_id);
    try std.testing.expectEqual(@as(i64, 260), plan.extents[0].max_id);
    try std.testing.expectEqual(@as(u32, 0), plan.extents[0].earliest_pos);
    try std.testing.expectEqual(@as(i64, 10), plan.extents[1].min_id);
    try std.testing.expectEqual(@as(i64, 73), plan.extents[1].max_id);
    try std.testing.expectEqual(@as(u16, 3), plan.extents[1].count);
    try std.testing.expectEqual(@as(i64, 74), plan.extents[2].min_id);
    try std.testing.expectEqual(@as(i64, 75), plan.extents[2].max_id);

    const dim: usize = 32;
    const unique_rows = try a.alloc(u16, plan.unique_ids.len * dim);
    defer a.free(unique_rows);
    for (plan.unique_ids, 0..) |id, u| {
        for (0..dim) |d| unique_rows[u * dim + d] = @truncate(@as(u64, @intCast(id)) * 131 + d);
    }
    const got = try a.alloc(u16, idx.len * dim);
    defer a.free(got);
    try plan.gatherRows(unique_rows, dim, got);
    for (idx, 0..) |id, k| {
        for (0..dim) |d| {
            const want: u16 = @truncate(@as(u64, @intCast(id)) * 131 + d);
            try std.testing.expectEqual(want, got[k * dim + d]);
        }
    }
    // Fail-closed on negative, out-of-range, or invalid run cap.
    try std.testing.expectError(error.EngramRowOutsideShard, WholePromptPlan.build(a, &.{-1}, 512, max_run_rows));
    try std.testing.expectError(error.EngramRowOutsideShard, WholePromptPlan.build(a, &.{512}, 512, max_run_rows));
    try std.testing.expectError(error.BadEngramPlan, WholePromptPlan.build(a, &.{1}, 512, 0));
    try std.testing.expectError(error.BadEngramPlan, WholePromptPlan.build(a, &.{1}, 512, max_run_rows + 1));
}

test "dsv41 engram safetensors: per-request prefetch tickets isolate completion across concurrent requests" {
    var tickets: PrefetchTickets = .{};
    const t_a = tickets.acquire();
    const t_b = tickets.acquire();
    try std.testing.expect(t_a != 0 and t_b != 0 and t_a != t_b);
    try std.testing.expectEqual(@as(usize, 2), tickets.activeCount());
    try std.testing.expect(!tickets.isCanceled(t_a));
    try std.testing.expect(!tickets.isCanceled(t_b));
    // Request B completing must never cancel Request A queued prefetches.
    tickets.complete(t_b);
    try std.testing.expect(tickets.isCanceled(t_b));
    try std.testing.expect(!tickets.isCanceled(t_a));
    try std.testing.expectEqual(@as(usize, 1), tickets.activeCount());
    tickets.complete(t_a);
    try std.testing.expect(tickets.isCanceled(t_a));
    try std.testing.expectEqual(@as(usize, 0), tickets.activeCount());
    try std.testing.expect(!tickets.isCanceled(0));
}

test "dsv41 engram safetensors: single-flight InFlightTable coalesces concurrent readers and wakes on ready/fail" {
    var tbl: InFlightTable = .{};
    const ep1 = switch (tbl.claim(1, 42)) {
        .owner => |ep| ep,
        else => return error.TestUnexpectedResult,
    };
    try std.testing.expectEqual(@as(usize, 1), tbl.activeCount());
    const WaitCtx = struct {
        tbl: *InFlightTable,
        li: u8,
        id: i64,
        got_wait: bool = false,
        ok: bool = false,
        done: std.atomic.Value(bool) = .init(false),
        fn run(ctx: *@This()) void {
            defer ctx.done.store(true, .release);
            switch (ctx.tbl.claim(ctx.li, ctx.id)) {
                .wait_ready => |ep| {
                    ctx.got_wait = true;
                    ctx.ok = ctx.tbl.waitDone(ctx.li, ctx.id, ep);
                },
                else => {},
            }
        }
    };
    var w1: WaitCtx = .{ .tbl = &tbl, .li = 1, .id = 42 };
    var w2: WaitCtx = .{ .tbl = &tbl, .li = 1, .id = 42 };
    const th1 = try std.Thread.spawn(.{}, WaitCtx.run, .{&w1});
    const th2 = try std.Thread.spawn(.{}, WaitCtx.run, .{&w2});
    for (0..200_000) |_| {
        _ = c.pthread_mutex_lock(&tbl.mu);
        var waiters: u16 = 0;
        for (tbl.slots) |s| if (s.state == .in_flight and s.li == 1 and s.raw_id == 42) {
            waiters = s.waiters;
        };
        _ = c.pthread_mutex_unlock(&tbl.mu);
        if (waiters == 2 or (w1.done.load(.acquire) and w2.done.load(.acquire))) break;
        std.Thread.yield() catch {};
    }
    tbl.finish(1, 42, ep1, true);
    th1.join();
    th2.join();
    try std.testing.expect(w1.got_wait and w1.ok);
    try std.testing.expect(w2.got_wait and w2.ok);
    try std.testing.expectEqual(@as(usize, 0), tbl.activeCount());

    const ep2 = switch (tbl.claim(0, 99)) {
        .owner => |ep| ep,
        else => return error.TestUnexpectedResult,
    };
    var wf: WaitCtx = .{ .tbl = &tbl, .li = 0, .id = 99 };
    const thf = try std.Thread.spawn(.{}, WaitCtx.run, .{&wf});
    for (0..200_000) |_| {
        _ = c.pthread_mutex_lock(&tbl.mu);
        var waiters: u16 = 0;
        for (tbl.slots) |s| if (s.state == .in_flight and s.li == 0 and s.raw_id == 99) {
            waiters = s.waiters;
        };
        _ = c.pthread_mutex_unlock(&tbl.mu);
        if (waiters == 1 or wf.done.load(.acquire)) break;
        std.Thread.yield() catch {};
    }
    tbl.finish(0, 99, ep2, false);
    thf.join();
    try std.testing.expect(wf.got_wait and !wf.ok);
    try std.testing.expectEqual(@as(usize, 0), tbl.activeCount());
}
