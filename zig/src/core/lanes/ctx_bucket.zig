//! Deterministic KV-context bucketing so lone and shared pricing adapt to context length identically across TP ranks.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Table = @import("table.zig").Table;

pub const count: usize = 5;

/// Coarse deterministic KV context bucket: 0 (<2K), 1 (2K..8K), 2 (8K..32K), 3 (32K..128K), 4 (>=128K).
pub fn of(pos: u64) u8 {
    if (pos < 2048) return 0;
    if (pos < 8192) return 1;
    if (pos < 32768) return 2;
    if (pos < 131072) return 3;
    return 4;
}

/// Deterministic KV position for one stream from cache_len and context length alone, never wall clock.
pub fn streamPos(s: anytype) u64 {
    return @max(s.cache_len, @as(u64, @intCast(s.context.items.len)));
}

pub fn ofStream(s: anytype) u8 {
    return of(streamPos(s));
}

pub fn ofStreams(streams: anytype) u8 {
    if (streams.len == 0) return 0;
    var sum: u128 = 0;
    for (streams) |s| sum += streamPos(s);
    return of(@intCast(sum / streams.len));
}

pub fn planPos(p: anytype) u64 {
    return @max(p.position, streamPos(p.stream));
}

pub fn ofPlans(plans: anytype) u8 {
    if (plans.len == 0) return 0;
    var sum: u128 = 0;
    for (plans) |p| sum += planPos(p);
    return of(@intCast(sum / plans.len));
}

pub fn bucketFloor(bucket: u8) u64 {
    return switch (bucket) {
        0 => 0,
        1 => 2048,
        2 => 8192,
        3 => 32768,
        else => 131072,
    };
}

pub fn ofWhos(whos: anytype) u8 {
    if (whos.len == 0) return 0;
    var sum: u128 = 0;
    for (whos) |w| sum += w.ctx_pos orelse bucketFloor(w.ctx_bucket);
    return of(@intCast(sum / whos.len));
}

pub fn distance(a: u8, b: u8) u8 {
    return if (a > b) a - b else b - a;
}

fn streamDistance(a: u32, b: usize) usize {
    const x: usize = a;
    return if (x > b) x - b else b - x;
}

/// Non-zero context buckets' tables alongside a Rule's existing bucket-0 Table fields.
pub const ExtraTables = struct {
    tables: [count - 1]Table = @splat(.{}),

    pub fn deinit(t: *ExtraTables, gpa: Allocator) void {
        for (&t.tables) |*slot| slot.deinit(gpa);
    }

    pub fn at(t: *ExtraTables, base: *Table, bucket: u8) *Table {
        if (bucket == 0 or bucket >= count) return base;
        return &t.tables[bucket - 1];
    }

    pub fn nearestGet(t: *const ExtraTables, base: Table, target: u8, drafts: i64) ?f64 {
        var best: ?f64 = null;
        var best_dist: u8 = std.math.maxInt(u8);
        for (0..count) |i| {
            const b: u8 = @intCast(i);
            if (b == target) continue;
            const tab = if (b == 0) base else t.tables[b - 1];
            const val = tab.get(drafts) orelse continue;
            const d = distance(b, target);
            if (d < best_dist) {
                best_dist = d;
                best = val;
            }
        }
        return best;
    }
};

/// Inactive per-bucket tables for a stream's `State.ms` so `State.ms` always holds the active context bucket.
pub const StateTables = struct {
    saved: [count]?Table = @splat(null),

    pub fn deinit(t: *StateTables, gpa: Allocator) void {
        for (&t.saved) |*slot| if (slot.*) |*tab| tab.deinit(gpa);
        t.* = .{};
    }

    pub fn sync(t: *StateTables, active: *?Table, active_bucket: *u8, target: u8) void {
        const b: u8 = if (target < count) target else @intCast(count - 1);
        if (active_bucket.* == b) return;
        const old: u8 = if (active_bucket.* < count) active_bucket.* else 0;
        t.saved[old] = active.*;
        active.* = t.saved[b];
        t.saved[b] = null;
        active_bucket.* = b;
    }

    pub fn select(t: *StateTables, active: *?Table, active_bucket: *u8, target: u8) *Table {
        t.sync(active, active_bucket, target);
        if (active.* == null) active.* = .{};
        return &active.*.?;
    }

    pub fn nearestGet(t: *const StateTables, active: ?Table, active_bucket: u8, target: u8, drafts: i64) ?f64 {
        var best: ?f64 = null;
        var best_dist: u8 = std.math.maxInt(u8);
        for (0..count) |i| {
            const b: u8 = @intCast(i);
            if (b == target) continue;
            const maybe = if (b == active_bucket) active else t.saved[b];
            const tab = maybe orelse continue;
            const val = tab.get(drafts) orelse continue;
            const d = distance(b, target);
            if (d < best_dist) {
                best_dist = d;
                best = val;
            }
        }
        return best;
    }
};

/// Unmeasured width estimate in `ctx_bucket >= 1`: nearest bucket if empty, proportional on 1 point, OLS on 2+.
pub fn estimateCtx(table: Table, fallback_ms: ?f64, family_costs: *const Table, drafts: i64, r: anytype) ?f64 {
    const forward = family_costs.get(drafts + 1) orelse return null;
    const modeled = forward + r.draftHeadMs(drafts);
    var n: usize = 0;
    var sum_d: f64 = 0;
    var sum_e: f64 = 0;
    var single_d: f64 = 0;
    var single_e: f64 = 0;
    for (table.slots, 0..) |slot, idx| {
        const ms = slot orelse continue;
        const fc = family_costs.get(@intCast(idx + 1)) orelse continue;
        const df: f64 = @floatFromInt(idx);
        const ex = ms - fc - r.draftHeadMs(@intCast(idx));
        if (!std.math.isFinite(ex)) continue;
        n += 1;
        sum_d += df;
        sum_e += ex;
        single_d = df;
        single_e = ex;
    }
    if (n == 0) return fallback_ms orelse modeled;
    if (n == 1) {
        const rows: f64 = @floatFromInt(drafts + 1);
        const est = if (single_e > 0.0) modeled + rows * (single_e / (single_d + 1.0)) else modeled + single_e;
        return if (est > 0.0 and std.math.isFinite(est)) est else modeled;
    }
    const nf: f64 = @floatFromInt(n);
    const mean_d = sum_d / nf;
    const mean_e = sum_e / nf;
    var var_d: f64 = 0;
    var cov: f64 = 0;
    for (table.slots, 0..) |slot, idx| {
        const ms = slot orelse continue;
        const fc = family_costs.get(@intCast(idx + 1)) orelse continue;
        const ex = ms - fc - r.draftHeadMs(@intCast(idx));
        if (!std.math.isFinite(ex)) continue;
        const dd = @as(f64, @floatFromInt(idx)) - mean_d;
        var_d += dd * dd;
        cov += dd * (ex - mean_e);
    }
    const slope = if (var_d > 0.0) cov / var_d else 0.0;
    const intercept = mean_e - slope * mean_d;
    const est = modeled + intercept + slope * @as(f64, @floatFromInt(drafts));
    const floor = 0.25 * modeled;
    return if (std.math.isFinite(est)) @max(floor, est) else modeled;
}

/// Nearest overhead entry: exact or closest stream count first, then closest context bucket (first seen on ties).
pub fn nearestOverhead(comptime T: type, list: []const T, streams: usize, bucket: u8) ?T {
    if (list.len == 0) return null;
    var best = list[0];
    var best_s = streamDistance(best.streams, streams);
    var best_c = distance(best.ctx_bucket, bucket);
    for (list[1..]) |o| {
        const ds = streamDistance(o.streams, streams);
        const dc = distance(o.ctx_bucket, bucket);
        if (ds < best_s or (ds == best_s and dc < best_c)) {
            best = o;
            best_s = ds;
            best_c = dc;
        }
    }
    return best;
}

/// Update or insert an overhead entry keyed by `(streams, ctx_bucket)`.
pub fn addOverhead(comptime T: type, gpa: Allocator, list: *std.ArrayList(T), streams: u32, bucket: u8, fixed: f64, head: f64) !void {
    for (list.items) |*o| {
        if (o.streams == streams and o.ctx_bucket == bucket) {
            o.ms = o.ms + 0.2 * (fixed - o.ms);
            o.head = o.head + 0.2 * (head - o.head);
            return;
        }
    }
    try list.append(gpa, .{ .streams = streams, .ctx_bucket = bucket, .ms = fixed, .head = head });
}
