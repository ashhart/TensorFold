//! Exact-count, exact-context, exact-mode shared prices: an independent plain option beside the drafted curve.
const std = @import("std");
const Allocator = std.mem.Allocator;
const ctx = @import("ctx_bucket.zig");
pub const every: u64 = 64;
pub const re_every: u64 = 2;
pub const stale: u64 = 256;
/// An unpriced round this many times its load-time forward runs on the table's prices well past the clock.
pub const over_table: f64 = 2;
const Point = struct { residual: f64, rows: f64, head: f64 = 0, at: u64 };
const Work = struct { tokens: f64, ms: f64, samples: u8, at: u64 };
const work_samples = 4;
const Bucket = struct {
    streams: usize,
    ctx_bucket: u8 = 0,
    sampled: bool,
    rounds: u64 = 0,
    last_probe: u64 = 0,
    trials: u64 = 0, // completed all-plain trials, the first a warm-up when no context bucket is calibrated yet
    plain: ?Point = null,
    draft: ?Point = null,
    work: ?Work = null,
    over: bool = false, // a round with no plain price took `over_table` times its load-time forward
};
pub const Price = struct { plain: f64, fixed: f64, row: f64, head: f64 = 0 };

pub const Prices = struct {
    buckets: std.ArrayList(Bucket) = .empty,

    pub fn deinit(p: *Prices, a: Allocator) void {
        p.buckets.deinit(a);
    }

    fn find(p: *const Prices, streams: usize, ctx_bucket: u8, sampled: bool) ?usize {
        for (p.buckets.items, 0..) |b, i| {
            if (b.streams == streams and b.ctx_bucket == ctx_bucket and b.sampled == sampled) return i;
        }
        return null;
    }

    fn get(p: *Prices, a: Allocator, streams: usize, ctx_bucket: u8, sampled: bool) !*Bucket {
        if (p.find(streams, ctx_bucket, sampled)) |i| return &p.buckets.items[i];
        try p.buckets.append(a, .{ .streams = streams, .ctx_bucket = ctx_bucket, .sampled = sampled });
        return &p.buckets.items[p.buckets.items.len - 1];
    }

    fn hasCalibrated(p: *const Prices, streams: usize, sampled: bool) bool {
        for (p.buckets.items) |b| {
            if (b.streams == streams and b.sampled == sampled and b.plain != null) return true;
        }
        return false;
    }

    fn nearestCalibrated(p: *const Prices, streams: usize, ctx_bucket: u8, sampled: bool, block: bool) ?*const Bucket {
        if (p.find(streams, ctx_bucket, sampled)) |i| {
            const exact = &p.buckets.items[i];
            if (block) if (exact.draft) |v| if (exact.rounds -| v.at >= stale) return null;
            if (exact.plain != null) return exact;
        }
        var best: ?*const Bucket = null;
        var best_dist: u8 = std.math.maxInt(u8);
        for (p.buckets.items) |*b| {
            if (b.streams != streams or b.sampled != sampled or b.plain == null) continue;
            const d = ctx.distance(b.ctx_bucket, ctx_bucket);
            if (d < best_dist or (d == best_dist and best != null and b.ctx_bucket < best.?.ctx_bucket)) {
                best_dist = d;
                best = b;
            }
        }
        if (best) |b| {
            if (block) if (b.draft) |v| if (b.rounds -| v.at >= stale) return null;
        }
        return best;
    }

    /// A missing or stale plain price earns a trial 64 rounds apart (or fast on a new bucket / marked count).
    pub fn due(p: *Prices, a: Allocator, streams: usize, sampled: bool) !bool {
        return p.dueFor(a, streams, 0, sampled);
    }

    pub fn dueFor(p: *Prices, a: Allocator, streams: usize, ctx_bucket: u8, sampled: bool) !bool {
        const warm = p.hasCalibrated(streams, sampled);
        const b = try p.get(a, streams, ctx_bucket, sampled);
        const next = b.rounds +| 1;
        const old = if (b.plain) |v| next -| v.at >= stale else true;
        // the kept trial must follow a completed warm-up: a selected trial that never completed waits `every`
        const early = b.plain == null and b.over and (b.last_probe == 0 or (b.trials == 1 and b.last_probe == b.rounds));
        const fast = b.plain == null and b.trials < 2 and warm;
        const gap = if (fast) re_every else every;
        return old and (early or next -| b.last_probe >= gap);
    }

    /// A round of a count with no plain price that takes `over_table` times its load-time forward marks the count.
    pub fn observeTable(p: *Prices, a: Allocator, streams: usize, sampled: bool, ms: f64, forward: f64) !void {
        return p.observeTableFor(a, streams, 0, sampled, ms, forward);
    }

    pub fn observeTableFor(p: *Prices, a: Allocator, streams: usize, ctx_bucket: u8, sampled: bool, ms: f64, forward: f64) !void {
        const b = try p.get(a, streams, ctx_bucket, sampled);
        if (b.plain == null and ms >= over_table * forward) b.over = true;
    }

    /// Spend the trial's spacing when it is selected, even if its forward width cannot be measured.
    pub fn probed(p: *Prices, a: Allocator, streams: usize, sampled: bool) !void {
        return p.probedFor(a, streams, 0, sampled);
    }

    pub fn probedFor(p: *Prices, a: Allocator, streams: usize, ctx_bucket: u8, sampled: bool) !void {
        const b = try p.get(a, streams, ctx_bucket, sampled);
        b.last_probe = b.rounds +| 1;
    }

    /// No drafting round moves the plain point; a count's first plain trial is a warm-up, each later one replaces it.
    pub fn observe(p: *Prices, a: Allocator, streams: usize, rows: u64, residual: f64, sampled: bool, plain: bool, calibration: bool) !void {
        return p.observeHeadFor(a, streams, 0, rows, residual, 0, sampled, plain, calibration);
    }

    pub fn observeFor(p: *Prices, a: Allocator, streams: usize, ctx_bucket: u8, rows: u64, residual: f64, sampled: bool, plain: bool, calibration: bool) !void {
        return p.observeHeadFor(a, streams, ctx_bucket, rows, residual, 0, sampled, plain, calibration);
    }

    pub fn observeHead(p: *Prices, a: Allocator, streams: usize, rows: u64, residual: f64, head: f64, sampled: bool, plain: bool, calibration: bool) !void {
        return p.observeHeadFor(a, streams, 0, rows, residual, head, sampled, plain, calibration);
    }

    pub fn observeHeadFor(p: *Prices, a: Allocator, streams: usize, ctx_bucket: u8, rows: u64, residual: f64, head: f64, sampled: bool, plain: bool, calibration: bool) !void {
        const warm = p.hasCalibrated(streams, sampled);
        const b = try p.get(a, streams, ctx_bucket, sampled);
        b.rounds +|= 1;
        if (calibration) b.last_probe = b.rounds;
        const trial = calibration and plain and rows == streams;
        if (trial) b.trials +|= 1;
        if (!std.math.isFinite(residual)) return;
        const point: Point = .{ .residual = residual, .rows = @floatFromInt(rows), .head = head, .at = b.rounds };
        if (trial) {
            if (b.trials > 1 or warm) b.plain = point;
        } else if (plain and rows == streams) {
            blend(&b.plain, point);
        } else if (rows > streams) {
            // A drafted point no drafted round refreshed for `stale` rounds is replaced, not blended onto.
            if (b.draft) |v| if (b.rounds -| v.at >= stale) {
                b.draft = null;
            };
            blend(&b.draft, point);
        }
    }

    /// The exact cohort's completed greedy token work. The round price must already have been observed.
    pub fn observeWork(p: *Prices, streams: usize, ctx_bucket: u8, committed: u64, ms: f64) void {
        if (committed == 0 or !(ms > 0) or !std.math.isFinite(ms)) return;
        const i = p.find(streams, ctx_bucket, false) orelse return;
        const b = &p.buckets.items[i];
        if (b.plain == null) return;
        const tokens: f64 = @floatFromInt(committed);
        if (b.work) |*w| if (b.rounds -| w.at < stale) {
            w.tokens += 0.25 * (tokens - w.tokens);
            w.ms += 0.25 * (ms - w.ms);
            w.samples +|= 1;
            w.at = b.rounds;
            return;
        };
        b.work = .{ .tokens = tokens, .ms = ms, .samples = 1, .at = b.rounds };
    }

    /// A measured value for one millisecond of shared verification, in committed output tokens.
    pub fn verifyWorkRate(p: *const Prices, streams: usize, ctx_bucket: u8) ?f64 {
        const i = p.find(streams, ctx_bucket, false) orelse return null;
        const b = &p.buckets.items[i];
        const w = b.work orelse return null;
        if (w.samples < work_samples or b.rounds -| w.at >= stale) return null;
        const rate = w.tokens / w.ms;
        return if (rate > 0 and std.math.isFinite(rate)) rate else null;
    }

    /// Until a plain round is measured, leave the existing allocator and its draft ranking in charge.
    pub fn blockPrice(p: *const Prices, streams: usize, sampled: bool, fixed: f64, head: f64, row: f64) ?Price {
        return p.blockPriceFor(streams, 0, sampled, fixed, head, row);
    }

    pub fn blockPriceFor(p: *const Prices, streams: usize, ctx_bucket: u8, sampled: bool, fixed: f64, head: f64, row: f64) ?Price {
        const b = p.nearestCalibrated(streams, ctx_bucket, sampled, true) orelse return null;
        const plain = b.plain.?;
        const draft = b.draft;
        return .{ .plain = plain.residual, .fixed = if (draft) |v| v.residual else fixed, .row = row, .head = if (draft) |v| v.head else head };
    }

    /// Copy and chained-head models keep the measured row feedback, head steps priced apart, until it goes `stale`.
    pub fn price(p: *const Prices, streams: usize, sampled: bool, row: f64) ?Price {
        return p.priceFor(streams, 0, sampled, row);
    }

    pub fn priceFor(p: *const Prices, streams: usize, ctx_bucket: u8, sampled: bool, row: f64) ?Price {
        const b = p.nearestCalibrated(streams, ctx_bucket, sampled, false) orelse return null;
        const plain = b.plain.?;
        var out: Price = .{ .plain = plain.residual, .fixed = plain.residual, .row = row };
        if (b.draft) |draft| if (draft.rows > plain.rows and b.rounds -| draft.at < stale) {
            out.row = @max(0, (draft.residual - plain.residual) / (draft.rows - plain.rows));
        };
        return out;
    }
};

fn blend(to: *?Point, v: Point) void {
    if (to.*) |*old| {
        old.residual += 0.2 * (v.residual - old.residual);
        old.rows += 0.2 * (v.rows - old.rows);
        old.head += 0.2 * (v.head - old.head);
        old.at = v.at;
    } else to.* = v;
}

/// Explicit confidence, custom family trim and forced tokens retain their own policies.
pub fn calibrate(e: anytype, plans: anytype) !bool {
    if (!e.cfg.timed or !e.cfg.plain_guard or e.cfg.draft_confidence != null or
        e.trim != null or plans.len < 2 or e.cfg.shared_costs.empty()) return false;
    for (plans) |p| if (p.kind == .forced or p.stream.rounds == 0) return false;
    const sampled = @import("windows.zig").anySampled(plans);
    const bucket = ctx.ofPlans(plans);
    if (!try e.rule.shared_price.dueFor(e.gpa, plans.len, bucket, sampled)) return false;
    try e.rule.shared_price.probedFor(e.gpa, plans.len, bucket, sampled);
    return true;
}
