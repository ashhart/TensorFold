//! Timings steer windows, never bits; retain each entry's fastest run and retime outliers.
const std = @import("std");

/// Real text for timing a window: its tokens route as a served reply's do, unlike a looping head chain's.
pub const text = "The river had been rising for three days, and by the time the ferry stopped running the town had moved its " ++
    "market up the hill. Children carried baskets of apples past the church while their parents argued about " ++
    "whether the old bridge would hold. In the workshop behind the bakery, a carpenter measured each plank " ++
    "twice, wrote the numbers on the wall, and cut slowly.\n\ndef mean(values):\n    total = 0\n    for v in " ++
    "values:\n        total += v\n    return total / len(values)\n";

/// Timed runs an entry keeps the fastest of, after one untimed.
pub const reps = 7;
/// An entry timed more than this fraction under the one before it is noise.
pub const dip = 0.03;
/// A table this far from the reference at any entry is timed a second time.
pub const drift = 0.15;

/// The fastest of `reps` runs after one untimed; `ctx.time(i)` times entry `i` once, in ms.
pub fn fastest(ctx: anytype, i: usize) !f64 {
    _ = try ctx.time(i);
    var best = std.math.inf(f64);
    for (0..reps) |_| best = @min(best, try ctx.time(i));
    return best;
}

/// Retime both entries around a dip up to twice, retaining their faster values.
pub fn smoothSerial(ctx: anytype, ms: []f64) !void {
    return smoothSerialSynced(ctx, ms, Local{}, true);
}

/// Both ranks repair the leader's dips in serial order, regardless of their own clocks.
fn smoothSerialSynced(ctx: anytype, ms: []f64, agree: anytype, lead: bool) !void {
    for (0..2) |_| {
        var dipped = false;
        for (1..ms.len) |i| {
            if (!try agree.decide(lead and !(ms[i] >= ms[i - 1] * (1 - dip)))) continue;
            ms[i - 1] = @min(ms[i - 1], try fastest(ctx, i - 1));
            ms[i] = @min(ms[i], try fastest(ctx, i));
            dipped = true;
        }
        if (!dipped) return;
    }
}

/// One warm pass and seven interleaved measured passes; observers run once per width spread across the passes.
pub fn interleaveWidths(windows: anytype, observer: anytype, ms: []f64, keep: bool) !void {
    for (0..ms.len) |i| _ = try windows.time(i);
    if (!keep) @memset(ms, std.math.inf(f64));
    for (0..reps) |pass| {
        for (0..ms.len) |slot| {
            const i = if (pass % 2 == 0) ms.len - 1 - slot else slot;
            const m = &ms[i];
            const measured = try windows.time(i);
            if (measured > 0 and std.math.isFinite(measured)) m.* = @min(m.*, measured);
            if (i % reps == pass) try observer.afterWidth(i);
        }
    }
    for (ms) |m| if (!(m > 0) or !std.math.isFinite(m)) return error.InvalidWindowCost;
}

fn checkedTime(windows: anytype, i: usize) !f64 {
    const ms = try windows.time(i);
    if (!(ms > 0) or !std.math.isFinite(ms)) return error.InvalidWindowCost;
    return ms;
}

/// Lead with the widest window to shift periodic delays, then sweep in increasing order.
fn timePass(windows: anytype, ms: []f64) !void {
    _ = try checkedTime(windows, ms.len - 1);
    for (ms, 0..) |*m, i| m.* = try checkedTime(windows, i);
}

/// Use the first agreeing pair's minima, or all passes' minima if no pair agrees.
pub fn steadyWindows(windows: anytype, ms: []f64, next: []f64, best: []f64) !void {
    std.debug.assert(ms.len == next.len and ms.len == best.len);
    if (ms.len == 0) return;
    try timePass(windows, ms);
    @memcpy(best, ms);
    for (1..reps) |_| {
        try timePass(windows, next);
        if (!drifted(next, ms) and !drifted(ms, next)) {
            for (ms, next) |*m, n| m.* = @min(m.*, n);
            return;
        }
        for (best, next) |*b, n| b.* = @min(b.*, n);
        @memcpy(ms, next);
    }
    @memcpy(ms, best);
}

pub const NoObserver = struct {
    pub fn afterWidth(_: *@This(), _: usize) !void {}
};

pub fn measureWindows(windows: anytype, ms: []f64, keep: bool) !void {
    var observer: NoObserver = .{};
    try interleaveWidths(windows, &observer, ms, keep);
}

/// Time each width to completion, then repair dips serially; a stateful scratch timer keeps its original order.
pub fn serialWindows(windows: anytype, ms: []f64) !void {
    return serialWindowsSynced(windows, ms, Local{}, true);
}

/// Paired serial timing: both ranks complete each width and take only the leader's dip repairs.
pub fn serialWindowsSynced(windows: anytype, ms: []f64, agree: anytype, lead: bool) !void {
    for (ms, 0..) |*m, i| m.* = try fastest(windows, i);
    try smoothSerialSynced(windows, ms, agree, lead);
}

/// Retime a high local outlier or both sides of a dip, never changing a real step to an interpolated value.
pub fn repairAt(ms: []const f64, i: usize) bool {
    return repairGrid(ms, null, i);
}

fn coordinate(widths: ?[]const u32, i: usize) f64 {
    return @floatFromInt(if (widths) |w| w[i] else i + 1);
}

pub fn repairGrid(ms: []const f64, widths: ?[]const u32, i: usize) bool {
    const value = ms[i];
    if (!(value > 0) or !std.math.isFinite(value)) return true;
    if (i > 0 and value < ms[i - 1] * (1 - dip)) return true;
    if (i + 1 < ms.len and ms[i + 1] < value * (1 - dip)) return true;
    if (ms.len < 3) return false;
    const left = if (i == 0) 1 else if (i + 1 == ms.len) i - 2 else i - 1;
    const right = if (i == 0) 2 else if (i + 1 == ms.len) i - 1 else i + 1;
    const ratio = (coordinate(widths, i) - coordinate(widths, left)) / (coordinate(widths, right) - coordinate(widths, left));
    const predicted = ms[left] + (ms[right] - ms[left]) * ratio;
    return predicted > 0 and value > predicted * (1 + dip);
}

const Local = struct {
    pub fn decide(_: @This(), mine: bool) !bool {
        return mine;
    }
};

/// At most one extra warm read per width: at most one eighth of the initial window timing calls.
pub fn smooth(ctx: anytype, ms: []f64) !void {
    return smoothSynced(ctx, ms, Local{}, true);
}

/// Both ranks retime the same entries; the leader alone selects them from its table.
pub fn smoothSynced(ctx: anytype, ms: []f64, agree: anytype, lead: bool) !void {
    return smoothGrid(ctx, ms, null, agree, lead);
}

pub fn smoothWidths(ctx: anytype, ms: []f64, widths: []const u32) !void {
    std.debug.assert(ms.len == widths.len);
    return smoothGrid(ctx, ms, widths, Local{}, true);
}

fn smoothGrid(ctx: anytype, ms: []f64, widths: ?[]const u32, agree: anytype, lead: bool) !void {
    var remaining = ms.len;
    while (remaining > 0) {
        remaining -= 1;
        const i = remaining;
        if (!try agree.decide(lead and repairGrid(ms, widths, i))) continue;
        const measured = try ctx.time(i);
        if (measured > 0 and std.math.isFinite(measured)) ms[i] = if (ms[i] > 0 and std.math.isFinite(ms[i])) @min(ms[i], measured) else measured;
    }
}

pub const context = @import("cost_context.zig");

pub const warm_prices = @import("metal_cost_heal.zig");

pub fn healWindows(timer: anytype, ms: []f64, widths: []const u32, cursor: *u64) !warm_prices.Stats {
    return warm_prices.local(timer, ms, widths, cursor);
}

/// True when any entry is more than `drift` from the reference's, or the reference has another shape.
pub fn drifted(ms: []const f64, reference: []const f64) bool {
    if (ms.len != reference.len) return true;
    for (ms, reference) |m, r| if (!(r > 0) or changed(m, r)) return true;
    return false;
}

/// Compare a measured cost with its reference without imposing a positive-reference policy.
pub fn changed(ms: f64, reference: f64) bool {
    return @abs(ms - reference) > drift * reference;
}

/// A window table's entry from its timed runs: the fastest, so one slow run cannot set the table.
pub fn keepFastest(runs: []const f64) f64 {
    var best = std.math.inf(f64);
    for (runs) |v| best = @min(best, v);
    return best;
}

/// A kept table's spot check: one width's quick reading against the stored entry.
pub fn entryHolds(stored: f64, probed: f64) bool {
    if (!(stored > 0) or !std.math.isFinite(stored)) return false;
    return !changed(probed, stored);
}

/// Whether entries `at` and the head (sampled as `measure` does) time within drift, a drifted reading timed twice.
pub fn probeHolds(windows: anytype, heads: anytype, at: []const usize, reference: []const f64, head: ?f64) !bool {
    var best = std.math.inf(f64);
    for (at) |i| {
        if (i >= reference.len or !(reference[i] > 0) or !std.math.isFinite(reference[i])) return false;
        if (!try within(windows, i, try fastest(windows, i), reference[i])) return false;
        if (head != null) best = @min(best, try heads.time(0));
    }
    const h = head orelse return true;
    if (!(h > 0) or !std.math.isFinite(h)) return false;
    return within(heads, 0, @min(best, try fastest(heads, 0)), h);
}

fn within(ctx: anytype, i: usize, ms: f64, reference: f64) !bool {
    return !changed(ms, reference) or !changed(@min(ms, try fastest(ctx, i)), reference);
}

/// A second full pass, each entry keeping its faster value.
pub fn again(ctx: anytype, ms: []f64) !void {
    for (ms, 0..) |*m, i| m.* = @min(m.*, try fastest(ctx, i));
}

/// Sample each width, then the observer; retries retain each width's faster value.
pub fn measureWidths(windows: anytype, observer: anytype, ms: []f64, keep: bool) !void {
    for (ms, 0..) |*m, i| {
        const value = try fastest(windows, i);
        m.* = if (keep) @min(m.*, value) else value;
        try observer.afterWidth(i);
    }
}

/// Sample the head between widths, keeping its whole-pass minimum; retries retain each entry's faster value.
pub fn measure(windows: anytype, heads: anytype, ms: []f64, head_ms: ?*f64, keep: bool) !void {
    const Observer = struct {
        heads: @TypeOf(heads),
        enabled: bool,
        best: f64 = std.math.inf(f64),

        pub fn afterWidth(o: *@This(), _: usize) !void {
            if (o.enabled) o.best = @min(o.best, try o.heads.time(0));
        }
    };
    var observer: Observer = .{ .heads = heads, .enabled = head_ms != null };
    try interleaveWidths(windows, &observer, ms, keep);
    if (head_ms) |h| h.* = if (keep) @min(h.*, observer.best) else observer.best;
}

/// Keep independent minima for one- and eight-level chains sampled between widths.
pub fn ChainLevel(comptime Timer: type) type {
    return struct {
        timer: Timer,
        best: [2]f64 = @splat(std.math.inf(f64)),

        pub fn afterWidth(c: *@This(), _: usize) !void {
            for ([_]usize{ 1, 8 }, &c.best) |levels, *best| best.* = @min(best.*, try c.timer.time(levels));
        }

        pub fn level(c: @This()) f64 {
            return (c.best[1] - c.best[0]) / 7;
        }
    };
}

/// Scripted runs per entry, consumed in order, for the tests.
const Script = struct {
    runs: []const []const f64,
    next: []usize,
    pub fn time(s: Script, i: usize) !f64 {
        const at = s.next[i];
        s.next[i] += 1;
        return s.runs[i][at];
    }
};

test "an entry keeps its fastest timed run, never the untimed one" {
    var next = [_]usize{0};
    const s: Script = .{ .runs = &.{&.{ 1.0, 9, 5, 6, 4.5, 7, 8, 5 }}, .next = &next };
    try std.testing.expectEqual(@as(f64, 4.5), try fastest(s, 0));
    try std.testing.expectEqual(@as(usize, 8), next[0]);
}

test "a dip times both entries again and keeps the faster values; a real dip stays" {
    const first = [_]f64{ 4, 4, 4, 4, 4, 4, 4, 4 };
    const second = [_]f64{ 6, 6, 6, 6, 6, 6, 6, 6 };
    var next = [_]usize{ 0, 0 };
    const s: Script = .{ .runs = &.{ &first, &second }, .next = &next };
    var ms = [_]f64{ 6.5, 6 };
    try smoothSerial(s, &ms);
    try std.testing.expectEqualSlices(f64, &.{ 4, 6 }, &ms);
    const slow: [16]f64 = @splat(6.5);
    const fast: [16]f64 = @splat(6);
    var real_next = [_]usize{ 0, 0 };
    const real: Script = .{ .runs = &.{ &slow, &fast }, .next = &real_next };
    var kept = [_]f64{ 6.5, 6 };
    try smoothSerial(real, &kept);
    try std.testing.expectEqualSlices(f64, &.{ 6.5, 6 }, &kept);
    try std.testing.expectEqual(@as(usize, 16), real_next[0]);
}

test "drift is any entry more than 15 percent from the reference, or another shape" {
    try std.testing.expect(!drifted(&.{ 10, 20 }, &.{ 11, 18 }));
    try std.testing.expect(drifted(&.{ 10, 20 }, &.{ 10, 24 }));
    try std.testing.expect(drifted(&.{10}, &.{ 10, 20 }));
    try std.testing.expect(drifted(&.{10}, &.{0}));
}

test "a probe holds while every probed entry stays within drift, and stops at the first that does not" {
    const near = [_]f64{ 0, 10.5, 10.4, 10.6, 10.5, 10.5, 10.5, 10.5 };
    const slow: [16]f64 = @splat(30);
    const close: [8]f64 = @splat(21);
    const runs = [_][]const f64{ &near, &slow, &close };
    var next = [_]usize{ 0, 0, 0 };
    const s: Script = .{ .runs = &runs, .next = &next };
    try std.testing.expect(try probeHolds(s, s, &.{ 0, 2 }, &.{ 10, 20, 20 }, null));
    try std.testing.expect(!try probeHolds(s, s, &.{ 1, 2 }, &.{ 10, 20, 20 }, null));
    try std.testing.expectEqual(@as(usize, 16), next[1]); // a reading past drift is timed a second time
    try std.testing.expectEqual(@as(usize, 8), next[2]); // entry 2 is not timed again once entry 1 drifts
    try std.testing.expect(!try probeHolds(s, s, &.{3}, &.{ 10, 20, 20 }, null));
    try std.testing.expect(!try probeHolds(s, s, &.{0}, &.{ 0, 20, 20 }, null));
}

test "one slow reading of a kept entry or head is timed again; a slow build stays refused" {
    const once = [_]f64{ 0, 30, 30, 30, 30, 30, 30, 30, 0, 10.2, 10.2, 10.2, 10.2, 10.2, 10.2, 10.2 };
    const runs = [_][]const f64{&once};
    var next = [_]usize{0};
    const s: Script = .{ .runs = &runs, .next = &next };
    try std.testing.expect(try probeHolds(s, s, &.{0}, &.{10}, null));
    // the head: one sample after the window, then a fastest-of that reads 24% slow, then a second fastest-of
    const window = [_]f64{ 0, 10, 10, 10, 10, 10, 10, 10 };
    const head = [_]f64{ 1.8, 0, 1.84, 1.84, 1.84, 1.84, 1.84, 1.84, 1.84, 0, 1.49, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5 };
    var at = [_]usize{ 0, 0 };
    const w: Script = .{ .runs = &.{&window}, .next = at[0..1] };
    const h: Script = .{ .runs = &.{&head}, .next = at[1..2] };
    try std.testing.expect(try probeHolds(w, h, &.{0}, &.{10}, 1.484));
    try std.testing.expectEqual(@as(usize, 17), at[1]);
    const slow_head: [24]f64 = @splat(1.8);
    var slow_at = [_]usize{ 0, 0 };
    const w2: Script = .{ .runs = &.{&window}, .next = slow_at[0..1] };
    const h2: Script = .{ .runs = &.{&slow_head}, .next = slow_at[1..2] };
    try std.testing.expect(!try probeHolds(w2, h2, &.{0}, &.{10}, 1.484));
    var none_at = [_]usize{ 0, 0 };
    const w3: Script = .{ .runs = &.{&window}, .next = none_at[0..1] };
    try std.testing.expect(!try probeHolds(w3, h2, &.{0}, &.{10}, 0));
}

test "the head reads as the fastest of its samples after each probed window and its own runs" {
    const window: [16]f64 = @splat(10);
    const head = [_]f64{ 1.49, 1.5, 0, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8, 1.8 };
    var at = [_]usize{ 0, 0 };
    const w: Script = .{ .runs = &.{&window}, .next = at[0..1] };
    const h: Script = .{ .runs = &.{&head}, .next = at[1..2] };
    const entries = [_]usize{ 0, 0 };
    try std.testing.expect(try probeHolds(w, h, &entries, &.{10}, 1.484));
    try std.testing.expectEqual(@as(usize, 10), at[1]); // two samples and one fastest-of, no second timing
}

const SteadyProbe = struct {
    pub fn time(_: @This(), _: usize) !f64 {
        return 10;
    }
};

test "a probe refuses non-finite and non-positive window references" {
    const timer: SteadyProbe = .{};
    try std.testing.expect(try probeHolds(timer, timer, &.{0}, &.{10}, null));
    for ([_]f64{ std.math.inf(f64), -std.math.inf(f64), std.math.nan(f64), 0, -1 }) |invalid| {
        try std.testing.expect(!try probeHolds(timer, timer, &.{0}, &.{invalid}, null));
    }
}

test "a probe refuses non-finite and non-positive head references" {
    const timer: SteadyProbe = .{};
    try std.testing.expect(try probeHolds(timer, timer, &.{0}, &.{10}, 10));
    for ([_]f64{ std.math.inf(f64), -std.math.inf(f64), std.math.nan(f64), 0, -1 }) |invalid| {
        try std.testing.expect(!try probeHolds(timer, timer, &.{0}, &.{10}, invalid));
    }
}

test {
    _ = @import("cost_rule_test.zig");
    _ = @import("metal_cost_rule_test.zig");
    _ = @import("metal_cost_review_test.zig");
    _ = @import("cuda_cost_rule_test.zig");
}
