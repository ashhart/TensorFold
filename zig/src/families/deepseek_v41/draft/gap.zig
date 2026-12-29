//! TF_DSV41_GAP: host work between two verify windows moved beside the GPU's, and the counters of what that gave.
const std = @import("std");
const iface = @import("iface.zig");
const quiet = @import("builtin").is_test; // a test's stderr is the build runner's channel

const us = std.time.ns_per_us;

/// Unset: today's order and no clock read. Any word also counts; both ranks set the same (cuda_model.zig).
pub const Settings = struct {
    count: bool = false, // today's order, counted: the one to compare with
    collect: bool = false, // a lone stream's wait for its running draft pass moves into its next round
    shared_keep: bool = false, // shared rounds run `keep` before `draft` when the running pass already ingested every window
    spec_warm: bool = false, // speculative pending-row Engram warm right after `sp.run` (before `conclude`), 1 and N writers

    pub fn fromEnv() !Settings {
        return of(try @import("sys").environment.read(u64, "TF_DSV41_GAP", 0));
    }

    /// The rule's word bits (platform/environment_deepseek.zig).
    pub fn of(word: u64) Settings {
        return .{
            .count = word & 1 != 0,
            .collect = word & 2 != 0,
            .shared_keep = word & 4 != 0,
            .spec_warm = word & 8 != 0,
        };
    }

    pub fn bits(s: Settings) u5 {
        return @as(u5, @intFromBool(s.count)) |
            @as(u5, @intFromBool(s.collect)) << 1 |
            @as(u5, @intFromBool(s.shared_keep)) << 2 |
            @as(u5, @intFromBool(s.spec_warm)) << 3;
    }
};

pub fn nowNs() u64 {
    var ts: std.c.timespec = undefined;
    _ = std.c.clock_gettime(.MONOTONIC, &ts);
    return @as(u64, @intCast(ts.sec)) * std.time.ns_per_s + @as(u64, @intCast(ts.nsec));
}

/// Under `count` the counters also go to the log each time this many windows have passed, not only at a clean stop.
pub const log_every = 4096;

/// Durations in 512 bins of `step` ns; one past the last bin (other work came between) is only counted, as `over`.
pub fn Span(comptime step: u64) type {
    return struct {
        const Self = @This();
        n: u64 = 0,
        over: u64 = 0,
        ns: u64 = 0,
        max_ns: u64 = 0,
        bins: [512]u32 = @splat(0),

        pub fn add(s: *Self, ns: u64) void {
            if (ns / step >= s.bins.len) {
                s.over += 1;
                return;
            }
            s.n += 1;
            s.ns += ns;
            if (ns > s.max_ns) s.max_ns = ns;
            s.bins[@intCast(ns / step)] += 1;
        }

        pub fn meanUs(s: *const Self) f64 {
            return @as(f64, @floatFromInt(s.ns)) / @as(f64, @floatFromInt(@max(1, s.n))) / us;
        }

        pub fn maxUs(s: *const Self) f64 {
            return @as(f64, @floatFromInt(s.max_ns)) / us;
        }

        /// The middle of the bin holding the `per` hundredth's duration, in us (0: none counted).
        pub fn quantileUs(s: *const Self, per: u64) f64 {
            var left = (s.n * per + 99) / 100;
            for (s.bins, 0..) |c, i| {
                if (c >= left and s.n > 0) return (@as(f64, @floatFromInt(i)) + 0.5) * @as(f64, step) / us;
                left -|= c;
            }
            return 0;
        }

        fn print(s: *const Self, w: *std.Io.Writer, name: []const u8) !void {
            try w.print("; {s} p50 {d:.1} p95 {d:.1} mean {d:.1} max {d:.1} us (n {d}, {d} past the scale)", .{ name, s.quantileUs(50), s.quantileUs(95), s.meanUs(), s.maxUs(), s.n, s.over });
        }
    };
}

/// Why a round waits for its running pass where it does today.
pub const Why = enum {
    shared,
    timed,
    ended,
    undrafted,
    structured,
    no_pass,
    other_pass,

    fn words(y: Why) []const u8 {
        return switch (y) {
            .shared => "several writers share the round",
            .timed => "rounds are priced by the wall clock (TF_DSV41_DRAFT_TIMED)",
            .ended => "the reply ended",
            .undrafted => "the next round asks for no drafts",
            .structured => "a grammar or logprobs read the round",
            .no_pass => "no pass runs yet",
            .other_pass => "the running pass is for another path or token",
        };
    }
};

/// Recorded pending-row warm issued under `spec_warm` right after `sp.run`.
pub const WarmMark = struct { start: u64, anchor: u32 };
pub const WarmResult = enum { none, hit, mismatch };

/// Rank 0's counters over the lane rounds; the times are lone rounds' only.
pub const Rounds = struct {
    set: Settings,
    commits: u32 = 0, // since the last depth choice: exactly one in a lone round
    committed: u64 = 0, // the newest commit
    waited: u64 = 0, // blocked on the running pass since then
    ready: u64 = 0, // the pass's results came in (0: a window took them)
    windows: u64 = 0, // all windows, for `log_every`
    asked: bool = false, // the engine asked whether this round's collect may move
    warmed_slots: [16]?WarmMark = @splat(null), // `spec_warm` pending-row marks per slot
    choice: Span(20 * us) = .{}, // the commit to the next depth choice, as TF_DSV41_ACCEPT_LOG times them
    wait: Span(20 * us) = .{}, // of it, blocked on the running pass
    turn: Span(us) = .{}, // the pass's results in to the next window's call: the GPU idles
    moved: u64 = 0, // collects the next round took
    early_flushed: u64 = 0, // moved collects flushed early by settle/join/cancel/detach
    kept: u64 = 0, // whole windows kept beside the pass instead of before the next window
    warmed: u64 = 0, // non-moved rounds whose pending-row Engram warm went out before `settle`
    shared_kept: u64 = 0, // shared rounds whose `keep` ran before `draft` beside the pass
    shared_keep_fallback: u64 = 0, // shared rounds that fell back to keep-after-draft
    spec_warm_issued: u64 = 0, // speculative pending-row warms issued right after `sp.run`
    spec_warm_used: u64 = 0, // of them, matched at draft and avoided a duplicate warm
    spec_warm_missed: u64 = 0, // of them, mismatched or unused (stream ended/cancelled/overwritten)
    spec_warm_mismatch: u64 = 0,
    spec_warm_ended: u64 = 0,
    stayed: std.EnumArray(Why, u64) = .initFill(0),
    // what a pass started on a guess could know: every draft landed, a drafted token was left, it was the next token
    lone: u64 = 0,
    landed: u64 = 0,
    left: u64 = 0,
    named: u64 = 0,

    pub fn commit(g: *Rounds) void {
        g.commits += 1;
        g.committed = nowNs();
        g.waited = 0;
    }

    pub fn chosen(g: *Rounds, alone: bool) void {
        defer g.commits = 0;
        if (!alone or g.commits != 1) return;
        g.choice.add(nowNs() - g.committed);
        g.wait.add(g.waited);
    }

    /// The running pass's results are in; the host blocked on them from `from`.
    pub fn collected(g: *Rounds, from: u64) void {
        g.ready = nowNs();
        g.waited += g.ready - from;
    }

    pub fn window(g: *Rounds, alone: bool) void {
        defer g.ready = 0;
        g.windows += 1;
        if (g.set.count and !quiet and g.windows % log_every == 0) g.report();
        if (alone and g.ready != 0) g.turn.add(nowNs() - g.ready);
    }

    pub fn stay(g: *Rounds, y: Why) void {
        const c = g.stayed.getPtr(y);
        c.* += 1;
        if (c.* == 1 and !quiet) std.log.scoped(.dsv41).info("TF_DSV41_GAP=collect: a round waits for its pass as before: {s}", .{y.words()});
    }

    pub fn noteSharedFallback(g: *Rounds) void {
        g.shared_keep_fallback += 1;
        if (g.shared_keep_fallback == 1 and !quiet) std.log.scoped(.dsv41).info("TF_DSV41_GAP=shared_keep: a shared round keeps after draft as before (no matching in-flight pass)", .{});
    }

    /// Issue speculative pending-row Engram warms right after `sp.run` (`spec_warm` only; read-only).
    pub fn warmSpeculated(g: *Rounds, target: iface.Target, asks: []const iface.Ask) void {
        if (!g.set.spec_warm or target.vtable.warm == null or asks.len == 0) return;
        var ws: [16]iface.Warm = undefined;
        var ids: [16]u32 = undefined;
        var n: usize = 0;
        for (asks) |ask| {
            if (n == ws.len or ask.slot >= g.warmed_slots.len) continue;
            ids[n] = ask.anchor;
            ws[n] = .{ .slot = ask.slot, .start = ask.start, .ids = ids[n..][0..1] };
            if (g.warmed_slots[ask.slot] != null) {
                g.spec_warm_missed += 1;
                g.spec_warm_mismatch += 1;
            }
            g.warmed_slots[ask.slot] = .{ .start = ask.start, .anchor = ask.anchor };
            g.spec_warm_issued += 1;
            n += 1;
        }
        if (n > 0) target.warm(ws[0..n]);
    }

    pub fn consumeWarmed(g: *Rounds, slot: u32, start: u64, anchor: u32) WarmResult {
        if (slot >= g.warmed_slots.len) return .none;
        const m = g.warmed_slots[slot] orelse return .none;
        g.warmed_slots[slot] = null;
        if (m.start == start and m.anchor == anchor) {
            g.spec_warm_used += 1;
            return .hit;
        }
        g.spec_warm_missed += 1;
        g.spec_warm_mismatch += 1;
        return .mismatch;
    }

    /// Drop any unconsumed speculative warm mark on stream end, cancel, release or slot reuse.
    pub fn forget(g: *Rounds, slot: u32) void {
        if (slot >= g.warmed_slots.len) return;
        if (g.warmed_slots[slot] != null) {
            g.warmed_slots[slot] = null;
            g.spec_warm_missed += 1;
            g.spec_warm_ended += 1;
        }
    }

    /// A lone DSpark round's verdict: `held` drafts, the first `shown` verified, `accepted` of them kept, then `next`.
    pub fn guess(g: *Rounds, held: []const u32, shown: usize, accepted: usize, next: u32) void {
        g.lone += 1;
        if (accepted != shown) return;
        g.landed += 1;
        if (held.len <= shown) return;
        g.left += 1;
        g.named += @intFromBool(held[shown] == next);
    }

    pub fn describe(g: *const Rounds, w: *std.Io.Writer) !void {
        try w.print("{d} lone rounds, {d} kept every draft, {d} of them with a drafted token left, {d} named the next token; {d} collects moved ({d} flushed early), {d} whole windows kept beside the pass, {d} shared warms early, {d} shared keeps early ({d} fallback)", .{ g.lone, g.landed, g.left, g.named, g.moved, g.early_flushed, g.kept, g.warmed, g.shared_kept, g.shared_keep_fallback });
        if (g.spec_warm_issued > 0) try w.print(", spec_warm {d} issued/{d} used/{d} missed ({d} mismatch, {d} ended)", .{ g.spec_warm_issued, g.spec_warm_used, g.spec_warm_missed, g.spec_warm_mismatch, g.spec_warm_ended });
        for (std.enums.values(Why)) |y| if (g.stayed.get(y) > 0) try w.print(", {d} stayed ({t})", .{ g.stayed.get(y), y });
        try g.choice.print(w, "commit to choice");
        try g.wait.print(w, "of it blocked on the pass");
        try g.turn.print(w, "pass in to window call");
    }

    /// The counters' line on stderr, beside `Lanes.reportSpec`'s.
    pub fn report(g: *const Rounds) void {
        var buf: [1536]u8 = undefined;
        var w: std.Io.Writer = .fixed(&buf);
        g.describe(&w) catch {};
        std.debug.print("dsv41 gap: {s}\n", .{w.buffered()});
    }
};

test "TF_DSV41_GAP's words, unset is off" {
    const e = @import("sys").environment;
    try std.testing.expectEqual(Settings{}, Settings.of(try e.value(u64, "TF_DSV41_GAP", null, 0)));
    try std.testing.expectEqual(Settings{}, Settings.of(try e.value(u64, "TF_DSV41_GAP", "0", 0)));
    try std.testing.expectEqual(Settings{ .count = true, .collect = true, .shared_keep = true, .spec_warm = true }, Settings.of(try e.value(u64, "TF_DSV41_GAP", "1", 0)));
    try std.testing.expectEqual(Settings{ .collect = true, .shared_keep = true }, Settings.of(try e.value(u64, "TF_DSV41_GAP", " collect, shared_keep ", 0)));
    try std.testing.expectEqual(Settings{ .spec_warm = true }, Settings.of(try e.value(u64, "TF_DSV41_GAP", "spec_warm", 0)));
    for ([_][]const u8{ "2", "on", "collect;head", "early" }) |bad| try std.testing.expectError(error.InvalidEnvironment, e.value(u64, "TF_DSV41_GAP", bad, 0));
    for (0..16) |w| try std.testing.expectEqual(@as(u5, @intCast(w)), Settings.of(w).bits());
}

test "a span keeps its count, mean and quantiles, and other work between two marks apart" {
    var s: Span(us) = .{};
    try std.testing.expectEqual(@as(f64, 0), s.quantileUs(50));
    for (1..101) |i| s.add(i * us);
    s.add(700 * us);
    try std.testing.expectEqual(@as(u64, 100), s.n);
    try std.testing.expectEqual(@as(u64, 1), s.over);
    try std.testing.expectApproxEqAbs(@as(f64, 50.5), s.meanUs(), 1e-9);
    try std.testing.expectEqual(@as(f64, 100.0), s.maxUs());
    try std.testing.expectEqual(@as(f64, 50.5), s.quantileUs(50));
    try std.testing.expectEqual(@as(f64, 95.5), s.quantileUs(95));
}

test "the round counters: a lone round's times, a shared round's none, what a guess could have named" {
    var g: Rounds = .{ .set = .{ .count = true } };
    g.commit();
    g.collected(nowNs());
    g.chosen(true);
    g.window(true);
    g.commit();
    g.commit();
    g.chosen(true); // two commits: a shared or a copy round came between
    g.window(true); // no pass came in since the last window
    try std.testing.expectEqual(@as(u64, 1), g.choice.n + g.choice.over);
    try std.testing.expectEqual(@as(u64, 1), g.wait.n + g.wait.over);
    try std.testing.expectEqual(@as(u64, 1), g.turn.n + g.turn.over);
    const held = [_]u32{ 7, 8, 9 };
    g.guess(&held, 2, 2, 9);
    g.guess(&held, 2, 2, 5);
    g.guess(&held, 3, 3, 9);
    g.guess(&held, 2, 1, 8);
    try std.testing.expectEqualSlices(u64, &.{ 4, 3, 2, 1 }, &.{ g.lone, g.landed, g.left, g.named });
    g.stay(.ended);
    var buf: [1024]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try g.describe(&w);
    try std.testing.expect(std.mem.indexOf(u8, w.buffered(), "1 stayed (ended)") != null);
}
