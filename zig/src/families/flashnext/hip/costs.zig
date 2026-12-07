//! Flash Next's HIP verify window costs, timed at load on scratch caches for DFlash2 depth and shared pricing.
const std = @import("std");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const cache = @import("cache.zig");
const engine_mod = @import("engine.zig");
const Engine = engine_mod.Engine;
const forward = @import("forward.zig");

const shared = serve.costs;
const draw = serve.draw;
pub const Costs = shared.Costs;
pub const nowNs = serve.backend.nowNs;

/// Scratch cache position used when timing target windows.
const at = 16;

/// Shared-round total row anchors timed beyond lone windows (capped at streams * cache.max_window).
pub const shared_anchors = [_]usize{ 2, 4, 8, 12, 16, 24, 32, 48, 64 };

/// Token ids for a timed forward: one repeated id for a lone window, distinct ids across shared rows for MoE routing.
pub fn fillTokens(tokens: []u32, windows: usize, vocab: usize) void {
    const span = @max(1, @min(vocab, 65536) -| 1);
    const stride: usize = if (span % 7919 == 0) 7927 else 7919;
    const single: u32 = if (vocab > 1) 1 else 0;
    for (tokens, 0..) |*t, k| {
        t.* = if (windows > 1 and vocab > 2) @intCast(1 + (k * stride) % span) else single;
    }
}

/// Fills tokens and greedy draw requests for windows of `widths`; returns the total row count.
pub fn fillRound(tokens: []u32, reqs: []draw.Request, widths: []const usize, vocab: usize) usize {
    var total: usize = 0;
    for (widths) |w| {
        for (0..w) |j| reqs[total + j] = .{ .sampling = null, .position = at + j + 1 };
        total += w;
    }
    fillTokens(tokens[0..total], widths.len, vocab);
    return total;
}

const Rig = struct {
    gpa: std.mem.Allocator,
    e: *Engine,
    caches: []cache.Caches = &.{},
    made: usize = 0,
    segs: []forward.Seg = &.{},
    tokens: []u32 = &.{},
    reqs: []draw.Request = &.{},
    drawn: []u32 = &.{},

    fn init(gpa: std.mem.Allocator, e: *Engine, streams: usize, most: usize) !Rig {
        var r: Rig = .{ .gpa = gpa, .e = e };
        errdefer r.deinit();
        r.caches = try gpa.alloc(cache.Caches, streams);
        r.segs = try gpa.alloc(forward.Seg, streams);
        r.tokens = try gpa.alloc(u32, most);
        r.reqs = try gpa.alloc(draw.Request, most);
        r.drawn = try gpa.alloc(u32, most);
        // Lease real pooled slots so Engine.choose captures and replays real HIP graphs without eager overhead bias.
        while (r.made < streams) : (r.made += 1) {
            r.caches[r.made] = try e.lease(@intCast(r.made));
        }
        return r;
    }

    fn deinit(r: *Rig) void {
        r.e.stream.synchronize() catch {};
        for (r.caches[0..r.made]) |c| r.e.unlease(c);
        r.gpa.free(r.drawn);
        r.gpa.free(r.reqs);
        r.gpa.free(r.tokens);
        r.gpa.free(r.segs);
        r.gpa.free(r.caches);
    }

    /// Mean ms of a verify round and greedy draw over `widths` windows (replaying captured HIP graphs when enabled).
    pub fn time(r: *Rig, widths: []const usize) !f64 {
        const total = fillRound(r.tokens, r.reqs, widths, r.e.cfg.vocab);
        var from: usize = 0;
        for (widths, 0..) |w, i| {
            r.segs[i] = .{ .c = &r.caches[i], .tokens = r.tokens[from..][0..w], .pos = at };
            from += w;
        }
        const n = shared.runs(total);
        // Engine.choose runs eager on call 0, captures on call 1, and replays from call 2 onward.
        const warm = @max(n.warm, 2);
        var spent: u64 = 0;
        for (0..warm + n.reps) |i| {
            for (widths, 0..) |_, j| r.caches[j].pooled = at / r.e.cfg.index_ratio;
            const t0 = nowNs();
            const pick = try r.e.choose(r.segs[0..widths.len]);
            const done = try r.e.round(r.segs[0..widths.len], pick);
            try r.e.drawer.draw(r.e.ops(&r.e.arena), r.e.stream, done.logits, r.reqs[0..total], r.drawn[0..total], false);
            try r.e.stream.synchronize();
            if (i >= warm) spent += nowNs() - t0;
        }
        return @as(f64, @floatFromInt(spent)) / @as(f64, @floatFromInt(n.reps)) / 1e6;
    }
};

/// Times lone windows `1..max_window` and, when `streams > 1`, evenly split shared totals up to `batch_rows`.
pub fn forwards(r: anytype, streams: usize, batch_rows: usize, out: *Costs) !void {
    const widest = @min(cache.max_window, batch_rows);
    try shared.windows(r, widest, out);
    out.shareds = 0;
    if (streams <= 1) return;
    const cap = @min(batch_rows, streams * cache.max_window);
    var totals: [shared_anchors.len + 2]usize = undefined;
    var n_totals: usize = 0;
    for (shared_anchors) |t| {
        if (t >= 2 and t <= cap) {
            totals[n_totals] = t;
            n_totals += 1;
        }
    }
    for ([_]usize{ streams, cap }) |extra| {
        if (extra < 2 or extra > cap) continue;
        if (std.mem.indexOfScalar(usize, totals[0..n_totals], extra) == null) {
            totals[n_totals] = extra;
            n_totals += 1;
        }
    }
    std.mem.sort(usize, totals[0..n_totals], {}, std.sort.asc(usize));
    var widths: [forward.max_segs]usize = undefined;
    for (totals[0..n_totals]) |total| {
        if (out.shareds >= out.shared.len) break;
        const n = @min(streams, total, widths.len);
        for (widths[0..n], 0..) |*w, i| w.* = total / n + @intFromBool(i < total % n);
        out.shared[out.shareds] = .{ .width = @intCast(total), .ms = try r.time(widths[0..n]) };
        out.shareds += 1;
    }
}

/// Measures Flash Next target window and shared-round costs on pooled slots with current taps active.
pub fn measure(gpa: std.mem.Allocator, e: *Engine, streams: usize, out: *Costs) !void {
    if (e.o.capacity < at + cache.max_window) return;
    var n_streams: usize = @min(@max(streams, 1), 4, shared.most_streams, forward.max_segs);
    if (e.weights.model.gdn) |g| n_streams = @min(n_streams, g.plans.len);
    const batch_rows = @min(n_streams * cache.max_window, e.drawer.rows);
    const saved_captured = e.graphs.captured;
    const saved_replayed = e.graphs.replayed;
    const saved_rounds = e.graphs.rounds;
    const saved_capture = e.graphs.capture_ns;
    const saved_submit = e.graphs.submit_ns;
    defer {
        e.stream.synchronize() catch {};
        e.graphs.deinit();
        e.graphs = engine_mod.Graphs.init(e.gpa);
        e.graphs.captured = saved_captured;
        e.graphs.replayed = saved_replayed;
        e.graphs.rounds = saved_rounds;
        e.graphs.capture_ns = saved_capture;
        e.graphs.submit_ns = saved_submit;
        e.chosen = null;
    }
    e.chosen = null;
    var r: Rig = try .init(gpa, e, n_streams, batch_rows);
    defer r.deinit();
    try forwards(&r, n_streams, batch_rows, out);
}

test "forwards times lone widths 1..max_window and splits shared anchors evenly across streams" {
    const T = std.testing;
    const FakeRig = struct {
        calls: std.ArrayList([]const usize) = .empty,
        fn deinit(f: *@This()) void {
            for (f.calls.items) |c| T.allocator.free(c);
            f.calls.deinit(T.allocator);
        }
        pub fn time(f: *@This(), widths: []const usize) !f64 {
            try f.calls.append(T.allocator, try T.allocator.dupe(usize, widths));
            var rows: usize = 0;
            for (widths) |w| {
                if (w == 0 or w > cache.max_window) return error.WindowTooWide;
                rows += w;
            }
            return @as(f64, @floatFromInt(rows)) + @as(f64, @floatFromInt(widths.len)) * 10.0;
        }
    };

    // Single stream: only lone window costs 1..8 are timed.
    var lone: FakeRig = .{};
    defer lone.deinit();
    var c1: Costs = .{};
    try forwards(&lone, 1, cache.max_window, &c1);
    try T.expectEqual(@as(usize, cache.max_window), c1.windows);
    try T.expectEqual(@as(usize, 0), c1.shareds);
    try T.expectEqual(@as(usize, cache.max_window), lone.calls.items.len);

    // Three streams: plain anchor 3 and cap 24 are included alongside standard anchors, all widths <= 8.
    var multi: FakeRig = .{};
    defer multi.deinit();
    var c3: Costs = .{};
    try forwards(&multi, 3, 3 * cache.max_window, &c3);
    try T.expectEqual(@as(usize, cache.max_window), c3.windows);
    const want_widths = [_]u32{ 2, 3, 4, 8, 12, 16, 24 };
    try T.expectEqual(want_widths.len, c3.shareds);
    for (want_widths, c3.shared[0..c3.shareds]) |want, got| {
        try T.expectEqual(want, got.width);
    }
    try T.expectEqualSlices(usize, &.{ 1, 1 }, multi.calls.items[8]);
    try T.expectEqualSlices(usize, &.{ 1, 1, 1 }, multi.calls.items[9]);
    try T.expectEqualSlices(usize, &.{ 2, 1, 1 }, multi.calls.items[10]);
    try T.expectEqualSlices(usize, &.{ 3, 3, 2 }, multi.calls.items[11]);
    try T.expectEqualSlices(usize, &.{ 8, 8, 8 }, multi.calls.items[14]);
}

test "fillTokens repeats one id for lone windows and spreads distinct ids across shared rows" {
    const T = std.testing;
    var tokens: [64]u32 = undefined;
    fillTokens(&tokens, 1, 248320);
    for (tokens) |t| try T.expectEqual(@as(u32, 1), t);

    fillTokens(&tokens, 4, 248320);
    var seen: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer seen.deinit(T.allocator);
    for (tokens) |t| {
        try T.expect(t > 0 and t < 248320);
        try T.expect(!(try seen.getOrPut(T.allocator, t)).found_existing);
    }

    var reqs: [8]draw.Request = undefined;
    try T.expectEqual(@as(usize, 5), fillRound(&tokens, &reqs, &.{ 2, 3 }, 248320));
    try T.expectEqual(reqs[0].position, reqs[2].position);
    try T.expectEqual(reqs[2].position + 2, reqs[4].position);
}

test "applyCosts feeds lone family_costs and separate shared_costs cleanly into lanes.Config" {
    const T = std.testing;
    const facts_mod = @import("facts.zig");
    var c: Costs = .{};
    for (0..cache.max_window) |i| c.window[i] = .{ .width = @intCast(i + 1), .ms = 10.0 + @as(f64, @floatFromInt(i)) };
    c.windows = cache.max_window;
    c.shared[0] = .{ .width = 2, .ms = 22.0 };
    c.shared[1] = .{ .width = 4, .ms = 26.0 };
    c.shared[2] = .{ .width = 8, .ms = 34.0 };
    c.shared[3] = .{ .width = 16, .ms = 50.0 };
    c.shareds = 4;

    var m = facts_mod.factsFor(cache.max_window, 2, false, 0);
    facts_mod.applyCosts(&m, &c);
    try T.expect(m.plain_guard and m.copy_guard and m.window_costs_lone);
    try T.expectEqual(@as(u32, 0), m.shared_mtp_cap);

    var cfg = try lanes.Config.init(T.allocator, m, cache.max_window, cache.max_window - 1);
    defer cfg.deinit(T.allocator);
    try T.expectApproxEqAbs(@as(f64, 10.0), cfg.family_costs.get(1).?, 1e-12);
    try T.expectApproxEqAbs(@as(f64, 17.0), cfg.family_costs.get(8).?, 1e-12);
    // Shared table uses shared_costs without lone-window sawtooth at odd widths.
    try T.expectApproxEqAbs(@as(f64, 22.0), cfg.shared_costs.get(2).?, 1e-12);
    try T.expectApproxEqAbs(@as(f64, 24.0), cfg.shared_costs.get(3).?, 1e-12);
    try T.expectApproxEqAbs(@as(f64, 34.0), cfg.shared_costs.get(8).?, 1e-12);
    try T.expectApproxEqAbs(@as(f64, 50.0), cfg.shared_costs.get(16).?, 1e-12);
}
