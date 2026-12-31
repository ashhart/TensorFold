//! Muse Glimmer HIP verify-cost calibration for DFlash-2: steady-state event sampling and monotonic anchor fitting.
const std = @import("std");
const hip = @import("hip");
const serve = @import("hip_serve");
const eng = @import("engine.zig");

/// Verify forwards timed on the engine's first cache slots before any stream opens: what drafts are priced against.
const Rig = struct {
    e: *eng.Engine,
    t0_ev: hip.Event,
    t1_ev: hip.Event,
    tokens: [eng.round_rows]u32 = @splat(1),

    const Run = struct { r: *Rig, segments: []const eng.Segment, rows: usize };

    fn init(e: *eng.Engine) !Rig {
        var t0_ev = try hip.Event.init(&e.driver, true);
        errdefer t0_ev.deinit();
        const t1_ev = try hip.Event.init(&e.driver, true);
        return .{ .e = e, .t0_ev = t0_ev, .t1_ev = t1_ev };
    }

    fn deinit(r: *Rig) void {
        r.t1_ev.deinit();
        r.t0_ev.deinit();
    }

    /// One verify forward timed with GPU hardware events (immune to host scheduling / futex wakeup jitter).
    fn onceTimed(x: Run) anyerror!f64 {
        const host_t0 = std.Io.Clock.awake.now(x.r.e.io).toNanoseconds();
        try x.r.t0_ev.record(x.r.e.stream);
        _ = try x.r.e.forwardWithArgmax(x.segments, false, x.rows, true);
        try x.r.t1_ev.record(x.r.e.stream);
        try x.r.t1_ev.synchronize();
        x.r.e.meta_state = .{ .free, .free };
        const host_ms = @as(f64, @floatFromInt(std.Io.Clock.awake.now(x.r.e.io).toNanoseconds() - host_t0)) / 1e6;
        const gpu_ms: f64 = @floatCast(try hip.Event.elapsedMs(x.r.t0_ev, x.r.t1_ev));
        return if (std.math.isFinite(gpu_ms) and gpu_ms > 0) gpu_ms else host_ms;
    }

    pub fn time(r: *Rig, widths: []const usize) !f64 {
        var segments: [eng.round_rows]eng.Segment = undefined;
        if (widths.len > segments.len or widths.len > r.e.streams()) return error.WindowTooWide;
        var rows: usize = 0;
        for (widths, 0..) |w, i| {
            segments[i] = .{ .slot = i, .tokens = r.tokens[0..w], .p0 = 0 };
            rows += w;
        }
        const run: Run = .{ .r = r, .segments = segments[0..widths.len], .rows = rows };
        // Under calibrating mode, runGraph captures on hit 1: 1 capture+warm run, then steady-state adaptive sampling.
        const warm: usize = if (r.e.calibrating) 1 else @max(serve.costs.runs(rows).warm, 2);
        for (0..warm) |_| _ = try onceTimed(run);
        return sampleSteady(run, onceTimed);
    }
};

/// Adaptive steady-state sampler (2..5 runs, stops when consecutive runs agree within 1.5%, else median).
pub const steady_tol: f64 = 0.015;
pub const max_steady_reps: usize = 5;

pub fn sampleSteady(ctx: anytype, comptime runOnce: fn (@TypeOf(ctx)) anyerror!f64) !f64 {
    var samples: [max_steady_reps]f64 = undefined;
    for (0..max_steady_reps) |i| {
        samples[i] = try runOnce(ctx);
        if (i >= 1) {
            const a = samples[i - 1];
            const b = samples[i];
            const lo = @min(a, b);
            if (lo > 0 and @abs(b - a) <= steady_tol * lo) {
                return 0.5 * (a + b);
            }
        }
    }
    std.mem.sort(f64, &samples, {}, std.sort.asc(f64));
    return samples[max_steady_reps / 2];
}

/// Backward-min monotonicity clamp: clamps inflated narrower anchors down to wider anchors.
pub fn sanitizeMonotonic(costs: []serve.costs.Cost) void {
    if (costs.len < 2) return;
    var i = costs.len - 1;
    while (i > 0) : (i -= 1) {
        if (costs[i - 1].ms > costs[i].ms) costs[i - 1].ms = costs[i].ms;
    }
}

fn sanitizeSliceMonotonic(vals: []f64) void {
    if (vals.len < 2) return;
    var i = vals.len - 1;
    while (i > 0) : (i -= 1) {
        if (vals[i - 1] > vals[i]) vals[i - 1] = vals[i];
    }
}

/// True when a lone verify window anchor (<=16 rows, memory-bandwidth bound) inverted or spiked implausibly.
pub fn windowAnchorSuspicious(anchor_ms: []const f64, i: usize) bool {
    if (i == 0 or i >= anchor_ms.len) return false;
    const prev = anchor_ms[i - 1];
    const cur = anchor_ms[i];
    if (prev <= 0 or cur <= 0) return true;
    return cur < prev * 0.995 or cur > prev * 1.15;
}

/// True when a shared verify anchor inverted against a wider anchor or spiked super-linearly above its predecessor.
pub fn sharedAnchorSuspicious(shared: []const serve.costs.Cost, i: usize, base_w1_ms: f64) bool {
    if (i >= shared.len) return false;
    const cur = shared[i];
    if (cur.ms <= 0) return true;
    if (i + 1 < shared.len and cur.ms > shared[i + 1].ms * 1.005) return true;
    if (i == 0) return base_w1_ms > 0 and cur.ms > base_w1_ms * 1.15;
    const prev = shared[i - 1];
    if (prev.ms <= 0) return true;
    const width_ratio = @as(f64, @floatFromInt(cur.width)) / @as(f64, @floatFromInt(@max(prev.width, 1)));
    const max_step = @max(1.30, width_ratio * 1.25);
    return cur.ms > prev.ms * max_step;
}

const min_warm_ms = 300;
const max_warm_ms = 1000;
const warm_tol: f64 = 0.02;
const shared_anchors = [_]u32{ 2, 4, 8, 12, 16, 24, 32, 48, 64, 65, 96, 97, 128, 129, 192, 193, 256 };
const measure_window_anchors = [_]usize{ 1, 4, 8, 16 };
const measure_shared_anchors = [_]u32{ 2, 16, 32, 64, 65, 96, 97, 128, 129, 192, 193, 256 };

fn splitSharedWidths(lanes_n: usize, total: u32, widths: *[serve.draft.max_streams]usize) usize {
    const n = @min(lanes_n, total);
    for (widths[0..n], 0..) |*w, i| w.* = total / n + @intFromBool(i < total % n);
    return n;
}

/// Time lone verify windows to `widest` and shared anchor totals up to `eng.round_rows` over `streams` lanes.
pub fn measureShared(r: anytype, widest: usize, streams: usize, out: *serve.costs.Costs) !void {
    try serve.costs.windows(r, widest, out);
    out.shareds = 0;
    const lanes_n = @min(streams, serve.draft.max_streams);
    if (lanes_n == 0) return;
    for (shared_anchors) |total| {
        if (total > eng.round_rows or total > lanes_n * widest) break;
        var widths: [serve.draft.max_streams]usize = undefined;
        const n = splitSharedWidths(lanes_n, total, &widths);
        out.shared[out.shareds] = .{ .width = total, .ms = try r.time(widths[0..n]) };
        out.shareds += 1;
    }
}

/// Anchor-based calibration with self-healing spike re-measurement and guaranteed monotonicity.
pub fn measureAnchors(r: anytype, widest: usize, streams: usize, out: *serve.costs.Costs) !void {
    const lim = @min(widest, out.window.len);
    out.windows = lim;
    var anchor_w: [measure_window_anchors.len + 1]usize = undefined;
    var anchor_ms: [measure_window_anchors.len + 1]f64 = undefined;
    var na: usize = 0;
    for (measure_window_anchors) |aw| {
        if (aw > lim) break;
        anchor_w[na] = aw;
        anchor_ms[na] = try r.time(&.{aw});
        na += 1;
    }
    if (na == 0 or anchor_w[na - 1] < lim) {
        anchor_w[na] = lim;
        anchor_ms[na] = try r.time(&.{lim});
        na += 1;
    }
    var win_bad = false;
    for (0..na) |ai| {
        if (windowAnchorSuspicious(anchor_ms[0..na], ai)) {
            win_bad = true;
            break;
        }
    }
    if (win_bad) {
        for (0..na) |ai| anchor_ms[ai] = try r.time(&.{anchor_w[ai]});
    }
    sanitizeSliceMonotonic(anchor_ms[0..na]);
    for (0..lim) |idx| {
        const w = idx + 1;
        var ms_val: f64 = anchor_ms[na - 1];
        for (0..na) |ai| {
            if (w == anchor_w[ai]) {
                ms_val = anchor_ms[ai];
                break;
            }
            if (ai + 1 < na and w > anchor_w[ai] and w < anchor_w[ai + 1]) {
                const frac = @as(f64, @floatFromInt(w - anchor_w[ai])) / @as(f64, @floatFromInt(anchor_w[ai + 1] - anchor_w[ai]));
                ms_val = anchor_ms[ai] + frac * (anchor_ms[ai + 1] - anchor_ms[ai]);
                break;
            }
        }
        out.window[idx] = .{ .width = @intCast(w), .ms = ms_val };
    }
    serve.costs.poolWindowRows(out.window[0..out.windows]);
    out.shareds = 0;
    const lanes_n = @min(streams, serve.draft.max_streams);
    if (lanes_n > 0) {
        for (measure_shared_anchors) |total| {
            if (total > eng.round_rows or total > lanes_n * widest) break;
            var widths: [serve.draft.max_streams]usize = undefined;
            const n = splitSharedWidths(lanes_n, total, &widths);
            out.shared[out.shareds] = .{ .width = total, .ms = try r.time(widths[0..n]) };
            out.shareds += 1;
        }
        const base_w1 = if (na > 0) anchor_ms[0] else 0;
        for (0..2) |_| {
            var any_bad = false;
            for (0..out.shareds) |si| {
                if (!sharedAnchorSuspicious(out.shared[0..out.shareds], si, base_w1)) continue;
                any_bad = true;
                var widths: [serve.draft.max_streams]usize = undefined;
                const n = splitSharedWidths(lanes_n, out.shared[si].width, &widths);
                out.shared[si].ms = try r.time(widths[0..n]);
            }
            if (!any_bad) break;
        }
        sanitizeMonotonic(out.shared[0..out.shareds]);
    }
}

/// Lone verify windows to `widest` rows and shared rounds over the engine's slots, timed into `out`.
pub fn measure(e: *eng.Engine, widest: usize, out: *serve.costs.Costs) !void {
    const slots = @min(e.streams(), serve.draft.max_streams);
    var opened: usize = 0;
    defer for (0..opened) |i| e.kv.close(i);
    while (opened < slots) : (opened += 1) try e.kv.open(opened, eng.round_rows);
    e.calibrating = true;
    defer e.calibrating = false;
    var r = try Rig.init(e);
    defer r.deinit();
    const warm_seg = [_]eng.Segment{.{ .slot = 0, .tokens = r.tokens[0..widest], .p0 = 0 }};
    const warm_run: Rig.Run = .{ .r = &r, .segments = &warm_seg, .rows = widest };
    const warm_start = std.Io.Clock.awake.now(e.io).toNanoseconds();
    var prev_warm_ms: f64 = 0;
    var warm_iters: usize = 0;
    while (true) : (warm_iters += 1) {
        const dt = try Rig.onceTimed(warm_run);
        const elapsed_ns = std.Io.Clock.awake.now(e.io).toNanoseconds() - warm_start;
        if (elapsed_ns >= max_warm_ms * std.time.ns_per_ms) break;
        if (warm_iters >= 2 and elapsed_ns >= min_warm_ms * std.time.ns_per_ms) {
            const lo = @min(prev_warm_ms, dt);
            if (lo > 0 and @abs(dt - prev_warm_ms) <= warm_tol * lo) break;
        }
        prev_warm_ms = dt;
    }
    try measureAnchors(&r, widest, slots, out);
}

test "muse_glimmer hip draft: shared cost anchors span 2..256 rows across 16 streams" {
    const Fake = struct {
        pub fn time(_: @This(), widths: []const usize) !f64 {
            var rows: usize = 0;
            for (widths) |w| rows += w;
            return @floatFromInt(rows);
        }
    };
    var out: serve.costs.Costs = .{};
    try measureShared(Fake{}, 16, 16, &out);
    try std.testing.expectEqual(@as(usize, 16), out.windows);
    try std.testing.expectEqual(shared_anchors.len, out.shareds);
    try std.testing.expectEqual(@as(u32, 256), out.shared[out.shareds - 1].width);
    try std.testing.expectApproxEqAbs(@as(f64, 256), out.shared[out.shareds - 1].ms, 1e-12);
    var narrow: serve.costs.Costs = .{};
    try measureShared(Fake{}, 16, 4, &narrow);
    try std.testing.expectEqual(@as(u32, 64), narrow.shared[narrow.shareds - 1].width);
}

test "muse_glimmer hip draft: sampleSteady converges on clean pairs, boost settle, spikes, and noisy medians" {
    const Seq = struct {
        vals: []const f64,
        idx: *usize,
        fn run(s: @This()) anyerror!f64 {
            const v = s.vals[s.idx.*];
            s.idx.* += 1;
            return v;
        }
    };
    {
        var idx: usize = 0;
        const got = try sampleSteady(Seq{ .vals = &.{ 25.5, 25.6, 99.0 }, .idx = &idx }, Seq.run);
        try std.testing.expectEqual(@as(usize, 2), idx);
        try std.testing.expectApproxEqAbs(@as(f64, 25.55), got, 1e-9);
    }
    {
        var idx: usize = 0;
        const got = try sampleSteady(Seq{ .vals = &.{ 84.0, 87.3, 87.5 }, .idx = &idx }, Seq.run);
        try std.testing.expectEqual(@as(usize, 3), idx);
        try std.testing.expectApproxEqAbs(@as(f64, 87.4), got, 1e-9);
    }
    {
        var idx: usize = 0;
        const got = try sampleSteady(Seq{ .vals = &.{ 314.0, 54.1, 54.2 }, .idx = &idx }, Seq.run);
        try std.testing.expectEqual(@as(usize, 3), idx);
        try std.testing.expectApproxEqAbs(@as(f64, 54.15), got, 1e-9);
    }
    {
        var idx: usize = 0;
        const got = try sampleSteady(Seq{ .vals = &.{ 60.0, 34.0, 48.0, 35.0, 42.0 }, .idx = &idx }, Seq.run);
        try std.testing.expectEqual(@as(usize, 5), idx);
        try std.testing.expectApproxEqAbs(@as(f64, 42.0), got, 1e-9);
    }
}

test "muse_glimmer hip draft: measureAnchors re-measures spiked anchors and guarantees monotonic costs" {
    const FaultyRig = struct {
        calls: [257]usize = @splat(0),
        spike_w16: bool = false,
        spike_s64: bool = false,
        spike_s192: bool = false,
        persistent_s64: bool = false,

        fn trueCost(rows: usize) f64 {
            return switch (rows) {
                1 => 25.5,
                2 => 25.6,
                4 => 25.7,
                8 => 25.9,
                16 => 26.3,
                32 => 27.4,
                64 => 30.0,
                65 => 30.8,
                96 => 34.2,
                97 => 34.8,
                128 => 39.7,
                129 => 40.5,
                192 => 54.0,
                193 => 55.2,
                256 => 67.5,
                else => 25.5 + @as(f64, @floatFromInt(rows)) * 0.16,
            };
        }

        pub fn time(self: *@This(), widths: []const usize) !f64 {
            var rows: usize = 0;
            for (widths) |w| rows += w;
            const call = self.calls[rows];
            self.calls[rows] += 1;
            const base = trueCost(rows);
            if (self.spike_w16 and rows == 16 and widths.len == 1 and call == 0) return 41.49;
            if (self.spike_s64 and rows == 64 and call == 0) return 60.40;
            if (self.spike_s192 and rows == 192 and call == 0) return 314.08;
            if (self.persistent_s64 and rows == 64) return 60.40;
            return base;
        }
    };
    {
        var rig: FaultyRig = .{ .spike_w16 = true, .spike_s64 = true, .spike_s192 = true };
        var out: serve.costs.Costs = .{};
        try measureAnchors(&rig, 16, 16, &out);
        try std.testing.expectApproxEqAbs(@as(f64, 26.3), out.window[15].ms, 1e-6);
        for (out.shared[0..out.shareds]) |sc| {
            if (sc.width == 64) try std.testing.expectApproxEqAbs(@as(f64, 30.0), sc.ms, 1e-6);
            if (sc.width == 192) try std.testing.expectApproxEqAbs(@as(f64, 54.0), sc.ms, 1e-6);
        }
        for (1..out.shareds) |i| try std.testing.expect(out.shared[i - 1].ms <= out.shared[i].ms);
    }
    {
        var rig: FaultyRig = .{ .persistent_s64 = true };
        var out: serve.costs.Costs = .{};
        try measureAnchors(&rig, 16, 16, &out);
        for (1..out.shareds) |i| try std.testing.expect(out.shared[i - 1].ms <= out.shared[i].ms);
        for (out.shared[0..out.shareds]) |sc| {
            if (sc.width == 64) try std.testing.expectApproxEqAbs(@as(f64, 30.8), sc.ms, 1e-6);
        }
    }
}
