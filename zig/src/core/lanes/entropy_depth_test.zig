//! Unit and end-to-end verification parity tests for the entropy/fork speculative draft-depth governor.
const std = @import("std");
const ed = @import("entropy_depth.zig");
const Config = @import("config.zig").Config;
const Cost = @import("config.zig").Cost;
const Engine = @import("engine.zig").Engine;
const sm = @import("stream.zig");
const be = @import("backend.zig");
const accept = @import("accept.zig");
const logprob = @import("logprob.zig");
const sampling = @import("sampling.zig");
const fake = @import("fake.zig");

const gpa = std.testing.allocator;
const vocab: usize = 16;
const test_prompt = [_]u32{ 1, 3, 5, 7 };

fn f32ToBf16(x: f32) u16 {
    return @intCast(@as(u32, @bitCast(x)) >> 16);
}

const Scenario = enum { calm_run, fork_heavy, mixed };

const RegimeBackend = struct {
    const Lane = struct {
        scenario: Scenario,
        history: std.ArrayList(u32) = .empty,
        rows: std.ArrayList(u32) = .empty,
        held: std.ArrayList(u32) = .empty,
        base: usize = 0,
        fn deinit(l: *Lane, a: std.mem.Allocator) void {
            l.history.deinit(a);
            l.rows.deinit(a);
            l.held.deinit(a);
        }
    };

    a: std.mem.Allocator,
    default_scenario: Scenario,
    lanes: std.AutoHashMapUnmanaged(*sm.Stream, Lane) = .empty,
    handles: std.ArrayList(u32) = .empty,
    max_draft_depth: u32 = 0,

    fn init(a: std.mem.Allocator, scenario: Scenario) RegimeBackend {
        return .{ .a = a, .default_scenario = scenario };
    }

    fn deinit(x: *RegimeBackend) void {
        var it = x.lanes.valueIterator();
        while (it.next()) |l| l.deinit(x.a);
        x.lanes.deinit(x.a);
        x.handles.deinit(x.a);
    }

    fn setScenario(x: *RegimeBackend, s: *sm.Stream, scenario: Scenario) !void {
        const gop = try x.lanes.getOrPut(x.a, s);
        if (!gop.found_existing) gop.value_ptr.* = .{ .scenario = scenario } else gop.value_ptr.scenario = scenario;
    }

    fn backend(x: *RegimeBackend) be.Backend {
        return .{
            .ptr = x,
            .vtable = &.{
                .prefill = prefill,
                .first = first,
                .first_row = firstRow,
                .queue = queue,
                .read = read,
                .verify = verify,
                .keep = keep,
                .draft = draft,
                .release = release,
            },
        };
    }

    fn self(ptr: *anyopaque) *RegimeBackend {
        return @ptrCast(@alignCast(ptr));
    }

    fn isFork(scenario: Scenario, pos: u64) bool {
        return switch (scenario) {
            .calm_run => false,
            .fork_heavy => true,
            .mixed => (pos % 18) >= 10,
        };
    }

    fn logitsAt(scenario: Scenario, history: []const u32, pos: u64) [vocab]f32 {
        var h: u64 = 0x9e3779b97f4a7c15 ^ (pos *% 0xbf58476d1ce4e5b9);
        for (history) |t| h = (h *% 33) ^ t;
        const p: usize = @intCast(h % vocab);
        const r: usize = (p + 1) % vocab;
        var out: [vocab]f32 = @splat(-4.0);
        if (isFork(scenario, pos)) {
            out[p] = 5.0;
            out[r] = 4.95;
        } else {
            out[p] = 10.0;
            out[r] = 0.0;
        }
        return out;
    }

    fn drawToken(x: *RegimeBackend, sc: Scenario, hist: []const u32, samp: ?sampling.Sampling, pos: u64) !struct { tok: u32, logits: [vocab]f32 } {
        const logits = logitsAt(sc, hist, pos);
        if (samp) |s| {
            var vals: [vocab]f64 = undefined;
            var ids: [vocab]u64 = undefined;
            for (0..vocab) |i| {
                vals[i] = logits[i];
                ids[i] = i;
            }
            return .{ .tok = @intCast(try sampling.choose(x.a, &vals, &ids, pos, s)), .logits = logits };
        }
        var best: usize = 0;
        for (1..vocab) |i| if (logits[i] > logits[best]) {
            best = i;
        };
        return .{ .tok = @intCast(best), .logits = logits };
    }

    fn prefill(ptr: *anyopaque, s: *sm.Stream) anyerror!void {
        const x = self(ptr);
        const gop = try x.lanes.getOrPut(x.a, s);
        if (!gop.found_existing) gop.value_ptr.* = .{ .scenario = x.default_scenario };
        gop.value_ptr.history.clearRetainingCapacity();
        try gop.value_ptr.history.appendSlice(x.a, s.prompt());
    }

    fn first(ptr: *anyopaque, s: *sm.Stream, pos: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes.getPtr(s).?;
        const res = try x.drawToken(l.scenario, l.history.items, s.sampling, pos);
        const h: u64 = x.handles.items.len;
        try x.handles.append(x.a, res.tok);
        return h;
    }

    fn firstRow(ptr: *anyopaque, s: *sm.Stream) anyerror!logprob.Row {
        const x = self(ptr);
        const l = x.lanes.getPtr(s).?;
        const res = try x.drawToken(l.scenario, l.history.items, s.sampling, l.history.items.len);
        return logprob.f32Row(&res.logits, res.tok, s.logprobs.?);
    }

    fn queue(ptr: *anyopaque, s: *sm.Stream, feed: be.Feed, pos: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes.getPtr(s).?;
        try l.history.append(x.a, switch (feed) {
            .handle => |h| x.handles.items[@intCast(h)],
            .value => |v| v,
        });
        const res = try x.drawToken(l.scenario, l.history.items, s.sampling, pos);
        const h: u64 = x.handles.items.len;
        try x.handles.append(x.a, res.tok);
        return h;
    }

    fn read(ptr: *anyopaque, handle: u64) anyerror!u32 {
        return self(ptr).handles.items[@intCast(handle)];
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const x = self(ptr);
        for (windows, out) |w, o| {
            const l = x.lanes.getPtr(w.stream).?;
            l.base = l.history.items.len;
            l.rows.clearRetainingCapacity();
            try l.rows.append(x.a, w.pending);
            try l.rows.appendSlice(x.a, l.held.items[0..w.held]);
            try l.rows.appendSlice(x.a, w.tokens);
            @memcpy(o.drafts, l.rows.items[1..]);
            const parents = if (w.parents) |ps| try x.a.dupe(i32, ps) else try accept.rowParents(x.a, l.rows.items.len, null);
            defer x.a.free(parents);
            for (0..l.rows.items.len) |r| {
                l.history.shrinkRetainingCapacity(l.base);
                var path: std.ArrayList(u32) = .empty;
                defer path.deinit(x.a);
                var at: i32 = @intCast(r);
                while (at >= 0) : (at = parents[@intCast(at)]) try path.insert(x.a, 0, l.rows.items[@intCast(at)]);
                try l.history.appendSlice(x.a, path.items);
                const res = try x.drawToken(l.scenario, l.history.items, w.stream.sampling, w.positions[r]);
                o.sampled[r] = res.tok;
                if (o.rows.len > 0) o.rows[r] = logprob.f32Row(&res.logits, res.tok, w.stream.logprobs.?);
            }
            l.history.shrinkRetainingCapacity(l.base);
            try l.history.appendSlice(x.a, l.rows.items);
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const x = self(ptr);
        for (windows, paths) |w, path| {
            const l = x.lanes.getPtr(w.stream).?;
            l.history.shrinkRetainingCapacity(l.base);
            for (path) |r| try l.history.append(x.a, l.rows.items[r]);
        }
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const x = self(ptr);
        for (requests) |r| {
            x.max_draft_depth = @max(x.max_draft_depth, r.depth);
            const l = x.lanes.getPtr(r.stream).?;
            var guess: std.ArrayList(u32) = .empty;
            defer guess.deinit(x.a);
            if (r.rows) |path| {
                try guess.appendSlice(x.a, l.history.items[0..l.base]);
                for (path) |row| try guess.append(x.a, l.rows.items[row]);
            } else try guess.appendSlice(x.a, l.history.items);
            const pending = if (r.first) |feed| switch (feed) {
                .handle => |h| x.handles.items[@intCast(h)],
                .value => |v| v,
            } else r.follow[r.follow.len - 1];
            l.held.clearRetainingCapacity();
            try guess.append(x.a, pending);
            for (0..r.depth) |j| {
                const pos = r.position + j;
                const res = try x.drawToken(l.scenario, guess.items, r.stream.sampling, pos);
                const tok = if (isFork(l.scenario, pos)) (res.tok + 1) % @as(u32, vocab) else res.tok;
                try l.held.append(x.a, tok);
                try guess.append(x.a, tok);
            }
        }
    }

    fn release(ptr: *anyopaque, s: *sm.Stream) void {
        const x = self(ptr);
        if (x.lanes.fetchRemove(s)) |kv| {
            var l = kv.value;
            l.deinit(x.a);
        }
    }
};

fn testConfig(entropy_on: bool, prior: []const f64) !Config {
    const win_costs = [_]Cost{
        .{ .width = 1, .ms = 1.0 },  .{ .width = 2, .ms = 1.08 }, .{ .width = 3, .ms = 1.16 },
        .{ .width = 4, .ms = 1.24 }, .{ .width = 5, .ms = 1.32 }, .{ .width = 6, .ms = 1.40 },
        .{ .width = 7, .ms = 1.48 },
    };
    const shared_costs = [_]Cost{
        .{ .width = 1, .ms = 1.0 },  .{ .width = 2, .ms = 1.05 },  .{ .width = 4, .ms = 1.15 },
        .{ .width = 8, .ms = 1.35 }, .{ .width = 16, .ms = 1.75 },
    };
    var cfg = try Config.init(gpa, .{
        .exact_width = 16,
        .mtp = true,
        .speculate = true,
        .speculate_early = false,
        .drafts = 6,
        .draft_prior = prior,
        .window_costs = &win_costs,
        .shared_costs = &shared_costs,
        .mtp_step_ms = 0.05,
        .hidden_rows = true,
        .batch_rows = 32,
        .max_streams = 8,
        .shared_heads = true,
        .draft_streams = true,
    }, 16, 6);
    cfg.timed = false;
    cfg.k.entropy_depth = entropy_on;
    return cfg;
}

const RunSummary = struct {
    tokens: []u32,
    rows: []logprob.Row,
    drafted: u64,
    accepted: u64,
    wasted: u64,
    rounds: u64,
    max_draft_depth: u32,
    stretches: u64,
    fork_throttles: u64,
    fn deinit(r: RunSummary, a: std.mem.Allocator) void {
        a.free(r.tokens);
        a.free(r.rows);
    }
};

fn runOne(sc: Scenario, drafts: bool, entropy_on: bool, samp: ?sampling.Sampling, prior: []const f64, seed_gov: ?ed.Governor) !RunSummary {
    var cfg = try testConfig(entropy_on, prior);
    defer cfg.deinit(gpa);
    var rb = RegimeBackend.init(gpa, sc);
    defer rb.deinit();
    var clock: fake.FixedClock = .{};
    var eng = Engine.init(gpa, &cfg, rb.backend(), clock.clock());
    defer eng.deinit();
    var stream = try sm.Stream.init(gpa, .{ .id = "s0", .prompt = &test_prompt, .max_new = 36, .eos = &.{99}, .sampling = samp, .drafts = drafts, .logprobs = 4 });
    defer stream.deinit(gpa);
    if (seed_gov) |g| stream.entropy_gov = g;
    try eng.addStream(&stream);
    while (eng.activeCount() > 0) try eng.step();
    return .{
        .tokens = try gpa.dupe(u32, stream.emitted()),
        .rows = try gpa.dupe(logprob.Row, stream.rows.items),
        .drafted = stream.drafted,
        .accepted = stream.accepted,
        .wasted = stream.drafted - stream.accepted,
        .rounds = stream.rounds,
        .max_draft_depth = rb.max_draft_depth,
        .stretches = if (stream.entropy_gov) |g| g.stretches else 0,
        .fork_throttles = if (stream.entropy_gov) |g| g.fork_throttles else 0,
    };
}

fn runSharedPair(entropy_on: bool, samp: sampling.Sampling, prior: []const f64) !struct { a: RunSummary, b: RunSummary } {
    var cfg = try testConfig(entropy_on, prior);
    defer cfg.deinit(gpa);
    var rb = RegimeBackend.init(gpa, .calm_run);
    defer rb.deinit();
    var clock: fake.FixedClock = .{};
    var eng = Engine.init(gpa, &cfg, rb.backend(), clock.clock());
    defer eng.deinit();
    var a = try sm.Stream.init(gpa, .{ .id = "calm", .prompt = &test_prompt, .max_new = 36, .eos = &.{99}, .drafts = true, .logprobs = 4 });
    defer a.deinit(gpa);
    var b = try sm.Stream.init(gpa, .{ .id = "fork", .prompt = &test_prompt, .max_new = 36, .eos = &.{99}, .sampling = samp, .drafts = true, .logprobs = 4 });
    defer b.deinit(gpa);
    if (entropy_on) a.entropy_gov = ed.Governor.init(1, 6, 2, .{});
    try rb.setScenario(&a, .calm_run);
    try rb.setScenario(&b, .fork_heavy);
    try eng.addStream(&a);
    try eng.addStream(&b);
    while (eng.activeCount() > 0) try eng.step();
    return .{
        .a = .{ .tokens = try gpa.dupe(u32, a.emitted()), .rows = try gpa.dupe(logprob.Row, a.rows.items), .drafted = a.drafted, .accepted = a.accepted, .wasted = a.drafted - a.accepted, .rounds = a.rounds, .max_draft_depth = rb.max_draft_depth, .stretches = if (a.entropy_gov) |g| g.stretches else 0, .fork_throttles = if (a.entropy_gov) |g| g.fork_throttles else 0 },
        .b = .{ .tokens = try gpa.dupe(u32, b.emitted()), .rows = try gpa.dupe(logprob.Row, b.rows.items), .drafted = b.drafted, .accepted = b.accepted, .wasted = b.drafted - b.accepted, .rounds = b.rounds, .max_draft_depth = rb.max_draft_depth, .stretches = if (b.entropy_gov) |g| g.stretches else 0, .fork_throttles = if (b.entropy_gov) |g| g.fork_throttles else 0 },
    };
}

fn expectRowsBitIdentical(a: []const logprob.Row, b: []const logprob.Row) !void {
    try std.testing.expectEqual(a.len, b.len);
    for (a, b) |x, y| {
        try std.testing.expectEqual(x.token, y.token);
        try std.testing.expectEqual(x.count, y.count);
        try std.testing.expectEqual(x.forced, y.forced);
        try std.testing.expectEqual(@as(u32, @bitCast(x.logprob)), @as(u32, @bitCast(y.logprob)));
        for (0..x.count) |i| {
            try std.testing.expectEqual(x.ids[i], y.ids[i]);
            try std.testing.expectEqual(@as(u32, @bitCast(x.logprobs[i])), @as(u32, @bitCast(y.logprobs[i])));
        }
    }
}

test "entropy draft gov: deterministic low-entropy stretch ramps cleanly to max_k" {
    const calm = ed.Signal.fromTopProbs(&.{ 0.985, 0.010, 0.003, 0.002 });
    try std.testing.expect(calm.valid and calm.entropy_bits < 0.20 and calm.margin > 0.95);
    var g1 = ed.Governor.init(1, 7, 2, .{});
    var g2 = ed.Governor.init(1, 7, 2, .{});
    for ([_]u32{ 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 7 }) |want| {
        const k1 = g1.observe(calm);
        try std.testing.expectEqual(want, k1);
        try std.testing.expectEqual(k1, g2.observe(calm));
    }
    try std.testing.expectEqual(@as(u64, 5), g1.stretches);
    try std.testing.expectEqual(@as(u64, 0), g1.fork_throttles);
    try std.testing.expectEqual(@as(u64, 0), g1.fail_closed_events);
    try std.testing.expectEqual(ed.Regime.calm, g1.last_regime);
}

test "entropy draft gov: bimodal decision fork throttles immediately to min_k" {
    const calm = ed.Signal.fromTopProbs(&.{ 0.99, 0.005, 0.003, 0.002 });
    const fork = ed.Signal.fromTopProbs(&.{ 0.49, 0.48, 0.02, 0.01 });
    try std.testing.expect(fork.valid and fork.isBimodalFork(.{}));
    for ([_]u32{ 1, 0 }) |min_k| {
        var g = ed.Governor.init(min_k, 6, 2, .{});
        for (0..10) |_| _ = g.observe(calm);
        try std.testing.expectEqual(@as(u32, 6), g.current_k);
        try std.testing.expectEqual(min_k, g.observe(fork));
        try std.testing.expectEqual(ed.Regime.bimodal_fork, g.last_regime);
        try std.testing.expectEqual(@as(u64, 1), g.fork_throttles);
        try std.testing.expect(g.isThrottled());
        try std.testing.expectEqual(min_k, g.observe(calm));
        try std.testing.expectEqual(min_k, g.observe(calm));
        try std.testing.expectEqual(min_k + 1, g.observe(calm));
        try std.testing.expect(!g.isThrottled());
    }
}

test "entropy draft gov: uniform high-entropy and flat tail throttle immediately to min_k" {
    const calm = ed.Signal.fromTopProbs(&.{ 0.99, 0.005, 0.003, 0.002 });
    const uniform4 = ed.Signal.fromTopProbs(&.{ 0.25, 0.25, 0.25, 0.25 });
    const flat10 = ed.Signal.fromTopProbs(&.{ 0.10, 0.10, 0.10, 0.10 });
    try std.testing.expect(uniform4.valid and uniform4.entropy_bits >= 1.99);
    try std.testing.expect(flat10.valid and flat10.entropy_bits >= 3.30);
    var g = ed.Governor.init(1, 6, 3, .{});
    for (0..8) |_| _ = g.observe(calm);
    try std.testing.expectEqual(@as(u32, 6), g.current_k);
    try std.testing.expectEqual(@as(u32, 1), g.observe(uniform4));
    try std.testing.expect(g.last_regime == .bimodal_fork or g.last_regime == .high_entropy);
    for (0..10) |_| _ = g.observe(calm);
    try std.testing.expect(g.current_k >= 4);
    try std.testing.expectEqual(@as(u32, 1), g.observe(flat10));
    try std.testing.expectEqual(ed.Regime.high_entropy, g.last_regime);
    try std.testing.expect(g.entropy_throttles >= 1);
}

test "entropy draft gov: NaN, Inf, negative, degenerate, and forced signals fail closed" {
    const calm = ed.Signal.fromTopProbs(&.{ 0.99, 0.005, 0.003, 0.002 });
    const nan = std.math.nan(f32);
    const pos_inf = std.math.inf(f32);
    const neg_inf = -std.math.inf(f32);
    const forced_row = logprob.f32Row(&.{ 8.0, 0.0, 0.0, 0.0 }, 0, 4).forToken(1);
    var bad_lp_row = logprob.f32Row(&.{ 8.0, 0.0, 0.0, 0.0 }, 0, 4);
    bad_lp_row.logprobs[0] = 0.5;
    const bads = [_]ed.Signal{
        ed.Signal.fromTopProbs(&.{}),
        ed.Signal.fromTopProbs(&.{nan}),
        ed.Signal.fromTopProbs(&.{pos_inf}),
        ed.Signal.fromTopProbs(&.{neg_inf}),
        ed.Signal.fromTopProbs(&.{ nan, 0.5 }),
        ed.Signal.fromTopProbs(&.{ pos_inf, 0.1 }),
        ed.Signal.fromTopProbs(&.{ neg_inf, 0.5 }),
        ed.Signal.fromTopProbs(&.{ -0.05, 1.0 }),
        ed.Signal.fromTopProbs(&.{ 0.0, 0.0, 0.0, 0.0 }),
        ed.Signal.fromTopProbs(&.{ 0.80, 0.80 }),
        ed.Signal.fromLogits(&.{}),
        ed.Signal.fromLogits(&.{ nan, 1.0 }),
        ed.Signal.fromLogits(&.{ pos_inf, 1.0 }),
        ed.Signal.fromLogits(&.{ neg_inf, neg_inf }),
        ed.Signal.fromBf16Logits(&.{ 0x7fc0, f32ToBf16(1.0) }),
        ed.Signal.fromBf16Logits(&.{ 0x7f80, f32ToBf16(1.0) }),
        ed.Signal.fromLogRow(forced_row),
        ed.Signal.fromLogRow(bad_lp_row),
        .{ .top1 = nan, .top2 = 0.0, .margin = 1.0, .entropy_bits = 0.1, .valid = true },
    };
    var g = ed.Governor.init(1, 6, 3, .{});
    for (bads) |bad| {
        for (0..8) |_| _ = g.observe(calm);
        try std.testing.expect(g.current_k >= 3);
        try std.testing.expectEqual(@as(u32, 1), g.observe(bad));
        try std.testing.expectEqual(ed.Regime.fail_closed, g.last_regime);
        try std.testing.expect(g.isThrottled());
    }
    try std.testing.expectEqual(@as(u64, bads.len), g.fail_closed_events);
    for (0..4) |_| _ = g.observe(calm);
    try std.testing.expect(g.current_k >= 2 and !g.isThrottled());
    var bad_pol = ed.Governor.init(1, 6, 3, .{ .stretch_entropy_bits = nan });
    try std.testing.expectEqual(@as(u32, 1), bad_pol.observe(calm));
    try std.testing.expectEqual(ed.Regime.fail_closed, bad_pol.last_regime);
}

test "entropy draft gov: hysteresis bounds oscillation on choppy calm, neutral, and fork streams" {
    const calm = ed.Signal.fromTopProbs(&.{ 0.99, 0.005, 0.003, 0.002 });
    const neutral = ed.Signal.fromTopProbs(&.{ 0.72, 0.18, 0.06, 0.04 });
    const fork = ed.Signal.fromTopProbs(&.{ 0.49, 0.48, 0.02, 0.01 });

    var g_alt = ed.Governor.init(1, 6, 3, .{});
    var changes: usize = 0;
    var prev = g_alt.current_k;
    for (0..20) |i| {
        const k = g_alt.observe(if (i % 2 == 0) calm else neutral);
        if (k != prev) changes += 1;
        prev = k;
    }
    try std.testing.expectEqual(@as(usize, 0), changes);

    var g_chop = ed.Governor.init(1, 6, 3, .{});
    try std.testing.expectEqual(@as(u32, 1), g_chop.observe(fork));
    for (0..20) |i| try std.testing.expectEqual(@as(u32, 1), g_chop.observe(if (i % 2 == 0) calm else fork));

    var g_cool = ed.Governor.init(1, 6, 2, .{});
    for (0..10) |_| _ = g_cool.observe(calm);
    try std.testing.expectEqual(@as(u32, 6), g_cool.current_k);
    for (0..24) |_| _ = g_cool.observe(neutral);
    try std.testing.expectEqual(@as(u32, 2), g_cool.current_k);
}

test "entropy draft gov: signal extraction across logprob rows, scalar fallback, f32 and bf16 logits" {
    const sig_f32 = ed.Signal.fromLogits(&.{ 10.0, 0.0, 0.0, 0.0, -std.math.inf(f32) });
    const sig_bf16 = ed.Signal.fromBf16Logits(&.{ f32ToBf16(10.0), f32ToBf16(0.0), f32ToBf16(0.0), f32ToBf16(0.0), 0xff80 });
    const sig_row4 = ed.Signal.fromLogRow(logprob.f32Row(&.{ 10.0, 0.0, 0.0, 0.0 }, 0, 4));
    const sig_row0 = ed.Signal.fromLogRow(logprob.f32Row(&.{ 10.0, 0.0, 0.0, 0.0 }, 0, 0));
    try std.testing.expect(sig_f32.valid and sig_bf16.valid and sig_row4.valid and sig_row0.valid);
    try std.testing.expectApproxEqAbs(sig_f32.top1, sig_bf16.top1, 1e-4);
    try std.testing.expectApproxEqAbs(sig_f32.entropy_bits, sig_row4.entropy_bits, 1e-3);
    try std.testing.expect(sig_row0.margin > 0.99 and sig_row0.entropy_bits < 0.05);
    const sig_fork0 = ed.Signal.fromLogRow(logprob.f32Row(&.{ 5.0, 4.95, -4.0, -4.0 }, 0, 0));
    try std.testing.expect(sig_fork0.valid and sig_fork0.isBimodalFork(.{}));
}

test "entropy draft gov: end-to-end speculative verify parity (greedy and sampled, 0 diffs, fork savings)" {
    const high_prior = [_]f64{ 0.92, 0.90, 0.88, 0.86, 0.84, 0.82 };
    const low_prior = [_]f64{ 0.65, 0.50, 0.25, 0.20, 0.15, 0.10 };
    const samp = sampling.Sampling{ .seed = 0x5eed_1234, .temperature = 0.75, .top_k = 8, .top_p = 0.95 };

    for ([_]?sampling.Sampling{ null, samp }) |mode| {
        const plain_fork = try runOne(.fork_heavy, false, false, mode, &high_prior, null);
        defer plain_fork.deinit(gpa);
        const off_fork = try runOne(.fork_heavy, true, false, mode, &high_prior, null);
        defer off_fork.deinit(gpa);
        const off_repeat = try runOne(.fork_heavy, true, false, mode, &high_prior, null);
        defer off_repeat.deinit(gpa);
        const on_fork = try runOne(.fork_heavy, true, true, mode, &high_prior, null);
        defer on_fork.deinit(gpa);

        try std.testing.expectEqualSlices(u32, plain_fork.tokens, off_fork.tokens);
        try std.testing.expectEqualSlices(u32, plain_fork.tokens, on_fork.tokens);
        try expectRowsBitIdentical(plain_fork.rows, off_fork.rows);
        try expectRowsBitIdentical(plain_fork.rows, on_fork.rows);
        try std.testing.expectEqual(off_fork.drafted, off_repeat.drafted);
        try std.testing.expectEqual(off_fork.accepted, off_repeat.accepted);
        try std.testing.expect(on_fork.fork_throttles > 0 and on_fork.wasted < off_fork.wasted);

        const plain_calm = try runOne(.calm_run, false, false, mode, &low_prior, null);
        defer plain_calm.deinit(gpa);
        const off_calm = try runOne(.calm_run, true, false, mode, &low_prior, null);
        defer off_calm.deinit(gpa);
        const on_calm = try runOne(.calm_run, true, true, mode, &low_prior, ed.Governor.init(1, 6, 2, .{}));
        defer on_calm.deinit(gpa);

        try std.testing.expectEqualSlices(u32, plain_calm.tokens, off_calm.tokens);
        try std.testing.expectEqualSlices(u32, plain_calm.tokens, on_calm.tokens);
        try expectRowsBitIdentical(plain_calm.rows, on_calm.rows);
        try std.testing.expectEqual(@as(u32, 6), on_calm.max_draft_depth);
        try std.testing.expect(on_calm.stretches > 0 and on_calm.rounds < off_calm.rounds);

        const plain_mix = try runOne(.mixed, false, false, mode, &high_prior, null);
        defer plain_mix.deinit(gpa);
        const off_mix = try runOne(.mixed, true, false, mode, &high_prior, null);
        defer off_mix.deinit(gpa);
        const on_mix = try runOne(.mixed, true, true, mode, &high_prior, ed.Governor.init(1, 6, 2, .{}));
        defer on_mix.deinit(gpa);

        try std.testing.expectEqualSlices(u32, plain_mix.tokens, off_mix.tokens);
        try std.testing.expectEqualSlices(u32, plain_mix.tokens, on_mix.tokens);
        try expectRowsBitIdentical(plain_mix.rows, on_mix.rows);
        try std.testing.expect(on_mix.stretches > 0 and on_mix.fork_throttles > 0 and on_mix.wasted < off_mix.wasted);
    }
}

test "entropy draft gov: shared multi-stream rounds preserve 0-ULP parity and isolate calm vs fork streams" {
    const prior = [_]f64{ 0.90, 0.85, 0.80, 0.75, 0.70, 0.65 };
    const samp = sampling.Sampling{ .seed = 0x1055_1e55, .temperature = 0.8, .top_k = 8, .top_p = 0.95 };
    const plain_a = try runOne(.calm_run, false, false, null, &prior, null);
    defer plain_a.deinit(gpa);
    const plain_b = try runOne(.fork_heavy, false, false, samp, &prior, null);
    defer plain_b.deinit(gpa);

    const off_pair = try runSharedPair(false, samp, &prior);
    defer off_pair.a.deinit(gpa);
    defer off_pair.b.deinit(gpa);
    const on_pair = try runSharedPair(true, samp, &prior);
    defer on_pair.a.deinit(gpa);
    defer on_pair.b.deinit(gpa);

    try std.testing.expectEqualSlices(u32, plain_a.tokens, off_pair.a.tokens);
    try std.testing.expectEqualSlices(u32, plain_a.tokens, on_pair.a.tokens);
    try std.testing.expectEqualSlices(u32, plain_b.tokens, off_pair.b.tokens);
    try std.testing.expectEqualSlices(u32, plain_b.tokens, on_pair.b.tokens);
    try expectRowsBitIdentical(plain_a.rows, on_pair.a.rows);
    try expectRowsBitIdentical(plain_b.rows, on_pair.b.rows);
    try std.testing.expect(on_pair.a.stretches > 0);
    try std.testing.expect(on_pair.b.fork_throttles > 0);
    try std.testing.expect(on_pair.b.wasted < off_pair.b.wasted);
}

test "entropy draft gov: direct Stream.observeEntropy works cleanly with logprobs disabled" {
    const prior = [_]f64{ 0.90, 0.85, 0.80, 0.75, 0.70, 0.65 };
    var cfg = try testConfig(true, &prior);
    defer cfg.deinit(gpa);
    var rb = RegimeBackend.init(gpa, .fork_heavy);
    defer rb.deinit();
    var clock: fake.FixedClock = .{};
    var eng = Engine.init(gpa, &cfg, rb.backend(), clock.clock());
    defer eng.deinit();
    var stream = try sm.Stream.init(gpa, .{ .id = "nolp", .prompt = &test_prompt, .max_new = 12, .eos = &.{99}, .drafts = true, .logprobs = null });
    defer stream.deinit(gpa);
    _ = stream.observeEntropy(ed.Signal.fromTopProbs(&.{ 0.49, 0.48, 0.02, 0.01 }));
    try std.testing.expectEqual(@as(u32, 1), stream.entropy_gov.?.current_k);
    try eng.addStream(&stream);
    while (eng.activeCount() > 0) try eng.step();
    try std.testing.expectEqual(@as(usize, 12), stream.emitted().len);
    try std.testing.expectEqual(@as(u32, 1), rb.max_draft_depth);
}
