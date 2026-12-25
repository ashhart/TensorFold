//! Regression tests for entropy draft-depth governor caps, guards, and shared-round invariants.
const std = @import("std");
const ed = @import("entropy_depth.zig");
const Config = @import("config.zig").Config;
const Cost = @import("config.zig").Cost;
const Model = @import("config.zig").Model;
const Engine = @import("engine.zig").Engine;
const sm = @import("stream.zig");
const be = @import("backend.zig");
const open = @import("open.zig");
const win = @import("windows.zig");
const cut = @import("window_cut.zig");
const logprob = @import("logprob.zig");
const proposer = @import("proposer.zig");
const fake = @import("fake.zig");

const gpa = std.testing.allocator;
const prompt = [_]u32{ 1, 3, 5, 7 };

const TestBackend = struct {
    inner: fake.Fake,
    table: be.Backend.VTable = undefined,
    caps: std.AutoHashMapUnmanaged(*sm.Stream, u32) = .empty,
    default_cap: u32 = 6,
    enable_cap: bool = false,
    fork_rows: bool = false,
    depths: std.ArrayList(u32) = .empty,

    fn init(a: std.mem.Allocator, enable_cap: bool, fork_rows: bool) TestBackend {
        return .{ .inner = .{ .gpa = a }, .enable_cap = enable_cap, .fork_rows = fork_rows };
    }

    fn deinit(x: *TestBackend) void {
        x.caps.deinit(x.inner.gpa);
        x.depths.deinit(x.inner.gpa);
        x.inner.deinit();
    }

    fn setCap(x: *TestBackend, s: *sm.Stream, cap: u32) !void {
        try x.caps.put(x.inner.gpa, s, cap);
    }

    fn backend(x: *TestBackend) be.Backend {
        const base = x.inner.backend();
        x.table = base.vtable.*;
        x.table.prefill = prefill;
        x.table.first = first;
        x.table.first_row = firstRow;
        x.table.queue = queue;
        x.table.read = read;
        x.table.verify = verify;
        x.table.keep = keep;
        x.table.draft = draft;
        x.table.release = release;
        x.table.draft_capacity = if (x.enable_cap) draftCap else null;
        return .{ .ptr = x, .vtable = &x.table };
    }

    fn wrap(ptr: *anyopaque) *TestBackend {
        return @ptrCast(@alignCast(ptr));
    }

    fn draftCap(ptr: *anyopaque, s: *sm.Stream) u32 {
        const x = wrap(ptr);
        return x.caps.get(s) orelse x.default_cap;
    }

    fn prefill(ptr: *anyopaque, s: *sm.Stream) anyerror!void {
        const x = wrap(ptr);
        return x.inner.backend().vtable.prefill(x.inner.backend().ptr, s);
    }

    fn first(ptr: *anyopaque, s: *sm.Stream, pos: u64) anyerror!u64 {
        const x = wrap(ptr);
        return x.inner.backend().vtable.first(x.inner.backend().ptr, s, pos);
    }

    fn firstRow(ptr: *anyopaque, s: *sm.Stream) anyerror!logprob.Row {
        const x = wrap(ptr);
        if (x.fork_rows) return logprob.f32Row(&.{ 5.0, 4.95, -4.0, -4.0 }, 0, s.logprobs.?);
        return logprob.f32Row(&.{ 10.0, 0.0, -4.0, -4.0 }, 0, s.logprobs.?);
    }

    fn queue(ptr: *anyopaque, s: *sm.Stream, feed: be.Feed, pos: u64) anyerror!u64 {
        const x = wrap(ptr);
        return x.inner.backend().vtable.queue(x.inner.backend().ptr, s, feed, pos);
    }

    fn read(ptr: *anyopaque, handle: u64) anyerror!u32 {
        const x = wrap(ptr);
        return x.inner.backend().vtable.read(x.inner.backend().ptr, handle);
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const x = wrap(ptr);
        try x.inner.backend().vtable.verify(x.inner.backend().ptr, windows, out);
        if (x.fork_rows) {
            for (windows, out) |w, o| {
                for (o.rows, 0..) |*row, r| {
                    row.* = logprob.f32Row(&.{ 5.0, 4.95, -4.0, -4.0 }, o.sampled[r] % 4, w.stream.logprobs.?);
                }
            }
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const x = wrap(ptr);
        return x.inner.backend().vtable.keep(x.inner.backend().ptr, windows, paths);
    }

    fn draft(ptr: *anyopaque, reqs: []const be.DraftRequest) anyerror!void {
        const x = wrap(ptr);
        for (reqs) |r| try x.depths.append(x.inner.gpa, r.depth);
        return x.inner.backend().vtable.draft(x.inner.backend().ptr, reqs);
    }

    fn release(ptr: *anyopaque, s: *sm.Stream) void {
        const x = wrap(ptr);
        x.inner.backend().vtable.release(x.inner.backend().ptr, s);
    }
};

const ReadyCopyProposer = struct {
    const tokens = [_]u32{ 10, 11, 12 };

    fn propose(_: *anyopaque, _: []const u32, max_draft: i64) anyerror![]const u32 {
        const n: usize = @intCast(@min(@as(i64, tokens.len), @max(@as(i64, 0), max_draft)));
        return tokens[0..n];
    }

    fn lastMatch(_: *anyopaque) i64 {
        return 16;
    }

    fn asProposer(self: *ReadyCopyProposer) proposer.Proposer {
        return .{ .ptr = self, .vtable = &.{ .propose = propose, .last_match = lastMatch } };
    }
};

fn makeCfg(model_overrides: Model, entropy_on: bool) !Config {
    const win_costs = [_]Cost{
        .{ .width = 1, .ms = 1.0 },  .{ .width = 2, .ms = 1.05 }, .{ .width = 3, .ms = 1.10 },
        .{ .width = 4, .ms = 1.15 }, .{ .width = 5, .ms = 1.20 }, .{ .width = 6, .ms = 1.25 },
        .{ .width = 7, .ms = 1.30 },
    };
    const shared_costs = [_]Cost{
        .{ .width = 1, .ms = 1.0 },  .{ .width = 2, .ms = 1.05 },  .{ .width = 4, .ms = 1.12 },
        .{ .width = 8, .ms = 1.25 }, .{ .width = 16, .ms = 1.50 },
    };
    const prior = [_]f64{ 0.92, 0.90, 0.88, 0.86, 0.84, 0.82 };
    var m = model_overrides;
    if (m.exact_width == 1) m.exact_width = 16;
    if (m.drafts == 1) m.drafts = 6;
    if (m.batch_rows == 0) m.batch_rows = 32;
    if (m.max_streams == 0) m.max_streams = 8;
    m.mtp = true;
    m.speculate = true;
    m.hidden_rows = true;
    m.shared_heads = true;
    m.draft_streams = true;
    m.draft_prior = &prior;
    m.window_costs = &win_costs;
    m.shared_costs = &shared_costs;
    var cfg = try Config.init(gpa, m, m.exact_width, m.drafts);
    cfg.timed = false;
    cfg.k.entropy_depth = entropy_on;
    return cfg;
}

fn calmGov(min_k: u32, max_k: u32) ed.Governor {
    var g = ed.Governor.init(min_k, max_k, 2, .{});
    const calm = ed.Signal.fromTopProbs(&.{ 0.99, 0.005, 0.003, 0.002 });
    for (0..12) |_| _ = g.observe(calm);
    return g;
}

fn forkGov(min_k: u32, max_k: u32) ed.Governor {
    var g = ed.Governor.init(min_k, max_k, 2, .{});
    const fork = ed.Signal.fromTopProbs(&.{ 0.49, 0.48, 0.02, 0.01 });
    _ = g.observe(fork);
    return g;
}

test "entropy draft gov: Backend.draft_capacity clamps govern, open.firstDepth, and applyShared" {
    var cfg = try makeCfg(.{}, true);
    defer cfg.deinit(gpa);
    var tb = TestBackend.init(gpa, true, false);
    defer tb.deinit();
    var clock: fake.FixedClock = .{};
    var eng = Engine.init(gpa, &cfg, tb.backend(), clock.clock());
    defer eng.deinit();

    var s0 = try sm.Stream.init(gpa, .{ .id = "cap0", .prompt = &prompt, .max_new = 32, .drafts = true });
    defer s0.deinit(gpa);
    var s1 = try sm.Stream.init(gpa, .{ .id = "cap1", .prompt = &prompt, .max_new = 32, .drafts = true });
    defer s1.deinit(gpa);
    s0.entropy_gov = calmGov(1, 6);
    s1.entropy_gov = calmGov(1, 6);
    try tb.setCap(&s0, 2);
    try tb.setCap(&s1, 5);

    try std.testing.expectEqual(@as(u32, 2), ed.govern(&eng, &s0, 4));
    try std.testing.expectEqual(@as(u32, 2), try open.firstDepth(&eng, &s0, .rule));

    const plans = [_]win.Plan{
        .{ .stream = &s0, .position = 0, .kind = .none },
        .{ .stream = &s1, .position = 0, .kind = .none },
    };
    var budgets = [_]i64{ 1, 1 };
    ed.applyShared(&eng, &plans, &.{ 0, 1 }, &budgets);
    try std.testing.expectEqualSlices(i64, &.{ 2, 5 }, &budgets);

    // Over-capacity incoming budget shrinks cleanly, including zero capacity.
    budgets = .{ 4, 4 };
    ed.applyShared(&eng, &plans, &.{ 0, 1 }, &budgets);
    try std.testing.expectEqualSlices(i64, &.{ 2, 5 }, &budgets);

    try tb.setCap(&s0, 0);
    try std.testing.expectEqual(@as(u32, 0), ed.govern(&eng, &s0, 4));
    try std.testing.expectEqual(@as(u32, 0), try open.firstDepth(&eng, &s0, .rule));
    budgets = .{ 3, 2 };
    ed.applyShared(&eng, &plans, &.{ 0, 1 }, &budgets);
    try std.testing.expectEqualSlices(i64, &.{ 0, 5 }, &budgets);

    // Tight draftRoom() - 1 also clamps in both govern and applyShared.
    var tight = try sm.Stream.init(gpa, .{ .id = "tight", .prompt = &prompt, .max_new = 3, .drafts = true });
    defer tight.deinit(gpa);
    tight.entropy_gov = calmGov(1, 6);
    try tb.setCap(&tight, 6);
    try std.testing.expectEqual(@as(u32, 2), ed.govern(&eng, &tight, 4));
    const tight_plans = [_]win.Plan{.{ .stream = &tight, .position = 0, .kind = .none }};
    var tight_b = [_]i64{1};
    ed.applyShared(&eng, &tight_plans, &.{0}, &tight_b);
    try std.testing.expectEqual(@as(i64, 2), tight_b[0]);
}

test "entropy draft gov: open.firstDepth enforces shared_mtp_cap and opening draft room after observeRows" {
    var cfg = try makeCfg(.{ .shared_mtp_cap = 2, .draft_probabilities = true }, true);
    defer cfg.deinit(gpa);
    var fk: fake.Fake = .{ .gpa = gpa };
    defer fk.deinit();
    var clock: fake.FixedClock = .{};
    var eng = Engine.init(gpa, &cfg, fk.backend(), clock.clock());
    defer eng.deinit();

    var s0 = try sm.Stream.init(gpa, .{ .id = "live", .prompt = &prompt, .max_new = 32, .drafts = true });
    defer s0.deinit(gpa);
    var s1 = try sm.Stream.init(gpa, .{ .id = "join", .prompt = &prompt, .max_new = 32, .drafts = true, .logprobs = 4 });
    defer s1.deinit(gpa);
    var short_s = try sm.Stream.init(gpa, .{ .id = "short", .prompt = &prompt, .max_new = 4, .drafts = true, .logprobs = 4 });
    defer short_s.deinit(gpa);

    const calm_row = logprob.f32Row(&.{ 10.0, 0.0, -4.0, -4.0 }, 0, 4);
    const calm_rows: [12]logprob.Row = @splat(calm_row);
    ed.observeRows(&eng, &s1, &calm_rows);
    ed.observeRows(&eng, &short_s, &calm_rows);
    try std.testing.expectEqual(@as(u32, 6), s1.entropy_gov.?.current_k);

    // Lone stream has no shared_mtp_cap, yet still respects who.draft_room - 1 on token 1.
    try std.testing.expectEqual(@as(u32, 6), try open.firstDepth(&eng, &s1, .rule));
    try std.testing.expectEqual(@as(u32, 2), try open.firstDepth(&eng, &short_s, .rule));

    // Joining a live shared round must never exceed shared_mtp_cap even after observeRows ramped current_k to 6.
    try eng.live.append(gpa, &s0);
    try std.testing.expectEqual(@as(u32, 2), try open.firstDepth(&eng, &s1, .rule));
    try std.testing.expectEqual(@as(u32, 2), try open.firstDepth(&eng, &s1, .head));
}

test "entropy draft gov: applyShared enforces shared_mtp_cap, shared_drafts, pair_drafts, and batch_rows" {
    var fk: fake.Fake = .{ .gpa = gpa };
    defer fk.deinit();
    var clock: fake.FixedClock = .{};

    // 1) shared_mtp_cap alone caps calm growth in applyShared.
    {
        var cfg = try makeCfg(.{ .shared_mtp_cap = 2 }, true);
        defer cfg.deinit(gpa);
        var eng = Engine.init(gpa, &cfg, fk.backend(), clock.clock());
        defer eng.deinit();
        var s0 = try sm.Stream.init(gpa, .{ .id = "m0", .prompt = &prompt, .max_new = 32, .drafts = true });
        defer s0.deinit(gpa);
        var s1 = try sm.Stream.init(gpa, .{ .id = "m1", .prompt = &prompt, .max_new = 32, .drafts = true });
        defer s1.deinit(gpa);
        var s2 = try sm.Stream.init(gpa, .{ .id = "m2", .prompt = &prompt, .max_new = 32, .drafts = true });
        defer s2.deinit(gpa);
        s0.entropy_gov = calmGov(1, 6);
        s1.entropy_gov = calmGov(1, 6);
        s2.entropy_gov = calmGov(1, 6);
        const plans = [_]win.Plan{
            .{ .stream = &s0, .position = 0, .kind = .none },
            .{ .stream = &s1, .position = 0, .kind = .none },
            .{ .stream = &s2, .position = 0, .kind = .none },
        };
        var budgets = [_]i64{ 1, 1, 1 };
        ed.applyShared(&eng, &plans, &.{ 0, 1, 2 }, &budgets);
        try std.testing.expectEqualSlices(i64, &.{ 2, 2, 2 }, &budgets);
    }

    // 2) shared_drafts alone caps calm growth in applyShared.
    {
        var cfg = try makeCfg(.{ .shared_drafts = 3 }, true);
        defer cfg.deinit(gpa);
        var eng = Engine.init(gpa, &cfg, fk.backend(), clock.clock());
        defer eng.deinit();
        var s0 = try sm.Stream.init(gpa, .{ .id = "d0", .prompt = &prompt, .max_new = 32, .drafts = true });
        defer s0.deinit(gpa);
        var s1 = try sm.Stream.init(gpa, .{ .id = "d1", .prompt = &prompt, .max_new = 32, .drafts = true });
        defer s1.deinit(gpa);
        var s2 = try sm.Stream.init(gpa, .{ .id = "d2", .prompt = &prompt, .max_new = 32, .drafts = true });
        defer s2.deinit(gpa);
        s0.entropy_gov = calmGov(1, 6);
        s1.entropy_gov = calmGov(1, 6);
        s2.entropy_gov = calmGov(1, 6);
        const plans = [_]win.Plan{
            .{ .stream = &s0, .position = 0, .kind = .none },
            .{ .stream = &s1, .position = 0, .kind = .none },
            .{ .stream = &s2, .position = 0, .kind = .none },
        };
        var budgets = [_]i64{ 1, 1, 1 };
        ed.applyShared(&eng, &plans, &.{ 0, 1, 2 }, &budgets);
        try std.testing.expectEqualSlices(i64, &.{ 3, 3, 3 }, &budgets);
    }

    // 3) pair_drafts caps rounds of exactly two drafting readers (including after one shrinks to 0).
    {
        var cfg = try makeCfg(.{ .pair_drafts = 3 }, true);
        defer cfg.deinit(gpa);
        var eng = Engine.init(gpa, &cfg, fk.backend(), clock.clock());
        defer eng.deinit();
        var s0 = try sm.Stream.init(gpa, .{ .id = "p0", .prompt = &prompt, .max_new = 32, .drafts = true });
        defer s0.deinit(gpa);
        var s1 = try sm.Stream.init(gpa, .{ .id = "p1", .prompt = &prompt, .max_new = 32, .drafts = true });
        defer s1.deinit(gpa);
        var s2 = try sm.Stream.init(gpa, .{ .id = "p2", .prompt = &prompt, .max_new = 32, .drafts = true });
        defer s2.deinit(gpa);
        s0.entropy_gov = calmGov(1, 6);
        s1.entropy_gov = calmGov(1, 6);
        s2.entropy_gov = calmGov(1, 6);
        const two_plans = [_]win.Plan{
            .{ .stream = &s0, .position = 0, .kind = .none },
            .{ .stream = &s1, .position = 0, .kind = .none },
        };
        var b2 = [_]i64{ 1, 1 };
        ed.applyShared(&eng, &two_plans, &.{ 0, 1 }, &b2);
        try std.testing.expectEqualSlices(i64, &.{ 3, 3 }, &b2);

        const three_plans = [_]win.Plan{
            .{ .stream = &s0, .position = 0, .kind = .none },
            .{ .stream = &s1, .position = 0, .kind = .none },
            .{ .stream = &s2, .position = 0, .kind = .none },
        };
        var b3 = [_]i64{ 1, 1, 1 };
        ed.applyShared(&eng, &three_plans, &.{ 0, 1, 2 }, &b3);
        try std.testing.expectEqualSlices(i64, &.{ 6, 6, 6 }, &b3);

        s2.entropy_gov = forkGov(0, 6);
        b3 = .{ 4, 4, 2 };
        ed.applyShared(&eng, &three_plans, &.{ 0, 1, 2 }, &b3);
        try std.testing.expectEqualSlices(i64, &.{ 3, 3, 0 }, &b3);
    }

    // 4) Tight batch_rows alone caps total next-round rows.
    {
        var cfg = try makeCfg(.{ .batch_rows = 6 }, true);
        defer cfg.deinit(gpa);
        var eng = Engine.init(gpa, &cfg, fk.backend(), clock.clock());
        defer eng.deinit();
        var s0 = try sm.Stream.init(gpa, .{ .id = "b0", .prompt = &prompt, .max_new = 32, .drafts = true });
        defer s0.deinit(gpa);
        var s1 = try sm.Stream.init(gpa, .{ .id = "b1", .prompt = &prompt, .max_new = 32, .drafts = true });
        defer s1.deinit(gpa);
        s0.entropy_gov = calmGov(1, 6);
        s1.entropy_gov = calmGov(1, 6);
        const plans = [_]win.Plan{
            .{ .stream = &s0, .position = 0, .kind = .none },
            .{ .stream = &s1, .position = 0, .kind = .none },
        };
        var budgets = [_]i64{ 1, 1 };
        ed.applyShared(&eng, &plans, &.{ 0, 1 }, &budgets);
        try std.testing.expectEqual(@as(i64, 6), 2 + budgets[0] + budgets[1]);
        try std.testing.expectEqualSlices(i64, &.{ 3, 1 }, &budgets);
    }
}

test "entropy draft gov: applyShared accounts for forced drafting streams and granted_depth capPass" {
    var fk: fake.Fake = .{ .gpa = gpa };
    defer fk.deinit();
    var clock: fake.FixedClock = .{};

    // Forced drafting stream consumes 1 + min(base_width - 1, force.items.len) rows.
    {
        var cfg = try makeCfg(.{ .exact_width = 16, .first_copy_rows = 4, .batch_rows = 8 }, true);
        defer cfg.deinit(gpa);
        var eng = Engine.init(gpa, &cfg, fk.backend(), clock.clock());
        defer eng.deinit();
        var s0 = try sm.Stream.init(gpa, .{ .id = "h0", .prompt = &prompt, .max_new = 32, .drafts = true });
        defer s0.deinit(gpa);
        var s1 = try sm.Stream.init(gpa, .{ .id = "h1", .prompt = &prompt, .max_new = 32, .drafts = true });
        defer s1.deinit(gpa);
        var forced = try sm.Stream.init(gpa, .{ .id = "fd", .prompt = &prompt, .max_new = 32, .drafts = true });
        defer forced.deinit(gpa);
        try forced.force.appendNTimes(gpa, 11, 3);
        s0.entropy_gov = calmGov(1, 6);
        s1.entropy_gov = forkGov(1, 6);
        const plans = [_]win.Plan{
            .{ .stream = &s0, .position = 0, .kind = .none },
            .{ .stream = &s1, .position = 0, .kind = .none },
            .{ .stream = &forced, .position = 0, .kind = .forced },
        };
        var budgets = [_]i64{ 1, 1 };
        ed.applyShared(&eng, &plans, &.{ 0, 1 }, &budgets);
        // Fixed = 1 (s0) + 1 (s1) + 4 (forced) = 6; budgets = 2 -> 8 == batch_rows: zero room to grow.
        try std.testing.expectEqualSlices(i64, &.{ 1, 1 }, &budgets);

        // Plain forced stream costs 1 row, leaving 3 rows of headroom for calm growth.
        forced.drafts = false;
        ed.applyShared(&eng, &plans, &.{ 0, 1 }, &budgets);
        try std.testing.expectEqualSlices(i64, &.{ 4, 1 }, &budgets);
    }

    // With 1 freed row from a fork stream alongside a forced drafting stream, calm grows by exactly 1.
    {
        var cfg = try makeCfg(.{ .exact_width = 16, .first_copy_rows = 4, .batch_rows = 9 }, true);
        defer cfg.deinit(gpa);
        var eng = Engine.init(gpa, &cfg, fk.backend(), clock.clock());
        defer eng.deinit();
        var s0 = try sm.Stream.init(gpa, .{ .id = "h0", .prompt = &prompt, .max_new = 32, .drafts = true });
        defer s0.deinit(gpa);
        var s1 = try sm.Stream.init(gpa, .{ .id = "h1", .prompt = &prompt, .max_new = 32, .drafts = true });
        defer s1.deinit(gpa);
        var forced = try sm.Stream.init(gpa, .{ .id = "fd", .prompt = &prompt, .max_new = 32, .drafts = true });
        defer forced.deinit(gpa);
        try forced.force.appendNTimes(gpa, 11, 3);
        s0.entropy_gov = calmGov(1, 6);
        s1.entropy_gov = forkGov(1, 6);
        const plans = [_]win.Plan{
            .{ .stream = &s0, .position = 0, .kind = .none },
            .{ .stream = &s1, .position = 0, .kind = .none },
            .{ .stream = &forced, .position = 0, .kind = .forced },
        };
        var budgets = [_]i64{ 1, 2 };
        ed.applyShared(&eng, &plans, &.{ 0, 1 }, &budgets);
        try std.testing.expectEqualSlices(i64, &.{ 2, 1 }, &budgets);
    }

    // granted_depth enforces depth.Rule.capPass(budgets, batch_rows) so padded blocks fit batch_rows.
    {
        var cfg = try makeCfg(.{ .batch_rows = 10, .draft_probabilities = true, .granted_depth = true }, true);
        defer cfg.deinit(gpa);
        var eng = Engine.init(gpa, &cfg, fk.backend(), clock.clock());
        defer eng.deinit();
        var s0 = try sm.Stream.init(gpa, .{ .id = "g0", .prompt = &prompt, .max_new = 32, .drafts = true });
        defer s0.deinit(gpa);
        var s1 = try sm.Stream.init(gpa, .{ .id = "g1", .prompt = &prompt, .max_new = 32, .drafts = true });
        defer s1.deinit(gpa);
        s0.entropy_gov = calmGov(1, 6);
        s1.entropy_gov = forkGov(1, 6);
        const plans = [_]win.Plan{
            .{ .stream = &s0, .position = 0, .kind = .none },
            .{ .stream = &s1, .position = 0, .kind = .none },
        };
        var budgets = [_]i64{ 3, 3 };
        ed.applyShared(&eng, &plans, &.{ 0, 1 }, &budgets);
        // Two drafting streams under batch_rows=10 allow at most 10/2 = 5 per stream, never 6.
        try std.testing.expectEqualSlices(i64, &.{ 5, 1 }, &budgets);

        budgets = .{ 6, 1 };
        ed.applyShared(&eng, &plans, &.{ 0, 1 }, &budgets);
        try std.testing.expectEqualSlices(i64, &.{ 5, 1 }, &budgets);
    }
}

test "entropy draft gov: fixed lane_depth guard holds after observeRows and with attached governor" {
    var cfg = try makeCfg(.{ .lane_depth = 3 }, true);
    defer cfg.deinit(gpa);
    var tb = TestBackend.init(gpa, false, true);
    defer tb.deinit();
    var clock: fake.FixedClock = .{};
    var eng = Engine.init(gpa, &cfg, tb.backend(), clock.clock());
    defer eng.deinit();

    var s = try sm.Stream.init(gpa, .{ .id = "lane", .prompt = &prompt, .max_new = 16, .drafts = true, .logprobs = 4 });
    defer s.deinit(gpa);
    const fork_row = logprob.f32Row(&.{ 5.0, 4.95, -4.0, -4.0 }, 0, 4);

    // observeRows must be a no-op under lane_depth > 0.
    ed.observeRows(&eng, &s, &.{fork_row});
    try std.testing.expectEqual(@as(?ed.Governor, null), s.entropy_gov);
    try std.testing.expectEqual(@as(u32, 3), ed.govern(&eng, &s, 3));

    // Even with a pre-attached throttled governor, lane_depth > 0 holds unconditionally.
    s.entropy_gov = forkGov(1, 6);
    const before_obs = s.entropy_gov.?.observations;
    ed.observeRows(&eng, &s, &.{fork_row});
    try std.testing.expectEqual(before_obs, s.entropy_gov.?.observations);
    try std.testing.expectEqual(@as(u32, 3), ed.govern(&eng, &s, 3));
    try std.testing.expectEqual(@as(u32, 3), ed.governCapped(&eng, &s, 3, 6));
    try std.testing.expectEqual(@as(u32, 3), try open.firstDepth(&eng, &s, .rule));
    const plans = [_]win.Plan{.{ .stream = &s, .position = 0, .kind = .none }};
    var budgets = [_]i64{3};
    ed.applyShared(&eng, &plans, &.{0}, &budgets);
    try std.testing.expectEqual(@as(i64, 3), budgets[0]);

    // Window cut with allow_entropy=false preserves lane_depth drafts.
    var plan: win.Plan = .{ .stream = &s, .position = 0, .kind = .head, .held = 3 };
    try cut.applyDraftBudgetWithEntropy(gpa, &s, &plan, false);
    try std.testing.expectEqual(@as(usize, 3), plan.count());

    // End-to-end run with fork logprobs keeps depth fixed at 3 until draftRoom shrinks below 4.
    var live_s = try sm.Stream.init(gpa, .{ .id = "e2e", .prompt = &prompt, .max_new = 12, .eos = &.{99}, .drafts = true, .logprobs = 4 });
    defer live_s.deinit(gpa);
    try eng.addStream(&live_s);
    while (eng.activeCount() > 0) try eng.step();
    try std.testing.expectEqual(@as(?ed.Governor, null), live_s.entropy_gov);
    try std.testing.expect(tb.depths.items.len >= 2);
    try std.testing.expectEqual(@as(u32, 3), tb.depths.items[0]);
    try std.testing.expectEqual(@as(u32, 3), tb.depths.items[1]);
}

test "entropy draft gov: governHead and applySharedWithCopies respect copy_first and ready copy draft" {
    var fk: fake.Fake = .{ .gpa = gpa };
    defer fk.deinit();
    var clock: fake.FixedClock = .{};
    var prop: ReadyCopyProposer = .{};

    for ([_]bool{ true, false }) |copy_first| {
        var cfg = try makeCfg(.{ .lone_copies = true, .copy_first = copy_first }, true);
        defer cfg.deinit(gpa);
        var eng = Engine.init(gpa, &cfg, fk.backend(), clock.clock());
        defer eng.deinit();

        var s = try sm.Stream.init(gpa, .{ .id = "cp", .prompt = &prompt, .max_new = 32, .drafts = true, .proposer = prop.asProposer() });
        defer s.deinit(gpa);
        s.entropy_gov = calmGov(1, 6);
        const w = win.who(&s);
        const want: u32 = if (copy_first) 0 else 1;
        try std.testing.expectEqual(want, try ed.governHead(&eng, &s, &w, null));

        const plans = [_]win.Plan{.{ .stream = &s, .position = 0, .kind = .none }};
        var budgets = [_]i64{1};
        ed.applySharedWithCopies(&eng, &plans, &.{0}, &budgets, &.{true});
        try std.testing.expectEqual(@as(i64, want), budgets[0]);
    }
}
