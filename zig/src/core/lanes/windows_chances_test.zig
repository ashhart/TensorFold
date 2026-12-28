//! What windows.zig prices drafts by: planChances' copies and held trees, and the chances and cuts allocate commits.
const std = @import("std");
const Config = @import("config.zig").Config;
const Cost = @import("config.zig").Cost;
const Model = @import("config.zig").Model;
const Engine = @import("engine.zig").Engine;
const Stream = @import("stream.zig").Stream;
const be = @import("backend.zig");
const bonus = @import("bonus_sample.zig");
const fake = @import("fake.zig");
const win = @import("windows.zig");

const a = std.testing.allocator;

/// The chain chances a three-draft head reports, the two its confidence prefix keeps, and a stream's earlier prices.
const chain = [_]f64{ 0.9, 0.8, 0.7 };
const prefix = [_]f64{ 0.9, 0.8 };
const earlier = [_]f64{ 0.25, 0.2 };

const Hook = *const fn (ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool;

/// A three-draft head's chances, marking the third as the first one a cut left unmeasured.
fn chainChances(_: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
    if (out.len != chain.len) return false;
    @memcpy(out, &chain);
    s.draft_chances_cut = 2;
    return true;
}

/// Five cumulative chances whose mark sits past the confidence prefix, so the commit has to clamp it.
fn deepChances(_: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
    const all = [_]f64{ 0.9, 0.8, 0.4, 0.3, 0.2 };
    if (out.len != all.len) return false;
    @memcpy(out, &all);
    s.draft_chances_cut = 5;
    return true;
}

/// A head that marks its cut and then fails, as a partially read logits buffer does.
fn markThenFail(_: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
    _ = out;
    s.draft_chances_cut = 3;
    return error.NoDraftProbabilities;
}

fn heldTokens(_: *anyopaque, _: *Stream, out: []u32) anyerror!void {
    @memset(out, 5);
}

/// A head with no chances to give, which a confidence floor turns into a refusal.
fn noChances(_: *anyopaque, _: *Stream, _: []f64) anyerror!bool {
    return false;
}

/// One engine on the fake target with this round's chances hook, and the shared commit enabled.
const Round = struct {
    cfg: Config = undefined,
    target: fake.Fake = undefined,
    clock: fake.FixedClock = .{},
    vtable: be.Backend.VTable = undefined,
    engine: Engine = undefined,

    fn start(r: *Round, m: Model, max_draft: u32, hook: ?Hook) !void {
        r.cfg = try Config.init(a, m, 32, max_draft);
        r.target = .{ .gpa = a };
        const plain = r.target.backend();
        r.vtable = plain.vtable.*;
        r.vtable.probabilities = hook;
        r.engine = Engine.init(a, &r.cfg, .{ .ptr = plain.ptr, .vtable = &r.vtable, .chunk_invariant = plain.chunk_invariant }, r.clock.clock());
    }

    fn finish(r: *Round) void {
        r.engine.deinit();
        r.target.deinit();
        r.cfg.deinit(a);
    }
};

/// The shared-round model: the head prices its drafts and their prices are committed per stream.
const shared_model = Model{ .exact_width = 32, .drafts = 5, .batch_rows = 32, .allocate_shared_drafts = true, .draft_probabilities = true };

fn headStream(s: *Stream) !void {
    try s.draft_chances.appendSlice(a, &earlier);
    s.draft_chances_cut = 1;
}

test "cached draft cuts: a head round commits the head's chances and its marked cut" {
    var r: Round = .{};
    try r.start(shared_model, 5, chainChances);
    defer r.finish();
    var s = try Stream.init(a, .{ .id = "head", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer s.deinit(a);
    try headStream(&s);
    const tokens = [_]u32{ 11, 12, 13 };
    var plans = [_]win.Plan{.{ .stream = &s, .position = 3, .kind = .head, .tokens = &tokens }};
    try win.allocate(&r.engine, &plans);
    try std.testing.expectEqualSlices(f64, &chain, s.draft_chances.items);
    try std.testing.expectEqual(@as(?usize, 2), s.draft_chances_cut);
}

test "cached draft cuts: a confidence prefix commits its rows and clamps the marker to them" {
    var r: Round = .{};
    var m = shared_model;
    m.draft_confidence = 0.5; // keeps 0.9 and 0.8, so the head's mark of 5 is past what was committed
    try r.start(m, 5, deepChances);
    defer r.finish();
    var s = try Stream.init(a, .{ .id = "floor", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer s.deinit(a);
    try headStream(&s);
    const tokens = [_]u32{ 11, 12, 13, 14, 15 };
    var plans = [_]win.Plan{.{ .stream = &s, .position = 5, .kind = .head, .tokens = &tokens }};
    try win.allocate(&r.engine, &plans);
    try std.testing.expectEqualSlices(f64, &prefix, s.draft_chances.items);
    try std.testing.expectEqual(@as(?usize, 2), s.draft_chances_cut);
}

test "cached draft cuts: a forced round keeps the previous chances and marker" {
    var r: Round = .{};
    try r.start(shared_model, 5, chainChances);
    defer r.finish();
    var s = try Stream.init(a, .{ .id = "forced", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer s.deinit(a);
    try headStream(&s);
    const tokens = [_]u32{ 11, 12 };
    var plans = [_]win.Plan{.{ .stream = &s, .position = 2, .kind = .forced, .tokens = &tokens, .forced = &tokens }};
    try win.allocate(&r.engine, &plans);
    try std.testing.expectEqualSlices(f64, &earlier, s.draft_chances.items);
    try std.testing.expectEqual(@as(?usize, 1), s.draft_chances_cut);
}

test "cached draft cuts: an empty round keeps the previous chances and marker" {
    var r: Round = .{};
    try r.start(shared_model, 5, chainChances);
    defer r.finish();
    var s = try Stream.init(a, .{ .id = "empty", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer s.deinit(a);
    try headStream(&s);
    var plans = [_]win.Plan{.{ .stream = &s, .position = 1, .kind = .none }};
    try win.allocate(&r.engine, &plans);
    try std.testing.expectEqualSlices(f64, &earlier, s.draft_chances.items);
    try std.testing.expectEqual(@as(?usize, 1), s.draft_chances_cut);
}

test "cached draft cuts: a grafted round is no head, so it keeps the previous chances and marker" {
    var r: Round = .{};
    try r.start(shared_model, 5, chainChances);
    defer r.finish();
    var s = try Stream.init(a, .{ .id = "fill", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer s.deinit(a);
    try headStream(&s);
    const tokens = [_]u32{ 11, 12, 13 };
    var plans = [_]win.Plan{.{ .stream = &s, .position = 3, .kind = .fill, .tokens = &tokens }};
    try win.allocate(&r.engine, &plans);
    try std.testing.expectEqualSlices(f64, &earlier, s.draft_chances.items);
    try std.testing.expectEqual(@as(?usize, 1), s.draft_chances_cut);
}

test "cached draft cuts: a head with no priced rows keeps the previous chances and marker" {
    var r: Round = .{};
    var m = shared_model;
    m.draft_confidence = 0.5;
    try r.start(m, 0, chainChances); // most_drafts 0: the confidence prefix keeps nothing for this head
    defer r.finish();
    var s = try Stream.init(a, .{ .id = "unpriced", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer s.deinit(a);
    try headStream(&s);
    const tokens = [_]u32{ 11, 12, 13 };
    var plans = [_]win.Plan{.{ .stream = &s, .position = 3, .kind = .head, .tokens = &tokens }};
    try win.allocate(&r.engine, &plans);
    try std.testing.expectEqualSlices(f64, &earlier, s.draft_chances.items);
    try std.testing.expectEqual(@as(?usize, 1), s.draft_chances_cut);
}

test "cached draft cuts: a copy round clears both the chances and the marker" {
    var r: Round = .{};
    try r.start(shared_model, 5, chainChances);
    defer r.finish();
    var s = try Stream.init(a, .{ .id = "copy", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer s.deinit(a);
    try headStream(&s);
    const tokens = [_]u32{ 11, 12 };
    var plans = [_]win.Plan{.{ .stream = &s, .position = 2, .kind = .copy, .tokens = &tokens }};
    try win.allocate(&r.engine, &plans);
    try std.testing.expectEqual(@as(usize, 0), s.draft_chances.items.len);
    try std.testing.expectEqual(@as(?usize, null), s.draft_chances_cut);
}

test "cached draft cuts: a context copy clears both the chances and the marker" {
    var r: Round = .{};
    try r.start(shared_model, 5, chainChances);
    defer r.finish();
    var s = try Stream.init(a, .{ .id = "context", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer s.deinit(a);
    try headStream(&s);
    const tokens = [_]u32{ 11, 12, 13 };
    var plans = [_]win.Plan{.{ .stream = &s, .position = 3, .kind = .head, .tokens = &tokens, .context_copy = true }};
    try win.allocate(&r.engine, &plans);
    try std.testing.expectEqual(@as(usize, 0), s.draft_chances.items.len);
    try std.testing.expectEqual(@as(?usize, null), s.draft_chances_cut);
}

test "cached draft cuts: a failing chances hook restores the previous marker" {
    var r: Round = .{};
    try r.start(shared_model, 5, markThenFail);
    defer r.finish();
    var s = try Stream.init(a, .{ .id = "failed", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer s.deinit(a);
    try headStream(&s);
    const tokens = [_]u32{ 11, 12, 13 };
    var plans = [_]win.Plan{.{ .stream = &s, .position = 3, .kind = .head, .tokens = &tokens }};
    try std.testing.expectError(error.NoDraftProbabilities, win.allocate(&r.engine, &plans));
    try std.testing.expectEqualSlices(f64, &earlier, s.draft_chances.items);
    try std.testing.expectEqual(@as(?usize, 1), s.draft_chances_cut);
}

test "cached draft cuts: a head without chances under a floor restores the previous marker" {
    var r: Round = .{};
    var m = shared_model;
    m.draft_confidence = 0.5;
    try r.start(m, 5, noChances);
    defer r.finish();
    var s = try Stream.init(a, .{ .id = "refused", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
    defer s.deinit(a);
    try headStream(&s);
    const tokens = [_]u32{ 11, 12, 13 };
    var plans = [_]win.Plan{.{ .stream = &s, .position = 3, .kind = .head, .tokens = &tokens }};
    try std.testing.expectError(error.NoDraftProbabilities, win.allocate(&r.engine, &plans));
    try std.testing.expectEqualSlices(f64, &earlier, s.draft_chances.items);
    try std.testing.expectEqual(@as(?usize, 1), s.draft_chances_cut);
}

test "shared tree chances: a shared round's held tree alone asks the head; a lone tree or any chain keeps the depth rule" {
    const chain_rates = [_]f64{ 0.5, 0.25, 0.125 };
    const parents = [_]i32{ -1, -1, 0 };
    const tokens = [_]u32{ 11, 12, 13 };
    const Cell = struct { fact: bool = true, alone: bool = false, tree: bool = true, hook: ?Hook = chainChances, asked: bool = false };
    for ([_]Cell{ .{ .asked = true }, .{ .alone = true }, .{ .tree = false }, .{ .fact = false }, .{ .hook = noChances }, .{ .hook = null } }) |cell| {
        var r: Round = .{};
        try r.start(.{ .exact_width = 32, .drafts = 5, .batch_rows = 32, .draft_prior = &.{0.5}, .shared_tree_chances = cell.fact }, 5, cell.hook);
        defer r.finish();
        try std.testing.expect(!r.cfg.node_probabilities);
        r.engine.alone = cell.alone;
        var s = try Stream.init(a, .{ .id = "tree", .prompt = &.{ 7, 13, 29 }, .max_new = 64 });
        defer s.deinit(a);
        const p: win.Plan = .{ .stream = &s, .position = 3, .kind = .head, .tokens = &tokens, .parents = if (cell.tree) &parents else null };
        try std.testing.expectEqualSlices(f64, if (cell.asked) &chain else &chain_rates, try win.planChances(&r.engine, p, 3));
        if (!cell.fact) try std.testing.expect(!(Model{}).shared_tree_chances);
    }
}

test "copy rows: each priced at its parent's chance times the stream's copy rate, which follows its copies" {
    var cfg = try Config.init(a, .{ .exact_width = 64, .drafts = 15, .batch_rows = 128 }, 64, 15);
    defer cfg.deinit(a);
    var target: fake.Fake = .{ .gpa = a };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var e = Engine.init(a, &cfg, target.backend(), clock.clock());
    defer e.deinit();
    var s = try Stream.init(a, .{ .id = "copy", .prompt = &.{ 1, 2 }, .max_new = 64 });
    defer s.deinit(a);
    // two drafts, then a copy of two rows from the second draft (row parents -1, 0, 1, 2)
    const parents = [_]i32{ -1, 0, 1, 2 };
    const ids = [_]u32{ 5, 6, 7, 8 };
    const p: win.Plan = .{ .stream = &s, .position = 2, .kind = .head, .tokens = &ids, .parents = &parents, .branch_from = 3, .context_copy = true };
    const drafts = try win.nodeChances(&e, &s, 2);
    const out = try win.planChances(&e, p, 4);
    const rate = win.copyRate(&e, &s, true);
    try std.testing.expectApproxEqAbs(cfg.copy_rate, rate, 1e-12);
    try std.testing.expectApproxEqAbs(drafts[1], out[1], 1e-12);
    try std.testing.expectApproxEqAbs(rate * drafts[1], out[2], 1e-12);
    try std.testing.expectApproxEqAbs(rate * rate * drafts[1], out[3], 1e-12);
    // copies that land whole raise the rate toward 1; copies that break lower it below the prior
    for (0..30) |_| win.observeCopy(&e, &s, true, 12, 12);
    try std.testing.expect(win.copyRate(&e, &s, true) > 0.99);
    for (0..80) |_| win.observeCopy(&e, &s, true, 1, 12); // one row landed, then a miss: toward 1 / (1 + 1)
    try std.testing.expect(win.copyRate(&e, &s, true) < 0.55);
    // an untrusted copy starts from short_rate; trusted copies teach both histories, untrusted ones only their own
    var fresh = try Stream.init(a, .{ .id = "short", .prompt = &.{ 1, 2 }, .max_new = 64 });
    defer fresh.deinit(a);
    const short: win.Plan = .{ .stream = &fresh, .position = 2, .kind = .head, .tokens = &ids, .parents = &parents, .branch_from = 3, .context_copy = true, .copy_trusted = false };
    try std.testing.expectApproxEqAbs(win.short_rate * drafts[1], (try win.planChances(&e, short, 4))[2], 1e-12);
    for (0..3) |_| win.observeCopy(&e, &fresh, true, 12, 12);
    try std.testing.expect(win.copyRate(&e, &fresh, false) > 0.6);
    for (0..60) |_| win.observeCopy(&e, &fresh, false, 0, 12);
    try std.testing.expect(win.copyRate(&e, &fresh, false) < 0.1 and win.copyRate(&e, &fresh, true) > 0.95);
    // a window without a copy keeps the head's own chances
    const plain: win.Plan = .{ .stream = &s, .position = 2, .kind = .head, .tokens = ids[0..2] };
    try std.testing.expectEqualSlices(f64, try win.nodeChances(&e, &s, 2), try win.planChances(&e, plain, 2));
}

test "shared tree chances: a sampled stream's due probe keeps a held tree's first nodes, and no bonus scores a tree" {
    const costs = [_]Cost{ .{ .width = 1, .ms = 5 }, .{ .width = 2, .ms = 50 }, .{ .width = 32, .ms = 1400 } };
    const tokens = [_]u32{ 11, 12, 13 };
    var r: Round = .{};
    try r.start(.{ .exact_width = 32, .drafts = 5, .batch_rows = 32, .draft_prior = &.{ 0.5, 0.25 }, .window_costs = &costs, .shared_costs = &costs, .draft_probabilities = true, .granted_depth = true, .plain_guard = true, .keep_probes = true, .shared_tree_chances = true }, 5, chainChances);
    defer r.finish();
    r.vtable.held = heldTokens;
    r.engine.alone = false;
    r.engine.rule.k.depth_probe_every = 1;
    for ([_]bool{ false, true }) |on_host| {
        var s = try Stream.init(a, .{ .id = "tree", .prompt = &.{ 7, 13, 29 }, .max_new = 64, .sampling = .{ .seed = 7 } });
        defer s.deinit(a);
        s.granted = 0;
        _ = try r.engine.rule.rates(win.who(&s));
        const tree: win.Plan = .{ .stream = &s, .position = 3, .kind = .head, .held = if (on_host) 0 else 3, .tokens = if (on_host) &tokens else &.{}, .parents = &.{ -1, -1, 0 }, .probe_rows = 2 };
        var plans = [_]win.Plan{ tree, .{ .stream = &s, .position = 3, .kind = .none } };
        try win.allocate(&r.engine, &plans);
        const p = plans[0];
        try std.testing.expectEqual(.{ @as(u32, 0), @as(usize, 2), @as(?u32, 2) }, .{ s.granted.?, p.count(), p.probe_rows });
        try std.testing.expectEqualSlices(i32, &.{ -1, -1 }, p.parents.?);
        // a grant of one that leaves a second draft held: a chain's bonus scores it, a tree's next node is a sibling
        s.granted = 1;
        var grown = tree;
        grown.probe_rows = null;
        try std.testing.expectEqual(null, try bonus.extra(&r.engine, &grown, 1));
        grown.parents = null;
        try std.testing.expectEqual(!on_host, try bonus.extra(&r.engine, &grown, 1) != null);
    }
}
