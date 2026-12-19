//! Regression tests for backends whose lone rounds verify trees while shared rounds verify chains only.
const std = @import("std");
const Allocator = std.mem.Allocator;
const accept = @import("accept.zig");
const be = @import("backend.zig");
const cfg_mod = @import("config.zig");
const dr = @import("drafter.zig");
const Drafted = @import("drafted.zig").Drafted;
const Engine = @import("engine.zig").Engine;
const fake = @import("fake.zig");
const Stream = @import("stream.zig").Stream;
const Held = @import("stream.zig").Held;
const win = @import("windows.zig");

const BranchTarget = struct {
    gpa: Allocator,
    inner: fake.Fake,
    accept_shared_trees: bool = false,
    logits_rows_max: usize = 32,
    solo_trees: usize = 0,
    shared_rounds: usize = 0,
    shared_trees_seen: usize = 0,
    max_shared_streams: usize = 0,
    max_shared_rows: usize = 0,
    trees: std.AutoHashMapUnmanaged(*Stream, Held) = .empty,

    fn init(gpa: Allocator) BranchTarget {
        return .{ .gpa = gpa, .inner = .{ .gpa = gpa } };
    }

    fn deinit(t: *BranchTarget) void {
        var it = t.trees.valueIterator();
        while (it.next()) |h| {
            if (h.tokens) |toks| t.gpa.free(toks);
            if (h.parents) |pars| t.gpa.free(pars);
        }
        t.trees.deinit(t.gpa);
        t.inner.deinit();
    }

    fn clearTree(t: *BranchTarget, s: *Stream) void {
        if (t.trees.fetchRemove(s)) |kv| {
            if (kv.value.tokens) |toks| t.gpa.free(toks);
            if (kv.value.parents) |pars| t.gpa.free(pars);
        }
    }

    fn backend(t: *BranchTarget, with_tree_head: bool) be.Backend {
        const inner_b = t.inner.backend();
        return .{
            .ptr = t,
            .chunk_invariant = inner_b.chunk_invariant,
            .vtable = if (with_tree_head) &head_vtable else &target_vtable,
        };
    }

    const head_vtable: be.Backend.VTable = .{
        .prefill = prefillFn,
        .first = firstFn,
        .queue = queueFn,
        .read = readFn,
        .verify = verifyFn,
        .keep = keepFn,
        .draft = draftFn,
        .tree = treeFn,
        .features = featuresFn,
        .release = releaseFn,
    };

    const target_vtable: be.Backend.VTable = .{
        .prefill = prefillFn,
        .first = firstFn,
        .queue = queueFn,
        .read = readFn,
        .verify = verifyFn,
        .keep = keepFn,
        .draft = draftFn,
        .features = featuresFn,
        .release = releaseFn,
    };

    fn self(ptr: *anyopaque) *BranchTarget {
        return @ptrCast(@alignCast(ptr));
    }

    fn prefillFn(ptr: *anyopaque, s: *Stream) anyerror!void {
        return self(ptr).inner.backend().prefill(s);
    }

    fn firstFn(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        return self(ptr).inner.backend().first(s, position);
    }

    fn queueFn(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        return self(ptr).inner.backend().queue(s, feed, position);
    }

    fn readFn(ptr: *anyopaque, handle: u64) anyerror!u32 {
        return self(ptr).inner.backend().read(handle);
    }

    fn featuresFn(ptr: *anyopaque, s: *Stream, taps: []const u32, start: u64, count: u32) anyerror!be.Features {
        return self(ptr).inner.backend().features(s, taps, start, count);
    }

    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const t = self(ptr);
        var total: usize = 0;
        for (windows) |w| {
            total += w.rows();
            if (windows.len == 1) {
                if (w.parents) |ps| if (!accept.isChain(ps)) {
                    t.solo_trees += 1;
                };
            } else {
                if (total > t.logits_rows_max) return error.NemochonkWindow;
                if (w.parents) |ps| {
                    if (!accept.isChain(ps)) {
                        t.shared_trees_seen += 1;
                        if (!t.accept_shared_trees) return error.NemochonkWindow;
                    }
                }
            }
        }
        if (windows.len > 1) {
            t.shared_rounds += 1;
            t.max_shared_streams = @max(t.max_shared_streams, windows.len);
            t.max_shared_rows = @max(t.max_shared_rows, total);
        }
        return t.inner.backend().verify(windows, out);
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const t = self(ptr);
        if (windows.len > 1 and !t.accept_shared_trees) {
            for (paths) |path| for (path, 0..) |r, i| if (r != i) return error.NemochonkTreeUnsupported;
        }
        return t.inner.backend().keep(windows, paths);
    }

    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const t = self(ptr);
        try t.inner.backend().draft(requests);
        for (requests) |r| {
            t.clearTree(r.stream);
            if (r.depth == 0) continue;
            // Like NemoChonk's growDynamicTree, a positive depth grows a branching tree of up to 12 nodes.
            const n: usize = 6;
            const toks = try t.gpa.alloc(u32, n);
            errdefer t.gpa.free(toks);
            const pars = try t.gpa.alloc(i32, n);
            errdefer t.gpa.free(pars);
            // Branching tree: two root siblings, then alternating branches off the trunk.
            for (0..n) |i| {
                toks[i] = @intCast((i * 7 + r.position) % fake.vocab);
                pars[i] = switch (i) {
                    0 => -1,
                    1 => -1,
                    2 => 0,
                    3 => 1,
                    4 => 2,
                    else => @as(i32, @intCast(i - 2)),
                };
            }
            try t.trees.put(t.gpa, r.stream, .{ .count = @intCast(n), .tokens = toks, .parents = pars });
        }
    }

    fn treeFn(ptr: *anyopaque, s: *Stream, gpa: Allocator) anyerror!?Held {
        const t = self(ptr);
        const h = t.trees.get(s) orelse return null;
        return .{
            .count = h.count,
            .tokens = try gpa.dupe(u32, h.tokens.?),
            .parents = try gpa.dupe(i32, h.parents.?),
        };
    }

    fn releaseFn(ptr: *anyopaque, s: *Stream) void {
        const t = self(ptr);
        t.clearTree(s);
        t.inner.backend().release(s);
    }
};

const BranchDrafter = struct {
    gpa: Allocator,
    return_chances: bool = true,
    held_map: std.AutoHashMapUnmanaged(*Stream, Held) = .empty,
    probs_map: std.AutoHashMapUnmanaged(*Stream, []f64) = .empty,

    const tap_layers = [_]u32{0};
    const costs = [_]cfg_mod.Cost{
        .{ .width = 1, .ms = 9.7 },
        .{ .width = 8, .ms = 14.8 },
        .{ .width = 16, .ms = 19.6 },
    };

    fn deinit(d: *BranchDrafter) void {
        var it = d.held_map.valueIterator();
        while (it.next()) |h| {
            if (h.tokens) |toks| d.gpa.free(toks);
            if (h.parents) |pars| d.gpa.free(pars);
        }
        d.held_map.deinit(d.gpa);
        var pit = d.probs_map.valueIterator();
        while (pit.next()) |p| d.gpa.free(p.*);
        d.probs_map.deinit(d.gpa);
    }

    fn clear(d: *BranchDrafter, s: *Stream) void {
        if (d.held_map.fetchRemove(s)) |kv| {
            if (kv.value.tokens) |toks| d.gpa.free(toks);
            if (kv.value.parents) |pars| d.gpa.free(pars);
        }
        if (d.probs_map.fetchRemove(s)) |kv| d.gpa.free(kv.value);
    }

    fn drafter(d: *BranchDrafter) dr.Drafter {
        return .{
            .kind = "DFlash2",
            .ptr = d,
            .vtable = &.{
                .taps = tapsFn,
                .facts = factsFn,
                .open = openFn,
                .absorb = absorbFn,
                .hold = holdFn,
                .held = heldFn,
                .release = releaseFn,
                .tree = treeFn,
                .chances = chancesFn,
            },
        };
    }

    fn self(ptr: *anyopaque) *BranchDrafter {
        return @ptrCast(@alignCast(ptr));
    }

    fn tapsFn(_: *anyopaque) []const u32 {
        return &tap_layers;
    }

    fn factsFn(_: *anyopaque) dr.Facts {
        return .{
            .fixed_block = true,
            .depth = 15,
            .step_ms = 0.4,
            .plain_guard = false,
            .tree_nodes = 15,
            .chances = true,
            .window_costs = &costs,
            .lane_costs = &costs,
        };
    }

    fn openFn(_: *anyopaque, _: *Stream) anyerror!void {}
    fn absorbFn(_: *anyopaque, _: []const dr.Absorb) anyerror!void {}

    fn holdFn(ptr: *anyopaque, items: []const dr.Hold) anyerror!void {
        const d = self(ptr);
        for (items) |it| {
            d.clear(it.stream);
            if (it.depth == 0) continue;
            const n: usize = 6;
            const toks = try d.gpa.dupe(u32, &.{
                @intCast((it.position + 1) % fake.vocab),
                @intCast((it.position + 2) % fake.vocab),
                @intCast((it.position + 3) % fake.vocab),
                @intCast((it.position + 4) % fake.vocab),
                @intCast((it.position + 5) % fake.vocab),
                @intCast((it.position + 6) % fake.vocab),
            });
            errdefer d.gpa.free(toks);
            const pars = try d.gpa.dupe(i32, &.{ -1, -1, 0, -1, 2, 1 });
            errdefer d.gpa.free(pars);
            const probs = try d.gpa.dupe(f64, &.{ 0.92, 0.25, 0.84, 0.10, 0.72, 0.15 });
            errdefer d.gpa.free(probs);
            try d.held_map.put(d.gpa, it.stream, .{ .count = @intCast(n), .tokens = toks, .parents = pars });
            try d.probs_map.put(d.gpa, it.stream, probs);
        }
    }

    fn heldFn(ptr: *anyopaque, streams: []const *Stream, out: []const []u32) anyerror!void {
        const d = self(ptr);
        for (streams, out) |s, dst| {
            const h = d.held_map.get(s) orelse return error.TooFewDrafts;
            if (dst.len > h.tokens.?.len) return error.TooFewDrafts;
            @memcpy(dst, h.tokens.?[0..dst.len]);
        }
    }

    fn treeFn(ptr: *anyopaque, s: *Stream, gpa: Allocator) anyerror!?Held {
        const d = self(ptr);
        const h = d.held_map.get(s) orelse return null;
        return .{
            .count = h.count,
            .tokens = try gpa.dupe(u32, h.tokens.?),
            .parents = try gpa.dupe(i32, h.parents.?),
        };
    }

    fn chancesFn(ptr: *anyopaque, s: *Stream, out: []f64) anyerror!bool {
        const d = self(ptr);
        if (!d.return_chances) return false;
        const probs = d.probs_map.get(s) orelse return false;
        if (out.len > probs.len) return false;
        @memcpy(out, probs[0..out.len]);
        return true;
    }

    fn releaseFn(ptr: *anyopaque, s: *Stream) void {
        self(ptr).clear(s);
    }
};

fn soloPlain(gpa: Allocator, prompt: []const u32, max_new: u32) ![]u32 {
    var target = fake.Fake{ .gpa = gpa };
    defer target.deinit();
    var cfg = try cfg_mod.Config.init(gpa, .{ .exact_width = 16, .hidden_rows = true, .batch_rows = 32, .max_streams = 8 }, 16, 0);
    defer cfg.deinit(gpa);
    var clock = fake.FixedClock{};
    var e = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer e.deinit();
    var s = try Stream.init(gpa, .{ .id = "solo", .prompt = prompt, .max_new = max_new, .drafts = false });
    defer s.deinit(gpa);
    try e.addStream(&s);
    while (!s.finished) try e.step();
    e.release(&s);
    return gpa.dupe(u32, s.emitted());
}

fn nemochonkLikeModel(shared_trees: bool) cfg_mod.Model {
    const window_costs = [_]cfg_mod.Cost{
        .{ .width = 1, .ms = 9.70 },
        .{ .width = 2, .ms = 10.70 },
        .{ .width = 3, .ms = 11.45 },
        .{ .width = 4, .ms = 12.20 },
        .{ .width = 5, .ms = 13.00 },
        .{ .width = 6, .ms = 13.80 },
    };
    const lane_costs = [_]cfg_mod.Cost{
        .{ .width = 1, .ms = 9.70 },
        .{ .width = 2, .ms = 10.70 },
        .{ .width = 3, .ms = 11.45 },
        .{ .width = 4, .ms = 12.20 },
        .{ .width = 5, .ms = 13.00 },
        .{ .width = 6, .ms = 13.80 },
        .{ .width = 8, .ms = 14.75 },
        .{ .width = 12, .ms = 17.80 },
        .{ .width = 16, .ms = 19.60 },
    };
    return .{
        .exact_width = 16,
        .hidden_rows = true,
        .batch_rows = 32,
        .max_streams = 8,
        .streams_exact = true,
        .shared_trees = shared_trees,
        .copy_drafts = true,
        .mtp = true,
        .speculate = true,
        .speculate_early = false,
        .plain_guard = false,
        .drafts = 15,
        .mtp_step_ms = 0.58,
        .window_costs = &window_costs,
        .lane_costs = &lane_costs,
    };
}

test "shared_trees=false: lone rounds keep trees, shared rounds flatten to chains and match solo tokens" {
    const gpa = std.testing.allocator;
    const p1 = [_]u32{ 1, 2, 3, 4 };
    const p2 = [_]u32{ 5, 6, 7, 8, 9 };
    const p3 = [_]u32{ 10, 11, 12 };
    const want1 = try soloPlain(gpa, &p1, 16);
    defer gpa.free(want1);
    const want2 = try soloPlain(gpa, &p2, 10);
    defer gpa.free(want2);
    const want3 = try soloPlain(gpa, &p3, 8);
    defer gpa.free(want3);

    var target = BranchTarget.init(gpa);
    defer target.deinit();
    var cfg = try cfg_mod.Config.init(gpa, nemochonkLikeModel(false), 16, 15);
    defer cfg.deinit(gpa);
    var clock = fake.FixedClock{};
    var e = Engine.init(gpa, &cfg, target.backend(true), clock.clock());
    defer e.deinit();

    var s1 = try Stream.init(gpa, .{ .id = "s1", .prompt = &p1, .max_new = 16 });
    defer s1.deinit(gpa);
    var s2 = try Stream.init(gpa, .{ .id = "s2", .prompt = &p2, .max_new = 10 });
    defer s2.deinit(gpa);
    var s3 = try Stream.init(gpa, .{ .id = "s3", .prompt = &p3, .max_new = 8 });
    defer s3.deinit(gpa);

    try e.addStream(&s1);
    try e.step(); // lone round: verifies branching tree
    try std.testing.expect(target.solo_trees >= 1);

    try e.addStream(&s2); // s1 still holds a branching tree when s2 arrives
    try e.step();
    try e.addStream(&s3); // 3 streams share a round within batch_rows=32
    while (!s1.finished or !s2.finished or !s3.finished) try e.step();

    try std.testing.expect(target.shared_rounds >= 2);
    try std.testing.expectEqual(@as(usize, 0), target.shared_trees_seen);
    try std.testing.expectEqual(@as(usize, 3), target.max_shared_streams);
    try std.testing.expect(target.max_shared_rows <= 32);
    try std.testing.expectEqualSlices(u32, want1, s1.emitted());
    try std.testing.expectEqualSlices(u32, want2, s2.emitted());
    try std.testing.expectEqualSlices(u32, want3, s3.emitted());
}

test "shared_trees=false: Drafted preserves target policy with tree drafter and remaps chances" {
    const gpa = std.testing.allocator;
    const p1 = [_]u32{ 2, 4, 6, 8 };
    const p2 = [_]u32{ 3, 5, 7, 9 };
    const p3 = [_]u32{ 13, 14, 15 };
    const want1 = try soloPlain(gpa, &p1, 12);
    defer gpa.free(want1);
    const want2 = try soloPlain(gpa, &p2, 10);
    defer gpa.free(want2);
    const want3 = try soloPlain(gpa, &p3, 8);
    defer gpa.free(want3);

    var target = BranchTarget.init(gpa);
    defer target.deinit();
    var df2 = BranchDrafter{ .gpa = gpa };
    defer df2.deinit();
    var wrapped = try Drafted.init(gpa, target.backend(false), df2.drafter());
    defer wrapped.deinit();

    const base_model: cfg_mod.Model = .{
        .exact_width = 16,
        .hidden_rows = true,
        .batch_rows = 32,
        .max_streams = 8,
        .streams_exact = true,
        .shared_trees = false,
        .copy_drafts = true,
    };
    const drafted_model = wrapped.facts(base_model);
    try std.testing.expect(!drafted_model.shared_trees);
    try std.testing.expectEqual(@as(u32, 32), drafted_model.batch_rows);

    var cfg = try cfg_mod.Config.init(gpa, drafted_model, 16, 15);
    defer cfg.deinit(gpa);
    var clock = fake.FixedClock{};
    var e = Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
    defer e.deinit();

    var s1 = try Stream.init(gpa, .{ .id = "d1", .prompt = &p1, .max_new = 12 });
    defer s1.deinit(gpa);
    var s2 = try Stream.init(gpa, .{ .id = "d2", .prompt = &p2, .max_new = 10 });
    defer s2.deinit(gpa);
    var s3 = try Stream.init(gpa, .{ .id = "d3", .prompt = &p3, .max_new = 8 });
    defer s3.deinit(gpa);

    try e.addStream(&s1);
    try e.step();
    try std.testing.expect(target.solo_trees >= 1);

    try e.addStream(&s2);
    try e.addStream(&s3);
    while (!s1.finished or !s2.finished or !s3.finished) try e.step();

    try std.testing.expect(target.shared_rounds >= 2);
    try std.testing.expectEqual(@as(usize, 0), target.shared_trees_seen);
    try std.testing.expect(target.max_shared_rows <= 32);
    try std.testing.expectEqualSlices(u32, want1, s1.emitted());
    try std.testing.expectEqualSlices(u32, want2, s2.emitted());
    try std.testing.expectEqualSlices(u32, want3, s3.emitted());
}

test "shared_trees=true control: reproduces NemochonkWindow on chain-only backend and keeps multi-stream trees" {
    const gpa = std.testing.allocator;
    const p1 = [_]u32{ 1, 2, 3, 4 };
    const p2 = [_]u32{ 5, 6, 7, 8 };

    // Control 1: chain-only shared backend fails with NemochonkWindow when shared_trees is left true.
    {
        var target = BranchTarget.init(gpa);
        defer target.deinit();
        var cfg = try cfg_mod.Config.init(gpa, nemochonkLikeModel(true), 16, 15);
        defer cfg.deinit(gpa);
        var clock = fake.FixedClock{};
        var e = Engine.init(gpa, &cfg, target.backend(true), clock.clock());
        defer e.deinit();

        var s1 = try Stream.init(gpa, .{ .id = "c1", .prompt = &p1, .max_new = 8 });
        defer s1.deinit(gpa);
        var s2 = try Stream.init(gpa, .{ .id = "c2", .prompt = &p2, .max_new = 8 });
        defer s2.deinit(gpa);

        try e.addStream(&s1);
        try e.addStream(&s2);
        try std.testing.expectError(error.NemochonkWindow, e.step());
        e.release(&s1);
        e.release(&s2);
    }

    // Control 2: multi-stream tree backend still receives tree windows in shared rounds by default.
    {
        var target = BranchTarget.init(gpa);
        target.accept_shared_trees = true;
        defer target.deinit();
        var cfg = try cfg_mod.Config.init(gpa, nemochonkLikeModel(true), 16, 15);
        defer cfg.deinit(gpa);
        var clock = fake.FixedClock{};
        var e = Engine.init(gpa, &cfg, target.backend(true), clock.clock());
        defer e.deinit();

        var s1 = try Stream.init(gpa, .{ .id = "m1", .prompt = &p1, .max_new = 6 });
        defer s1.deinit(gpa);
        var s2 = try Stream.init(gpa, .{ .id = "m2", .prompt = &p2, .max_new = 6 });
        defer s2.deinit(gpa);

        try e.addStream(&s1);
        try e.addStream(&s2);
        try e.step();
        try std.testing.expect(target.shared_trees_seen >= 2);
        e.release(&s1);
        e.release(&s2);
    }
}

test "planChances: flattened shared tree uses chain depth rates when node probabilities are off or absent" {
    const gpa = std.testing.allocator;
    const prior = [_]f64{ 0.72, 0.56, 0.42, 0.30, 0.22, 0.16 };
    const tree_toks = [_]u32{ 10, 11, 12, 13, 14, 15, 20, 30 };
    const tree_pars = [_]i32{ -1, -1, -1, -1, -1, -1, 0, 6 };
    const want_chain = [_]f64{ 0.72, 0.72 * 0.56, 0.72 * 0.56 * 0.42 };

    // Case 1: node_probabilities=false (NemoChonk Metal/CUDA MTP) uses chain depths 0..2, not tree indices 0,6,7.
    {
        var target = BranchTarget.init(gpa);
        defer target.deinit();
        var model = nemochonkLikeModel(false);
        model.draft_prior = &prior;
        var cfg = try cfg_mod.Config.init(gpa, model, 16, 15);
        defer cfg.deinit(gpa);
        var clock = fake.FixedClock{};
        var e = Engine.init(gpa, &cfg, target.backend(true), clock.clock());
        defer e.deinit();
        e.alone = false;
        var s = try Stream.init(gpa, .{ .id = "mtp", .prompt = &.{ 1, 2 }, .max_new = 16 });
        defer s.deinit(gpa);
        s.next = .{ .count = tree_toks.len, .tokens = try gpa.dupe(u32, &tree_toks), .parents = try gpa.dupe(i32, &tree_pars) };
        const p = try win.plan(&e, &s, null);
        try std.testing.expectEqualSlices(u32, &.{ 10, 20, 30 }, p.tokens);
        try std.testing.expect(p.parents == null);
        const got = try win.planChances(&e, p, 3);
        for (want_chain, got) |w, g| try std.testing.expectApproxEqAbs(w, g, 1e-12);
    }

    // Case 2 & 3: node_probabilities=true gathers tree probs on hit, falls back to chain depths on miss.
    {
        var target = BranchTarget.init(gpa);
        defer target.deinit();
        var df2 = BranchDrafter{ .gpa = gpa };
        defer df2.deinit();
        var wrapped = try Drafted.init(gpa, target.backend(false), df2.drafter());
        defer wrapped.deinit();
        var base = nemochonkLikeModel(false);
        base.draft_prior = &prior;
        var drafted_m = wrapped.facts(base);
        drafted_m.draft_prior = &prior;
        var cfg = try cfg_mod.Config.init(gpa, drafted_m, 16, 15);
        defer cfg.deinit(gpa);
        var clock = fake.FixedClock{};
        var e = Engine.init(gpa, &cfg, wrapped.backend(), clock.clock());
        defer e.deinit();
        e.alone = false;
        var s = try Stream.init(gpa, .{ .id = "df2", .prompt = &.{ 1, 2 }, .max_new = 16 });
        defer s.deinit(gpa);
        try wrapped.lanes.put(gpa, &s, .{ .rows = true });
        try df2.probs_map.put(gpa, &s, try gpa.dupe(f64, &.{ 0.90, 0.20, 0.15, 0.10, 0.08, 0.05, 0.75, 0.60 }));

        s.next = .{ .count = tree_toks.len, .tokens = try gpa.dupe(u32, &tree_toks), .parents = try gpa.dupe(i32, &tree_pars) };
        const p_ok = try win.plan(&e, &s, null);
        const got_ok = try win.planChances(&e, p_ok, 3);
        try std.testing.expectEqualSlices(f64, &.{ 0.90, 0.75, 0.60 }, got_ok);

        df2.return_chances = false;
        s.next = .{ .count = tree_toks.len, .tokens = try gpa.dupe(u32, &tree_toks), .parents = try gpa.dupe(i32, &tree_pars) };
        const p_fb = try win.plan(&e, &s, null);
        const got_fb = try win.planChances(&e, p_fb, 3);
        for (want_chain, got_fb) |w, g| try std.testing.expectApproxEqAbs(w, g, 1e-12);
    }
}
