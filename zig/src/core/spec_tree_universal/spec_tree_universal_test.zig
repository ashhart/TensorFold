//! Trees over a chain-only family: the draws, caches and whole replies are those of the family without trees.
const std = @import("std");
const lanes = @import("lanes");
const universal = @import("root.zig");
const toy = @import("toy.zig");

const be = lanes.backend;
const Stream = lanes.Stream;
const Toy = toy.Toy;
const Row = lanes.logprob.Row;
const unrun = universal.resolve.unrun;
const gpa = std.testing.allocator;

test {
    _ = @import("resolve_test.zig");
}

const fp32: lanes.Sampling = .{ .seed = 7, .temperature = 0.9, .top_k = 8, .top_p = 0.95 };
const hot: lanes.Sampling = .{ .seed = 41, .temperature = 1.3, .top_k = 0, .top_p = 1.0, .min_p = 0.02 };

/// How a run draws: its sampling, and whether by the FP64 host rule instead of the FP32 one.
const Draws = struct { sampling: ?lanes.Sampling = null, wide: bool = false };
const all_draws = [_]Draws{ .{}, .{ .sampling = fp32 }, .{ .sampling = fp32, .wide = true }, .{ .sampling = hot }, .{ .sampling = hot, .wide = true } };

/// One stream's window for a round, and what the family without trees draws at each of its rows.
const Case = struct {
    const most = 14;

    tokens: [most]u32 = undefined,
    parents: [most]i32 = undefined,
    positions: [most]u64 = undefined,
    masks: [most]u32 = undefined,
    want: [most]u32 = undefined,
    want_rows: [most]Row = undefined,
    picks: [most]u32 = undefined,
    drafts: [most]u32 = undefined,
    rows: [most]Row = undefined,
    n: usize = 0,
    masked: bool = false,
    scored: bool = false,

    /// Random bushy rows behind `fed`; a draft is often the token its parent row draws, a first child or not.
    fn fill(c: *Case, r: std.Random, fed: []const u32, d: Draws, chain: bool) !void {
        c.n = r.intRangeAtMost(usize, 2, most);
        c.masked = r.boolean();
        c.scored = r.boolean();
        for (0..c.n) |row| {
            const up: i32 = if (row == 0) -1 else if (chain) @intCast(row - 1) else @intCast(row - 1 - r.uintLessThan(usize, @min(row, 4)));
            c.parents[row] = up;
            const lucky = row > 0 and r.boolean();
            c.tokens[row] = if (lucky) c.want[@intCast(up)] else r.uintLessThan(u32, toy.vocab);
            c.positions[row] = if (row == 0) fed.len + 1 else c.positions[@intCast(up)] + 1;
            c.masks[row] = r.intRangeAtMost(u32, 1, (1 << toy.vocab) - 1);
            var cache: std.ArrayList(u32) = .empty;
            defer cache.deinit(gpa);
            try cache.appendSlice(gpa, fed);
            var path: [most]u32 = undefined;
            var len: usize = 0;
            var at: i32 = @intCast(row);
            while (at >= 0) : (at = c.parents[@intCast(at)]) {
                path[len] = c.tokens[@intCast(at)];
                len += 1;
            }
            while (len > 0) : (len -= 1) try cache.append(gpa, path[len - 1]);
            c.want[row] = try toy.draw(cache.items, d.sampling, c.positions[row], d.wide, if (c.masked) c.masks[row..][0..1] else &.{});
            c.want_rows[row] = toy.rowAfter(cache.items, c.want[row]);
        }
    }

    fn window(c: *Case, s: *Stream) be.Window {
        return .{ .stream = s, .pending = c.tokens[0], .held = 0, .tokens = c.tokens[1..c.n], .parents = c.parents[0..c.n], .positions = c.positions[0..c.n], .masks = if (c.masked) c.masks[0..c.n] else &.{} };
    }

    fn out(c: *Case) be.Verified {
        return .{ .sampled = c.picks[0..c.n], .drafts = c.drafts[0 .. c.n - 1], .rows = if (c.scored) c.rows[0..c.n] else &.{} };
    }
};

test "any trees and chains in a round: the accepted paths' draws, rows and caches are the target's own" {
    var hops: [2]u64 = @splat(0);
    var wins: [2]u64 = @splat(0);
    for (all_draws, 65..) |d, seed| for ([_]Toy.Kind{ .shared, .spare }, &hops, &wins) |kind, *hopped, *won| {
        var prng = std.Random.DefaultPrng.init(seed); // the same trees with spare lanes and without
        const r = prng.random();
        var t = Toy.init(gpa);
        defer t.deinit();
        t.wide = d.wide;
        const b = t.backend(kind);
        var streams: [3]Stream = undefined;
        for (&streams, 0..) |*s, i| {
            s.* = try Stream.init(gpa, .{ .id = "s", .prompt = &.{ 3, 1, @intCast(i) }, .max_new = 64, .sampling = d.sampling });
            try b.prefill(s);
        }
        defer for (&streams) |*s| s.deinit(gpa);
        for (0..30) |round| {
            var cases: [3]Case = @splat(.{});
            var windows: [3]be.Window = undefined;
            var outs: [3]be.Verified = undefined;
            for (&cases, &streams, &windows, &outs) |*c, *s, *w, *o| {
                try c.fill(r, t.lane(s).fed.items, d, r.uintLessThan(u32, 5) == 0);
                w.* = c.window(s);
                o.* = c.out();
            }
            const live = 1 + round % 3;
            try b.verify(windows[0..live], outs[0..live]);
            for (t.busy) |busy| try std.testing.expect(!busy);
            var paths: [3][]const u32 = @splat(&.{});
            var caches: [3][]u32 = @splat(&.{});
            defer for (paths[0..live], caches[0..live]) |path, cache| {
                gpa.free(path);
                gpa.free(cache);
            };
            for (cases[0..live], streams[0..live], 0..) |*c, *s, i| {
                const tokens, const parents = .{ c.tokens[0..c.n], c.parents[0..c.n] };
                const want = try lanes.accept.acceptPath(gpa, tokens, parents, c.want[0..c.n]);
                defer gpa.free(want);
                const got = try lanes.accept.acceptPath(gpa, tokens, parents, c.picks[0..c.n]);
                defer gpa.free(got);
                try std.testing.expectEqualSlices(u32, want, got);
                try std.testing.expectEqualSlices(u32, tokens[1..], c.drafts[0 .. c.n - 1]);
                for (c.picks[0..c.n], c.want[0..c.n], 0..) |pick, own, row| {
                    if (pick != unrun) try std.testing.expectEqual(own, pick);
                    if (c.scored) try std.testing.expectEqual(pick, c.rows[row].token);
                }
                for (want) |row| {
                    try std.testing.expectEqual(c.want[row], c.picks[row]);
                    if (!c.scored) continue;
                    try std.testing.expectEqual(c.want_rows[row].token, c.rows[row].token);
                    try std.testing.expectEqual(c.want_rows[row].logprob, c.rows[row].logprob);
                }
                // the host may cut the accepted path anywhere past the pending row
                paths[i] = try gpa.dupe(u32, want[0..r.intRangeAtMost(usize, 1, want.len)]);
                const l = t.lane(s);
                const cache = try gpa.alloc(u32, l.base + paths[i].len);
                @memcpy(cache[0..l.base], l.fed.items[0..l.base]);
                for (cache[l.base..], paths[i]) |*x, row| x.* = tokens[row];
                caches[i] = cache;
            }
            try b.keep(windows[0..live], paths[0..live]);
            for (caches[0..live], streams[0..live]) |cache, *s| try std.testing.expectEqualSlices(u32, cache, t.lane(s).fed.items);
        }
        const st = t.trees.stats;
        try std.testing.expect(st.trees > 0 and st.repeated > 0 and st.rows > st.repeated);
        hopped.* += st.hops;
        won.* += st.spare_wins;
    };
    // a path past the first chain takes another forward, unless a spare lane already ran it
    try std.testing.expect(hops[0] > hops[1] and hops[1] > 0);
    try std.testing.expect(wins[0] == 0 and wins[1] > 0);
}

/// The reply without drafts or lanes: one token, one draw at its own position, again and again.
fn serial(prompt: []const u32, n: usize, d: Draws) ![]u32 {
    var fed: std.ArrayList(u32) = .empty;
    defer fed.deinit(gpa);
    try fed.appendSlice(gpa, prompt);
    for (0..n) |_| try fed.append(gpa, try toy.draw(fed.items, d.sampling, fed.items.len, d.wide, &.{}));
    return gpa.dupe(u32, fed.items[prompt.len..]);
}

const prompts = [_][]const u32{ &.{ 3, 1, 4, 1, 5 }, &.{ 9, 2, 6 }, &.{ 5, 3, 5, 8, 9, 7, 9 } };

const costs = [_]lanes.config.Cost{ .{ .width = 1, .ms = 9.7 }, .{ .width = 4, .ms = 12.2 }, .{ .width = 8, .ms = 14.75 }, .{ .width = 16, .ms = 19.6 } };

fn model(shared_trees: bool) lanes.config.Model {
    return .{ .exact_width = 16, .hidden_rows = true, .batch_rows = 48, .max_streams = 8, .streams_exact = true, .shared_trees = shared_trees, .copy_drafts = false, .mtp = true, .speculate = true, .speculate_early = false, .plain_guard = false, .drafts = 15, .mtp_step_ms = 0.58, .window_costs = &costs, .lane_costs = &costs };
}

/// The first `live` prompts' replies through the lane engine over `b`, each checked against its serial reply.
fn decode(b: be.Backend, m: lanes.config.Model, live: usize, d: Draws, max_new: u32) !void {
    var cfg = try lanes.Config.init(gpa, m, 16, 15);
    defer cfg.deinit(gpa);
    var clock: lanes.fake.FixedClock = .{};
    var e = lanes.Engine.init(gpa, &cfg, b, clock.clock());
    defer e.deinit();
    var streams: [prompts.len]Stream = undefined;
    for (streams[0..live], prompts[0..live]) |*s, prompt| {
        s.* = try Stream.init(gpa, .{ .id = "reply", .prompt = prompt, .max_new = max_new, .sampling = d.sampling });
        try e.addStream(s);
    }
    defer for (streams[0..live]) |*s| s.deinit(gpa);
    while (e.activeCount() > 0) try e.step();
    for (streams[0..live], prompts[0..live]) |*s, prompt| {
        const want = try serial(prompt, max_new, d);
        defer gpa.free(want);
        try std.testing.expectEqualSlices(u32, want, s.emitted());
    }
}

fn replies(kind: Toy.Kind, live: usize, d: Draws, max_new: u32) !universal.lane.Stats {
    var t = Toy.init(gpa);
    defer t.deinit();
    t.wide = d.wide;
    try decode(t.backend(kind), model(kind != .lone), live, d, max_new);
    return t.trees.stats;
}

test "replies with trees are the undrafted replies, token for token, alone and in shared rounds" {
    for (all_draws) |d| {
        const lone = try replies(.lone, 1, d, 40);
        try std.testing.expect(lone.trees > 0 and lone.hops > 0);
        const mixed = try replies(.lone, 3, d, 24); // its shared rounds are chains, its lone ones trees
        try std.testing.expectEqual(@as(u64, 0), mixed.spare_wins);
        const shared = try replies(.shared, 3, d, 24);
        try std.testing.expect(shared.trees > 0 and shared.hops > 0);
        const spare = try replies(.spare, 3, d, 24);
        try std.testing.expect(spare.trees > 0 and spare.spare_wins > 0);
        try std.testing.expect(spare.hops < shared.hops);
    }
}

/// A drafter outside the family: it grows trees, and checks that each row it is given is one the reply took.
const Grower = struct {
    t: *Toy,
    rows: usize = 0, // the reply's rows it was given
    counted: usize = 0, // of its nodes, those it was told a window carried
    head_trees: bool = false,

    const table: lanes.drafter.Drafter.VTable = .{ .taps = taps, .facts = facts, .open = open, .absorb = absorb, .hold = hold, .held = held, .release = release, .tree = tree };

    fn self(ptr: *anyopaque) *Grower {
        return @ptrCast(@alignCast(ptr));
    }
    fn taps(_: *anyopaque) []const u32 {
        return &.{0};
    }
    fn facts(ptr: *anyopaque) lanes.drafter.Facts {
        const g = self(ptr);
        return .{ .depth = 15, .step_ms = 0.58, .trees = g.head_trees, .tree_nodes = if (g.head_trees) 0 else 15, .plain_guard = false };
    }
    fn open(_: *anyopaque, _: *Stream) anyerror!void {}
    fn release(_: *anyopaque, _: *Stream) void {}
    fn held(_: *anyopaque, _: []const *Stream, _: []const []u32) anyerror!void {
        return error.HeldOnHost;
    }
    fn tree(ptr: *anyopaque, s: *Stream, into: std.mem.Allocator) anyerror!?lanes.stream.Held {
        return Toy.heldTree(self(ptr).t, s, into);
    }
    fn hold(ptr: *anyopaque, items: []const lanes.drafter.Hold) anyerror!void {
        const t = self(ptr).t;
        for (items) |it| try t.grow(t.lane(it.stream), it.position - 1, it.pending);
    }
    fn absorb(ptr: *anyopaque, items: []const lanes.drafter.Absorb) anyerror!void {
        const g = self(ptr);
        for (items) |it| {
            if (it.rows != null or it.features.buffer != it.start or it.features.rows < it.follow.len) return error.OtherRows;
            const cache = g.t.lane(it.stream).fed.items;
            for (it.follow, 0..) |token, i| {
                const n = it.start + i + 1;
                const prompt = it.stream.prompt();
                const next = if (n < prompt.len) prompt[n] else try toy.draw(cache[0..n], it.stream.sampling, n, g.t.wide, &.{});
                try std.testing.expectEqual(next, token);
            }
            if (!it.prompt) g.rows += it.follow.len;
            if (it.offered == 0) continue;
            // it counts its nodes in their order, which is only the window's order where they are one chain
            const grown = g.t.lane(it.stream).held.?;
            for (grown.parents.?[0..it.offered], 0..) |q, i| try std.testing.expectEqual(@as(i32, @intCast(i)) - 1, q);
            const landed = @min(it.offered, it.follow.len - 1);
            try std.testing.expectEqualSlices(u32, it.follow[0..landed], grown.tokens.?[0..landed]);
            g.counted += it.offered;
        }
    }
};

test "a drafter that grows trees over a chain-only target: replies and the rows it is given are the undrafted reply's" {
    var counted: usize = 0;
    for (all_draws) |d| for ([_]toy.Trees.More{ Toy.own_lane, Toy.more_lanes }) |hooks| for ([_]usize{ 1, 3 }) |live| {
        var target = Toy.init(gpa);
        defer target.deinit();
        target.wide = d.wide;
        var g: Grower = .{ .t = &target };
        var x = try universal.Drafting(lanes).init(gpa, target.backend(.bare), .{ .ptr = &g, .vtable = &Grower.table }, hooks);
        defer x.deinit();
        const f = x.facts(model(true));
        try std.testing.expect(!f.shared_trees and !f.head_trees);
        try decode(try x.backend(), f, live, d, 24);
        try std.testing.expect(g.rows > 0);
        counted += g.counted;
        const st = x.trees.stats;
        if (live == 1) try std.testing.expect(st.trees > 0 and (if (hooks.spare == null) st.hops else st.spare_wins) > 0);
        for (target.busy) |busy| try std.testing.expect(!busy);
        try std.testing.expectEqual(@as(usize, 0), x.trees.open.items.len + x.lead.count()); // every stream has left
    };
    try std.testing.expect(counted > 0); // trees that were chains still count for the drafter
}

test "Drafting.facts turns off head_trees and shared_trees even when the drafter advertises head trees" {
    var target = Toy.init(gpa);
    defer target.deinit();
    var g: Grower = .{ .t = &target, .head_trees = true };
    var x = try universal.Drafting(lanes).init(gpa, target.backend(.bare), .{ .ptr = &g, .vtable = &Grower.table }, Toy.own_lane);
    defer x.deinit();
    const before = x.drafted.facts(model(true));
    try std.testing.expect(before.shared_trees and before.head_trees);
    const after = x.facts(model(true));
    try std.testing.expect(!after.shared_trees and !after.head_trees);
}

test "a window no tree can be resolved from is refused by name, before any forward" {
    var t = Toy.init(gpa);
    defer t.deinit();
    var s = try Stream.init(gpa, .{ .id = "a", .prompt = &.{ 1, 2 }, .max_new = 8 });
    defer s.deinit(gpa);
    var other = try Stream.init(gpa, .{ .id = "b", .prompt = &.{ 1, 2 }, .max_new = 8 });
    defer other.deinit(gpa);
    const b = t.backend(.lone);
    try b.prefill(&s);
    try b.prefill(&other);
    const good: be.Window = .{ .stream = &s, .pending = 4, .held = 0, .tokens = &.{ 5, 6 }, .parents = &.{ -1, 0, 0 }, .positions = &.{ 3, 4, 4 } };
    var picks: [3]u32 = undefined;
    var drafts: [2]u32 = undefined;
    var chain_picks: [1]u32 = undefined;
    var out = [_]be.Verified{ .{ .sampled = &picks, .drafts = &drafts }, .{ .sampled = &chain_picks, .drafts = &.{} } };
    var bad: [13]be.Window = @splat(good);
    bad[0].held = 2;
    bad[0].tokens = &.{};
    bad[1].early = true;
    bad[2].masks = &.{ 1, 1 };
    bad[3].positions = &.{ 3, 4, 5 };
    bad[4].parents = &.{ -1, 0, 2 };
    bad[5].parents = &.{ -1, 0, -1 };
    bad[6].parents = &.{ 0, 0, 0 };
    bad[7].parents = &.{ -1, 0, 0, 0 };
    bad[8].positions = &.{ 3, 4 };
    bad[9].tokens = &.{5};
    bad[10].parents = &.{ -1, 0 };
    bad[11].parents = &.{ -1, 0, 1, 2 };
    bad[12].parents = &.{};
    const why = [bad.len]anyerror{
        error.HeldTree,    error.EarlyTree,   error.TreeMasks,   error.TreeDraws,
        error.TreeParents, error.TreeParents, error.TreeParents, error.TreeRows,
        error.TreeRows,    error.TreeRows,    error.TreeRows,    error.TreeRows,
        error.TreeRows,
    };
    for (bad, why) |w, err| try std.testing.expectError(err, b.verify(&.{w}, out[0..1]));
    const chain: be.Window = .{ .stream = &other, .pending = 4, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{3} };
    try std.testing.expectError(error.SharedTrees, b.verify(&.{ good, chain }, &out));
    try std.testing.expectError(error.WindowCount, b.verify(&.{good}, &out));
    try std.testing.expectEqual(@as(u64, 0), t.forwards);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, t.lane(&s).fed.items);
    // and the window itself is fine: its keep must come before the stream's next one, once
    try b.verify(&.{good}, out[0..1]);
    try std.testing.expectError(error.TreeNotKept, b.verify(&.{good}, out[0..1]));
    try std.testing.expectError(error.NotResolved, b.keep(&.{good}, &.{&.{ 0, 1, 2 }}));
    try b.keep(&.{good}, &.{&.{0}});
    try std.testing.expectError(error.TreeKept, b.keep(&.{good}, &.{&.{0}}));
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 4 }, t.lane(&s).fed.items);
    // the stream's next window ends the tree
    try std.testing.expect(t.trees.branched(&s));
    const next: be.Window = .{ .stream = &s, .pending = 5, .held = 0, .tokens = &.{}, .parents = null, .positions = &.{4} };
    try b.verify(&.{next}, out[1..2]);
    try std.testing.expect(!t.trees.branched(&s));
}

test "a round without trees reaches the family as it came and allocates nothing here" {
    var failing: std.testing.FailingAllocator = .init(gpa, .{ .fail_index = 0 });
    var t = Toy.init(failing.allocator());
    defer t.deinit();
    const b = t.backend(.spare);
    var streams: [2]Stream = undefined;
    for (&streams) |*s| {
        s.* = try Stream.init(gpa, .{ .id = "s", .prompt = &.{ 1, 2 }, .max_new = 8 });
        try b.prefill(s);
    }
    defer for (&streams) |*s| s.deinit(gpa);
    var windows: [2]be.Window = undefined;
    for (&windows, &streams) |*w, *s| w.* = .{ .stream = s, .pending = 4, .held = 0, .tokens = &.{5}, .parents = null, .positions = &.{ 3, 4 } };
    var picks: [2][2]u32 = undefined;
    var drafts: [2][1]u32 = undefined;
    const out = [_]be.Verified{ .{ .sampled = &picks[0], .drafts = &drafts[0] }, .{ .sampled = &picks[1], .drafts = &drafts[1] } };
    var results = out;
    try b.verify(&windows, &results);
    const asked: be.DraftRequest = .{ .stream = &streams[0], .follow = picks[0][0..1], .rows = &.{0}, .start = 2, .position = 4, .depth = 4 };
    try b.vtable.draft(b.ptr, &.{asked});
    try b.keep(&windows, &.{ &.{0}, &.{ 0, 1 } });
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 4 }, t.lane(&streams[0]).fed.items);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 4, 5 }, t.lane(&streams[1]).fed.items);
    try std.testing.expect(!failing.has_induced_failure);
    windows[0].parents = &.{ -1, 0 }; // a tree by its form alone still needs a list of its own
    windows[0].positions = &.{ 4, 5 };
    try std.testing.expectError(error.OutOfMemory, b.verify(windows[0..1], results[0..1]));
}

/// A window whose accepted path leaves the first chain: row 0 draws row 3's token.
fn hopping(t: *Toy, s: *Stream, tokens: *[3]u32) !be.Window {
    var fed: std.ArrayList(u32) = .empty;
    defer fed.deinit(gpa);
    try fed.appendSlice(gpa, t.lane(s).fed.items);
    try fed.append(gpa, 4);
    const right = (try toy.draw(fed.items, null, fed.items.len, false, &.{}) + @as(u32, if (t.unstable) 3 else 0)) % toy.vocab;
    tokens.* = .{ (right + 1) % toy.vocab, 0, right };
    return .{ .stream = s, .pending = 4, .held = 0, .tokens = tokens, .parents = &.{ -1, 0, 1, 0 }, .positions = &.{ 3, 4, 5, 4 } };
}

test "a row that draws another token when run again stops the round" {
    for ([_]Toy.Kind{ .lone, .spare }) |kind| {
        var t = Toy.init(gpa);
        defer t.deinit();
        t.unstable = true; // three rows in the first chain, two in the sibling's
        var s = try Stream.init(gpa, .{ .id = "s", .prompt = &.{ 1, 2 }, .max_new = 8 });
        defer s.deinit(gpa);
        const b = t.backend(kind);
        try b.prefill(&s);
        var tokens: [3]u32 = undefined;
        var picks: [4]u32 = undefined;
        var drafts: [3]u32 = undefined;
        var out = [_]be.Verified{.{ .sampled = &picks, .drafts = &drafts }};
        const w = try hopping(&t, &s, &tokens);
        try std.testing.expectError(error.BranchUnstable, b.verify(&.{w}, &out));
        for (t.busy) |busy| try std.testing.expect(!busy);
        try std.testing.expectEqual(@as(usize, 0), t.trees.open.items.len);
    }
}

test "a failed forward or allocation gives every spare lane back and leaves no tree open" {
    for ([_]Toy.Kind{ .lone, .spare }) |kind| {
        var failures: usize = 0;
        for (0..40) |k| {
            var failing: std.testing.FailingAllocator = .init(gpa, .{ .fail_index = if (k < 2) std.math.maxInt(usize) else k - 2 });
            var t = Toy.init(failing.allocator());
            defer t.deinit();
            var s = try Stream.init(gpa, .{ .id = "s", .prompt = &.{ 1, 2 }, .max_new = 8 });
            defer s.deinit(gpa);
            const b = t.backend(kind);
            try b.prefill(&s);
            var tokens: [3]u32 = undefined;
            var picks: [4]u32 = undefined;
            var drafts: [3]u32 = undefined;
            var out = [_]be.Verified{.{ .sampled = &picks, .drafts = &drafts }};
            const w = try hopping(&t, &s, &tokens);
            if (k < 2) t.fail_at = k + 1;
            if (b.verify(&.{w}, &out)) |_| {
                try std.testing.expectEqual(@as(u32, tokens[2]), picks[0]);
                try std.testing.expect(picks[3] != unrun);
            } else |err| {
                failures += 1;
                try std.testing.expect(err == error.GpuFailed or err == error.OutOfMemory);
                try std.testing.expectEqual(@as(usize, 0), t.trees.open.items.len);
            }
            for (t.busy) |busy| try std.testing.expect(!busy);
            b.release(&s);
            try std.testing.expectEqual(@as(usize, 0), t.trees.open.items.len);
        }
        try std.testing.expect(failures > 2);
    }
}
