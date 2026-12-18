//! The hoisted edge scoring against the per-candidate scoring it replaced: identical tokens, parents and score bits.
const std = @import("std");
const selector = @import("selector.zig");
const weights = @import("weights.zig");
const op = @import("operators.zig");
const fixtures = @import("fixtures.zig");
const Config = @import("config.zig").Config;
const t = std.testing;

/// The tree search as it scored before the hoist, every edge read from both codebooks per candidate.
const Oracle = struct {
    const Node = struct { score: f64, parent: i32, token: u32, depth: u32 };
    fn before(a: Node, b: Node) bool {
        return a.score > b.score or (a.score == b.score and (a.parent < b.parent or (a.parent == b.parent and a.token < b.token)));
    }
    fn native(w: weights.Tensor, row: u32, column: u32) !f64 {
        const at = (try std.math.add(usize, try std.math.mul(usize, row, w.shape[1]), column)) * 2;
        if (at + 2 > w.bytes.len) return error.DraftCodebookShape;
        const value: f32 = @bitCast(@as(u32, std.mem.readInt(u16, w.bytes[at..][0..2], .little)) << 16);
        if (!std.math.isFinite(value)) return error.DraftCodebookFinite;
        return value;
    }
    fn edges(g: *const weights.Graph, lattice: op.Lattice, parent: u32, token: u32, depth: u32) !f64 {
        @setFloatMode(.strict);
        var sum: f64 = 0;
        for (0..g.config.rank) |r| sum += (try native(g.predecessor, parent, @intCast(r))) * @as(f64, lattice.projected[@as(usize, depth) * lattice.rank + r]) * (try native(g.successor, token, @intCast(r)));
        return sum;
    }
    fn expand(g: *const weights.Graph, lattice: op.Lattice, o: selector.Options, first: u64, parent_token: u32, parent: i32, depth: u32, cumulative: f64, frontier: *std.ArrayList(Node)) !void {
        @setFloatMode(.strict);
        var scores: [16]f64 = undefined;
        var order: [16]u32 = undefined;
        const temperature = if (o.noise != null) @max(o.temperature, 1e-6) else 1;
        const row = @as(usize, depth) * lattice.topk;
        var maximum: f64 = -std.math.inf(f64);
        for (0..lattice.topk) |i| {
            const token = lattice.candidates[row + i];
            var score = @as(f64, lattice.unary[row + i]) / temperature + o.edge * try edges(g, lattice, parent_token, token, depth) / temperature;
            if (o.noise) |n| score += o.noise_weight * try n.draw(n.ptr, try std.math.add(u64, first, depth), token);
            score /= o.tau;
            if (!std.math.isFinite(score)) return error.DraftScoreFinite;
            scores[i] = score;
            order[i] = @intCast(i);
            maximum = @max(maximum, score);
        }
        var denominator: f64 = 0;
        for (scores[0..lattice.topk]) |*score| {
            score.* -= maximum;
            denominator += @exp(score.*);
        }
        const normalizer = @log(denominator);
        for (scores[0..lattice.topk]) |*score| score.* -= normalizer;
        const Rank = struct {
            scores: []const f64,
            fn less(x: @This(), a: u32, b: u32) bool {
                return x.scores[a] > x.scores[b] or (x.scores[a] == x.scores[b] and a < b);
            }
        };
        std.mem.sort(u32, order[0..lattice.topk], Rank{ .scores = scores[0..lattice.topk] }, Rank.less);
        for (order[0..@min(o.children, lattice.topk)]) |i| frontier.appendAssumeCapacity(.{ .score = cumulative + scores[i], .parent = parent, .token = lattice.candidates[row + i], .depth = depth });
    }
    /// The selected nodes before any cost cut, which the cut only shortens.
    fn propose(g: *const weights.Graph, lattice: op.Lattice, anchor: u32, first: u64, o: selector.Options, out: *Picked) !void {
        var storage: [16 * 64]Node = undefined;
        var frontier: std.ArrayList(Node) = .initBuffer(&storage);
        if (o.nodes > 0) try expand(g, lattice, o, first, anchor, -1, 0, 0, &frontier);
        while (frontier.items.len > 0 and out.n < o.nodes) {
            var best: usize = 0;
            for (frontier.items[1..], 1..) |node, i| if (before(node, frontier.items[best])) {
                best = i;
            };
            const node = frontier.swapRemove(best);
            out.tokens[out.n] = node.token;
            out.parents[out.n] = node.parent;
            out.scores[out.n] = node.score;
            const me = out.n;
            out.n += 1;
            if (node.depth + 1 < lattice.depth) try expand(g, lattice, o, first, node.token, @intCast(me), node.depth + 1, node.score, &frontier);
        }
    }
};
const Picked = struct { tokens: [63]u32 = undefined, parents: [63]i32 = undefined, scores: [63]f64 = undefined, n: usize = 0 };

/// A keyed Gumbel draw from the position and token alone, as the drafters' noise is.
const Keyed = struct {
    seed: u64,
    fn draw(p: *anyopaque, pos: u64, tok: u32) anyerror!f64 {
        const k: *const Keyed = @ptrCast(@alignCast(p));
        var h = std.hash.Wyhash.init(k.seed);
        h.update(std.mem.asBytes(&pos));
        h.update(std.mem.asBytes(&tok));
        const u = (@as(f64, @floatFromInt(h.final() >> 11)) + 0.5) / 9007199254740992.0;
        return -@log(-@log(u));
    }
};

/// A finite BF16 value across many binades, so the f64 products and sums round differently per order.
fn bf16(rng: std.Random) u16 {
    const v: f32 = @floatCast(rng.floatNorm(f64) * std.math.pow(f64, 2, @floatFromInt(rng.intRangeAtMost(i32, -20, 12))));
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}
fn fill(rng: std.Random, bytes: []const u8) void {
    const out = @constCast(bytes);
    for (0..out.len / 2) |i| std.mem.writeInt(u16, out[i * 2 ..][0..2], bf16(rng), .little);
}
fn latticeOf(rng: std.Random, c: Config, depth: u32) !op.Lattice {
    const a = t.allocator;
    const candidates = try a.alloc(u32, depth * c.topk);
    errdefer a.free(candidates);
    const unary = try a.alloc(f32, candidates.len);
    errdefer a.free(unary);
    const projected = try a.alloc(f32, depth * c.rank);
    for (0..depth) |d| {
        var ids: [64]u32 = undefined;
        for (&ids, 0..) |*id, i| id.* = @intCast(i);
        rng.shuffle(u32, ids[0..c.vocab]);
        @memcpy(candidates[d * c.topk ..][0..c.topk], ids[0..c.topk]);
    }
    for (unary) |*u| u.* = @floatCast(rng.floatNorm(f64) * 3);
    for (projected) |*p| p.* = @floatCast(rng.floatNorm(f64) * std.math.pow(f64, 2, @floatFromInt(rng.intRangeAtMost(i32, -8, 6))));
    return .{ .gpa = a, .depth = depth, .topk = c.topk, .rank = c.rank, .candidates = candidates, .unary = unary, .projected = projected };
}
fn same(g: *const weights.Graph, lattice: op.Lattice, anchor: u32, first: u64, o: selector.Options) !void {
    var want: Picked = .{};
    try Oracle.propose(g, lattice, anchor, first, o, &want);
    var got = try selector.propose(t.allocator, g, lattice, anchor, first, o);
    defer got.deinit();
    // a cost cut only shortens the selected prefix; without one the whole selection returns
    if (o.costs.len == 0) try t.expectEqual(want.n, got.tokens.len) else try t.expect(got.tokens.len <= want.n);
    try t.expectEqualSlices(u32, want.tokens[0..got.tokens.len], got.tokens);
    try t.expectEqualSlices(i32, want.parents[0..got.tokens.len], got.parents);
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(want.scores[0..got.tokens.len]), std.mem.sliceAsBytes(got.scores));
}

test "DFlash2 selector: hoisted edges keep every tree and score bit at ranks 16, 256 and the 257 fallback" {
    var prng = std.Random.DefaultPrng.init(0x5eed_d1a5);
    const rng = prng.random();
    for ([_]Config{ fixtures.toy, wide(256), wide(257) }) |c| {
        var store = try fixtures.Store.initConfig(t.allocator, c);
        defer store.deinit();
        for (store.keys, store.tensors) |name, w| if (std.mem.endsWith(u8, name, "_codebook")) fill(rng, w.bytes);
        var g = try store.graph(t.allocator);
        defer g.deinit();
        var keyed: Keyed = .{ .seed = 7 };
        const costs = [_]f64{ 9, 9.5, 10, 10.25, 10.5, 11, 11.5, 12, 12.5, 13, 14, 15, 16, 17, 18, 19 };
        for (0..12) |round| {
            var lattice = try latticeOf(rng, c, @intCast(1 + round % 15));
            defer lattice.deinit();
            const anchor = rng.uintLessThan(u32, c.vocab);
            const first = rng.int(u32);
            for ([_]u32{ 0, 1, 7, 15, 63 }) |nodes| for ([_]u32{ 1, 2, 4, 16 }) |children| for ([_]f64{ 0, 0.6, -1.25 }) |edge| for ([_]bool{ false, true }) |noisy| {
                var o: selector.Options = .{ .nodes = nodes, .children = children, .edge = edge, .tau = if (noisy) 0.75 else 1.5 };
                if (noisy) {
                    o.noise = .{ .ptr = &keyed, .draw = Keyed.draw };
                    o.temperature = 0.6;
                }
                try same(&g, lattice, anchor, first, o);
                if (nodes < costs.len) {
                    o.costs = &costs;
                    o.overhead_ms = 1.5;
                    try same(&g, lattice, anchor, first, o);
                }
            };
        }
    }
}

test "DFlash2 selector: a nonfinite codebook entry refuses as before, from either codebook" {
    var prng = std.Random.DefaultPrng.init(41);
    const rng = prng.random();
    for ([_][]const u8{ "candidate_selector.predecessor_codebook", "candidate_selector.successor_codebook" }) |poisoned| {
        var store = try fixtures.Store.initConfig(t.allocator, fixtures.toy);
        defer store.deinit();
        for (store.keys, store.tensors) |name, w| if (std.mem.endsWith(u8, name, "_codebook")) fill(rng, w.bytes);
        var lattice = try latticeOf(rng, fixtures.toy, 3);
        defer lattice.deinit();
        const anchor: u32 = 5;
        for (store.keys, store.tensors) |name, w| if (std.mem.eql(u8, name, poisoned)) {
            // the anchor's predecessor row, or the successor row of a first-depth candidate, holds a NaN
            const row = if (std.mem.indexOf(u8, poisoned, "predecessor") != null) anchor else lattice.candidates[1];
            std.mem.writeInt(u16, @constCast(w.bytes)[(row * fixtures.toy.rank + 3) * 2 ..][0..2], 0x7fc0, .little);
        };
        var g = try store.graph(t.allocator);
        defer g.deinit();
        var want: Picked = .{};
        try t.expectError(error.DraftCodebookFinite, Oracle.propose(&g, lattice, anchor, 0, .{}, &want));
        try t.expectError(error.DraftCodebookFinite, selector.propose(t.allocator, &g, lattice, anchor, 0, .{}));
    }
}

fn wide(rank: u32) Config {
    var c = fixtures.toy;
    c.rank = rank;
    c.topk = 16;
    return c;
}
