//! Parent-conditioned DFlash tree search leaves all target verification and keyed draws authoritative.
const std = @import("std");
const weights = @import("weights.zig");
const op = @import("operators.zig");
pub const Noise = struct { ptr: *anyopaque, draw: *const fn (*anyopaque, u64, u32) anyerror!f64 };
pub const Options = struct { nodes: u32 = 15, children: u32 = 4, tau: f64 = 1.5, edge: f64 = 0.6, noise_weight: f64 = 0.7, temperature: f64 = 1, top_k: u32 = 0, top_p: f64 = 1.0, min_p: f64 = 0.0, noise: ?Noise = null, costs: []const f64 = &.{}, overhead_ms: f64 = 0 };
pub const Tree = struct {
    gpa: std.mem.Allocator,
    tokens: []u32,
    parents: []i32,
    scores: []f64,
    pub fn deinit(t: *Tree) void {
        t.gpa.free(t.tokens);
        t.gpa.free(t.parents);
        t.gpa.free(t.scores);
        t.* = undefined;
    }
    pub fn verifyParents(t: Tree, gpa: std.mem.Allocator) ![]i32 {
        const parents = try gpa.alloc(i32, t.parents.len + 1);
        parents[0] = -1;
        for (t.parents, 0..) |p, i| {
            if (p < -1 or p >= i) {
                gpa.free(parents);
                return error.BadDraftParents;
            }
            parents[i + 1] = p + 1;
        }
        return parents;
    }
};
const Node = struct { score: f64, parent: i32, token: u32, depth: u32 };
fn before(a: Node, b: Node) bool {
    return a.score > b.score or (a.score == b.score and (a.parent < b.parent or (a.parent == b.parent and a.token < b.token)));
}
fn native(t: weights.Tensor, row: u32, column: u32) !f64 {
    const at = (try std.math.add(usize, try std.math.mul(usize, row, t.shape[1]), column)) * 2;
    if (at + 2 > t.bytes.len) return error.DraftCodebookShape;
    const bits = std.mem.readInt(u16, t.bytes[at..][0..2], .little);
    const value: f32 = @bitCast(@as(u32, bits) << 16);
    if (!std.math.isFinite(value)) return error.DraftCodebookFinite;
    return value;
}
fn edges(g: *const weights.Graph, lattice: op.Lattice, parent: u32, token: u32, depth: u32) !f64 {
    @setFloatMode(.strict);
    var sum: f64 = 0;
    for (0..g.config.rank) |r| sum += (try native(g.predecessor, parent, @intCast(r))) * @as(f64, lattice.projected[@as(usize, depth) * lattice.rank + r]) * (try native(g.successor, token, @intCast(r)));
    return sum;
}
/// Stock DFlash2 selector rank: wider codebooks score through `edges` itself.
pub const edge_rank_max = 256;
/// The parent's codebook row times the depth's projection, the left product `edges` forms for every candidate.
fn parentWeights(g: *const weights.Graph, lattice: op.Lattice, parent: u32, depth: u32, out: []f64) !void {
    @setFloatMode(.strict);
    for (out, 0..) |*w, r| w.* = (try native(g.predecessor, parent, @intCast(r))) * @as(f64, lattice.projected[@as(usize, depth) * lattice.rank + r]);
}
/// `edges` with the parent's products hoisted: the same f64 terms, multiplied and summed in the same order.
fn edgesFrom(g: *const weights.Graph, parent_weights: []const f64, token: u32) !f64 {
    @setFloatMode(.strict);
    const rank = g.config.rank;
    const row_start = (try std.math.mul(usize, token, rank)) * 2;
    const row_end = try std.math.add(usize, row_start, rank * 2);
    if (row_end > g.successor.bytes.len) return error.DraftCodebookShape;
    const bytes = g.successor.bytes[row_start..row_end];
    var sum: f64 = 0;
    for (parent_weights, 0..) |w, r| {
        const bits = std.mem.readInt(u16, bytes[r * 2 ..][0..2], .little);
        const value: f32 = @bitCast(@as(u32, bits) << 16);
        if (!std.math.isFinite(value)) return error.DraftCodebookFinite;
        sum += w * @as(f64, value);
    }
    return sum;
}
fn expand(g: *const weights.Graph, lattice: op.Lattice, options: Options, first: u64, parent_token: u32, parent: i32, depth: u32, cumulative: f64, frontier: *std.ArrayList(Node)) !void {
    @setFloatMode(.strict);
    var raw_z: [64]f64 = undefined;
    var scores: [64]f64 = undefined;
    var order: [64]u32 = undefined;
    var kept: [64]bool = @splat(true);
    const temperature = if (options.noise != null) @max(options.temperature, 1e-6) else 1;
    const row = @as(usize, depth) * lattice.topk;
    var parent_weights: [edge_rank_max]f64 = undefined;
    const hoisted = g.config.rank <= edge_rank_max;
    const pw = parent_weights[0..if (hoisted) g.config.rank else 0];
    if (hoisted) try parentWeights(g, lattice, parent_token, depth, pw);
    for (0..lattice.topk) |i| {
        const token = lattice.candidates[row + i];
        const edge = if (hoisted) try edgesFrom(g, pw, token) else try edges(g, lattice, parent_token, token, depth);
        const z = @as(f64, lattice.unary[row + i]) / temperature + options.edge * edge / temperature;
        if (!std.math.isFinite(z)) return error.DraftScoreFinite;
        raw_z[i] = z;
        order[i] = @intCast(i);
    }
    // When sampling with top_k / top_p / min_p, filter to the target nucleus before adding Gumbel noise
    // so out-of-nucleus tokens never steal draft slots under keyed Gumbel coupling.
    if (options.noise != null and (options.top_k > 0 or (options.top_p > 0.0 and options.top_p < 1.0) or options.min_p > 0.0)) {
        const ZRank = struct {
            zs: []const f64,
            cands: []const u32,
            fn less(x: @This(), a: u32, b: u32) bool {
                return x.zs[a] > x.zs[b] or (x.zs[a] == x.zs[b] and x.cands[a] < x.cands[b]);
            }
        };
        std.mem.sort(u32, order[0..lattice.topk], ZRank{ .zs = raw_z[0..lattice.topk], .cands = lattice.candidates[row..][0..lattice.topk] }, ZRank.less);
        var keep: usize = lattice.topk;
        if (options.top_k > 0 and options.top_k < keep) keep = options.top_k;
        const slack: f64 = if (lattice.topk >= 64) 0.01 else 0.03;
        const eff_top_p = if (options.top_p > 0.0 and options.top_p < 1.0) @min(1.0, options.top_p + slack) else options.top_p;
        if (eff_top_p > 0.0 and eff_top_p < 1.0 and keep > 1) {
            const z0 = raw_z[order[0]];
            var probs: [64]f64 = undefined;
            var total: f64 = 0;
            for (0..keep) |j| {
                probs[j] = @exp(raw_z[order[j]] - z0);
                total += probs[j];
            }
            if (total > 0 and std.math.isFinite(total)) {
                var cum: f64 = 0;
                var below: usize = 0;
                for (0..keep) |j| {
                    cum += probs[j] / total;
                    if (cum < eff_top_p) below += 1;
                }
                keep = @min(keep, below + 1);
            }
        }
        if (options.min_p > 0.0 and keep > 1) {
            const fl = raw_z[order[0]] + @log(options.min_p);
            var m: usize = 0;
            for (0..keep) |j| {
                if (raw_z[order[j]] >= fl) m += 1 else break;
            }
            keep = @max(1, m);
        }
        @memset(kept[0..lattice.topk], false);
        for (0..keep) |j| kept[order[j]] = true;
    }
    var maximum: f64 = -std.math.inf(f64);
    for (0..lattice.topk) |i| {
        const token = lattice.candidates[row + i];
        var score: f64 = -std.math.inf(f64);
        if (kept[i]) {
            score = raw_z[i];
            if (options.noise) |n| score += options.noise_weight * try n.draw(n.ptr, try std.math.add(u64, first, depth), token);
            score /= options.tau;
            if (!std.math.isFinite(score)) return error.DraftScoreFinite;
            maximum = @max(maximum, score);
        }
        scores[i] = score;
        order[i] = @intCast(i);
    }
    var denominator: f64 = 0;
    for (scores[0..lattice.topk], kept[0..lattice.topk]) |*score, is_kept| {
        if (!is_kept) continue;
        score.* -= maximum;
        denominator += @exp(score.*);
    }
    const normalizer = @log(denominator);
    for (scores[0..lattice.topk], kept[0..lattice.topk]) |*score, is_kept| {
        if (is_kept) score.* -= normalizer;
    }
    const Rank = struct {
        scores: []const f64,
        fn less(x: @This(), a: u32, b: u32) bool {
            return x.scores[a] > x.scores[b] or (x.scores[a] == x.scores[b] and a < b);
        }
    };
    std.mem.sort(u32, order[0..lattice.topk], Rank{ .scores = scores[0..lattice.topk] }, Rank.less);
    var pushed: usize = 0;
    for (order[0..lattice.topk]) |i| {
        if (!kept[i] or pushed >= options.children) break;
        std.debug.assert(frontier.items.len < frontier.capacity);
        frontier.appendAssumeCapacity(.{ .score = cumulative + scores[i], .parent = parent, .token = lattice.candidates[row + i], .depth = depth });
        pushed += 1;
    }
}
pub fn propose(gpa: std.mem.Allocator, g: *const weights.Graph, lattice: op.Lattice, anchor: u32, first_position: u64, options: Options) !Tree {
    try g.config.check();
    // a v1 draft has no codebooks (rank 0): its edges score nothing and its tree follows each depth's marginals
    if (g.config.rank > 0) for ([_]weights.Tensor{ g.predecessor, g.successor }) |t| if (t.dtype != .bf16 or t.rank != 2 or t.shape[0] != g.config.vocab or t.shape[1] != g.config.rank) return error.DraftCodebookShape;
    try lattice.check(g.config);
    if (anchor >= g.config.vocab or options.nodes > 63 or options.children == 0 or options.children > 16 or lattice.topk > 64 or !std.math.isFinite(options.tau) or options.tau <= 0 or !std.math.isFinite(options.edge) or !std.math.isFinite(options.noise_weight) or !std.math.isFinite(options.temperature) or options.temperature <= 0) return error.BadDraftSelector;
    if (!std.math.isFinite(options.overhead_ms) or options.overhead_ms < 0) return error.BadDraftCosts;
    if (options.costs.len > 0) {
        if (options.costs.len <= options.nodes) return error.BadDraftCosts;
        for (options.costs) |ms| if (!std.math.isFinite(ms) or ms <= 0) return error.BadDraftCosts;
    }
    // At most sixteen roots and sixteen children for each of the sixty-three selected nodes.
    var storage: [16 * 64]Node = undefined;
    var frontier: std.ArrayList(Node) = .initBuffer(&storage);
    var tokens: [63]u32 = undefined;
    var parents: [63]i32 = undefined;
    var scores: [63]f64 = undefined;
    if (options.nodes > 0) try expand(g, lattice, options, first_position, anchor, -1, 0, 0, &frontier);
    var count: usize = 0;
    while (frontier.items.len > 0 and count < options.nodes) {
        var best: usize = 0;
        for (frontier.items[1..], 1..) |node, i| if (before(node, frontier.items[best])) {
            best = i;
        };
        const node = frontier.swapRemove(best);
        tokens[count] = node.token;
        parents[count] = node.parent;
        scores[count] = node.score;
        const me = count;
        count += 1;
        if (node.depth + 1 < lattice.depth) try expand(g, lattice, options, first_position, node.token, @intCast(me), node.depth + 1, node.score, &frontier);
    }
    // Each included path contributes its probability to expected accepted depth; every prefix is parent-closed.
    if (options.costs.len > 0) {
        var best: usize = 0;
        var expected: f64 = 1;
        var rate = expected / (options.costs[0] + options.overhead_ms);
        for (scores[0..count], 0..) |score, i| {
            expected += @exp(score);
            const next = expected / (options.costs[i + 1] + options.overhead_ms);
            if (next > rate) {
                rate = next;
                best = i + 1;
            }
        }
        count = best;
    }
    const out_tokens = try gpa.dupe(u32, tokens[0..count]);
    errdefer gpa.free(out_tokens);
    const out_parents = try gpa.dupe(i32, parents[0..count]);
    errdefer gpa.free(out_parents);
    return .{ .gpa = gpa, .tokens = out_tokens, .parents = out_parents, .scores = try gpa.dupe(f64, scores[0..count]) };
}

test "draft roots shift to pending row while descendants retain topology" {
    const a = std.testing.allocator;
    const t = Tree{ .gpa = a, .tokens = &.{}, .parents = @constCast(&[_]i32{ -1, -1, 0, 2 }), .scores = &.{} };
    const parents = try t.verifyParents(a);
    defer a.free(parents);
    try std.testing.expectEqualSlices(i32, &.{ -1, 0, 0, 1, 3 }, parents);
}

test {
    _ = @import("selector_test.zig");
}
