//! Any backend's drafts from a hold's candidates: a chain, the planner's lanes, or a best-first tree (DFlash2, DSpine).
const std = @import("std");
const platform = @import("sys");
const Sampling = @import("sampling.zig").Sampling;
const gpu_rule = @import("gpu_rule.zig");
const shape = @import("shape.zig");

/// Children a node, the selector's weight, the softmax scale, and the nodes a tree takes by default.
pub const branch = 4;
pub const edge_weight: f64 = 0.6;
pub const scale: f64 = 1.5;
/// A sampled stream's candidates carry the draw's own Gumbel noise at this weight (the 27B engine's draft_tree).
pub const noise_weight: f64 = 0.7;
const default_nodes = 15;
/// Candidates a row at most (the arrays the walker sizes by it).
pub const lp_top = 20;
const lp_words = 3 + 2 * lp_top;

/// Where a row's words hold its candidates: `words` u32 a row, ids from `ids`, f32 logits from `logits`.
pub const Layout = struct { words: usize = lp_words, ids: usize = 2, logits: usize = 2 + lp_top };

/// A backend's rows apart (HIP's downloads): ids and f32 logits `topk` a row, f32 selector projections `rank` a row.
pub const Apart = struct { ids: []const u32, logits: []const f32, projected: []const f32 };

/// A hold's rows: each row's logprob words (ids, then logits at lp_top), its selector projection, the codebooks.
pub const Candidates = struct {
    words: []const u8 = &.{},
    projected: []const u8 = &.{}, // bf16 (rows, rank), or DSpine's table
    topk: usize,
    rank: usize,
    predecessor: []const u16, // (vocab, rank) bf16
    successor: []const u16,
    // a sampled stream's rule and its first draft's position: row r's candidates scored as the target's draw at r
    sampling: ?Sampling = null,
    position: u64 = 0,
    // DSpine: `projected` holds f32 [row][sender][candidate] logits, the sender the row before's candidate (or pending)
    table: bool = false,
    layout: Layout = .{}, // CUDA's topkRows words; another backend gives its own
    apart: ?Apart = null, // the rows apart instead of `words` and `projected`
};

/// Row `r`'s candidate row buffers and top-k width fit the candidate layout before any read.
fn checkRow(c: Candidates, r: usize) !void {
    if (c.topk == 0 or c.topk > lp_top) return error.ProposalNonfinite;
    const row1 = r + 1;
    if (c.apart) |a| {
        const need = try std.math.mul(usize, row1, c.topk);
        if (need > a.ids.len or need > a.logits.len) return error.ProposalNonfinite;
        if (!c.table and try std.math.mul(usize, row1, c.rank) > a.projected.len) return error.ProposalNonfinite;
    } else {
        if (try std.math.add(usize, c.layout.ids, c.topk) > c.layout.words) return error.ProposalNonfinite;
        if (try std.math.add(usize, c.layout.logits, c.topk) > c.layout.words) return error.ProposalNonfinite;
        const words_need = try std.math.mul(usize, try std.math.mul(usize, row1, c.layout.words), 4);
        if (words_need > c.words.len) return error.ProposalNonfinite;
        if (!c.table and try std.math.mul(usize, try std.math.mul(usize, row1, c.rank), 2) > c.projected.len) {
            return error.ProposalNonfinite;
        }
    }
    if (c.table) {
        const table_need = try std.math.mul(usize, try std.math.mul(usize, row1, c.topk * c.topk), 4);
        if (table_need > c.projected.len) return error.ProposalNonfinite;
    }
}

/// Row `r`'s logits after `pred` from the table: its sender's row (row 0: any, all hold the pending token's).
fn tableRow(c: Candidates, r: usize, pred: u32) ?[]align(1) const f32 {
    const s = if (r == 0) 0 else for (0..c.topk) |j| {
        if (idAt(c, r - 1, j) == pred) break j;
    } else return null;
    return std.mem.bytesAsSlice(f32, c.projected[(r * c.topk + s) * c.topk * 4 ..][0 .. c.topk * 4]);
}

/// Row `r`'s candidate j's score after `pred`: its table logit, or unary logit plus `weight` x the selector edge.
fn score(c: Candidates, r: usize, pred: u32, row: ?[]align(1) const f32, j: usize, weight: f64) !f64 {
    const unary: f64 = logitAt(c, r, j);
    if (c.table) {
        const v: f64 = if (row) |t| t[j] else unary;
        if (std.math.isNan(v) or v == std.math.inf(f64)) return error.ProposalNonfinite;
        return v;
    }
    const id = idAt(c, r, j);
    if (c.apart) |a| return selected(c, pred, id, a.projected[r * c.rank ..][0..c.rank], unary, weight);
    return selected(c, pred, id, std.mem.bytesAsSlice(u16, c.projected[r * c.rank * 2 ..][0 .. c.rank * 2]), unary, weight);
}

/// `unary` + `weight` x the selector edge pred . hp . successor(id), `hp` bf16 or f32: choice's f32 sums at weight 1.
fn selected(c: Candidates, pred: u32, id: u32, hp: anytype, unary: f64, weight: f64) !f64 {
    if (std.math.isNan(unary) or unary == std.math.inf(f64)) return error.ProposalNonfinite;
    if (c.rank > 0) {
        if (@as(usize, pred) >= c.predecessor.len / c.rank or @as(usize, id) >= c.successor.len / c.rank) {
            return error.ProposalNonfinite;
        }
    }
    if (weight == 1) {
        var edge: f32 = 0;
        for (0..c.rank) |k| edge += bf32(c.predecessor[pred * c.rank + k]) * wide(hp[k]) * bf32(c.successor[id * c.rank + k]);
        if (!std.math.isFinite(edge)) return error.ProposalNonfinite;
        return @as(f32, @floatCast(unary)) + edge;
    }
    var edge: f64 = 0; // chancesAfter's f64 sums
    for (0..c.rank) |k| edge += bf16(c.predecessor[pred * c.rank + k]) * @as(f64, wide(hp[k])) * bf16(c.successor[id * c.rank + k]);
    if (!std.math.isFinite(edge)) return error.ProposalNonfinite;
    return unary + weight * edge;
}

/// A selector projection's value: a bf16 pattern widened, or an f32 as it is.
fn wide(h: anytype) f32 {
    return if (@TypeOf(h) == u16) bf32(h) else h;
}

/// A candidate's score as the target's draw sees it: its logit at the stream's temperature plus the draw's noise.
fn drawn(c: Candidates, r: usize, token: u32, logit: f64) f64 {
    const s = c.sampling orelse return logit;
    const u = @min(gpu_rule.uniform24(s.seed, @intCast(c.position + r), token), @as(f32, @bitCast(@as(u32, 0x3F7FFFFF))));
    return logit / @max(s.temperature, 1e-6) + noise_weight * -@log(-@log(@as(f64, u)));
}

/// A tree's nodes at most under `most_window` rows: 0 for chains and lane trees (`no_trees`, TF_DRAFT_NODES=0).
pub fn nodes(most_window: usize, no_trees: bool) !usize {
    if (no_trees) return 0;
    const n = try platform.environment.read(usize, "TF_DRAFT_NODES", default_nodes);
    return @min(n, most_window - 1);
}

/// Offered tree nodes (parent row kept) and landed ones by own log-chance in half-nat bins, greedy then every round's.
pub const Landing = struct {
    counts: [2][16][2]f64 = @splat(@splat(.{ 0, 0 })),

    /// NaN, -inf and log-chances at or below -8 take the last bin, so the cast only sees values in [0, 16).
    fn bin(own: f64) usize {
        if (!(own > -8)) return 15;
        return @min(15, @as(usize, @intFromFloat(@max(0, @floor(-own / 0.5)))));
    }

    pub fn observe(l: *Landing, sampled: bool, own: f64, landed: bool) void {
        for (l.counts[@intFromBool(sampled)..]) |*table| {
            const x = &table[bin(own)];
            x[0] += 1;
            if (landed) x[1] += 1;
        }
    }

    pub fn chance(l: *const Landing, sampled: bool, own: f64) f64 {
        const x = l.counts[@intFromBool(sampled)][bin(own)];
        const prior: f64 = if (std.math.isNan(own)) 0 else @exp(own); // a NaN own chance adds no prior
        return (x[1] + 2 * prior) / (x[0] + 2);
    }

    /// A verified window's offered nodes (the first `offered`, node i at row i + 1) against the rows it kept.
    pub fn observeTree(l: *Landing, sampled: bool, parents: []const i32, own: []const f64, offered: usize, kept: []const u32) void {
        for (parents[0..@min(offered, parents.len)], own[0..@min(offered, own.len)], 0..) |p, o, i| {
            const parent_row: u32 = if (p < 0) 0 else @intCast(p + 1);
            if (std.mem.indexOfScalar(u32, kept, parent_row) == null) continue;
            l.observe(sampled, o, std.mem.indexOfScalar(u32, kept, @intCast(i + 1)) != null);
        }
    }
};

fn bf16(h: u16) f64 {
    return @as(f32, @bitCast(@as(u32, h) << 16));
}

fn bf32(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

/// Row `r`'s `rank`th candidate after `pred`: unary logit + pred . projected . successor, ties to the earlier one.
fn choice(c: Candidates, r: usize, pred: u32, rank: usize) !u32 {
    try checkRow(c, r);
    if (rank >= c.topk) return error.ProposalNonfinite;
    const row = if (c.table) tableRow(c, r, pred) else null;
    var scores: [lp_top]f32 = undefined;
    for (0..c.topk) |j| {
        const s: f32 = @floatCast(drawn(c, r, idAt(c, r, j), try score(c, r, pred, row, j, 1)));
        if (std.math.isNan(s) or s == std.math.inf(f32)) return error.ProposalNonfinite;
        scores[j] = s;
    }
    var taken: [lp_top]bool = @splat(false);
    var pick: usize = 0;
    for (0..rank + 1) |_| {
        var best: f32 = -std.math.inf(f32);
        var found = false;
        pick = 0;
        for (0..c.topk) |j| if (!taken[j] and scores[j] > best) {
            best = scores[j];
            pick = j;
            found = true;
        };
        if (!found) return error.ProposalNonfinite;
        taken[pick] = true;
    }
    return idAt(c, r, pick);
}

/// The path through the rows' candidates: each row's best after the one before.
pub fn chain(c: Candidates, pending: u32, out: []u32) !void {
    var pred = pending;
    for (out, 0..) |*o, r| {
        o.* = try choice(c, r, pred, 0);
        pred = o.*;
    }
}

/// The planner's lanes in order: lane i the rank-r candidate at its depth's row after its parent lane's token.
pub fn lanesOf(c: Candidates, pending: u32, rows: usize, l: *const shape.Shape, out: []u32) !void {
    const n = l.parents.len;
    if (l.depths.len != n or l.ranks.len != n or out.len < n) return error.BadLanes;
    for (l.parents, l.depths, l.ranks, 0..) |par, depth, rank, i| {
        if (depth >= rows or rank >= c.topk or par >= @as(i32, @intCast(i))) return error.BadLanes;
        out[i] = try choice(c, depth, if (par < 0) pending else out[@intCast(par)], rank);
    }
}

fn ids(c: Candidates, r: usize) []align(1) const u32 {
    return std.mem.bytesAsSlice(u32, c.words[r * c.layout.words * 4 ..][0 .. c.layout.words * 4]);
}

/// Row `r`'s candidate j's id: from its words, or from the rows apart.
fn idAt(c: Candidates, r: usize, j: usize) u32 {
    if (c.apart) |a| return a.ids[r * c.topk + j];
    return ids(c, r)[c.layout.ids + j];
}

/// Row `r`'s candidate j's unary logit: from its words, or from the rows apart.
fn logitAt(c: Candidates, r: usize, j: usize) f32 {
    if (c.apart) |a| return a.logits[r * c.topk + j];
    return @bitCast(ids(c, r)[c.layout.logits + j]);
}

/// Row `r`'s candidates after `pred` as log-chances: softmax of (unary + edge x selector) / scale.
fn chancesAfter(c: Candidates, r: usize, pred: u32, out: *[lp_top]f64) !void {
    try checkRow(c, r);
    const row = if (c.table) tableRow(c, r, pred) else null;
    var most: f64 = -std.math.inf(f64);
    for (0..c.topk) |j| {
        const s = try score(c, r, pred, row, j, edge_weight);
        const v = drawn(c, r, idAt(c, r, j), s) / @as(f64, if (c.table) 1 else scale);
        if (std.math.isNan(v) or v == std.math.inf(f64)) return error.ProposalNonfinite;
        out[j] = v;
        most = @max(most, v);
    }
    if (!std.math.isFinite(most)) return error.ProposalNonfinite;
    var total: f64 = 0;
    for (out[0..c.topk]) |v| total += @exp(v - most);
    if (!std.math.isFinite(total) or total <= 0) return error.ProposalNonfinite;
    const log_total = most + @log(total);
    for (out[0..c.topk]) |*v| v.* -= log_total;
}

/// Grown nodes' own log-chances as path scores in place: each node's plus its parent's path.
pub fn pathScores(parents: []const i32, scores: []f64) void {
    for (parents, scores, 0..) |p, *s, i| {
        std.debug.assert(p < @as(i32, @intCast(i)));
        if (p >= 0) s.* += scores[@intCast(p)];
    }
}

/// One recorded insertion; sequence and priority bits let replay reject loss and reordering.
pub const GrowNode = struct { sequence: u32, cost: f64, parent: i32, token: u32, row: usize, own: f64 };
pub const GrowTrace = struct { nodes: []GrowNode, len: usize = 0, expected: usize = 0, overflow: bool = false };

/// Up to `most` nodes best first, with no trace branch in the ordinary specialization.
pub inline fn grow(comptime most_window: usize, c: Candidates, pending: u32, rows: usize, most: usize, tokens: []u32, parents: []i32, own: []f64) !usize {
    return @call(.always_inline, growImpl, .{ most_window, false, c, pending, rows, most, tokens, parents, own, {} });
}

/// The traced compile-time specialization records every insertion after selection computes it.
pub fn growTraced(comptime most_window: usize, c: Candidates, pending: u32, rows: usize, most: usize, tokens: []u32, parents: []i32, own: []f64, trace: *GrowTrace) !usize {
    return growImpl(most_window, true, c, pending, rows, most, tokens, parents, own, trace);
}

fn growImpl(
    comptime most_window: usize,
    comptime traced: bool,
    c: Candidates,
    pending: u32,
    rows: usize,
    most: usize,
    tokens: []u32,
    parents: []i32,
    own: []f64,
    trace: if (traced) *GrowTrace else void,
) !usize {
    const Open = struct { cost: f64, parent: i32, token: u32, row: usize, own: f64 };

    var open: [branch * (most_window + 1)]Open = undefined;
    var n_open: usize = 0;
    var count: usize = 0;
    var pred = pending;
    var parent: i32 = -1;
    var row: usize = 0;
    var path: f64 = 0;
    while (true) {
        // the node just taken (or the pending token) opens its best children on the next row
        if (row < rows) {
            var lc: [lp_top]f64 = undefined;
            try chancesAfter(c, row, pred, &lc);
            var order: [lp_top]usize = undefined;
            for (order[0..c.topk], 0..) |*o, i| o.* = i;
            std.mem.sort(usize, order[0..c.topk], &lc, struct {
                fn more(v: *const [lp_top]f64, a: usize, b: usize) bool {
                    return v[a] > v[b] or (v[a] == v[b] and a < b);
                }
            }.more);
            for (order[0..@min(branch, c.topk)]) |j| {
                if (!std.math.isFinite(lc[j]) or n_open == open.len) break;
                open[n_open] = .{ .cost = path - lc[j], .parent = parent, .token = idAt(c, row, j), .row = row, .own = lc[j] };
                if (comptime traced) {
                    trace.expected += 1;
                    if (trace.len == trace.nodes.len) {
                        trace.overflow = true;
                    } else {
                        const inserted = open[n_open];
                        trace.nodes[trace.len] = .{
                            .sequence = @intCast(trace.len),
                            .cost = inserted.cost,
                            .parent = inserted.parent,
                            .token = inserted.token,
                            .row = inserted.row,
                            .own = inserted.own,
                        };
                        trace.len += 1;
                    }
                }
                n_open += 1;
            }
        }
        if (count == @min(most, tokens.len, parents.len, own.len) or n_open == 0) break;
        var best: usize = 0;
        for (open[1..n_open], 1..) |o, i| {
            const b = open[best];
            if (o.cost < b.cost or (o.cost == b.cost and (o.parent < b.parent or (o.parent == b.parent and (o.token < b.token or (o.token == b.token and o.row < b.row)))))) best = i;
        }
        const node = open[best];
        open[best] = open[n_open - 1];
        n_open -= 1;
        tokens[count] = node.token;
        parents[count] = node.parent;
        own[count] = node.own;
        pred = node.token;
        parent = @intCast(count);
        row = node.row + 1;
        path = node.cost;
        count += 1;
    }
    return count;
}

test "landing: a node is offered when its parent's row is kept, and landed when its own is" {
    var l: Landing = .{};
    // nodes 0 and 1 under the pending row, node 2 under node 0; the window kept rows 0, 1 (node 0) and 3 (node 2)
    l.observeTree(false, &.{ -1, -1, 0 }, &.{ -0.1, -1.2, -0.3 }, 3, &.{ 0, 1, 3 });
    try std.testing.expectEqual(@as(f64, 2), l.counts[0][0][0]); // nodes 0 and 2, both landed
    try std.testing.expectEqual(@as(f64, 2), l.counts[0][0][1]);
    try std.testing.expectEqual(@as(f64, 1), l.counts[0][2][0]); // node 1 offered, not landed
    try std.testing.expectEqual(@as(f64, 0), l.counts[0][2][1]);
    try std.testing.expectEqual(l.counts[0], l.counts[1]); // greedy rounds count for sampled streams too
    l.observeTree(true, &.{-1}, &.{-0.1}, 1, &.{0});
    try std.testing.expect(l.chance(true, -0.1) < l.chance(false, -0.1));
    try std.testing.expectApproxEqAbs((2 + 2 * @exp(@as(f64, -0.1))) / 4, l.chance(false, -0.1), 1e-12);
}

test "best first: a node's children follow it, the cheapest open node first, chances that sum to one a row" {
    // two rows, four candidates each, no selector (rank 1, zero codebooks): unary logits alone order the tree
    const rank = 1;
    var words: [2 * lp_words * 4]u8 = @splat(0);
    const w = std.mem.bytesAsSlice(u32, &words);
    const unary = [2][4]f32{ .{ 3, 1, 0, -1 }, .{ 2, 2, -5, -5 } };
    for (0..2) |r| for (0..4) |j| {
        w[r * lp_words + 2 + j] = @intCast(10 * r + j);
        w[r * lp_words + 2 + lp_top + j] = @bitCast(unary[r][j]);
    };
    const zeros: [32]u16 = @splat(0);
    const c: Candidates = .{ .words = &words, .projected = std.mem.sliceAsBytes(zeros[0..2]), .topk = 4, .rank = rank, .predecessor = &zeros, .successor = &zeros };
    var lc: [lp_top]f64 = undefined;
    try chancesAfter(c, 0, 0, &lc);
    var total: f64 = 0;
    for (lc[0..4]) |v| total += @exp(v);
    try std.testing.expectApproxEqAbs(@as(f64, 1), total, 1e-12);
    var tokens: [6]u32 = undefined;
    var parents: [6]i32 = undefined;
    var own: [6]f64 = undefined;
    const n = try grow(64, c, 5, 2, 6, &tokens, &parents, &own);
    try std.testing.expectEqual(@as(usize, 6), n);
    try std.testing.expectEqual(@as(u32, 0), tokens[0]); // row 0's best first
    try std.testing.expectEqual(@as(i32, -1), parents[0]);
    for (parents[0..n], 0..) |p, i| try std.testing.expect(p < @as(i32, @intCast(i)));
    for (tokens[0..n], parents[0..n]) |t, p| try std.testing.expectEqual(p >= 0, t >= 10); // row 1's ids under row 0's
    // a Tree's scores are paths: less the parent's, each node's own log-chance again, a chance of at most one
    var path = own;
    pathScores(parents[0..n], path[0..n]);
    var over_one = false; // planted: own log-chances read as paths put a child's chance above one
    for (parents[0..n], own[0..n], path[0..n]) |p, o, s| {
        const local = s - (if (p >= 0) path[@intCast(p)] else 0);
        try std.testing.expectApproxEqAbs(o, local, 1e-12);
        try std.testing.expect(@exp(local) <= 1);
        over_one = over_one or @exp(o - (if (p >= 0) own[@intCast(p)] else 0)) > 1;
    }
    try std.testing.expect(over_one);
}

test "DSpine table: each row's pick follows its sender's row; unary logits alone (no second pass) pick otherwise" {
    var words: [2 * lp_words * 4]u8 = @splat(0);
    const w = std.mem.bytesAsSlice(u32, &words);
    for (0..2) |r| for (0..2) |j| {
        w[r * lp_words + 2 + j] = @intCast(10 * (r + 1) + j);
        w[r * lp_words + 2 + lp_top + j] = @bitCast(@as(f32, if (j == 0) 1 else 0));
    };
    // [row][sender][candidate]: row 0 any sender; row 1 after 10 prefers 21, after 11 prefers 20
    const table = [2][2][2]f32{ .{ .{ 1, 0 }, .{ 1, 0 } }, .{ .{ 0, 2 }, .{ 3, 0 } } };
    const none: [1]u16 = .{0};
    var c: Candidates = .{ .words = &words, .projected = std.mem.asBytes(&table), .topk = 2, .rank = 1, .predecessor = &none, .successor = &none, .table = true };
    var out: [2]u32 = undefined;
    try chain(c, 7, &out);
    try std.testing.expectEqualSlices(u32, &.{ 10, 21 }, &out);
    const lanes_shape: shape.Shape = .{ .parents = @constCast(&[_]i32{ -1, 0 }), .depths = @constCast(&[_]u8{ 0, 1 }), .ranks = @constCast(&[_]u8{ 1, 0 }), .expected = 0 };
    try lanesOf(c, 7, 2, &lanes_shape, &out);
    try std.testing.expectEqualSlices(u32, &.{ 11, 20 }, &out);
    var lc: [lp_top]f64 = undefined;
    try chancesAfter(c, 1, 10, &lc);
    try std.testing.expectApproxEqAbs(@as(f64, -2) - @log(1 + @exp(@as(f64, -2))), lc[0], 1e-12);
    c.table = false;
    c.projected = std.mem.sliceAsBytes(none[0..1]);
    c.rank = 0;
    try chain(c, 7, &out);
    try std.testing.expectEqualSlices(u32, &.{ 10, 20 }, &out);
}

fn expectGrowTrace(comptime most_window: usize, c: Candidates, pending: u32, rows: usize, most: usize, capture: *const GrowTrace) !void {
    var open: [branch * (most_window + 1)]GrowNode = undefined;
    var n_open: usize = 0;
    var count: usize = 0;
    var event: usize = 0;
    var pred = pending;
    var parent: i32 = -1;
    var row: usize = 0;
    var path: f64 = 0;
    while (true) {
        if (row < rows) {
            var lc: [lp_top]f64 = undefined;
            try chancesAfter(c, row, pred, &lc);
            var order: [lp_top]usize = undefined;
            for (order[0..c.topk], 0..) |*o, i| o.* = i;
            std.mem.sort(usize, order[0..c.topk], &lc, struct {
                fn more(v: *const [lp_top]f64, a: usize, b: usize) bool {
                    return v[a] > v[b] or (v[a] == v[b] and a < b);
                }
            }.more);
            for (order[0..@min(branch, c.topk)]) |j| {
                if (!std.math.isFinite(lc[j]) or n_open == open.len) break;
                const inserted: GrowNode = .{ .sequence = @intCast(event), .cost = path - lc[j], .parent = parent, .token = idAt(c, row, j), .row = row, .own = lc[j] };
                try std.testing.expect(event < capture.len);
                const actual = capture.nodes[event];
                try std.testing.expectEqual(inserted.sequence, actual.sequence);
                try std.testing.expectEqual(inserted.parent, actual.parent);
                try std.testing.expectEqual(inserted.token, actual.token);
                try std.testing.expectEqual(inserted.row, actual.row);
                try std.testing.expectEqual(@as(u64, @bitCast(inserted.own)), @as(u64, @bitCast(actual.own)));
                try std.testing.expectEqual(@as(u64, @bitCast(inserted.cost)), @as(u64, @bitCast(actual.cost)));
                open[n_open] = inserted;
                n_open += 1;
                event += 1;
            }
        }
        if (count == most or n_open == 0) break;
        var best: usize = 0;
        for (open[1..n_open], 1..) |o, i| {
            const b = open[best];
            if (o.cost < b.cost or (o.cost == b.cost and (o.parent < b.parent or (o.parent == b.parent and (o.token < b.token or (o.token == b.token and o.row < b.row)))))) best = i;
        }
        const node = open[best];
        open[best] = open[n_open - 1];
        n_open -= 1;
        pred = node.token;
        parent = @intCast(count);
        row = node.row + 1;
        path = node.cost;
        count += 1;
    }
    try std.testing.expectEqual(capture.len, event);
    try std.testing.expectEqual(capture.expected, event);
}

test "rows apart walk as their words do: a chain, the planner's lanes and a grown tree, greedy and sampled" {
    // two rows of four candidates over a vocab of 8, rank 2, a selector that reorders them
    const rank = 2;
    var words: [2 * lp_words * 4]u8 = @splat(0);
    const w = std.mem.bytesAsSlice(u32, &words);
    var ids_apart: [8]u32 = undefined;
    var logits_apart: [8]f32 = undefined;
    const unary = [2][4]f32{ .{ 3, 2.5, 0, -1 }, .{ 2, 1.5, -5, 1 } };
    for (0..2) |r| for (0..4) |j| {
        ids_apart[r * 4 + j] = @intCast(4 * r + j);
        logits_apart[r * 4 + j] = unary[r][j];
        w[r * lp_words + 2 + j] = ids_apart[r * 4 + j];
        w[r * lp_words + 2 + lp_top + j] = @bitCast(unary[r][j]);
    };
    const hp = [_]u16{ 0x3f80, 0xbfc0, 0x4000, 0x3f00 }; // 1, -1.5, 2, 0.5
    var hp_apart: [4]f32 = undefined;
    for (hp, &hp_apart) |h, *x| x.* = bf32(h);
    var books: [8 * rank]u16 = undefined;
    for (&books, 0..) |*b, i| b.* = @truncate(@as(u32, @bitCast(@as(f32, @floatFromInt(i % 5)) * 0.5 - 1)) >> 16);
    const lanes_shape: shape.Shape = .{ .parents = @constCast(&[_]i32{ -1, -1, 0 }), .depths = @constCast(&[_]u8{ 0, 0, 1 }), .ranks = @constCast(&[_]u8{ 0, 1, 0 }), .expected = 0 };
    for ([_]?Sampling{ null, .{ .seed = 3, .temperature = 0.8 } }) |sampling| {
        const a: Candidates = .{ .words = &words, .projected = std.mem.sliceAsBytes(&hp), .topk = 4, .rank = rank, .predecessor = &books, .successor = &books, .sampling = sampling, .position = 9 };
        var b = a;
        b.words = &.{};
        b.projected = &.{};
        b.apart = .{ .ids = &ids_apart, .logits = &logits_apart, .projected = &hp_apart };
        var x: [3]u32 = undefined;
        var y: [3]u32 = undefined;
        try chain(a, 6, x[0..2]);
        try chain(b, 6, y[0..2]);
        try std.testing.expectEqualSlices(u32, x[0..2], y[0..2]);
        try lanesOf(a, 6, 2, &lanes_shape, &x);
        try lanesOf(b, 6, 2, &lanes_shape, &y);
        try std.testing.expectEqualSlices(u32, &x, &y);
        var tokens: [2][6]u32 = undefined;
        var parents: [2][6]i32 = undefined;
        var own: [2][6]f64 = undefined;
        const n = try grow(64, a, 6, 2, 6, &tokens[0], &parents[0], &own[0]);
        var captured: [branch * (64 + 1)]GrowNode = undefined;
        var capture: GrowTrace = .{ .nodes = &captured };
        try std.testing.expectEqual(n, try growTraced(64, b, 6, 2, 6, &tokens[1], &parents[1], &own[1], &capture));
        try std.testing.expectEqualSlices(u32, tokens[0][0..n], tokens[1][0..n]);
        try std.testing.expectEqualSlices(i32, parents[0][0..n], parents[1][0..n]);
        try std.testing.expectEqualSlices(f64, own[0][0..n], own[1][0..n]);
        try std.testing.expect(!capture.overflow);
        try std.testing.expect(capture.len > n);
        try expectGrowTrace(64, b, 6, 2, 6, &capture);
    }
}

test {
    _ = @import("draft_tree_nonfinite_test.zig");
}
