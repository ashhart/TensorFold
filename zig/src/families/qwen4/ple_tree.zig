//! Tree-window PLE rows: each node hashes along its own ancestor path; chain windows never come here.
const std = @import("std");
const ngram = @import("hybrid_ngram");
const tree_meta = @import("tree_meta.zig");

/// The n-gram tail before node `r`: `history`'s last tokens, then `r`'s ancestors oldest first.
pub fn nodeTail(tail: []u32, eos: u32, history: []const u32, tokens: []const u32, parents: []const i32, r: usize) !void {
    if (parents.len != tokens.len or r >= tokens.len or tail.len > 16) return error.Qwen4TreeShape;
    @memset(tail, eos);
    const kept = @min(tail.len, history.len);
    @memcpy(tail[tail.len - kept ..], history[history.len - kept ..]);
    var anc: [16]u32 = undefined;
    var n: usize = 0;
    var at = r;
    while (n < tail.len) {
        const p = parents[at];
        if (p < 0) break;
        const pu = std.math.cast(usize, p) orelse return error.Qwen4TreeShape;
        if (pu >= at) return error.Qwen4TreeShape;
        anc[n] = tokens[pu];
        n += 1;
        at = pu;
    }
    if (n == 0) return;
    std.mem.copyForwards(u32, tail[0 .. tail.len - n], tail[n..]);
    for (0..n) |k| tail[tail.len - n + k] = anc[n - 1 - k];
}

/// Every node's row ids, `heads` per node, hashed along its own path.
pub fn rowIds(a: std.mem.Allocator, policy: ngram.View, eos: u32, history: []const u32, tokens: []const u32, parents: []const i32, out: []usize) !void {
    const heads = (policy.ngram - 1) * policy.heads_per_ngram;
    if (out.len != try std.math.mul(usize, tokens.len, heads)) return error.Qwen4TreeShape;
    const tail = try a.alloc(u32, policy.ngram - 1);
    defer a.free(tail);
    for (tokens, 0..) |token, r| {
        try nodeTail(tail, eos, history, tokens, parents, r);
        try policy.step(tail, token, out[r * heads ..][0..heads]);
    }
}

/// One tree window's rows into `embedding` at row `offset`, written once; no read-ahead on tree windows.
pub fn lexicalRows(o: anytype, w: anytype, history: []const u32, tokens: []const u32, parents: []const i32, embedding: anytype, offset: usize) !void {
    const c = o.model.c;
    const heads = (c.ngram - 1) * c.ngram_heads;
    const width = c.ple_dim / heads;
    const ids = try o.host.alloc(usize, try std.math.mul(usize, tokens.len, heads));
    defer o.host.free(ids);
    try rowIds(o.host, w.policy, @intCast(c.ple_eos), history, tokens, parents, ids);
    const count = try std.math.mul(usize, tokens.len, c.ple_dim);
    const at = embedding.offset + offset * c.ple_dim * 2;
    if (comptime @hasDecl(@TypeOf(o.scratch.backend.*), "beginStage")) {
        const stage = try o.scratch.backend.beginStage(count * 2);
        errdefer o.scratch.backend.release(stage);
        const dst: [*]u16 = @ptrCast(@alignCast(stage.contents()));
        try o.model.weights.lookupPleBatch(w.table, ids, tokens.len, heads, width, dst[0..count], o.problem);
        try o.scratch.backend.commitStage(embedding.buffer, at, stage, count * 2);
        return;
    }
    const segment = try o.host.alloc(u16, count);
    defer o.host.free(segment);
    for (0..tokens.len) |r| for (0..heads) |j| {
        try o.model.weights.lookup(w.table, ids[r * heads + j], segment[r * c.ple_dim + j * width ..][0..width], o.problem);
    };
    try o.scratch.backend.write(embedding.buffer, at, std.mem.sliceAsBytes(segment));
}

/// The window's parents when it branches; null keeps the plain chain path byte for byte.
pub fn branching(seg: anytype) ?[]const i32 {
    if (comptime !@hasField(@TypeOf(seg), "parents")) return null;
    const ps = seg.parents orelse return null;
    return if (tree_meta.TreeInfo.isChain(ps)) null else ps;
}

test "ple_tree: a chain path's node tails equal the plain stepped tail" {
    const t = std.testing;
    const history = [_]u32{ 7, 8, 9 };
    const tokens = [_]u32{ 11, 12, 13, 14, 15 };
    const chain = [_]i32{ -1, 0, 1, 2, 3 };
    for ([_]usize{ 1, 2, 3, 6 }) |nm1| {
        var plain: [6]u32 = undefined;
        @memset(plain[0..nm1], 1);
        const kept = @min(nm1, history.len);
        @memcpy(plain[nm1 - kept .. nm1], history[history.len - kept ..]);
        for (tokens, 0..) |token, r| {
            var tree: [6]u32 = undefined;
            try nodeTail(tree[0..nm1], 1, &history, &tokens, &chain, r);
            try t.expectEqualSlices(u32, plain[0..nm1], tree[0..nm1]);
            std.mem.copyForwards(u32, plain[0 .. nm1 - 1], plain[1..nm1]);
            plain[nm1 - 1] = token;
        }
    }
}

test "ple_tree: a branch sees only its own ancestors, and bad parents are refused" {
    const t = std.testing;
    const history = [_]u32{ 7, 8 };
    const tokens = [_]u32{ 10, 20, 30, 40, 50 };
    const parents = [_]i32{ -1, 0, 0, 1, 2 };
    var tail: [3]u32 = undefined;
    try nodeTail(&tail, 1, &history, &tokens, &parents, 4);
    try t.expectEqualSlices(u32, &.{ 8, 10, 30 }, &tail);
    try nodeTail(&tail, 1, &history, &tokens, &parents, 3);
    try t.expectEqualSlices(u32, &.{ 8, 10, 20 }, &tail);
    try nodeTail(&tail, 1, &history, &tokens, &parents, 2);
    try t.expectEqualSlices(u32, &.{ 7, 8, 10 }, &tail);
    try t.expectError(error.Qwen4TreeShape, nodeTail(&tail, 1, &history, &tokens, &.{ -1, 0, 3, 1, 2 }, 2));
    try t.expectError(error.Qwen4TreeShape, nodeTail(&tail, 1, &history, &tokens, parents[0..4], 1));
}
