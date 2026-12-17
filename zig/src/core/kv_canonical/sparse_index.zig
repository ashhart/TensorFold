//! A sparse-attention indexer over canonical stored keys, with a total-order top-k: (score desc, position asc).
const std = @import("std");
const kv = @import("kv_canonical.zig");
const attention = @import("chunk_attention.zig");

const Error = kv.Error;
const tri = attention.tri;

/// Marks the unused tail of a token's picks when fewer than `topk` positions precede it.
pub const none = std.math.maxInt(u32);

pub const Config = struct {
    dtype: kv.StoredDtype,
    heads: usize,
    dim: usize,
    scale: f32,
    topk: usize,
    read: kv.ReadMode = .canonical,
};

/// Per token: `heads` query rows of `dim`, `heads` head weights, and one indexer key row of `dim`.
pub const Inputs = struct {
    tokens: usize,
    q: []const f32,
    w: []const f32,
    k: []const f32,
};

/// Scores (the causal lower triangle) and each token's `topk` picks in rank order, padded with `none`.
pub const Outputs = struct {
    scores: []f32,
    picks: []u32,

    pub fn init(gpa: std.mem.Allocator, c: Config, tokens: usize) Error!Outputs {
        if (c.topk == 0) return error.InvalidTopK;
        _ = try queryDim(c);
        if (tokens > none) return error.InvalidShape;
        const score_len = try kv.sliceLen(f32, try tri(tokens));
        const pick_len = try kv.sliceLen(u32, try kv.sizeMul(tokens, c.topk));
        const scores = try gpa.alloc(f32, score_len);
        errdefer gpa.free(scores);
        return .{ .scores = scores, .picks = try gpa.alloc(u32, pick_len) };
    }

    pub fn deinit(self: *Outputs, gpa: std.mem.Allocator) void {
        gpa.free(self.scores);
        gpa.free(self.picks);
        self.* = undefined;
    }
};

/// Whether position a ranks before position b: a higher score, or an equal score and a lower position.
pub fn ranksBefore(scores: []const f32, a: usize, b: usize) bool {
    return scores[a] > scores[b] or (scores[a] == scores[b] and a < b);
}

/// The top `k` positions of `scores` in rank order; refuses any non-finite score, so the order is total.
pub fn selectTopK(scores: []const f32, k: usize, out: []u32) Error!usize {
    if (k == 0) return error.InvalidTopK;
    if (out.len < k or scores.len > none) return error.InvalidShape;
    for (scores) |s| if (!std.math.isFinite(s)) return error.NonFiniteScore;
    var n: usize = 0;
    for (0..scores.len) |j| {
        if (n == k and !ranksBefore(scores, j, out[n - 1])) continue;
        var i = @min(n, k - 1);
        while (i > 0 and ranksBefore(scores, j, out[i - 1])) : (i -= 1) out[i] = out[i - 1];
        out[i] = @intCast(j);
        n = @min(n + 1, k);
    }
    @memset(out[n..k], none);
    return n;
}

/// Score positions cache.rows() up to `end` in chunks and pick each token's top-k over every earlier position.
pub fn run(
    gpa: std.mem.Allocator,
    c: Config,
    cache: *kv.RowStore,
    in: Inputs,
    end: usize,
    chunk: usize,
    o: Outputs,
) Error!void {
    const begin = cache.rows;
    try validate(c, cache, in, .{ begin, end }, chunk, o);
    const key = try gpa.alloc(f32, c.dim);
    defer gpa.free(key);
    errdefer cache.truncate(begin);
    var c0 = begin;
    while (c0 < end) {
        const c1 = c0 + @min(chunk, end - c0);
        for (c0..c1) |t| cache.appendChecked(in.k[t * c.dim ..][0..c.dim]);
        for (c0..c1) |t| {
            const row = o.scores[try tri(t)..][0 .. t + 1];
            for (row, 0..) |*s, j| {
                readKey(c, cache, in, c0, j, key);
                s.* = try score(c, in, t, key);
            }
            _ = try selectTopK(row, c.topk, o.picks[t * c.topk ..][0..c.topk]);
        }
        c0 = c1;
    }
}

/// Run a whole sequence in one indexer cache, as a fresh prefill does.
pub fn prefill(gpa: std.mem.Allocator, c: Config, in: Inputs, chunk: usize, o: Outputs) Error!void {
    try validateShape(c, in, .{ 0, in.tokens }, chunk, o);
    var cache = try kv.RowStore.init(gpa, c.dtype, c.dim, in.tokens);
    defer cache.deinit(gpa);
    try run(gpa, c, &cache, in, in.tokens, chunk, o);
}

/// Prefill [0, split), keep the stored indexer keys as a prefix, then resume a new cache for [split, tokens).
pub fn prefillResumed(
    gpa: std.mem.Allocator,
    c: Config,
    in: Inputs,
    split: usize,
    chunks: [2]usize,
    o: Outputs,
) Error!void {
    if (split > in.tokens) return error.InvalidShape;
    try validateShape(c, in, .{ 0, split }, chunks[0], o);
    try validateShape(c, in, .{ split, in.tokens }, chunks[1], o);
    const prefix = blk: {
        var first = try kv.RowStore.init(gpa, c.dtype, c.dim, in.tokens);
        defer first.deinit(gpa);
        try run(gpa, c, &first, in, split, chunks[0], o);
        break :blk try gpa.dupe(u16, first.prefix(split));
    };
    defer gpa.free(prefix);
    var resumed = try kv.RowStore.init(gpa, c.dtype, c.dim, in.tokens);
    defer resumed.deinit(gpa);
    try resumed.appendStored(prefix, error.NonFiniteKey);
    try run(gpa, c, &resumed, in, in.tokens, chunks[1], o);
}

fn queryDim(c: Config) Error!usize {
    if (c.heads == 0 or c.dim == 0) return error.InvalidShape;
    return kv.sizeMul(c.heads, c.dim);
}

fn validateShape(c: Config, in: Inputs, span: [2]usize, chunk: usize, o: Outputs) Error!void {
    const begin, const end = span;
    if (chunk == 0) return error.InvalidChunkSize;
    if (c.topk == 0) return error.InvalidTopK;
    if (end < begin or end > in.tokens or end > none) return error.InvalidShape;
    const qd = try queryDim(c);
    const q_len = try kv.sliceLen(f32, try kv.sizeMul(in.tokens, qd));
    const w_len = try kv.sliceLen(f32, try kv.sizeMul(in.tokens, c.heads));
    const k_len = try kv.sliceLen(f32, try kv.sizeMul(in.tokens, c.dim));
    const score_len = try kv.sliceLen(f32, try tri(end));
    const pick_len = try kv.sliceLen(u32, try kv.sizeMul(end, c.topk));
    _ = try kv.sliceLen(f32, c.dim);
    if (in.q.len != q_len or in.w.len != w_len or in.k.len != k_len) return error.InvalidShape;
    if (o.scores.len < score_len or o.picks.len < pick_len) return error.InvalidShape;
}

fn validate(c: Config, cache: *const kv.RowStore, in: Inputs, span: [2]usize, chunk: usize, o: Outputs) Error!void {
    const begin, const end = span;
    try validateShape(c, in, span, chunk, o);
    if (end > cache.capacity) return error.InvalidShape;
    if (cache.dtype != c.dtype or cache.width != c.dim) return error.InvalidShape;
    if (!std.math.isFinite(c.scale)) return error.NonFiniteScale;
    const qd = try queryDim(c);
    for (begin..end) |t| {
        try kv.checkFinite(in.q[t * qd ..][0..qd], error.NonFiniteQuery);
        try kv.checkFinite(in.w[t * c.heads ..][0..c.heads], error.NonFiniteQuery);
        try kv.checkRow(c.dtype, in.k[t * c.dim ..][0..c.dim], error.NonFiniteKey);
    }
}

/// Position j's key: from the cache, or (negative control only) the raw fp32 row when j is in this chunk.
fn readKey(c: Config, cache: *const kv.RowStore, in: Inputs, c0: usize, j: usize, key: []f32) void {
    if (c.read == .raw_same_chunk and j >= c0) return @memcpy(key, in.k[j * c.dim ..][0..c.dim]);
    cache.read(j, key);
}

/// sum over heads, in head order, of weight times relu(q_h . key), then times the scale.
fn score(c: Config, in: Inputs, t: usize, key: []const f32) Error!f32 {
    var s: f32 = 0;
    for (0..c.heads) |h| {
        const d = attention.dot(in.q[(t * c.heads + h) * c.dim ..][0..c.dim], key);
        if (!std.math.isFinite(d)) return error.NonFiniteScore;
        const r: f32 = if (d > 0) d else 0;
        s += in.w[t * c.heads + h] * r;
        if (!std.math.isFinite(s)) return error.NonFiniteScore;
    }
    const scaled = s * c.scale;
    if (!std.math.isFinite(scaled)) return error.NonFiniteScore;
    return scaled;
}

test "selectTopK ranks by score, then by the lower position, and pads short rows" {
    const s = [_]f32{ 1, 3, 3, -0.0, 0.0, 2 };
    var out: [8]u32 = undefined;
    try std.testing.expectEqual(@as(usize, 6), try selectTopK(&s, 8, &out));
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 5, 0, 3, 4, none, none }, &out);
    try std.testing.expectEqual(@as(usize, 2), try selectTopK(&s, 2, out[0..2]));
    try std.testing.expectEqualSlices(u32, &.{ 1, 2 }, out[0..2]);
}
