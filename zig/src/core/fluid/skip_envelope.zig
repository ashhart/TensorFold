//! The exact skip a selecting mixer runs under: a sealed block goes unread only when none of its rows can place.
const std = @import("std");
const Allocator = std.mem.Allocator;
const csa2 = @import("../csa2_prune/csa2_prune.zig");
const index_rows = @import("../index_rows.zig");
const mixers = @import("token_mixers.zig");
const state = @import("mixer_state.zig");

/// One query's index heads [heads][dim], a weight a head (null: none is applied), and the scale over their sum.
pub const Query = struct {
    q: []const f32,
    heads: usize,
    weights: ?[]const f32 = null,
    scale: f32 = 1,

    fn head(x: Query, h: usize) []const f32 {
        const dim = x.q.len / x.heads;
        return x.q[h * dim ..][0..dim];
    }

    fn weight(x: Query, h: usize) ?f32 {
        return if (x.weights) |w| w[h] else null;
    }
};

/// A head joins a score as the index-score kernels fold it: relu (a NaN stays), then its weight, then the sum.
fn join(sum: ?f32, weight: ?f32, dot: f32) f32 {
    @setFloatMode(.strict);
    const cut: f32 = if (dot < 0) 0 else dot;
    const term: f32 = if (weight) |w| w * cut else cut;
    return if (sum) |s| s + term else term;
}

/// A row's score, bit for bit the kernels': an FP32 fma chain a head, heads joined in order, then the scale.
pub fn score(x: Query, key: []const f32) f32 {
    @setFloatMode(.strict);
    var sum: ?f32 = null;
    for (0..x.heads) |h| {
        var dot: f32 = 0;
        for (x.head(h), key) |q, k| dot = @mulAdd(f32, q, k, dot);
        sum = join(sum, x.weight(h), dot);
    }
    return sum.? * x.scale;
}

/// No row of `block` scores above this: rounding keeps order, so `score`'s fold over each head's bound is a bound.
pub fn upper(x: Query, block: csa2.SubPageSummary) f32 {
    @setFloatMode(.strict);
    const unknown = std.math.inf(f32);
    if (!(x.scale > 0)) return unknown; // a negative scale turns the order round, and a NaN has none
    var sum: ?f32 = null;
    for (0..x.heads) |h| {
        const top = csa2.upperScoreBound(x.head(h), block);
        if (!std.math.isFinite(top)) return unknown; // some row's head may be NaN or infinite
        const w = x.weight(h);
        sum = join(sum, w, if ((w orelse 1) < 0) 0 else top); // under a negative weight a head cut to 0 is best
    }
    return sum.? * x.scale;
}

/// Whether every row of `block` misses a top k whose last score is `kth`. Strict, so a block that may tie is read.
pub fn canSkip(x: Query, block: csa2.SubPageSummary, kth: f32) bool {
    return upper(x, block) < kth;
}

/// The devices' pick order: a NaN above +inf, both zeros alike, and the lower row on a tie.
fn before(_: void, a: csa2.Candidate, b: csa2.Candidate) bool {
    const x = index_rows.key(a.score, .exact);
    const y = index_rows.key(b.score, .exact);
    return if (x != y) x > y else a.index < b.index;
}

/// One layer's stored index keys: a strip of its stream's pages.
pub const Keys = struct {
    map: *const state.StateMap,
    mem: state.Pages,
    stream: *const state.Stream,
    strip: usize,

    /// Token `at`'s key, widened: an FP32 holds every bf16 value exactly.
    pub fn read(k: Keys, at: usize, out: []f32) void {
        const stored = k.map.rowAt(k.mem, k.stream, k.strip, @intCast(at));
        std.debug.assert(stored.len == 2 * out.len);
        for (out, 0..) |*v, i| v.* = @bitCast(@as(u32, std.mem.readInt(u16, stored[2 * i ..][0..2], .little)) << 16);
    }
};

/// The rows a query reads, ascending, and the sealed blocks it left unread to find them.
pub const Picks = struct { rows: []u32, skipped: usize };

/// One layer's skip summaries. Block k's is made once committed rows fill it, and no rollback reaches those rows.
pub const Summaries = struct {
    index: mixers.Dsa.Index,
    sealed: std.ArrayList(csa2.SubPageSummary) = .empty,

    pub fn deinit(z: *Summaries, a: Allocator) void {
        for (z.sealed.items) |*s| s.deinit(a);
        z.sealed.deinit(a);
        z.* = undefined;
    }

    /// Host bytes at `tokens`. The keys give them again, so no kept image holds them: a thaw or a fork seals anew.
    pub fn size(z: *const Summaries, tokens: u64) u64 {
        return tokens / z.index.block * z.index.dim * 2 * @sizeOf(f64);
    }

    /// Summarise each block the committed rows fill that has no summary yet.
    pub fn seal(z: *Summaries, a: Allocator, keys: Keys) !void {
        const block: usize = z.index.block;
        const dim: usize = z.index.dim;
        const full = keys.stream.length / block;
        if (full <= z.sealed.items.len) return;
        const rows = try a.alloc(f32, block * dim);
        defer a.free(rows);
        try z.sealed.ensureTotalCapacity(a, full);
        for (z.sealed.items.len..full) |b| {
            for (0..block) |r| keys.read(b * block + r, rows[r * dim ..][0..dim]);
            z.sealed.appendAssumeCapacity(try csa2.SubPageSummary.init(a, rows, dim, true));
        }
    }

    /// The best `k` committed rows for `x`: exactly the set that scoring every row would pick.
    pub fn select(z: *const Summaries, a: Allocator, keys: Keys, x: Query, k: usize) !Picks {
        const block: usize = z.index.block;
        const dim: usize = z.index.dim;
        if (k == 0 or x.heads == 0 or x.q.len != x.heads * dim) return error.BadQuery;
        if (x.weights) |w| if (w.len != x.heads) return error.BadQuery;
        const row = try a.alloc(f32, dim);
        defer a.free(row);
        var top: std.ArrayList(csa2.Candidate) = .empty; // best first once `k` rows are in
        defer top.deinit(a);
        var skipped: usize = 0;
        const n: usize = keys.stream.length;
        var first: usize = 0;
        while (first < n) : (first += block) {
            const b = first / block;
            if (b < z.sealed.items.len and top.items.len == k and canSkip(x, z.sealed.items[b], top.items[k - 1].score)) {
                skipped += 1;
                continue;
            }
            for (first..@min(n, first + block)) |r| {
                keys.read(r, row);
                try top.append(a, .{ .index = r, .score = score(x, row) });
            }
            std.mem.sort(csa2.Candidate, top.items, {}, before);
            top.shrinkRetainingCapacity(@min(k, top.items.len));
        }
        const rows = try a.alloc(u32, top.items.len);
        for (rows, top.items) |*r, c| r.* = @intCast(c.index);
        std.mem.sort(u32, rows, {}, std.sort.asc(u32));
        return .{ .rows = rows, .skipped = skipped };
    }
};
