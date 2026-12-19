//! Two-stage mathematically bit-exact Cauchy-Schwarz pruned argmax and top-k LM-head evaluation.
const std = @import("std");
const bound = @import("bound.zig");

pub const RowBounds = bound.RowBounds;

/// One vocabulary token paired with its exact Stage-2 binary32 logit.
pub const ScoredToken = struct {
    id: u32,
    score: f32,
};

/// Handling policy when the input hidden vector contains NaN or +/-Inf.
pub const NonFinitePolicy = enum {
    fail_closed,
    fallback_full_scan,
};

/// Tuning knobs for exact two-stage greedy argmax.
pub const ArgmaxOptions = struct {
    /// Number of highest Stage-1 proxy candidates evaluated first to raise the lower bound tau.
    seed_k: usize = 8,
    /// Optional caller-provided candidate token IDs evaluated before the main Stage-2 sweep.
    shortlist: []const u32 = &.{},
    /// Action taken when the input hidden state contains NaN or Inf.
    non_finite: NonFinitePolicy = .fail_closed,
};

/// Tuning knobs for exact two-stage top-k selection.
pub const TopKOptions = struct {
    /// Extra Stage-1 candidates seeded alongside the top k proxies to tighten the k-th threshold.
    seed_extra: usize = 8,
    /// Optional caller-provided candidate token IDs evaluated before the main Stage-2 sweep.
    shortlist: []const u32 = &.{},
    /// Action taken when the input hidden state contains NaN or Inf.
    non_finite: NonFinitePolicy = .fail_closed,
};

/// Exact Stage-1 / Stage-2 pruning telemetry for one decode step.
pub const StageStats = struct {
    vocab: usize,
    stage2_evaluated: usize,
    pruned_rows: usize,
    /// Fraction of vocabulary rows provably pruned, scaled to integer basis points (0..10000).
    prune_ratio_bps: u32,
    fallback_full_scan: bool,

    pub fn fromCounts(vocab: usize, evaluated: usize, fallback: bool) StageStats {
        const pruned = vocab - evaluated;
        const bps: u32 = if (vocab == 0) 0 else @intCast((@as(u64, pruned) * 10_000) / @as(u64, vocab));
        return .{
            .vocab = vocab,
            .stage2_evaluated = evaluated,
            .pruned_rows = pruned,
            .prune_ratio_bps = bps,
            .fallback_full_scan = fallback,
        };
    }
};

pub const ArgmaxResult = struct {
    best: ScoredToken,
    stats: StageStats,
};

pub const TopKResult = struct {
    count: usize,
    stats: StageStats,
};

pub const PruneError = error{
    EmptyVocab,
    DimensionMismatch,
    ShapeMismatch,
    NonFiniteInput,
    InvalidK,
    VocabTooLarge,
    OutOfMemory,
};

const SeedEntry = struct {
    id: u32,
    approx: f64,
};

/// Reusable Stage-1 / Stage-2 working buffers with transactional OOM-safe growth.
pub const Scratch = struct {
    ubs: []f64 = &.{},
    eval_bits: []u64 = &.{},
    seeds: []SeedEntry = &.{},
    heap: []ScoredToken = &.{},

    pub fn deinit(s: *Scratch, allocator: std.mem.Allocator) void {
        if (s.ubs.len > 0) {
            allocator.free(s.ubs);
            s.ubs = &.{};
        }
        if (s.eval_bits.len > 0) {
            allocator.free(s.eval_bits);
            s.eval_bits = &.{};
        }
        if (s.seeds.len > 0) {
            allocator.free(s.seeds);
            s.seeds = &.{};
        }
        if (s.heap.len > 0) {
            allocator.free(s.heap);
            s.heap = &.{};
        }
    }

    pub fn ensure(
        s: *Scratch,
        allocator: std.mem.Allocator,
        vocab: usize,
        seed_cap: usize,
        heap_cap: usize,
    ) error{OutOfMemory}!void {
        const words = (vocab + 63) / 64;
        if (s.ubs.len < vocab) {
            const next = try allocator.alloc(f64, vocab);
            if (s.ubs.len > 0) allocator.free(s.ubs);
            s.ubs = next;
        }
        if (s.eval_bits.len < words) {
            const next = try allocator.alloc(u64, words);
            if (s.eval_bits.len > 0) allocator.free(s.eval_bits);
            s.eval_bits = next;
        }
        if (s.seeds.len < seed_cap) {
            const next = try allocator.alloc(SeedEntry, seed_cap);
            if (s.seeds.len > 0) allocator.free(s.seeds);
            s.seeds = next;
        }
        if (s.heap.len < heap_cap) {
            const next = try allocator.alloc(ScoredToken, heap_cap);
            if (s.heap.len > 0) allocator.free(s.heap);
            s.heap = next;
        }
    }
};

/// Strict total order matching deterministic full scan: higher score wins, lowest token ID breaks ties.
pub inline fn isBetter(a: ScoredToken, b: ScoredToken) bool {
    const a_nan = std.math.isNan(a.score);
    const b_nan = std.math.isNan(b.score);
    if (a_nan or b_nan) {
        if (a_nan and b_nan) return a.id < b.id;
        return !a_nan;
    }
    return a.score > b.score or (a.score == b.score and a.id < b.id);
}

inline fn seedBetter(a: SeedEntry, b: SeedEntry) bool {
    const a_nan = std.math.isNan(a.approx);
    const b_nan = std.math.isNan(b.approx);
    if (a_nan or b_nan) {
        if (a_nan and b_nan) return a.id < b.id;
        return !a_nan;
    }
    return a.approx > b.approx or (a.approx == b.approx and a.id < b.id);
}

fn seedHeapPush(heap: []SeedEntry, len: *usize, cap: usize, entry: SeedEntry) void {
    if (cap == 0) return;
    if (len.* < cap) {
        var i = len.*;
        heap[i] = entry;
        len.* += 1;
        while (i > 0) {
            const p = (i - 1) / 2;
            if (!seedBetter(heap[p], heap[i])) break;
            std.mem.swap(SeedEntry, &heap[p], &heap[i]);
            i = p;
        }
        return;
    }
    if (!seedBetter(entry, heap[0])) return;
    heap[0] = entry;
    var i: usize = 0;
    while (true) {
        const l = 2 * i + 1;
        if (l >= cap) break;
        const r = l + 1;
        const worst = if (r < cap and seedBetter(heap[l], heap[r])) r else l;
        if (!seedBetter(heap[i], heap[worst])) break;
        std.mem.swap(SeedEntry, &heap[i], &heap[worst]);
        i = worst;
    }
}

fn tokenHeapSiftDown(heap: []ScoredToken, len: usize, start: usize) void {
    var i = start;
    while (true) {
        const l = 2 * i + 1;
        if (l >= len) break;
        const r = l + 1;
        const worst = if (r < len and isBetter(heap[l], heap[r])) r else l;
        if (!isBetter(heap[i], heap[worst])) break;
        std.mem.swap(ScoredToken, &heap[i], &heap[worst]);
        i = worst;
    }
}

fn tokenHeapPush(heap: []ScoredToken, len: *usize, k: usize, cand: ScoredToken) void {
    if (len.* < k) {
        var i = len.*;
        heap[i] = cand;
        len.* += 1;
        while (i > 0) {
            const p = (i - 1) / 2;
            if (!isBetter(heap[p], heap[i])) break;
            std.mem.swap(ScoredToken, &heap[p], &heap[i]);
            i = p;
        }
        return;
    }
    if (!isBetter(cand, heap[0])) return;
    heap[0] = cand;
    tokenHeapSiftDown(heap, k, 0);
}

inline fn testAndSetBit(bits: []u64, idx: usize) bool {
    const word = idx >> 6;
    const mask = @as(u64, 1) << @intCast(idx & 63);
    const was = (bits[word] & mask) != 0;
    bits[word] |= mask;
    return was;
}

inline fn isBitSet(bits: []const u64, idx: usize) bool {
    const word = idx >> 6;
    const mask = @as(u64, 1) << @intCast(idx & 63);
    return (bits[word] & mask) != 0;
}

const MatrixCtx = struct {
    weights: []const f32,
    dim: usize,
};

fn matrixExactDot(ctx: MatrixCtx, row: usize, x: []const f32) f32 {
    return bound.exactDotF32(ctx.weights[row * ctx.dim ..][0..ctx.dim], x);
}

fn fullScanArgmax(
    vocab: usize,
    x: []const f32,
    ctx: anytype,
    comptime exactFn: fn (@TypeOf(ctx), usize, []const f32) f32,
) ArgmaxResult {
    var best: ScoredToken = .{ .id = 0, .score = exactFn(ctx, 0, x) };
    for (1..vocab) |v| {
        const cand: ScoredToken = .{ .id = @intCast(v), .score = exactFn(ctx, v, x) };
        if (isBetter(cand, best)) best = cand;
    }
    return .{
        .best = best,
        .stats = StageStats.fromCounts(vocab, vocab, true),
    };
}

fn fullScanTopK(
    heap: []ScoredToken,
    vocab: usize,
    k: usize,
    x: []const f32,
    out: []ScoredToken,
    ctx: anytype,
    comptime exactFn: fn (@TypeOf(ctx), usize, []const f32) f32,
) TopKResult {
    var heap_len: usize = 0;
    for (0..vocab) |v| {
        const cand: ScoredToken = .{ .id = @intCast(v), .score = exactFn(ctx, v, x) };
        tokenHeapPush(heap, &heap_len, k, cand);
    }
    std.mem.sort(ScoredToken, heap[0..k], {}, struct {
        fn lessThan(_: void, a: ScoredToken, b: ScoredToken) bool {
            return isBetter(a, b);
        }
    }.lessThan);
    @memcpy(out[0..k], heap[0..k]);
    return .{
        .count = k,
        .stats = StageStats.fromCounts(vocab, vocab, true),
    };
}

fn runStage1(
    bounds: *const RowBounds,
    x: []const f32,
    x_norm_up: f64,
    ubs: []f64,
    seeds: []SeedEntry,
    seed_cap: usize,
) usize {
    const slack = bound.subnormalSlack(bounds.dim);
    const one_plus_g32 = bound.addUpF64(1.0, bound.gamma32(bounds.dim));
    var seed_len: usize = 0;
    for (0..bounds.vocab) |v| {
        const s_approx = bound.dotApproxF64(bounds.qRow(v), bounds.scales[v], x);
        ubs[v] = bound.upperBoundF64(
            s_approx,
            bounds.total_radius[v],
            bounds.weight_norm[v],
            x_norm_up,
            one_plus_g32,
            slack,
        );
        seedHeapPush(seeds, &seed_len, seed_cap, .{ .id = @intCast(v), .approx = s_approx });
    }
    std.mem.sort(SeedEntry, seeds[0..seed_len], {}, struct {
        fn lessThan(_: void, a: SeedEntry, b: SeedEntry) bool {
            return seedBetter(a, b);
        }
    }.lessThan);
    return seed_len;
}

/// Bit-exact two-stage greedy argmax with a caller-provided Stage-2 exact row evaluator.
pub fn exactArgmaxCustom(
    scratch: *Scratch,
    allocator: std.mem.Allocator,
    bounds: *const RowBounds,
    x: []const f32,
    ctx: anytype,
    comptime exactFn: fn (@TypeOf(ctx), usize, []const f32) f32,
    opts: ArgmaxOptions,
) PruneError!ArgmaxResult {
    if (x.len != bounds.dim) return error.DimensionMismatch;
    if (bounds.vocab == 0) return error.EmptyVocab;
    if (bounds.vocab > std.math.maxInt(u32)) return error.VocabTooLarge;

    const x_norm_up = bound.l2NormUpF64(x);
    if (!std.math.isFinite(x_norm_up)) {
        for (x) |xv| {
            if (!std.math.isFinite(xv)) {
                return switch (opts.non_finite) {
                    .fail_closed => error.NonFiniteInput,
                    .fallback_full_scan => fullScanArgmax(bounds.vocab, x, ctx, exactFn),
                };
            }
        }
        return fullScanArgmax(bounds.vocab, x, ctx, exactFn);
    }

    const seed_cap = @min(@max(opts.seed_k, 1), bounds.vocab);
    try scratch.ensure(allocator, bounds.vocab, seed_cap, 0);
    const words = (bounds.vocab + 63) / 64;
    @memset(scratch.eval_bits[0..words], 0);

    const seed_len = runStage1(bounds, x, x_norm_up, scratch.ubs, scratch.seeds, seed_cap);

    var has_best = false;
    var best: ScoredToken = undefined;
    var evaluated: usize = 0;

    for (scratch.seeds[0..seed_len]) |seed| {
        const v: usize = seed.id;
        if (testAndSetBit(scratch.eval_bits, v)) continue;
        const score = exactFn(ctx, v, x);
        evaluated += 1;
        if (!std.math.isFinite(score)) return fullScanArgmax(bounds.vocab, x, ctx, exactFn);
        const cand: ScoredToken = .{ .id = seed.id, .score = score };
        if (!has_best or isBetter(cand, best)) {
            best = cand;
            has_best = true;
        }
    }

    for (opts.shortlist) |tok| {
        const v: usize = tok;
        if (v >= bounds.vocab) continue;
        if (testAndSetBit(scratch.eval_bits, v)) continue;
        const score = exactFn(ctx, v, x);
        evaluated += 1;
        if (!std.math.isFinite(score)) return fullScanArgmax(bounds.vocab, x, ctx, exactFn);
        const cand: ScoredToken = .{ .id = tok, .score = score };
        if (!has_best or isBetter(cand, best)) {
            best = cand;
            has_best = true;
        }
    }

    var tau: f64 = @as(f64, best.score);
    for (0..bounds.vocab) |v| {
        if (isBitSet(scratch.eval_bits, v)) continue;
        if (scratch.ubs[v] < tau) continue;
        const score = exactFn(ctx, v, x);
        evaluated += 1;
        if (!std.math.isFinite(score)) return fullScanArgmax(bounds.vocab, x, ctx, exactFn);
        const cand: ScoredToken = .{ .id = @intCast(v), .score = score };
        if (isBetter(cand, best)) {
            best = cand;
            tau = @as(f64, best.score);
        }
    }

    return .{
        .best = best,
        .stats = StageStats.fromCounts(bounds.vocab, evaluated, false),
    };
}

/// Bit-exact two-stage greedy argmax using a reusable Scratch workspace.
pub fn exactArgmaxWithScratch(
    scratch: *Scratch,
    allocator: std.mem.Allocator,
    bounds: *const RowBounds,
    exact_weights: []const f32,
    x: []const f32,
    opts: ArgmaxOptions,
) PruneError!ArgmaxResult {
    const expected = std.math.mul(usize, bounds.vocab, bounds.dim) catch return error.ShapeMismatch;
    if (exact_weights.len != expected) return error.ShapeMismatch;
    const ctx: MatrixCtx = .{ .weights = exact_weights, .dim = bounds.dim };
    return exactArgmaxCustom(scratch, allocator, bounds, x, ctx, matrixExactDot, opts);
}

/// Convenience one-shot bit-exact two-stage greedy argmax with automatic scratch cleanup.
pub fn exactArgmax(
    allocator: std.mem.Allocator,
    bounds: *const RowBounds,
    exact_weights: []const f32,
    x: []const f32,
    opts: ArgmaxOptions,
) PruneError!ArgmaxResult {
    var scratch: Scratch = .{};
    defer scratch.deinit(allocator);
    return exactArgmaxWithScratch(&scratch, allocator, bounds, exact_weights, x, opts);
}

/// Bit-exact two-stage top-k selection with a caller-provided Stage-2 exact row evaluator.
pub fn exactTopKCustom(
    scratch: *Scratch,
    allocator: std.mem.Allocator,
    bounds: *const RowBounds,
    x: []const f32,
    out: []ScoredToken,
    ctx: anytype,
    comptime exactFn: fn (@TypeOf(ctx), usize, []const f32) f32,
    opts: TopKOptions,
) PruneError!TopKResult {
    if (x.len != bounds.dim) return error.DimensionMismatch;
    if (bounds.vocab == 0) return error.EmptyVocab;
    if (bounds.vocab > std.math.maxInt(u32)) return error.VocabTooLarge;
    const k = out.len;
    if (k == 0 or k > bounds.vocab) return error.InvalidK;

    const x_norm_up = bound.l2NormUpF64(x);
    if (!std.math.isFinite(x_norm_up)) {
        for (x) |xv| {
            if (!std.math.isFinite(xv)) {
                return switch (opts.non_finite) {
                    .fail_closed => error.NonFiniteInput,
                    .fallback_full_scan => blk: {
                        try scratch.ensure(allocator, 0, 0, k);
                        break :blk fullScanTopK(scratch.heap, bounds.vocab, k, x, out, ctx, exactFn);
                    },
                };
            }
        }
        try scratch.ensure(allocator, 0, 0, k);
        return fullScanTopK(scratch.heap, bounds.vocab, k, x, out, ctx, exactFn);
    }

    const seed_cap = @min(k +| opts.seed_extra, bounds.vocab);
    try scratch.ensure(allocator, bounds.vocab, seed_cap, k);
    const words = (bounds.vocab + 63) / 64;
    @memset(scratch.eval_bits[0..words], 0);

    const seed_len = runStage1(bounds, x, x_norm_up, scratch.ubs, scratch.seeds, seed_cap);

    var heap_len: usize = 0;
    var evaluated: usize = 0;

    for (scratch.seeds[0..seed_len]) |seed| {
        const v: usize = seed.id;
        if (testAndSetBit(scratch.eval_bits, v)) continue;
        const score = exactFn(ctx, v, x);
        evaluated += 1;
        if (!std.math.isFinite(score)) return fullScanTopK(scratch.heap, bounds.vocab, k, x, out, ctx, exactFn);
        tokenHeapPush(scratch.heap, &heap_len, k, .{ .id = seed.id, .score = score });
    }

    for (opts.shortlist) |tok| {
        const v: usize = tok;
        if (v >= bounds.vocab) continue;
        if (testAndSetBit(scratch.eval_bits, v)) continue;
        const score = exactFn(ctx, v, x);
        evaluated += 1;
        if (!std.math.isFinite(score)) return fullScanTopK(scratch.heap, bounds.vocab, k, x, out, ctx, exactFn);
        tokenHeapPush(scratch.heap, &heap_len, k, .{ .id = tok, .score = score });
    }

    var tau: f64 = if (heap_len == k) @as(f64, scratch.heap[0].score) else -std.math.inf(f64);
    for (0..bounds.vocab) |v| {
        if (isBitSet(scratch.eval_bits, v)) continue;
        if (heap_len == k and scratch.ubs[v] < tau) continue;
        const score = exactFn(ctx, v, x);
        evaluated += 1;
        if (!std.math.isFinite(score)) return fullScanTopK(scratch.heap, bounds.vocab, k, x, out, ctx, exactFn);
        tokenHeapPush(scratch.heap, &heap_len, k, .{ .id = @intCast(v), .score = score });
        if (heap_len == k) tau = @as(f64, scratch.heap[0].score);
    }

    std.mem.sort(ScoredToken, scratch.heap[0..k], {}, struct {
        fn lessThan(_: void, a: ScoredToken, b: ScoredToken) bool {
            return isBetter(a, b);
        }
    }.lessThan);
    @memcpy(out[0..k], scratch.heap[0..k]);

    return .{
        .count = k,
        .stats = StageStats.fromCounts(bounds.vocab, evaluated, false),
    };
}

/// Bit-exact two-stage top-k selection using a reusable Scratch workspace.
pub fn exactTopKWithScratch(
    scratch: *Scratch,
    allocator: std.mem.Allocator,
    bounds: *const RowBounds,
    exact_weights: []const f32,
    x: []const f32,
    out: []ScoredToken,
    opts: TopKOptions,
) PruneError!TopKResult {
    const expected = std.math.mul(usize, bounds.vocab, bounds.dim) catch return error.ShapeMismatch;
    if (exact_weights.len != expected) return error.ShapeMismatch;
    const ctx: MatrixCtx = .{ .weights = exact_weights, .dim = bounds.dim };
    return exactTopKCustom(scratch, allocator, bounds, x, out, ctx, matrixExactDot, opts);
}

/// Convenience one-shot bit-exact two-stage top-k selection with automatic scratch cleanup.
pub fn exactTopK(
    allocator: std.mem.Allocator,
    bounds: *const RowBounds,
    exact_weights: []const f32,
    x: []const f32,
    out: []ScoredToken,
    opts: TopKOptions,
) PruneError!TopKResult {
    var scratch: Scratch = .{};
    defer scratch.deinit(allocator);
    return exactTopKWithScratch(&scratch, allocator, bounds, exact_weights, x, out, opts);
}

/// Reference exact full-scan argmax for parity verification.
pub fn referenceArgmax(exact_weights: []const f32, vocab: usize, dim: usize, x: []const f32) PruneError!ScoredToken {
    if (x.len != dim) return error.DimensionMismatch;
    if (vocab == 0) return error.EmptyVocab;
    if (vocab > std.math.maxInt(u32)) return error.VocabTooLarge;
    const expected = std.math.mul(usize, vocab, dim) catch return error.ShapeMismatch;
    if (exact_weights.len != expected) return error.ShapeMismatch;
    const ctx: MatrixCtx = .{ .weights = exact_weights, .dim = dim };
    return fullScanArgmax(vocab, x, ctx, matrixExactDot).best;
}

/// Reference exact full-scan top-k selection for parity verification.
pub fn referenceTopK(
    allocator: std.mem.Allocator,
    exact_weights: []const f32,
    vocab: usize,
    dim: usize,
    x: []const f32,
    out: []ScoredToken,
) PruneError!usize {
    if (x.len != dim) return error.DimensionMismatch;
    if (vocab == 0) return error.EmptyVocab;
    if (vocab > std.math.maxInt(u32)) return error.VocabTooLarge;
    if (out.len == 0 or out.len > vocab) return error.InvalidK;
    const expected = std.math.mul(usize, vocab, dim) catch return error.ShapeMismatch;
    if (exact_weights.len != expected) return error.ShapeMismatch;
    const heap = try allocator.alloc(ScoredToken, out.len);
    defer allocator.free(heap);
    const ctx: MatrixCtx = .{ .weights = exact_weights, .dim = dim };
    return fullScanTopK(heap, vocab, out.len, x, out, ctx, matrixExactDot).count;
}
