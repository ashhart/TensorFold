//! Exhaustive exactness, adversarial edge-case, prune-rate, and OOM tests for exact_lm_prune.
const std = @import("std");
const elp = @import("root.zig");
const bound = elp.bound;

const t = std.testing;

fn expectScoredEqual(expected: elp.ScoredToken, got: elp.ScoredToken) !void {
    try t.expectEqual(expected.id, got.id);
    if (std.math.isNan(expected.score)) {
        try t.expect(std.math.isNan(got.score));
    } else {
        try t.expectEqual(@as(u32, @bitCast(expected.score)), @as(u32, @bitCast(got.score)));
    }
}

fn fillRandomNormalLike(rng: std.Random, buf: []f32, scale: f32) void {
    for (buf) |*v| {
        const s = (rng.float(f32) + rng.float(f32) + rng.float(f32) + rng.float(f32)) - 2.0;
        v.* = s * scale;
    }
}

test "exact_lm_prune: buildRowBounds validates shapes, non-finite weights, and residual invariants" {
    const gpa = t.allocator;
    const dummy = [_]f32{ 1.0, -2.0, 3.0, -4.0 };
    try t.expectError(error.EmptyVocab, elp.buildRowBounds(gpa, &.{}, 0, 2));
    try t.expectError(error.EmptyDimension, elp.buildRowBounds(gpa, &.{}, 2, 0));
    try t.expectError(error.DimensionTooLarge, elp.buildRowBounds(gpa, &dummy, 1, bound.max_dim + 1));
    try t.expectError(error.ShapeMismatch, elp.buildRowBounds(gpa, &dummy, 2, 3));

    const bad_nan = [_]f32{ 1.0, std.math.nan(f32), 0.5, -0.5 };
    try t.expectError(error.NonFiniteWeight, elp.buildRowBounds(gpa, &bad_nan, 2, 2));
    const bad_inf = [_]f32{ 1.0, 2.0, -std.math.inf(f32), 0.0 };
    try t.expectError(error.NonFiniteWeight, elp.buildRowBounds(gpa, &bad_inf, 2, 2));

    const sub = std.math.floatTrueMin(f32);
    const weights = [_]f32{
        0.0,      0.0,        0.0,       0.0,
        sub,      -sub * 2.0, sub * 3.0, 0.0,
        1.234567, -0.876543,  0.333333,  -0.019999,
        1.0e12,   -1.0e-12,   5.0e11,    -2.5e11,
    };
    var b = try elp.buildRowBounds(gpa, &weights, 4, 4);
    defer b.deinit(gpa);

    try t.expectEqual(@as(f32, 0.0), b.scales[0]);
    try t.expectEqual(@as(f64, 0.0), b.err_norm[0]);
    try t.expectEqual(@as(f64, 0.0), b.total_radius[0]);
    try t.expect(b.err_norm[1] > 0.0);

    for (0..4) |v| {
        const w_row = weights[v * 4 ..][0..4];
        const q_row = b.qRow(v);
        var sum_sq: f64 = 0.0;
        for (w_row, q_row) |w, q| {
            const diff = @as(f64, w) - @as(f64, b.scales[v]) * @as(f64, @floatFromInt(q));
            sum_sq += diff * diff;
        }
        try t.expect(b.err_norm[v] >= @sqrt(sum_sq));
        try t.expect(b.total_radius[v] >= b.err_norm[v]);
        try t.expect(@as(f64, b.total_radius_f32[v]) >= b.total_radius[v]);
    }
}

test "exact_lm_prune: 10000 randomized argmax and top-k trials achieve 0 mismatches" {
    const gpa = t.allocator;
    var prng = std.Random.DefaultPrng.init(0x5EED_72A0_0001);
    const rng = prng.random();

    const vocab: usize = 64;
    const dim: usize = 32;
    const weights = try gpa.alloc(f32, vocab * dim);
    defer gpa.free(weights);
    const x = try gpa.alloc(f32, dim);
    defer gpa.free(x);

    var scratch: elp.Scratch = .{};
    defer scratch.deinit(gpa);

    var got_topk: [8]elp.ScoredToken = undefined;
    var ref_topk: [8]elp.ScoredToken = undefined;

    const batches: usize = 20;
    const queries_per_batch: usize = 500;
    var total_trials: usize = 0;

    for (0..batches) |batch_idx| {
        const w_scale: f32 = switch (batch_idx % 4) {
            0 => 0.1,
            1 => 1.0,
            2 => 5.0,
            else => 0.01,
        };
        fillRandomNormalLike(rng, weights, w_scale);
        if (batch_idx % 3 == 0) {
            for (0..vocab) |v| weights[v * dim] -= @as(f32, @floatFromInt(v % 5)) * 0.5;
        }
        var b = try elp.buildRowBounds(gpa, weights, vocab, dim);
        defer b.deinit(gpa);

        for (0..queries_per_batch) |q_idx| {
            fillRandomNormalLike(rng, x, 1.0);
            if (q_idx % 5 == 0) {
                const winner = q_idx % vocab;
                for (0..dim) |j| x[j] += weights[winner * dim + j] * 2.5;
            }
            const ref_best = try elp.referenceArgmax(weights, vocab, dim, x);
            const res = try elp.exactArgmaxWithScratch(&scratch, gpa, &b, weights, x, .{ .seed_k = 4 });
            try expectScoredEqual(ref_best, res.best);
            try t.expectEqual(vocab, res.stats.stage2_evaluated + res.stats.pruned_rows);
            try t.expect(!res.stats.fallback_full_scan);

            if (q_idx % 4 == 0) {
                const k: usize = switch (q_idx % 3) {
                    0 => 1,
                    1 => 4,
                    else => 8,
                };
                _ = try elp.referenceTopK(gpa, weights, vocab, dim, x, ref_topk[0..k]);
                const tres = try elp.exactTopKWithScratch(&scratch, gpa, &b, weights, x, got_topk[0..k], .{ .seed_extra = 4 });
                try t.expectEqual(k, tres.count);
                try t.expectEqual(vocab, tres.stats.stage2_evaluated + tres.stats.pruned_rows);
                for (0..k) |i| try expectScoredEqual(ref_topk[i], got_topk[i]);
            }
            total_trials += 1;
        }
    }
    try t.expectEqual(@as(usize, 10_000), total_trials);
}

test "exact_lm_prune: adversarial 1e-7 near-tie with inverted INT8 proxy never prunes true winner" {
    const gpa = t.allocator;
    const vocab: usize = 64;
    const dim: usize = 16;
    const weights = try gpa.alloc(f32, vocab * dim);
    defer gpa.free(weights);
    @memset(weights, 0.0);

    var x: [dim]f32 = @splat(0.0);
    x[0] = 1.0;
    x[1] = 1.0;
    x[2] = 1.0;
    x[3] = 1.0;

    // Row 5 (exact 1.0) vs row 42 (exact 1.0 + 1 ULP ~= 1.19e-7 higher, same INT8 proxy 1.0).
    const eps_ulp = std.math.nextAfter(f32, 1.0, std.math.inf(f32)) - 1.0;
    weights[5 * dim + 0] = 127.0;
    weights[5 * dim + 1] = -126.0;
    weights[42 * dim + 0] = 127.0;
    weights[42 * dim + 1] = -126.0;
    weights[42 * dim + 2] = eps_ulp;

    // Row 10 decoy: INT8 proxy is 2.0 (above row 42's 1.0) while exact score is 0.99.
    weights[10 * dim + 0] = 127.0;
    weights[10 * dim + 1] = -126.49;
    weights[10 * dim + 2] = -0.49;
    weights[10 * dim + 3] = 0.97;

    for (0..vocab) |v| {
        if (v == 5 or v == 10 or v == 42) continue;
        weights[v * dim + 0] = -10.0;
    }

    var b = try elp.buildRowBounds(gpa, weights, vocab, dim);
    defer b.deinit(gpa);

    const p10 = bound.dotApproxF64(b.qRow(10), b.scales[10], &x);
    const p42 = bound.dotApproxF64(b.qRow(42), b.scales[42], &x);
    try t.expect(p10 > p42);

    const ref_best = try elp.referenceArgmax(weights, vocab, dim, &x);
    try t.expectEqual(@as(u32, 42), ref_best.id);
    const s5 = elp.exactDotF32(weights[5 * dim ..][0..dim], &x);
    try t.expect(ref_best.score > s5);
    try t.expect(ref_best.score - s5 <= 2.0e-7);

    const res = try elp.exactArgmax(gpa, &b, weights, &x, .{ .seed_k = 1, .shortlist = &.{ 5, 10 } });
    try expectScoredEqual(ref_best, res.best);
    try t.expect(res.stats.pruned_rows >= vocab - 4);

    var got_top: [3]elp.ScoredToken = undefined;
    var ref_top: [3]elp.ScoredToken = undefined;
    _ = try elp.referenceTopK(gpa, weights, vocab, dim, &x, &ref_top);
    _ = try elp.exactTopK(gpa, &b, weights, &x, &got_top, .{ .seed_extra = 1, .shortlist = &.{10} });
    for (0..3) |i| try expectScoredEqual(ref_top[i], got_top[i]);
}

test "exact_lm_prune: exact ties break deterministically by lowest token ID for argmax and top-k" {
    const gpa = t.allocator;
    const vocab: usize = 128;
    const dim: usize = 8;
    const weights = try gpa.alloc(f32, vocab * dim);
    defer gpa.free(weights);
    @memset(weights, -5.0);

    const tie_ids = [_]usize{ 3, 17, 99, 120 };
    for (tie_ids) |id| {
        for (0..dim) |j| weights[id * dim + j] = 1.0;
    }
    // Distinct vector at id=17 yielding the exact same sum (8.0) with a different quantization residual.
    weights[17 * dim + 0] = 8.0;
    for (1..dim) |j| weights[17 * dim + j] = 0.0;

    const x = [_]f32{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    var b = try elp.buildRowBounds(gpa, weights, vocab, dim);
    defer b.deinit(gpa);

    const ref_best = try elp.referenceArgmax(weights, vocab, dim, &x);
    try t.expectEqual(@as(u32, 3), ref_best.id);

    const res = try elp.exactArgmax(gpa, &b, weights, &x, .{ .seed_k = 2, .shortlist = &.{ 120, 99 } });
    try expectScoredEqual(ref_best, res.best);
    try t.expect(res.stats.pruned_rows >= 100);

    var got_top: [5]elp.ScoredToken = undefined;
    var ref_top: [5]elp.ScoredToken = undefined;
    _ = try elp.referenceTopK(gpa, weights, vocab, dim, &x, &ref_top);
    _ = try elp.exactTopK(gpa, &b, weights, &x, &got_top, .{ .seed_extra = 2, .shortlist = &.{ 120, 99 } });
    try t.expectEqual(@as(u32, 3), got_top[0].id);
    try t.expectEqual(@as(u32, 17), got_top[1].id);
    try t.expectEqual(@as(u32, 99), got_top[2].id);
    try t.expectEqual(@as(u32, 120), got_top[3].id);
    for (0..5) |i| try expectScoredEqual(ref_top[i], got_top[i]);
}

test "exact_lm_prune: zero hidden vector returns lowest IDs bit-identically to full scan" {
    const gpa = t.allocator;
    const vocab: usize = 32;
    const dim: usize = 16;
    const weights = try gpa.alloc(f32, vocab * dim);
    defer gpa.free(weights);
    var prng = std.Random.DefaultPrng.init(42);
    fillRandomNormalLike(prng.random(), weights, 2.0);

    const zero_x: [dim]f32 = @splat(0.0);
    var b = try elp.buildRowBounds(gpa, weights, vocab, dim);
    defer b.deinit(gpa);

    const ref_best = try elp.referenceArgmax(weights, vocab, dim, &zero_x);
    const res = try elp.exactArgmax(gpa, &b, weights, &zero_x, .{ .seed_k = 4, .shortlist = &.{ 15, 29 } });
    try expectScoredEqual(ref_best, res.best);
    try t.expectEqual(@as(u32, 0), res.best.id);

    var got_top: [5]elp.ScoredToken = undefined;
    var ref_top: [5]elp.ScoredToken = undefined;
    _ = try elp.referenceTopK(gpa, weights, vocab, dim, &zero_x, &ref_top);
    _ = try elp.exactTopK(gpa, &b, weights, &zero_x, &got_top, .{});
    for (0..5) |i| {
        try expectScoredEqual(ref_top[i], got_top[i]);
        try t.expectEqual(@as(u32, @intCast(i)), got_top[i].id);
    }
}

test "exact_lm_prune: extreme dynamic range, outlier channels, and f32 overflow stay bit-exact" {
    const gpa = t.allocator;
    const vocab: usize = 48;
    const dim: usize = 16;
    const weights = try gpa.alloc(f32, vocab * dim);
    defer gpa.free(weights);
    var prng = std.Random.DefaultPrng.init(9001);
    fillRandomNormalLike(prng.random(), weights, 1.0e-5);

    // Inject huge outlier channels and extreme dynamic range across rows.
    weights[7 * dim + 0] = 1.0e12;
    weights[7 * dim + 1] = 1.0e-34;
    weights[19 * dim + 0] = 1.0e12;
    weights[19 * dim + 2] = 1.0e6;
    weights[31 * dim + 3] = -1.0e15;

    var x: [dim]f32 = @splat(1.0e-5);
    x[0] = 1.0e6;
    x[2] = 1.0e6;

    var b = try elp.buildRowBounds(gpa, weights, vocab, dim);
    defer b.deinit(gpa);

    const ref_best = try elp.referenceArgmax(weights, vocab, dim, &x);
    const res = try elp.exactArgmax(gpa, &b, weights, &x, .{ .seed_k = 4 });
    try expectScoredEqual(ref_best, res.best);

    // Force f32 dot-product overflow (+inf) on two rows and confirm exact full-scan fallback preserves tie-break.
    weights[4 * dim + 0] = 1.0e25;
    weights[22 * dim + 0] = 1.0e25;
    x[0] = 1.0e25;
    var b_ov = try elp.buildRowBounds(gpa, weights, vocab, dim);
    defer b_ov.deinit(gpa);

    const ref_ov = try elp.referenceArgmax(weights, vocab, dim, &x);
    try t.expectEqual(@as(u32, 4), ref_ov.id);
    try t.expect(std.math.isPositiveInf(ref_ov.score));

    const got_ov = try elp.exactArgmax(gpa, &b_ov, weights, &x, .{ .seed_k = 2, .shortlist = &.{22} });
    try expectScoredEqual(ref_ov, got_ov.best);
    try t.expect(got_ov.stats.fallback_full_scan);

    var got_top_ov: [4]elp.ScoredToken = undefined;
    var ref_top_ov: [4]elp.ScoredToken = undefined;
    _ = try elp.referenceTopK(gpa, weights, vocab, dim, &x, &ref_top_ov);
    const top_ov = try elp.exactTopK(gpa, &b_ov, weights, &x, &got_top_ov, .{ .seed_extra = 1, .shortlist = &.{22} });
    try t.expect(top_ov.stats.fallback_full_scan);
    for (0..4) |i| try expectScoredEqual(ref_top_ov[i], got_top_ov[i]);
}

test "exact_lm_prune: alternative FP32 summation orders stay bit-exact under gamma32 rounding slack" {
    const gpa = t.allocator;
    const vocab: usize = 64;
    const dim: usize = 64;
    const weights = try gpa.alloc(f32, vocab * dim);
    defer gpa.free(weights);
    var prng = std.Random.DefaultPrng.init(0xA17E_5011);
    fillRandomNormalLike(prng.random(), weights, 1.0);

    var x: [dim]f32 = undefined;
    fillRandomNormalLike(prng.random(), &x, 1.0);

    var b = try elp.buildRowBounds(gpa, weights, vocab, dim);
    defer b.deinit(gpa);

    const ReverseCtx = struct {
        w: []const f32,
        d: usize,
        fn dot(ctx: @This(), row: usize, xv: []const f32) f32 {
            const slice = ctx.w[row * ctx.d ..][0..ctx.d];
            var acc: f32 = 0.0;
            var j: usize = ctx.d;
            while (j > 0) {
                j -= 1;
                acc += slice[j] * xv[j];
            }
            return acc;
        }
    };
    const ctx: ReverseCtx = .{ .w = weights, .d = dim };

    var ref_best: elp.ScoredToken = .{ .id = 0, .score = ReverseCtx.dot(ctx, 0, &x) };
    for (1..vocab) |v| {
        const c: elp.ScoredToken = .{ .id = @intCast(v), .score = ReverseCtx.dot(ctx, v, &x) };
        if (elp.isBetter(c, ref_best)) ref_best = c;
    }

    var scratch: elp.Scratch = .{};
    defer scratch.deinit(gpa);
    const res = try elp.exactArgmaxCustom(&scratch, gpa, &b, &x, ctx, ReverseCtx.dot, .{ .seed_k = 4 });
    try expectScoredEqual(ref_best, res.best);
}

test "exact_lm_prune: non-finite inputs fail closed by default and support full-scan fallback" {
    const gpa = t.allocator;
    const weights = [_]f32{ 1.0, -0.5, 0.25, 0.75, -1.0, 2.0, 0.5, -0.25 };
    var b = try elp.buildRowBounds(gpa, &weights, 2, 4);
    defer b.deinit(gpa);

    const bad_inputs = [_][4]f32{
        .{ 1.0, std.math.nan(f32), 0.0, 0.0 },
        .{ 1.0, std.math.inf(f32), 0.0, 0.0 },
        .{ -std.math.inf(f32), 0.0, 0.0, 0.0 },
    };
    var out_k: [2]elp.ScoredToken = undefined;
    var ref_k: [2]elp.ScoredToken = undefined;

    for (bad_inputs) |bad_x| {
        try t.expectError(error.NonFiniteInput, elp.exactArgmax(gpa, &b, &weights, &bad_x, .{}));
        try t.expectError(error.NonFiniteInput, elp.exactTopK(gpa, &b, &weights, &bad_x, &out_k, .{}));

        const ref_a = try elp.referenceArgmax(&weights, 2, 4, &bad_x);
        const fb_a = try elp.exactArgmax(gpa, &b, &weights, &bad_x, .{ .non_finite = .fallback_full_scan });
        try expectScoredEqual(ref_a, fb_a.best);
        try t.expect(fb_a.stats.fallback_full_scan);
        try t.expectEqual(@as(usize, 2), fb_a.stats.stage2_evaluated);
        try t.expectEqual(@as(usize, 0), fb_a.stats.pruned_rows);

        _ = try elp.referenceTopK(gpa, &weights, 2, 4, &bad_x, &ref_k);
        const fb_k = try elp.exactTopK(gpa, &b, &weights, &bad_x, &out_k, .{ .non_finite = .fallback_full_scan });
        try t.expect(fb_k.stats.fallback_full_scan);
        for (0..2) |i| try expectScoredEqual(ref_k[i], out_k[i]);
    }
}

test "exact_lm_prune: realistic peaked hidden state achieves >90% argmax and >85% top-k pruning" {
    const gpa = t.allocator;
    const vocab: usize = 8192;
    const dim: usize = 128;
    const weights = try gpa.alloc(f32, vocab * dim);
    defer gpa.free(weights);

    var prng = std.Random.DefaultPrng.init(0xBEEF_CAFE);
    fillRandomNormalLike(prng.random(), weights, 0.15);

    var b = try elp.buildRowBounds(gpa, weights, vocab, dim);
    defer b.deinit(gpa);

    const x = try gpa.alloc(f32, dim);
    defer gpa.free(x);
    const target_row: usize = 4321;
    for (0..dim) |j| x[j] = weights[target_row * dim + j] * 3.0;

    const ref_best = try elp.referenceArgmax(weights, vocab, dim, x);
    const res = try elp.exactArgmax(gpa, &b, weights, x, .{ .seed_k = 8 });
    try expectScoredEqual(ref_best, res.best);
    try t.expect(!res.stats.fallback_full_scan);
    try t.expect(res.stats.prune_ratio_bps >= 9000);

    var got_top: [16]elp.ScoredToken = undefined;
    var ref_top: [16]elp.ScoredToken = undefined;
    _ = try elp.referenceTopK(gpa, weights, vocab, dim, x, &ref_top);
    const tres = try elp.exactTopK(gpa, &b, weights, x, &got_top, .{ .seed_extra = 8 });
    try t.expect(!tres.stats.fallback_full_scan);
    try t.expect(tres.stats.prune_ratio_bps >= 8500);
    for (0..16) |i| try expectScoredEqual(ref_top[i], got_top[i]);
}

test "exact_lm_prune: shortlist deduplication, scratch reuse, and FailingAllocator OOM leak safety" {
    const gpa = t.allocator;
    const vocab: usize = 32;
    const dim: usize = 16;
    const weights = try gpa.alloc(f32, vocab * dim);
    defer gpa.free(weights);
    var prng = std.Random.DefaultPrng.init(777);
    fillRandomNormalLike(prng.random(), weights, 0.5);

    // Exhaustive OOM sweep on buildRowBounds.
    for (0..8) |fail_idx| {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        const got = elp.buildRowBounds(failing.allocator(), weights, vocab, dim);
        if (got) |*ok| {
            var owned = ok.*;
            owned.deinit(failing.allocator());
            break;
        } else |err| {
            try t.expectEqual(error.OutOfMemory, err);
        }
    }

    var b = try elp.buildRowBounds(gpa, weights, vocab, dim);
    defer b.deinit(gpa);

    var x: [dim]f32 = undefined;
    fillRandomNormalLike(prng.random(), &x, 1.0);
    const shortlist = [_]u32{ 0, 5, 5, 999, 31, 0 };

    // Exhaustive OOM sweep on exactArgmax and exactTopK.
    for (0..6) |fail_idx| {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        if (elp.exactArgmax(failing.allocator(), &b, weights, &x, .{ .shortlist = &shortlist })) |_| {
            break;
        } else |err| try t.expectEqual(error.OutOfMemory, err);
    }

    var top4: [4]elp.ScoredToken = undefined;
    for (0..6) |fail_idx| {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_idx });
        if (elp.exactTopK(failing.allocator(), &b, weights, &x, &top4, .{ .shortlist = &shortlist })) |_| {
            break;
        } else |err| try t.expectEqual(error.OutOfMemory, err);
    }

    // Reusable Scratch across repeated decode steps with validation checks.
    var scratch: elp.Scratch = .{};
    defer scratch.deinit(gpa);
    for (0..5) |_| {
        fillRandomNormalLike(prng.random(), &x, 1.0);
        const ref_a = try elp.referenceArgmax(weights, vocab, dim, &x);
        const got_a = try elp.exactArgmaxWithScratch(&scratch, gpa, &b, weights, &x, .{ .shortlist = &shortlist });
        try expectScoredEqual(ref_a, got_a.best);
        try t.expect(got_a.stats.stage2_evaluated <= vocab);
    }
    try t.expectError(error.DimensionMismatch, elp.exactArgmaxWithScratch(&scratch, gpa, &b, weights, x[0 .. dim - 1], .{}));
    try t.expectError(error.InvalidK, elp.exactTopKWithScratch(&scratch, gpa, &b, weights, &x, top4[0..0], .{}));
}

test "exact_lm_prune: intermediate f32 overflow with cancellation is never pruned" {
    const gpa = t.allocator;

    // Case 1: large x where f64 dot product cancels to -2e38 while f32 overflows to +inf.
    {
        const vocab: usize = 9;
        const dim: usize = 5;
        var weights: [vocab * dim]f32 = @splat(0.0);
        weights[8 * dim + 0] = 2.0e18;
        weights[8 * dim + 1] = 2.0e18;
        weights[8 * dim + 2] = -2.0e18;
        weights[8 * dim + 3] = -2.0e18;
        weights[8 * dim + 4] = -2.0e18;
        const x = [dim]f32{ 1.0e20, 1.0e20, 1.0e20, 1.0e20, 1.0e20 };

        var b = try elp.buildRowBounds(gpa, &weights, vocab, dim);
        defer b.deinit(gpa);

        const ref_best = try elp.referenceArgmax(&weights, vocab, dim, &x);
        const got_best = try elp.exactArgmax(gpa, &b, &weights, &x, .{});
        try t.expectEqual(@as(u32, 8), ref_best.id);
        try t.expect(std.math.isPositiveInf(ref_best.score));
        try expectScoredEqual(ref_best, got_best.best);
        try t.expect(got_best.stats.fallback_full_scan);

        var ref_top: [4]elp.ScoredToken = undefined;
        var got_top: [4]elp.ScoredToken = undefined;
        _ = try elp.referenceTopK(gpa, &weights, vocab, dim, &x, &ref_top);
        const top_res = try elp.exactTopK(gpa, &b, &weights, &x, &got_top, .{});
        try t.expectEqual(@as(u32, 8), ref_top[0].id);
        try t.expect(std.math.isPositiveInf(ref_top[0].score));
        try t.expect(top_res.stats.fallback_full_scan);
        for (0..4) |i| try expectScoredEqual(ref_top[i], got_top[i]);
    }

    // Case 2: small x against extreme finite weights where product/sum overflows f32.
    {
        const vocab: usize = 10;
        const dim: usize = 3;
        var weights: [vocab * dim]f32 = @splat(0.0);
        weights[9 * dim + 0] = 2.0e38;
        weights[9 * dim + 1] = -1.5e38;
        weights[9 * dim + 2] = -1.5e38;
        const x = [dim]f32{ 2.0, 2.0, 2.0 };

        var b = try elp.buildRowBounds(gpa, &weights, vocab, dim);
        defer b.deinit(gpa);

        const ref_best = try elp.referenceArgmax(&weights, vocab, dim, &x);
        const got_best = try elp.exactArgmax(gpa, &b, &weights, &x, .{});
        try t.expectEqual(@as(u32, 9), ref_best.id);
        try t.expect(std.math.isPositiveInf(ref_best.score));
        try expectScoredEqual(ref_best, got_best.best);
        try t.expect(got_best.stats.fallback_full_scan);

        var ref_top: [4]elp.ScoredToken = undefined;
        var got_top: [4]elp.ScoredToken = undefined;
        _ = try elp.referenceTopK(gpa, &weights, vocab, dim, &x, &ref_top);
        const top_res = try elp.exactTopK(gpa, &b, &weights, &x, &got_top, .{});
        try t.expect(top_res.stats.fallback_full_scan);
        for (0..4) |i| try expectScoredEqual(ref_top[i], got_top[i]);
    }
}

test "exact_lm_prune: empty RowBounds vocab returns error.EmptyVocab cleanly" {
    const gpa = t.allocator;
    const empty_bounds: elp.RowBounds = .{
        .vocab = 0,
        .dim = 4,
        .q_weights = &.{},
        .scales = &.{},
        .err_norm = &.{},
        .weight_norm = &.{},
        .total_radius = &.{},
        .total_radius_f32 = &.{},
    };
    const x = [4]f32{ 1.0, 2.0, 3.0, 4.0 };
    var scratch: elp.Scratch = .{};
    defer scratch.deinit(gpa);
    const noop = struct {
        fn eval(_: void, _: usize, _: []const f32) f32 {
            return 0.0;
        }
    }.eval;
    try t.expectError(error.EmptyVocab, elp.exactArgmaxCustom(&scratch, gpa, &empty_bounds, &x, {}, noop, .{}));
    try t.expectError(error.EmptyVocab, elp.exactArgmax(gpa, &empty_bounds, &.{}, &x, .{}));
    var out: [1]elp.ScoredToken = undefined;
    try t.expectError(error.EmptyVocab, elp.exactTopKCustom(&scratch, gpa, &empty_bounds, &x, &out, {}, noop, .{}));
    try t.expectError(error.EmptyVocab, elp.referenceArgmax(&.{}, 0, 4, &x));
    try t.expectError(error.EmptyVocab, elp.referenceTopK(gpa, &.{}, 0, 4, &x, &out));
}
