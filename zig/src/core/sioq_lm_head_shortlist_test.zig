//! Unit tests for SiOQ certified lm_head shortlist and INT8 shadow screening.
const std = @import("std");
const mod = @import("sioq_lm_head_shortlist.zig");
const Error = mod.Error;
const hNorm2Upper = mod.hNorm2Upper;
const TailEnvelope = mod.TailEnvelope;
const buildTailEnvelope = mod.buildTailEnvelope;
const validateDraftVocabMap = mod.validateDraftVocabMap;
const canSkipColdTail = mod.canSkipColdTail;
const certifyI8HeadTop1 = mod.certifyI8HeadTop1;
const ShortlistResult = mod.ShortlistResult;
const evalGreedyShortlist = mod.evalGreedyShortlist;
const evalFullRef = mod.evalFullRef;
const max_certified_top_k = mod.max_certified_top_k;
const i8_group_size = mod.i8_group_size;
const split_k_lanes = mod.split_k_lanes;
const bf16ToF32 = mod.bf16ToF32;
const f32ToBf16Rne = mod.f32ToBf16Rne;
const dotBf16FixedSplitK = mod.dotBf16FixedSplitK;
const ScreenQuery = mod.ScreenQuery;
const I8ShadowHead = mod.I8ShadowHead;
const dotI8Shadow = mod.dotI8Shadow;
const TopKItem = mod.TopKItem;
const TopKScreenResult = mod.TopKScreenResult;
const evalFullBf16TopKRef = mod.evalFullBf16TopKRef;
const evalCertifiedTopK = mod.evalCertifiedTopK;

test "sioq_lm_head_shortlist: certified INT8 Cauchy-Schwarz screen has 0 missed top-k across adversarial, heavy-tailed, CERT=1 top-2, bounded T>0, and fail-closed unbounded cases" {
    const alloc = std.testing.allocator;
    const vocab: usize = 512;
    const dim: usize = 128;

    const w_bf16 = try alloc.alloc(u16, vocab * dim);
    defer alloc.free(w_bf16);
    var x_bf16: [dim]u16 = undefined;

    var prng = std.Random.DefaultPrng.init(0xC5_41_7091);
    const rnd = prng.random();

    // Build adversarial mixed matrix: Gaussian rows + heavy-tailed Cauchy/outlier-channel rows + near-ties!
    for (0..vocab) |r| {
        for (0..dim) |j| {
            var v: f32 = rnd.floatNorm(f32) * 0.25;
            if (r % 17 == 0) {
                // Heavy-tailed outlier channel (stresses INT8 quantization error!)
                if (j == (r * 7) % dim) v = (if ((r & 1) == 0) @as(f32, 1.0) else -1.0) * 18.5;
            } else if (r >= 400 and r < 420) {
                // Heavy-tailed Cauchy-like ratio
                const denom = @max(@abs(rnd.floatNorm(f32)), 0.05);
                v = std.math.clamp(rnd.floatNorm(f32) / denom * 0.3, -12.0, 12.0);
            }
            w_bf16[r * dim + j] = f32ToBf16Rne(v);
        }
    }
    // Plant exact ties between two distant rows (row 10 and row 480) to test lowest-ID tie-breaking!
    @memcpy(w_bf16[480 * dim ..][0..dim], w_bf16[10 * dim ..][0..dim]);
    // Plant near-tie (differing by 1 BF16 ULP in one coordinate) between row 11 and row 481!
    @memcpy(w_bf16[481 * dim ..][0..dim], w_bf16[11 * dim ..][0..dim]);
    w_bf16[481 * dim + 3] +%= 1;

    var shadow = try I8ShadowHead.buildFromBf16(alloc, w_bf16, vocab, dim);
    defer shadow.deinit(alloc);

    var vmap: [vocab]u32 = undefined;
    for (0..vocab) |r| vmap[r] = @intCast((r * 257 + 19) % vocab);
    try validateDraftVocabMap(alloc, &vmap, vocab);

    // 1. Greedy T=0 (k=1), CERT=1 top-2 margins (k=2), and bounded T>0 top-K (k=8, 32, 64) across 40 queries
    const test_queries = [_]ScreenQuery{
        .{ .temperature = 0.0, .need_top2_margin = false }, // greedy k=1
        .{ .temperature = 0.0, .need_top2_margin = true }, // CERT=1 k=2
        .{ .temperature = 0.7, .top_k = 8, .top_p = 0.9, .min_p = 0.05 }, // bounded top_k=8
        .{ .temperature = 1.0, .top_k = 32, .top_p = 0.95 }, // bounded top_k=32
        .{ .temperature = 0.8, .top_k = 64, .need_top2_margin = true }, // max bounded top_k=64
    };

    var total_pruned: usize = 0;
    var total_checked: usize = 0;

    for (0..25) |trial| {
        if (trial == 0) {
            // Peaked vector aligned with tied row 10 (exact tie with row 480!)
            @memcpy(&x_bf16, w_bf16[10 * dim ..][0..dim]);
        } else if (trial == 1) {
            // Peaked vector aligned with near-tied row 11 (1-ULP difference vs row 481!)
            @memcpy(&x_bf16, w_bf16[11 * dim ..][0..dim]);
        } else if (trial == 2) {
            // Peaked vector aligned with heavy-tailed outlier row 34
            @memcpy(&x_bf16, w_bf16[34 * dim ..][0..dim]);
        } else {
            // Random & peaked hidden vectors
            const boost_row = rnd.uintLessThan(usize, vocab);
            for (0..dim) |j| {
                const base = rnd.floatNorm(f32) * 0.4 + bf16ToF32(w_bf16[boost_row * dim + j]) * 1.5;
                x_bf16[j] = f32ToBf16Rne(base);
            }
        }

        for (test_queries) |q| {
            const k = q.requiredK().?;
            const ref = try evalFullBf16TopKRef(w_bf16, &x_bf16, vocab, k, &vmap);
            const got = try evalCertifiedTopK(alloc, &shadow, w_bf16, &x_bf16, q, &vmap, 0);
            try std.testing.expect(!got.fell_back_full);
            try std.testing.expectEqual(ref.k, got.k);
            // Assert 0 missed top-k items & bit-identical exact BF16 logits!
            for (0..k) |i| {
                try std.testing.expectEqual(ref.items[i].token_id, got.items[i].token_id);
                try std.testing.expectEqual(
                    @as(u32, @bitCast(ref.items[i].logit)),
                    @as(u32, @bitCast(got.items[i].logit)),
                );
            }
            if (k >= 2) {
                try std.testing.expectEqual(
                    @as(u32, @bitCast(ref.top2_margin)),
                    @as(u32, @bitCast(got.top2_margin)),
                );
            }
            total_pruned += got.rows_pruned;
            total_checked += vocab;
        }
    }
    // Verify substantial pruning actually occurred (> 60% of rows pruned on average!)
    try std.testing.expect(total_pruned * 100 > total_checked * 60);

    // 2. Unbounded T>0 queries MUST fail closed to full BF16!
    const unbounded_queries = [_]ScreenQuery{
        .{ .temperature = 0.7, .top_k = 0, .top_p = 0.95 }, // pure top_p needs full tail
        .{ .temperature = 0.7, .top_k = 65, .top_p = 1.0 }, // k > 64 exceeds cap
        .{ .temperature = 1.0, .top_k = 0, .min_p = 0.05 }, // min_p without bounded top_k
        .{ .temperature = -0.1, .top_k = 8 }, // invalid negative T
        .{ .temperature = std.math.nan(f32), .top_k = 8 }, // NaN T
    };
    for (unbounded_queries) |uq| {
        try std.testing.expectEqual(@as(?usize, null), uq.requiredK());
        const res = try evalCertifiedTopK(alloc, &shadow, w_bf16, &x_bf16, uq, &vmap, 0);
        try std.testing.expect(res.fell_back_full);
        try std.testing.expectEqual(vocab, res.survivors_rescored);
        try std.testing.expectEqual(@as(usize, 0), res.rows_pruned);
    }

    // 3. Non-finite x fails closed cleanly to full BF16
    var bad_x = x_bf16;
    bad_x[7] = 0x7fc0; // BF16 NaN
    const bad_res = try evalCertifiedTopK(alloc, &shadow, w_bf16, &bad_x, .{ .temperature = 0.0 }, &vmap, 0);
    try std.testing.expect(bad_res.fell_back_full);

    // 4. Prepacked SIOQ_TIER_I8_HEAD round-trip produces identical results
    var pre = try I8ShadowHead.buildFromPrepacked(alloc, shadow.q_codes, shadow.scales, shadow.c_bounds, vocab, dim);
    defer pre.deinit(alloc);
    const r1 = try evalCertifiedTopK(alloc, &shadow, w_bf16, &x_bf16, .{ .temperature = 0.0, .need_top2_margin = true }, &vmap, 0);
    const r2 = try evalCertifiedTopK(alloc, &pre, w_bf16, &x_bf16, .{ .temperature = 0.0, .need_top2_margin = true }, &vmap, 0);
    try std.testing.expectEqual(r1.items[0].token_id, r2.items[0].token_id);
    try std.testing.expectEqual(@as(u32, @bitCast(r1.top2_margin)), @as(u32, @bitCast(r2.top2_margin)));
}

test "sioq_lm_head_shortlist: 0-ULP exactness on peaked, adversarial cold-tail, exact-tie, block-pruned, and T>0 cases" {
    const alloc = std.testing.allocator;
    const vocab: usize = 256;
    const dim: usize = 32;
    const shortlist: usize = 64;
    const block_rows: usize = 24; // 192 cold rows -> 8 cold blocks

    const weights = try alloc.alloc(f32, vocab * dim);
    defer alloc.free(weights);

    // Deterministic pseudo-random matrix with controlled norms: - Hot shortlist [0..64): norm ~ 2.0 (row 5 has strong
    var rng: u32 = 0x510C_7777;
    for (0..vocab) |r| {
        const scale: f32 = if (r == 5)
            0.90
        else if (r == 245)
            0.45
        else if (r < shortlist)
            0.25
        else
            0.05;
        for (0..dim) |j| {
            rng = rng *% 1664525 +% 1013904223;
            const u: f32 = (@as(f32, @floatFromInt(rng >> 8)) / 16777216.0) * 2.0 - 1.0;
            weights[r * dim + j] = u * scale;
        }
    }

    // Build frequency-ordered DRAFT_VOCAB_MAP permutation (bijection over 0..255)
    var vmap: [vocab]u32 = undefined;
    for (0..vocab) |r| vmap[r] = @intCast((r * 131 + 17) % vocab);
    try validateDraftVocabMap(alloc, &vmap, vocab);

    const built = try buildTailEnvelope(alloc, weights, vocab, dim, shortlist, block_rows);
    defer alloc.free(built.owned_blocks);
    const env = built.envelope;

    // Case 1: Peaked hidden vector aligned with hot row 5 -> skips ENTIRE cold tail (0 cold rows scanned!)
    var h_hot: [dim]f32 = undefined;
    @memcpy(&h_hot, weights[5 * dim ..][0..dim]);
    const ref_hot = evalFullRef(weights, &h_hot, vocab, &vmap);
    const fast_hot = try evalGreedyShortlist(weights, &h_hot, env, &vmap, 0.0);
    try std.testing.expectEqual(ref_hot.token_id, fast_hot.token_id);
    try std.testing.expectEqual(@as(u32, @bitCast(ref_hot.logit)), @as(u32, @bitCast(fast_hot.logit)));
    try std.testing.expectEqual(@as(usize, 0), fast_hot.cold_rows_scanned);
    try std.testing.expect(!fast_hot.full_scan_forced);

    // Case 2: Adversarial cold-tail winner aligned with cold row 245 -> Cauchy-Schwarz triggers fallback, prunes
    var h_cold: [dim]f32 = undefined;
    @memcpy(&h_cold, weights[245 * dim ..][0..dim]);
    const ref_cold = evalFullRef(weights, &h_cold, vocab, &vmap);
    const fast_cold = try evalGreedyShortlist(weights, &h_cold, env, &vmap, 0.0);
    try std.testing.expectEqual(ref_cold.token_id, fast_cold.token_id);
    try std.testing.expectEqual(@as(u32, @bitCast(ref_cold.logit)), @as(u32, @bitCast(fast_cold.logit)));
    try std.testing.expectEqual(vmap[245], fast_cold.token_id);
    try std.testing.expect(fast_cold.cold_rows_scanned > 0);
    try std.testing.expect(fast_cold.cold_blocks_pruned >= 1);

    // Case 3: Temperature > 0 ALWAYS forces full-vocab scan even when hot shortlist margin is huge!
    const sampled = try evalGreedyShortlist(weights, &h_hot, env, &vmap, 0.001);
    try std.testing.expect(sampled.full_scan_forced);
    try std.testing.expectEqual(vocab - shortlist, sampled.cold_rows_scanned);
    try std.testing.expectEqual(ref_hot.token_id, sampled.token_id);

    // Case 4: Exact tie boundary between a hot row (higher canonical ID) and a cold row (lower canonical ID): strict
    var tie_w = try alloc.alloc(f32, 4 * 4);
    defer alloc.free(tie_w);
    @memset(tie_w, 0.0);
    tie_w[0 * 4 + 0] = 1.0; // hot row 0 -> canonical ID 3
    tie_w[2 * 4 + 0] = 1.0; // cold row 2 -> canonical ID 1 (same dot product = 2.0, LOWER canonical ID!)
    const tie_map = [_]u32{ 3, 2, 1, 0 };
    const tie_built = try buildTailEnvelope(alloc, tie_w, 4, 4, 2, 2);
    defer alloc.free(tie_built.owned_blocks);
    const h_tie = [_]f32{ 2.0, 0.0, 0.0, 0.0 };
    const ref_tie = evalFullRef(tie_w, &h_tie, 4, &tie_map);
    const fast_tie = try evalGreedyShortlist(tie_w, &h_tie, tie_built.envelope, &tie_map, 0.0);
    try std.testing.expectEqual(@as(u32, 1), ref_tie.token_id);
    try std.testing.expectEqual(ref_tie.token_id, fast_tie.token_id);
    try std.testing.expect(fast_tie.cold_rows_scanned > 0);

    // Case 5: Non-finite inputs fail closed; I8_HEAD err_l2 certification respects strict margin
    try std.testing.expect(!canSkipColdTail(std.math.nan(f32), 1.0, 0.1, 0.0));
    try std.testing.expect(!canSkipColdTail(10.0, std.math.inf(f64), 0.1, 0.0));
    try std.testing.expect(!canSkipColdTail(10.0, 1.0, 0.1, -0.1));
    try std.testing.expect(certifyI8HeadTop1(12.0, 0.1, 10.0, 0.1, 5.0, 0.0)); // 12 - 0.5 > 10 + 0.5
    try std.testing.expect(!certifyI8HeadTop1(11.0, 0.1, 10.0, 0.1, 5.0, 0.0)); // 11 - 0.5 == 10 + 0.5 -> fail closed!
    try std.testing.expect(!certifyI8HeadTop1(12.0, 0.1, 10.0, 0.1, 5.0, 0.7)); // T > 0 -> fail closed!

    // Case 6: Duplicate entry in DRAFT_VOCAB_MAP rejected fail-closed
    var bad_map = vmap;
    bad_map[1] = bad_map[0];
    try std.testing.expectError(error.InvalidArg, validateDraftVocabMap(alloc, &bad_map, vocab));
}
