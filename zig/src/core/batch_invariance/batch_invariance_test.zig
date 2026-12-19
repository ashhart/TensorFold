//! Adversarial host tests for strict batch-invariant canonical reductions and SHA-256 cross-batch auditing.
const std = @import("std");
const bi = @import("root.zig");

fn fillDeterministic(prng: *std.Random.DefaultPrng, out: []f32, scale: f32) void {
    const rand = prng.random();
    for (out) |*dst| {
        const raw: i32 = rand.intRangeAtMost(i32, -256, 256);
        dst.* = (@as(f32, @floatFromInt(raw)) / 128.0) * scale;
    }
}

/// Runs one canonical mini-layer (RMSNorm -> RoPE -> Split-K GEMM -> Softmax) on `batch` streams.
fn runCanonicalBlock(
    allocator: std.mem.Allocator,
    x: []const f32,
    norm_w: []const f32,
    cos_t: []const f32,
    sin_t: []const f32,
    positions: []const usize,
    proj_w: []const f32,
    batch: usize,
    heads: usize,
    head_dim: usize,
    vocab: usize,
    k_tile: usize,
    logits_out: []f32,
    probs_out: []f32,
) !void {
    const dim = heads * head_dim;
    const normed = try allocator.alloc(f32, batch * dim);
    defer allocator.free(normed);
    const roped = try allocator.alloc(f32, batch * dim);
    defer allocator.free(roped);

    try bi.rmsnormBatch(x, norm_w, normed, batch, dim, 1.0e-5);
    try bi.ropeBatch(normed, cos_t, sin_t, positions, roped, batch, heads, head_dim);
    try bi.chunkedSplitKGemmBatch(roped, proj_w, logits_out, batch, dim, vocab, k_tile);
    try bi.softmaxBatch(logits_out, probs_out, batch, vocab);
}

test "solo c=1 matches concurrent c=8 and c=32 at 0 ULP across permutations and heterogeneous positions" {
    const gpa = std.testing.allocator;
    const heads: usize = 4;
    const head_dim: usize = 16;
    const dim: usize = heads * head_dim;
    const vocab: usize = 37;
    const max_pos: usize = 256;
    const half = head_dim / 2;

    var prng = std.Random.DefaultPrng.init(0xBA7C_1100);
    const norm_w = try gpa.alloc(f32, dim);
    defer gpa.free(norm_w);
    const proj_w = try gpa.alloc(f32, vocab * dim);
    defer gpa.free(proj_w);
    const cos_t = try gpa.alloc(f32, max_pos * half);
    defer gpa.free(cos_t);
    const sin_t = try gpa.alloc(f32, max_pos * half);
    defer gpa.free(sin_t);
    fillDeterministic(&prng, norm_w, 1.0);
    fillDeterministic(&prng, proj_w, 0.5);
    for (0..max_pos) |p| {
        for (0..half) |i| {
            const theta = @as(f32, @floatFromInt(p)) * 0.01 * @as(f32, @floatFromInt(i + 1));
            cos_t[p * half + i] = @cos(theta);
            sin_t[p * half + i] = @sin(theta);
        }
    }

    for ([_]usize{ 8, 32 }) |c_batch| {
        const xs = try gpa.alloc(f32, c_batch * dim);
        defer gpa.free(xs);
        const pos = try gpa.alloc(usize, c_batch);
        defer gpa.free(pos);
        fillDeterministic(&prng, xs, 2.5);
        for (0..c_batch) |s| {
            // Heterogeneous prompt positions across streams (short, medium, long).
            pos[s] = (s * 7 + 3) % max_pos;
        }

        // Run c=1 solo reference for every stream independently.
        const solo_logits = try gpa.alloc(f32, c_batch * vocab);
        defer gpa.free(solo_logits);
        const solo_probs = try gpa.alloc(f32, c_batch * vocab);
        defer gpa.free(solo_probs);
        const solo_toks = try gpa.alloc(u32, c_batch);
        defer gpa.free(solo_toks);
        const solo_recs = try gpa.alloc(bi.StreamTranscript, c_batch);
        defer gpa.free(solo_recs);

        for (0..c_batch) |s| {
            const p1 = [_]usize{pos[s]};
            try runCanonicalBlock(
                gpa,
                xs[s * dim .. (s + 1) * dim],
                norm_w,
                cos_t,
                sin_t,
                &p1,
                proj_w,
                1,
                heads,
                head_dim,
                vocab,
                bi.default_k_tile,
                solo_logits[s * vocab .. (s + 1) * vocab],
                solo_probs[s * vocab .. (s + 1) * vocab],
            );
            const arg = try bi.argmaxExact(solo_logits[s * vocab .. (s + 1) * vocab]);
            solo_toks[s] = arg.index;
            const kv_dig = try bi.digestKvPrefix(solo_probs[s * vocab .. (s + 1) * vocab]);
            solo_recs[s] = .{
                .stream_id = 1000 + s,
                .steps = 1,
                .vocab = vocab,
                .logits = solo_logits[s * vocab .. (s + 1) * vocab],
                .sampled_tokens = solo_toks[s .. s + 1],
                .kv_prefix_digest = kv_dig,
            };
        }

        // Run concurrent batch in BOTH reversed order and Fisher-Yates shuffled permutation.
        const perm = try gpa.alloc(usize, c_batch);
        defer gpa.free(perm);
        for (0..c_batch) |i| perm[i] = c_batch - 1 - i;

        var first_seal: [32]u8 = undefined;
        for (0..2) |round| {
            if (round == 1) {
                prng.random().shuffle(usize, perm);
            }
            const x_perm = try gpa.alloc(f32, c_batch * dim);
            defer gpa.free(x_perm);
            const p_perm = try gpa.alloc(usize, c_batch);
            defer gpa.free(p_perm);
            for (perm, 0..) |orig, dst_i| {
                @memcpy(x_perm[dst_i * dim .. (dst_i + 1) * dim], xs[orig * dim .. (orig + 1) * dim]);
                p_perm[dst_i] = pos[orig];
            }

            const conc_logits = try gpa.alloc(f32, c_batch * vocab);
            defer gpa.free(conc_logits);
            const conc_probs = try gpa.alloc(f32, c_batch * vocab);
            defer gpa.free(conc_probs);
            const conc_toks = try gpa.alloc(u32, c_batch);
            defer gpa.free(conc_toks);
            const conc_recs = try gpa.alloc(bi.StreamTranscript, c_batch);
            defer gpa.free(conc_recs);

            try runCanonicalBlock(
                gpa,
                x_perm,
                norm_w,
                cos_t,
                sin_t,
                p_perm,
                proj_w,
                c_batch,
                heads,
                head_dim,
                vocab,
                bi.default_k_tile,
                conc_logits,
                conc_probs,
            );
            for (perm, 0..) |orig, dst_i| {
                const row_l = conc_logits[dst_i * vocab .. (dst_i + 1) * vocab];
                const row_p = conc_probs[dst_i * vocab .. (dst_i + 1) * vocab];
                const arg = try bi.argmaxExact(row_l);
                conc_toks[dst_i] = arg.index;
                conc_recs[dst_i] = .{
                    .stream_id = 1000 + orig,
                    .steps = 1,
                    .vocab = vocab,
                    .logits = row_l,
                    .sampled_tokens = conc_toks[dst_i .. dst_i + 1],
                    .kv_prefix_digest = try bi.digestKvPrefix(row_p),
                };
            }

            const receipt = try bi.verifyBatchInvariant(gpa, solo_recs, conc_recs);
            try std.testing.expect(receipt.all_exact);
            try std.testing.expectEqual(@as(u32, 0), receipt.max_ulp_diff);
            try std.testing.expectEqual(@as(usize, 0), receipt.bit_mismatches);
            try std.testing.expectEqual(@as(usize, 0), receipt.argmax_mismatches);
            try std.testing.expectEqual(@as(usize, 0), receipt.token_mismatches);
            try std.testing.expectEqual(@as(usize, 0), receipt.kv_digest_mismatches);
            try std.testing.expectEqual(c_batch, receipt.streams_checked);
            try std.testing.expectEqual(c_batch * vocab, receipt.logits_checked);
            try std.testing.expectEqual(@as(?u64, null), receipt.first_mismatch_stream);

            if (round == 0) {
                first_seal = receipt.transcript_sha256;
            } else {
                // SHA-256 transcript seal must be 100% invariant to concurrent batch permutation.
                try std.testing.expectEqualSlices(u8, &first_seal, &receipt.transcript_sha256);
            }
        }
    }
}

test "planted 1-ULP cross-stream bleed, token mismatch, sign-zero drift, and KV digest fault are caught" {
    const gpa = std.testing.allocator;
    const vocab: usize = 8;
    const base_logits = [_]f32{ -1.5, 0.25, 2.5, 2.4999998, -0.0, 0.0, 1.0, -3.0 };
    var bled_logits = base_logits;
    bled_logits[2] = try bi.perturbUlps(base_logits[2], -1);

    const tok_ok = [_]u32{2};
    const tok_bad = [_]u32{3};
    const kv_ok = try bi.digestKvPrefix(&base_logits);
    var kv_bad = kv_ok;
    kv_bad[31] ^= 0x01;

    const solo = [_]bi.StreamTranscript{
        .{ .stream_id = 10, .steps = 1, .vocab = vocab, .logits = &base_logits, .sampled_tokens = &tok_ok, .kv_prefix_digest = kv_ok },
        .{ .stream_id = 20, .steps = 1, .vocab = vocab, .logits = &base_logits, .sampled_tokens = &tok_ok, .kv_prefix_digest = kv_ok },
    };

    // 1) Planted 1-ULP logit bleed on stream 20 (passed first to verify canonical stream_id reporting).
    const conc_bleed = [_]bi.StreamTranscript{
        .{ .stream_id = 20, .steps = 1, .vocab = vocab, .logits = &bled_logits, .sampled_tokens = &tok_ok, .kv_prefix_digest = kv_ok },
        .{ .stream_id = 10, .steps = 1, .vocab = vocab, .logits = &base_logits, .sampled_tokens = &tok_ok, .kv_prefix_digest = kv_ok },
    };
    const r_bleed = try bi.verifyBatchInvariant(gpa, &solo, &conc_bleed);
    try std.testing.expect(!r_bleed.all_exact);
    try std.testing.expectEqual(@as(u32, 1), r_bleed.max_ulp_diff);
    try std.testing.expectEqual(@as(usize, 1), r_bleed.bit_mismatches);
    try std.testing.expectEqual(@as(?u64, 20), r_bleed.first_mismatch_stream);
    try std.testing.expectEqual(@as(?usize, 2), r_bleed.first_mismatch_pos);
    try std.testing.expectEqual(@as(?bi.MismatchKind, .logit_bits), r_bleed.first_mismatch_kind);

    // 2) Signed-zero flip (-0.0 -> +0.0) has ULP distance 0 yet is still caught as a bit mismatch.
    var sign_logits = base_logits;
    sign_logits[4] = 0.0;
    const conc_sign = [_]bi.StreamTranscript{
        .{ .stream_id = 10, .steps = 1, .vocab = vocab, .logits = &sign_logits, .sampled_tokens = &tok_ok, .kv_prefix_digest = kv_ok },
        .{ .stream_id = 20, .steps = 1, .vocab = vocab, .logits = &base_logits, .sampled_tokens = &tok_ok, .kv_prefix_digest = kv_ok },
    };
    const r_sign = try bi.verifyBatchInvariant(gpa, &solo, &conc_sign);
    try std.testing.expect(!r_sign.all_exact);
    try std.testing.expectEqual(@as(u32, 0), r_sign.max_ulp_diff);
    try std.testing.expectEqual(@as(usize, 1), r_sign.bit_mismatches);
    try std.testing.expectEqual(@as(usize, 1), r_sign.sign_zero_mismatches);

    // 3) Sampled token mismatch and KV digest mismatch are both caught cleanly.
    const conc_tok = [_]bi.StreamTranscript{
        .{ .stream_id = 10, .steps = 1, .vocab = vocab, .logits = &base_logits, .sampled_tokens = &tok_bad, .kv_prefix_digest = kv_bad },
        .{ .stream_id = 20, .steps = 1, .vocab = vocab, .logits = &base_logits, .sampled_tokens = &tok_ok, .kv_prefix_digest = kv_ok },
    };
    const r_tok = try bi.verifyBatchInvariant(gpa, &solo, &conc_tok);
    try std.testing.expect(!r_tok.all_exact);
    try std.testing.expectEqual(@as(usize, 1), r_tok.token_mismatches);
    try std.testing.expectEqual(@as(usize, 1), r_tok.kv_digest_mismatches);
}

test "argmaxExact enforces lowest-ID tie-break including -0.0 vs +0.0 and refuses NaN/Inf" {
    const tie_neg_pos = [_]f32{ -1.0, -0.0, 0.0, -2.0 };
    const r1 = try bi.argmaxExact(&tie_neg_pos);
    try std.testing.expectEqual(@as(u32, 1), r1.index);
    try std.testing.expectEqual(@as(u32, 0x8000_0000), r1.value_bits);

    const tie_pos_neg = [_]f32{ -1.0, 0.0, -0.0, -2.0 };
    const r2 = try bi.argmaxExact(&tie_pos_neg);
    try std.testing.expectEqual(@as(u32, 1), r2.index);
    try std.testing.expectEqual(@as(u32, 0x0000_0000), r2.value_bits);

    const tie_max = [_]f32{ 3.5, 7.25, 7.25, 7.25 };
    const r3 = try bi.argmaxExact(&tie_max);
    try std.testing.expectEqual(@as(u32, 1), r3.index);

    try std.testing.expectError(error.InvalidShape, bi.argmaxExact(&.{}));
    try std.testing.expectError(error.NonFiniteInput, bi.argmaxExact(&.{ 1.0, std.math.nan(f32), 2.0 }));
    try std.testing.expectError(error.NonFiniteInput, bi.argmaxExact(&.{ 1.0, std.math.inf(f32) }));
}

test "padded dummy slots with extreme finite values never contaminate active rows in batch GEMM" {
    const gpa = std.testing.allocator;
    const k_dim: usize = 35;
    const n_dim: usize = 11;

    var prng = std.Random.DefaultPrng.init(0x9ADD_1100);
    const a_solo = try gpa.alloc(f32, k_dim);
    defer gpa.free(a_solo);
    const b_t = try gpa.alloc(f32, n_dim * k_dim);
    defer gpa.free(b_t);
    fillDeterministic(&prng, a_solo, 1.5);
    fillDeterministic(&prng, b_t, 1.5);

    const y_solo = try gpa.alloc(f32, n_dim);
    defer gpa.free(y_solo);
    try bi.chunkedSplitKGemmBatch(a_solo, b_t, y_solo, 1, k_dim, n_dim, 8);

    // Pack active row at slot 13 of a 16-row batch surrounded by extreme finite padding values.
    const a_pad = try gpa.alloc(f32, 16 * k_dim);
    defer gpa.free(a_pad);
    for (a_pad, 0..) |*v, i| v.* = if ((i & 1) == 0) 1.0e12 else -1.0e12;
    @memcpy(a_pad[13 * k_dim .. 14 * k_dim], a_solo);

    const y_pad = try gpa.alloc(f32, 16 * n_dim);
    defer gpa.free(y_pad);
    try bi.chunkedSplitKGemmBatch(a_pad, b_t, y_pad, 16, k_dim, n_dim, 8);

    for (0..n_dim) |col| {
        try std.testing.expectEqual(
            @as(u32, @bitCast(y_solo[col])),
            @as(u32, @bitCast(y_pad[13 * n_dim + col])),
        );
    }
}

test "fail-closed guards: NaN/Inf, overflow, aliasing, bad permutations, and OOM unwind" {
    const gpa = std.testing.allocator;

    // Non-finite inputs and overflow fail closed across all canonical primitives.
    var out4: [4]f32 = @splat(0.0);
    const w4 = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    const nan4 = [_]f32{ 1.0, std.math.nan(f32), 2.0, 3.0 };
    try std.testing.expectError(error.NonFiniteInput, bi.pairwiseSumStrict(&nan4));
    try std.testing.expectError(error.NonFiniteInput, bi.rmsnormBatch(&nan4, &w4, &out4, 1, 4, 1e-5));
    try std.testing.expectError(error.NonFiniteInput, bi.softmaxBatch(&nan4, &out4, 1, 4));

    const huge4 = [_]f32{ 3.0e38, 3.0e38, 3.0e38, 3.0e38 };
    try std.testing.expectError(error.NonFiniteOutput, bi.pairwiseSumStrict(&huge4));
    try std.testing.expectError(error.NonFiniteOutput, bi.rmsnormBatch(&huge4, &w4, &out4, 1, 4, 1e-5));
    // Variance overflow (mean_sq + eps -> +Inf) must NOT silently yield inv_rms = 0.0.
    const huge1 = [_]f32{1.8e19};
    var out1: [1]f32 = @splat(0.0);
    try std.testing.expectError(error.NonFiniteOutput, bi.rmsnormBatch(&huge1, &.{1.0}, &out1, 1, 1, 1.0e38));
    try std.testing.expectError(error.NonFiniteOutput, bi.chunkedSplitKGemmBatch(&huge4, &huge4, &out1, 1, 4, 1, 4));

    // Invalid epsilon, invalid batch size, aliasing, and invalid permutations.
    try std.testing.expectError(error.InvalidEpsilon, bi.rmsnormBatch(&w4, &w4, &out4, 1, 4, 0.0));
    try std.testing.expectError(error.InvalidBatchSize, bi.softmaxBatch(&w4, &out4, 65, 4));
    var aliased = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    try std.testing.expectError(error.AliasedBuffers, bi.softmaxBatch(&aliased, &aliased, 1, 4));

    const kv = try bi.digestKvPrefix(&w4);
    const t0 = bi.StreamTranscript{ .stream_id = 1, .steps = 1, .vocab = 4, .logits = &w4, .sampled_tokens = &.{0}, .kv_prefix_digest = kv };
    const t1 = bi.StreamTranscript{ .stream_id = 2, .steps = 1, .vocab = 4, .logits = &w4, .sampled_tokens = &.{0}, .kv_prefix_digest = kv };
    try std.testing.expectError(error.PermutationInvalid, bi.verifyBatchInvariant(gpa, &.{ t0, t0 }, &.{ t0, t1 }));
    try std.testing.expectError(error.PermutationInvalid, bi.verifyBatchInvariant(gpa, &.{t0}, &.{t1}));
    try std.testing.expectError(error.StreamCountMismatch, bi.verifyBatchInvariant(gpa, &.{t0}, &.{ t0, t1 }));

    // Exhaustive OOM unwind on verifyBatchInvariant.
    const OomProbe = struct {
        fn run(a: std.mem.Allocator) !void {
            const d = try bi.digestKvPrefix(&w4);
            const s0 = bi.StreamTranscript{ .stream_id = 1, .steps = 1, .vocab = 4, .logits = &w4, .sampled_tokens = &.{0}, .kv_prefix_digest = d };
            const s1 = bi.StreamTranscript{ .stream_id = 2, .steps = 1, .vocab = 4, .logits = &w4, .sampled_tokens = &.{0}, .kv_prefix_digest = d };
            const r = try bi.verifyBatchInvariant(a, &.{ s0, s1 }, &.{ s1, s0 });
            try std.testing.expect(r.all_exact);
        }
    };
    try std.testing.checkAllAllocationFailures(gpa, OomProbe.run, .{});
}
