//! Adversarial host tests for exact FP64 sampled block/tree verification, batch invariance and OOM unwind.
const std = @import("std");
const testing = std.testing;
const bv = @import("block_verify.zig");
const batch = @import("batch_verify.zig");

fn drawCategorical(probs: []const f64, rng: *bv.DeterministicRng) !u32 {
    var sum: f64 = 0.0;
    for (probs) |p| sum += p;
    return bv.sampleFromWeightsF64(probs, sum, rng.nextUniformF64());
}

test "exact analytical and empirical chi-square parity recovers p_target for linear and tree verification" {
    const a = testing.allocator;
    const logits = [_]f32{ 1.4, 0.2, -0.5, 0.9 };
    const draft_f32 = [_]f32{ 0.55, 0.25, 0.15, 0.05 };
    const sampling = bv.SamplingConfig{ .temperature = 0.8 };

    var p_target: [4]f64 = undefined;
    try bv.logitsToProbsF64(a, &logits, sampling, &p_target);
    var p_draft: [4]f64 = undefined;
    try bv.validateAndNormalizeDraftProbsF64(&draft_f32, 0, &p_draft);

    var res: [4]f64 = undefined;
    const z = try bv.computeResidualF64(&p_target, &p_draft, &res);
    try testing.expect(z > 0.0);
    for (0..4) |v| {
        const accept_mass = @min(p_target[v], p_draft[v]);
        const reject_mass = z * (res[v] / z);
        try testing.expectApproxEqAbs(p_target[v], accept_mass + reject_mass, 1e-15);
    }

    const trials: usize = 40_000;
    const target_rows = [_][]const f32{ &logits, &logits };
    const draft_rows = [_][]const f32{&draft_f32};
    var draft_rng = bv.DeterministicRng.init(0x1111_2222_3333_4444);
    var verify_rng = bv.DeterministicRng.init(0x5555_6666_7777_8888);
    var linear_counts = [_]usize{ 0, 0, 0, 0 };

    for (0..trials) |_| {
        const d_tok = try drawCategorical(&p_draft, &draft_rng);
        const d_arr = [_]u32{d_tok};
        const out = try bv.verifyLinearBlock(a, .{
            .draft_tokens = &d_arr,
            .target_logits = &target_rows,
            .draft_probs = &draft_rows,
        }, sampling, verify_rng);
        verify_rng = out.rng_after;
        const emitted = if (out.accepted_len > 0) out.accepted_tokens[0] else out.bonus_token;
        linear_counts[emitted] += 1;
    }

    var chi2_linear: f64 = 0.0;
    for (0..4) |v| {
        const expected = @as(f64, @floatFromInt(trials)) * p_target[v];
        const diff = @as(f64, @floatFromInt(linear_counts[v])) - expected;
        chi2_linear += (diff * diff) / expected;
    }
    try testing.expect(chi2_linear < 16.0);

    const draft_b_f32 = [_]f32{ 0.10, 0.45, 0.35, 0.10 };
    var p_draft_b: [4]f64 = undefined;
    try bv.validateAndNormalizeDraftProbsF64(&draft_b_f32, 0, &p_draft_b);
    const tree_targets = [_][]const f32{ &logits, &logits, &logits };
    const tree_drafts = [_][]const f32{ &draft_f32, &draft_b_f32 };
    var tree_counts = [_]usize{ 0, 0, 0, 0 };

    for (0..trials) |_| {
        const d0 = try drawCategorical(&p_draft, &draft_rng);
        const d1 = try drawCategorical(&p_draft_b, &draft_rng);
        const nodes = [_]bv.TreeNode{
            .{ .token = d0, .parent = -1 },
            .{ .token = d1, .parent = -1 },
        };
        const out = try bv.verifyTreeBlock(a, .{
            .nodes = &nodes,
            .target_logits = &tree_targets,
            .draft_probs = &tree_drafts,
        }, sampling, verify_rng);
        verify_rng = out.rng_after;
        const emitted = if (out.accepted_len > 0) out.accepted_tokens[0] else out.bonus_token;
        tree_counts[emitted] += 1;
    }

    var chi2_tree: f64 = 0.0;
    for (0..4) |v| {
        const expected = @as(f64, @floatFromInt(trials)) * p_target[v];
        const diff = @as(f64, @floatFromInt(tree_counts[v])) - expected;
        chi2_tree += (diff * diff) / expected;
    }
    try testing.expect(chi2_tree < 16.0);
}

test "greedy fast-path preserves exact lowest-token-ID tie-breaking including -0.0 and +0.0" {
    const a = testing.allocator;
    const neg_zero: f32 = -0.0;
    const pos_zero: f32 = 0.0;

    try testing.expectEqual(@as(u32, 0), try bv.greedyArgmaxF64(&.{ neg_zero, pos_zero }));
    try testing.expectEqual(@as(u32, 0), try bv.greedyArgmaxF64(&.{ pos_zero, neg_zero }));
    try testing.expectEqual(@as(u32, 1), try bv.greedyArgmaxF64(&.{ -1.0, neg_zero, pos_zero }));
    try testing.expectEqual(@as(u32, 0), try bv.greedyArgmaxF64(&.{ 3.25, 3.25, 3.25 }));

    const row0 = [_]f32{ -1.0, neg_zero, pos_zero, -2.0 };
    const row1 = [_]f32{ 2.0, 2.0, 1.0, -5.0 };
    const row2 = [_]f32{ -3.0, -2.0, 5.0, 5.0 };
    const targets = [_][]const f32{ &row0, &row1, &row2 };
    const greedy = bv.SamplingConfig{ .temperature = 0.0 };
    const seed_rng = bv.DeterministicRng.init(0xdeadbeef);

    const out_accept = try bv.verifyLinearBlock(a, .{
        .draft_tokens = &.{ 1, 0 },
        .target_logits = &targets,
    }, greedy, seed_rng);
    try testing.expectEqualSlices(u32, &.{ 1, 0 }, out_accept.acceptedSlice());
    try testing.expectEqual(@as(u32, 2), out_accept.bonus_token);
    try testing.expectEqual(@as(?usize, null), out_accept.rejected_at);
    try testing.expectEqual(@as(u64, 0), out_accept.rng_after.draws);
    try testing.expectEqual(seed_rng.state, out_accept.rng_after.state);

    const out_reject = try bv.verifyLinearBlock(a, .{
        .draft_tokens = &.{ 1, 3 },
        .target_logits = &targets,
    }, greedy, seed_rng);
    try testing.expectEqualSlices(u32, &.{1}, out_reject.acceptedSlice());
    try testing.expectEqual(@as(u32, 0), out_reject.bonus_token);
    try testing.expectEqual(@as(?usize, 1), out_reject.rejected_at);
}

test "strict FP64 tight-margin 1e-12 stability, zero-mass rejection and max block length 64" {
    const u_lo: f64 = 0.5 - 1e-12;
    const u_hi: f64 = 0.5 + 1e-12;
    try testing.expect(try bv.acceptStepF64(0.25, 0.5, u_lo));
    try testing.expect(!(try bv.acceptStepF64(0.25, 0.5, u_hi)));
    try testing.expect(!(try bv.acceptStepF64(0.25, 0.5, 0.5)));

    try testing.expect(try bv.acceptStepF64(0.25, 0.5 - 1e-12, 0.5));
    try testing.expect(!(try bv.acceptStepF64(0.25, 0.5 + 1e-12, 0.5)));

    try testing.expect(!(try bv.acceptStepF64(0.0, 0.5, 0.0)));
    const max_u: f64 = 1.0 - (1.0 / 9007199254740992.0);
    try testing.expect(try bv.acceptStepF64(0.25, 0.25, max_u));

    const p_t_row = [_]f64{ 0.5, 0.5 };
    const p_d_row = [_]f64{ 0.5, 0.5 };
    var draft_tokens: [bv.max_block_len]u32 = undefined;
    var targets: [bv.max_block_len + 1][]const f64 = undefined;
    var drafts: [bv.max_block_len][]const f64 = undefined;
    for (0..bv.max_block_len) |i| {
        draft_tokens[i] = @intCast(i & 1);
        targets[i] = &p_t_row;
        drafts[i] = &p_d_row;
    }
    targets[bv.max_block_len] = &p_t_row;

    var scratch: [2]f64 = undefined;
    const out = try bv.verifyLinearProbsF64(&draft_tokens, &targets, &drafts, bv.DeterministicRng.init(42), &scratch);
    try testing.expectEqual(bv.max_block_len, out.accepted_len);
    try testing.expectEqual(@as(?usize, null), out.rejected_at);
    try testing.expectEqual(@as(u64, bv.max_block_len + 1), out.rng_after.draws);
}

test "multi-branch tree verification, non-topological ordering and linear equivalence" {
    const a = testing.allocator;
    const sampling = bv.SamplingConfig{ .temperature = 1.0, .top_k = 2 };

    const t_root = [_]f32{ -40.0, 20.0, -40.0, -40.0 };
    const t_after_n0 = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    const t_after_n1 = [_]f32{ -40.0, -40.0, -40.0, 20.0 };
    const t_after_n2 = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    const t_after_n3 = [_]f32{ 20.0, -40.0, -40.0, -40.0 };
    const t_after_n4 = [_]f32{ -40.0, -40.0, 20.0, -40.0 };

    const uniform = [_]f32{ 0.25, 0.25, 0.25, 0.25 };
    const nodes = [_]bv.TreeNode{
        .{ .token = 0, .parent = -1 },
        .{ .token = 1, .parent = -1 },
        .{ .token = 2, .parent = 1 },
        .{ .token = 3, .parent = 1 },
        .{ .token = 0, .parent = 3 },
    };
    const targets = [_][]const f32{ &t_root, &t_after_n0, &t_after_n1, &t_after_n2, &t_after_n3, &t_after_n4 };
    const drafts = [_][]const f32{ &uniform, &uniform, &uniform, &uniform, &uniform };

    const out = try bv.verifyTreeBlock(a, .{
        .nodes = &nodes,
        .target_logits = &targets,
        .draft_probs = &drafts,
    }, sampling, bv.DeterministicRng.init(99));
    try testing.expectEqualSlices(u32, &.{ 1, 3, 0 }, out.acceptedSlice());
    try testing.expectEqualSlices(u32, &.{ 1, 3, 4 }, out.acceptedNodesSlice());
    try testing.expectEqual(@as(u32, 2), out.bonus_token);
    try testing.expectEqual(@as(?usize, null), out.rejected_at);

    const reordered_nodes = [_]bv.TreeNode{
        .{ .token = 0, .parent = 1 },
        .{ .token = 1, .parent = -1 },
    };
    const reordered_targets = [_][]const f32{ &t_root, &t_after_n4, &t_after_n3 };
    const reordered_drafts = [_][]const f32{ &uniform, &uniform };
    const reordered_out = try bv.verifyTreeBlock(a, .{
        .nodes = &reordered_nodes,
        .target_logits = &reordered_targets,
        .draft_probs = &reordered_drafts,
    }, sampling, bv.DeterministicRng.init(101));
    try testing.expectEqualSlices(u32, &.{ 1, 0 }, reordered_out.acceptedSlice());
    try testing.expectEqualSlices(u32, &.{ 1, 0 }, reordered_out.acceptedNodesSlice());
    try testing.expectEqual(@as(u32, 2), reordered_out.bonus_token);

    const lin_targets = [_][]const f32{ &t_root, &t_after_n1, &t_after_n3 };
    const lin_drafts = [_][]const f32{ &uniform, &uniform };
    const lin_out = try bv.verifyLinearBlock(a, .{
        .draft_tokens = &.{ 1, 3 },
        .target_logits = &lin_targets,
        .draft_probs = &lin_drafts,
    }, .{ .temperature = 0.9, .top_p = 0.95 }, bv.DeterministicRng.init(777));
    const tree_eq = try bv.verifyTreeBlock(a, .{
        .nodes = &.{
            .{ .token = 1, .parent = -1 },
            .{ .token = 3, .parent = 0 },
        },
        .target_logits = &lin_targets,
        .draft_probs = &lin_drafts,
    }, .{ .temperature = 0.9, .top_p = 0.95 }, bv.DeterministicRng.init(777));
    try testing.expect(bv.VerifyOutcome.eql(lin_out, tree_eq));
}

test "batch verification is bit-for-bit invariant across c=1, c=8 and stream permutations" {
    const a = testing.allocator;
    const l0 = [_]f32{ 1.5, 0.7, -0.3, 0.2, -1.1 };
    const l1 = [_]f32{ -0.4, 2.1, 0.8, 0.1, 0.5 };
    const l2 = [_]f32{ 0.3, -0.2, 1.9, 1.4, -0.7 };
    const l3 = [_]f32{ -0.9, 0.4, 0.6, 2.3, 0.2 };
    const l4 = [_]f32{ 0.1, 0.2, -0.5, 0.9, 1.8 };
    const q0 = [_]f32{ 0.40, 0.25, 0.15, 0.12, 0.08 };
    const q1 = [_]f32{ 0.10, 0.50, 0.20, 0.10, 0.10 };
    const q2 = [_]f32{ 0.15, 0.15, 0.45, 0.15, 0.10 };
    const q3 = [_]f32{ 0.20, 0.20, 0.20, 0.20, 0.20 };

    const t2 = [_][]const f32{ &l0, &l1 };
    const t3 = [_][]const f32{ &l1, &l2, &l3 };
    const t4 = [_][]const f32{ &l0, &l2, &l3, &l4 };
    const t5 = [_][]const f32{ &l2, &l3, &l0, &l1, &l4 };
    const d1 = [_][]const f32{&q0};
    const d2 = [_][]const f32{ &q1, &q2 };
    const d3 = [_][]const f32{ &q0, &q2, &q3 };
    const d4 = [_][]const f32{ &q2, &q3, &q0, &q1 };

    const tree_nodes = [_]bv.TreeNode{
        .{ .token = 1, .parent = -1 },
        .{ .token = 2, .parent = -1 },
        .{ .token = 3, .parent = 0 },
    };

    const requests = [_]batch.StreamRequest{
        .{
            .stream_id = 10,
            .rng = bv.DeterministicRng.fromStreamStep(0xabc, 10, 0),
            .sampling = .{ .temperature = 0.0 },
            .block = .{ .linear = .{ .draft_tokens = &.{0}, .target_logits = &t2 } },
        },
        .{
            .stream_id = 20,
            .rng = bv.DeterministicRng.fromStreamStep(0xabc, 20, 1),
            .sampling = .{ .temperature = 0.6, .top_k = 3 },
            .block = .{ .linear = .{ .draft_tokens = &.{ 1, 2 }, .target_logits = &t3, .draft_probs = &d2 } },
        },
        .{
            .stream_id = 30,
            .rng = bv.DeterministicRng.fromStreamStep(0xabc, 30, 2),
            .sampling = .{ .temperature = 1.0, .top_p = 0.85 },
            .block = .{ .linear = .{ .draft_tokens = &.{ 0, 2, 3 }, .target_logits = &t4, .draft_probs = &d3 } },
        },
        .{
            .stream_id = 40,
            .rng = bv.DeterministicRng.fromStreamStep(0xabc, 40, 3),
            .sampling = .{ .temperature = 1.2, .min_p = 0.15 },
            .block = .{ .linear = .{ .draft_tokens = &.{ 2, 3, 0, 1 }, .target_logits = &t5, .draft_probs = &d4 } },
        },
        .{
            .stream_id = 50,
            .rng = bv.DeterministicRng.fromStreamStep(0xabc, 50, 4),
            .sampling = .{ .temperature = 0.85, .top_k = 4, .top_p = 0.9, .min_p = 0.05 },
            .block = .{ .tree = .{ .nodes = &tree_nodes, .target_logits = &t4, .draft_probs = &d3 } },
        },
        .{
            .stream_id = 60,
            .rng = bv.DeterministicRng.fromStreamStep(0xabc, 60, 5),
            .sampling = .{ .temperature = 0.7 },
            .block = .{ .linear = .{ .draft_tokens = &.{0}, .target_logits = &t2, .draft_probs = &d1 } },
        },
        .{
            .stream_id = 70,
            .rng = bv.DeterministicRng.fromStreamStep(0xabc, 70, 6),
            .sampling = .{ .temperature = 0.0 },
            .block = .{ .tree = .{ .nodes = &tree_nodes, .target_logits = &t4 } },
        },
        .{
            .stream_id = 80,
            .rng = bv.DeterministicRng.fromStreamStep(0xabc, 80, 7),
            .sampling = .{ .temperature = 1.5, .top_k = 2, .top_p = 0.8 },
            .block = .{ .linear = .{ .draft_tokens = &.{ 1, 2 }, .target_logits = &t3, .draft_probs = &d2 } },
        },
    };

    var single_outcomes: [8]batch.StreamOutcome = undefined;
    for (requests, 0..) |req, i| {
        single_outcomes[i] = try batch.verifySingleStream(a, req);
    }

    const perms = [_][8]usize{
        .{ 0, 1, 2, 3, 4, 5, 6, 7 },
        .{ 7, 6, 5, 4, 3, 2, 1, 0 },
        .{ 5, 2, 7, 0, 4, 1, 6, 3 },
    };
    for (perms) |perm| {
        var permuted: [8]batch.StreamRequest = undefined;
        for (perm, 0..) |src_idx, dst_idx| permuted[dst_idx] = requests[src_idx];
        var res = try batch.verifyBatch(a, &permuted);
        defer res.deinit(a);
        try testing.expectEqual(@as(usize, 8), res.outcomes.len);
        for (single_outcomes) |expected| {
            const found = res.findByStreamId(expected.stream_id) orelse return error.TestUnexpectedResult;
            try testing.expect(batch.StreamOutcome.eql(expected, found));
        }
    }
}

test "fail-closed refusals on NaN/Inf logits, invalid drafts, cycles, OOB tokens and invalid batches" {
    const a = testing.allocator;
    const ok_row = [_]f32{ 1.0, 0.5, -0.5 };
    const nan_row = [_]f32{ 1.0, std.math.nan(f32), 0.0 };
    const inf_row = [_]f32{ 1.0, std.math.inf(f32), 0.0 };
    const ninf_row = [_]f32{ 1.0, -std.math.inf(f32), 0.0 };
    const ok_q = [_]f32{ 0.5, 0.3, 0.2 };
    const zero_tok_q = [_]f32{ 0.0, 0.6, 0.4 };
    const neg_q = [_]f32{ -0.1, 0.6, 0.5 };
    const unnorm_q = [_]f32{ 0.2, 0.2, 0.2 };
    const rng = bv.DeterministicRng.init(1);
    const s1 = bv.SamplingConfig{ .temperature = 1.0 };

    try testing.expectError(error.EmptyVocab, bv.greedyArgmaxF64(&.{}));
    try testing.expectError(error.NonFiniteLogit, bv.greedyArgmaxF64(&nan_row));
    try testing.expectError(error.NonFiniteLogit, bv.greedyArgmaxF64(&inf_row));
    try testing.expectError(error.NonFiniteLogit, bv.greedyArgmaxF64(&ninf_row));

    try testing.expectError(error.InvalidSamplingConfig, bv.validateSampling(.{ .temperature = -0.1 }));
    try testing.expectError(error.InvalidSamplingConfig, bv.validateSampling(.{ .temperature = std.math.nan(f32) }));
    try testing.expectError(error.InvalidSamplingConfig, bv.validateSampling(.{ .top_p = 0.0 }));
    try testing.expectError(error.InvalidSamplingConfig, bv.validateSampling(.{ .top_p = 1.1 }));
    try testing.expectError(error.InvalidSamplingConfig, bv.validateSampling(.{ .min_p = -0.01 }));
    try testing.expectError(error.InvalidSamplingConfig, bv.validateSampling(.{ .min_p = 1.01 }));

    const bad_nan_targets = [_][]const f32{ &ok_row, &nan_row };
    const good_drafts = [_][]const f32{&ok_q};
    try testing.expectError(
        error.NonFiniteLogit,
        bv.verifyLinearBlock(a, .{ .draft_tokens = &.{0}, .target_logits = &bad_nan_targets, .draft_probs = &good_drafts }, s1, rng),
    );
    try testing.expectError(
        error.MissingDraftDistribution,
        bv.verifyLinearBlock(a, .{ .draft_tokens = &.{0}, .target_logits = &.{ &ok_row, &ok_row } }, s1, rng),
    );
    try testing.expectError(
        error.ZeroMassDraftToken,
        bv.verifyLinearBlock(a, .{ .draft_tokens = &.{0}, .target_logits = &.{ &ok_row, &ok_row }, .draft_probs = &.{&zero_tok_q} }, s1, rng),
    );
    try testing.expectError(
        error.InvalidDraftDistribution,
        bv.verifyLinearBlock(a, .{ .draft_tokens = &.{1}, .target_logits = &.{ &ok_row, &ok_row }, .draft_probs = &.{&neg_q} }, s1, rng),
    );
    try testing.expectError(
        error.InvalidDraftDistribution,
        bv.verifyLinearBlock(a, .{ .draft_tokens = &.{1}, .target_logits = &.{ &ok_row, &ok_row }, .draft_probs = &.{&unnorm_q} }, s1, rng),
    );
    try testing.expectError(
        error.TokenOutOfRange,
        bv.verifyLinearBlock(a, .{ .draft_tokens = &.{3}, .target_logits = &.{ &ok_row, &ok_row }, .draft_probs = &good_drafts }, s1, rng),
    );
    try testing.expectError(
        error.InvalidBlockLength,
        bv.verifyLinearBlock(a, .{ .draft_tokens = &.{}, .target_logits = &.{&ok_row} }, s1, rng),
    );

    var oversize_toks: [bv.max_block_len + 1]u32 = @splat(0);
    try testing.expectError(
        error.InvalidBlockLength,
        bv.verifyLinearBlock(a, .{ .draft_tokens = &oversize_toks, .target_logits = &.{&ok_row} }, s1, rng),
    );

    try testing.expectError(error.InvalidParentIndex, bv.validateTreeTopology(&.{.{ .token = 0, .parent = -2 }}, 3));
    try testing.expectError(error.InvalidParentIndex, bv.validateTreeTopology(&.{.{ .token = 0, .parent = 1 }}, 3));
    try testing.expectError(error.TreeCycleDetected, bv.validateTreeTopology(&.{.{ .token = 0, .parent = 0 }}, 3));
    try testing.expectError(
        error.TreeCycleDetected,
        bv.validateTreeTopology(&.{ .{ .token = 0, .parent = 1 }, .{ .token = 1, .parent = 0 } }, 3),
    );
    try testing.expectError(
        error.TreeCycleDetected,
        bv.validateTreeTopology(&.{ .{ .token = 0, .parent = -1 }, .{ .token = 1, .parent = 2 }, .{ .token = 2, .parent = 1 } }, 3),
    );

    try testing.expectError(error.EmptyBatch, batch.verifyBatch(a, &.{}));
    const single_req = batch.StreamRequest{
        .stream_id = 7,
        .rng = rng,
        .sampling = .{ .temperature = 0.0 },
        .block = .{ .linear = .{ .draft_tokens = &.{0}, .target_logits = &.{ &ok_row, &ok_row } } },
    };
    try testing.expectError(error.DuplicateStreamId, batch.verifyBatch(a, &.{ single_req, single_req }));
    var over_batch: [batch.max_batch_streams + 1]batch.StreamRequest = undefined;
    for (&over_batch, 0..) |*slot, i| {
        slot.* = single_req;
        slot.stream_id = i;
    }
    try testing.expectError(error.BatchTooLarge, batch.verifyBatch(a, &over_batch));
}

fn oomExercise(allocator: std.mem.Allocator) !void {
    const l0 = [_]f32{ 1.2, 0.8, 0.3, -0.4 };
    const l1 = [_]f32{ -0.2, 1.6, 0.5, 0.1 };
    const l2 = [_]f32{ 0.4, 0.1, 1.4, -0.8 };
    const l3 = [_]f32{ 0.0, 0.2, 0.3, 1.1 };
    const q0 = [_]f32{ 0.4, 0.3, 0.2, 0.1 };
    const q1 = [_]f32{ 0.1, 0.5, 0.2, 0.2 };
    const q2 = [_]f32{ 0.25, 0.25, 0.25, 0.25 };

    const targets = [_][]const f32{ &l0, &l1, &l2, &l3 };
    const drafts = [_][]const f32{ &q0, &q1, &q2 };
    const nodes = [_]bv.TreeNode{
        .{ .token = 0, .parent = -1 },
        .{ .token = 1, .parent = -1 },
        .{ .token = 2, .parent = 0 },
    };

    const reqs = [_]batch.StreamRequest{
        .{
            .stream_id = 1,
            .rng = bv.DeterministicRng.init(11),
            .sampling = .{ .temperature = 0.8, .top_k = 3, .top_p = 0.9, .min_p = 0.1 },
            .block = .{ .linear = .{ .draft_tokens = &.{ 0, 1, 2 }, .target_logits = &targets, .draft_probs = &drafts } },
        },
        .{
            .stream_id = 2,
            .rng = bv.DeterministicRng.init(22),
            .sampling = .{ .temperature = 1.1, .top_k = 2, .top_p = 0.85 },
            .block = .{ .tree = .{ .nodes = &nodes, .target_logits = &targets, .draft_probs = &drafts } },
        },
    };
    var res = try batch.verifyBatch(allocator, &reqs);
    defer res.deinit(allocator);
    try testing.expectEqual(@as(usize, 2), res.outcomes.len);
}

test "zero-leak OOM unwind across linear, tree and multi-stream batch verification" {
    try testing.checkAllAllocationFailures(testing.allocator, oomExercise, .{});
}
