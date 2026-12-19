//! Adversarial 0-ULP bit-exactness, transpose, fail-closed, and LJF planner tests.
const std = @import("std");
const sr = @import("root.zig");

fn expectF32BitsEqual(expected: f32, actual: f32) !void {
    try std.testing.expectEqual(@as(u32, @bitCast(expected)), @as(u32, @bitCast(actual)));
}

fn fillSparseActivations(
    rng: std.Random,
    buf: []f32,
    zero_pct: usize,
    cap: f32,
) void {
    for (buf, 0..) |*slot, i| {
        const roll = rng.uintLessThan(usize, 100);
        if (roll < zero_pct) {
            // Mix +0.0 and -0.0 to verify IEEE-754 signed-zero handling.
            slot.* = if ((i & 1) == 0) 0.0 else -0.0;
        } else {
            const raw = rng.float(f32) * (cap * 1.5);
            const v = sr.clampedRelu2(raw, cap) catch unreachable;
            slot.* = if (v == 0.0) 0.25 else v;
        }
    }
}

fn fillFiniteBf16Weights(rng: std.Random, weights: []u16) void {
    for (weights, 0..) |*w, i| {
        const mag = (rng.float(f32) * 2.0 - 1.0) * 3.5;
        w.* = switch (i % 19) {
            0 => 0x8000, // -0.0
            1 => 0x0000, // +0.0
            2 => 0x0001, // smallest positive BF16 subnormal
            3 => 0x8001, // smallest negative BF16 subnormal
            else => sr.f32ToBf16Rne(mag),
        };
    }
}

fn fillFiniteMxfp4Blocks(rng: std.Random, blocks: []sr.Mxfp4Block) void {
    for (blocks, 0..) |*blk, i| {
        for (&blk.packed_e2m1) |*b| {
            b.* = rng.int(u8);
        }
        // Keep UE8M0 scale in [120, 134] (finite powers of 2 from 2^-7 to 2^7).
        blk.scale_ue8m0 = @intCast(120 + (i % 15));
    }
}

test "clampedRelu2 handles zeros, cap, subnormals, overflow, and fail-closed non-finite" {
    try expectF32BitsEqual(0.0, try sr.clampedRelu2(-5.0, 7.0));
    try expectF32BitsEqual(0.0, try sr.clampedRelu2(-0.0, 7.0));
    try expectF32BitsEqual(0.0, try sr.clampedRelu2(0.0, 7.0));
    try expectF32BitsEqual(6.25, try sr.clampedRelu2(2.5, 7.0));
    try expectF32BitsEqual(49.0, try sr.clampedRelu2(7.0, 7.0));
    try expectF32BitsEqual(49.0, try sr.clampedRelu2(99.0, 7.0));
    try expectF32BitsEqual(0.0, try sr.clampedRelu2(3.0, 0.0));

    // Subnormal positive value squares cleanly to finite +0.0 without trapping.
    const tiny: f32 = @bitCast(@as(u32, 0x0000_0001));
    try expectF32BitsEqual(0.0, try sr.clampedRelu2(tiny, 7.0));

    // Non-finite activations and invalid caps fail closed.
    try std.testing.expectError(error.NonFiniteActivation, sr.clampedRelu2(std.math.nan(f32), 7.0));
    try std.testing.expectError(error.NonFiniteActivation, sr.clampedRelu2(std.math.inf(f32), 7.0));
    try std.testing.expectError(error.NonFiniteActivation, sr.clampedRelu2(-std.math.inf(f32), 7.0));
    try std.testing.expectError(error.InvalidCap, sr.clampedRelu2(1.0, -1.0));
    try std.testing.expectError(error.InvalidCap, sr.clampedRelu2(1.0, std.math.nan(f32)));
    try std.testing.expectError(error.InvalidCap, sr.clampedRelu2(1.0, std.math.inf(f32)));
    try std.testing.expectError(error.NonFiniteActivation, sr.clampedRelu2(1e25, 1e30));

    // Strong exception safety: applyClampedRelu2 leaves output untouched if any element is NaN.
    var out = [_]f32{ 11.0, 22.0, 33.0 };
    const bad = [_]f32{ 2.0, std.math.nan(f32), 3.0 };
    try std.testing.expectError(error.NonFiniteActivation, sr.applyClampedRelu2(&bad, 7.0, &out));
    try expectF32BitsEqual(11.0, out[0]);
    try expectF32BitsEqual(22.0, out[1]);
    try expectF32BitsEqual(33.0, out[2]);
}

test "active mask extraction preserves ascending order, sparsity telemetry, and rejects NaN/Inf" {
    const pre = [_]f32{ -3.0, -0.0, 0.0, 2.0, -1.5, 9.0, 0.0, 0.5 };
    var idx_buf: [8]u32 = @splat(99);
    var val_buf: [8]f32 = @splat(-1.0);
    const s = try sr.extractClampedRelu2Active(&pre, 7.0, &idx_buf, &val_buf);
    try std.testing.expectEqual(@as(u32, 8), s.total_dim);
    try std.testing.expectEqual(@as(u32, 3), s.active_count);
    try std.testing.expectEqual(@as(u32, 6250), s.sparsity_bps);
    try std.testing.expect(!s.has_nonfinite);
    try std.testing.expectEqualSlices(u32, &.{ 3, 5, 7 }, idx_buf[0..3]);
    try expectF32BitsEqual(4.0, val_buf[0]);
    try expectF32BitsEqual(49.0, val_buf[1]);
    try expectF32BitsEqual(0.25, val_buf[2]);

    // Too-small output buffer fails closed without partial writes.
    var small_idx = [_]u32{ 77, 88 };
    var small_val = [_]f32{ 1.0, 2.0 };
    try std.testing.expectError(
        error.OutputTooSmall,
        sr.extractClampedRelu2Active(&pre, 7.0, &small_idx, &small_val),
    );
    try std.testing.expectEqual(@as(u32, 77), small_idx[0]);

    // NaN and Inf activations are never silently skipped.
    const with_nan = [_]f32{ 0.0, std.math.nan(f32), 0.0, 1.0 };
    const stats = try sr.scanActiveStats(&with_nan);
    try std.testing.expect(stats.has_nonfinite);
    try std.testing.expectError(error.NonFiniteActivation, sr.extractActiveIndices(&with_nan, &idx_buf, &val_buf));
    const with_inf = [_]f32{ 0.0, -std.math.inf(f32), 0.0, 1.0 };
    try std.testing.expectError(error.NonFiniteActivation, sr.extractActiveIndices(&with_inf, &idx_buf, &val_buf));
}

test "in-place BF16 w2_col transpose round-trips memcmp-0 and matches tiled transpose" {
    const gpa = std.testing.allocator;
    const shapes = [_][2]usize{
        .{ 1, 1 },
        .{ 1, 17 },
        .{ 17, 1 },
        .{ 4, 4 },
        .{ 37, 53 },
        .{ 64, 64 },
        .{ 64, 256 },
        .{ 96, 128 },
    };
    for (shapes) |sh| {
        const out_dim = sh[0];
        const inter_dim = sh[1];
        const total = out_dim * inter_dim;
        const orig = try gpa.alloc(u16, total);
        defer gpa.free(orig);
        const work = try gpa.alloc(u16, total);
        defer gpa.free(work);
        const tiled = try gpa.alloc(u16, total);
        defer gpa.free(tiled);

        for (0..total) |i| {
            orig[i] = @truncate((i * 257 + 13) & 0xFFFF);
        }
        @memcpy(work, orig);

        try sr.transposeBf16Tiled(orig, tiled, out_dim, inter_dim, 16);
        try sr.transposeBf16InPlace(gpa, work, out_dim, inter_dim);
        try std.testing.expectEqualSlices(u16, tiled, work);

        // Verify contiguous column-major indexing: w2_col[k * out_dim + o] == orig[o * inter_dim + k].
        for (0..inter_dim) |k| {
            for (0..out_dim) |o| {
                try std.testing.expectEqual(orig[o * inter_dim + k], work[k * out_dim + o]);
            }
        }

        // Round-trip inverse transpose restores exact original bytes (memcmp == 0).
        try sr.transposeBf16InPlace(gpa, work, inter_dim, out_dim);
        try std.testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(orig), std.mem.sliceAsBytes(work)));
    }

    // Aliased buffers and invalid shapes fail closed.
    var small = [_]u16{ 1, 2, 3, 4 };
    try std.testing.expectError(error.AliasedBuffers, sr.transposeBf16Tiled(&small, &small, 2, 2, 2));
    try std.testing.expectError(error.InvalidShape, sr.transposeBf16InPlace(gpa, &small, 0, 4));
    try std.testing.expectError(error.BufferSizeMismatch, sr.transposeBf16InPlace(gpa, &small, 2, 3));
}

test "in-place MXFP4 block and split-plane transposes round-trip memcmp-0 and enforce alignment" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x72B0_F00D);
    const rng = prng.random();

    const out_dim: usize = 96; // 3 blocks of 32
    const inter_dim: usize = 19;
    const total_blocks = (out_dim / sr.mxfp4_group_size) * inter_dim;

    const orig = try gpa.alloc(sr.Mxfp4Block, total_blocks);
    defer gpa.free(orig);
    const work = try gpa.alloc(sr.Mxfp4Block, total_blocks);
    defer gpa.free(work);
    const tiled = try gpa.alloc(sr.Mxfp4Block, total_blocks);
    defer gpa.free(tiled);

    fillFiniteMxfp4Blocks(rng, orig);
    @memcpy(work, orig);

    try sr.transposeMxfp4BlocksTiled(orig, tiled, out_dim, inter_dim, 8);
    try sr.transposeMxfp4BlocksInPlace(gpa, work, out_dim, inter_dim);
    try std.testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(tiled), std.mem.sliceAsBytes(work)));

    try sr.transposeMxfp4BlocksInPlace(gpa, work, inter_dim * sr.mxfp4_group_size, out_dim / sr.mxfp4_group_size);
    try std.testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(orig), std.mem.sliceAsBytes(work)));

    // Split-plane transpose round-trips and stays atomic on OOM.
    const nib_orig = try gpa.alloc([sr.mxfp4_packed_bytes]u8, total_blocks);
    defer gpa.free(nib_orig);
    const sc_orig = try gpa.alloc(u8, total_blocks);
    defer gpa.free(sc_orig);
    const nib_work = try gpa.alloc([sr.mxfp4_packed_bytes]u8, total_blocks);
    defer gpa.free(nib_work);
    const sc_work = try gpa.alloc(u8, total_blocks);
    defer gpa.free(sc_work);
    for (orig, 0..) |blk, i| {
        nib_orig[i] = blk.packed_e2m1;
        sc_orig[i] = blk.scale_ue8m0;
    }
    @memcpy(nib_work, nib_orig);
    @memcpy(sc_work, sc_orig);

    try sr.transposeMxfp4SplitInPlace(gpa, nib_work, sc_work, out_dim, inter_dim);
    for (tiled, 0..) |blk, i| {
        try std.testing.expectEqualSlices(u8, &blk.packed_e2m1, &nib_work[i]);
        try std.testing.expectEqual(blk.scale_ue8m0, sc_work[i]);
    }

    // Misaligned out_dim (not a multiple of 32) fails closed.
    try std.testing.expectError(error.AlignmentError, sr.transposeMxfp4BlocksInPlace(gpa, work, 30, inter_dim));

    // UE8M0 scale=255 decodes strictly to NaN.
    var nan_blk = orig[0];
    nan_blk.scale_ue8m0 = 255;
    var dec: [sr.mxfp4_group_size]f32 = undefined;
    sr.decodeMxfp4Block(nan_blk, &dec);
    for (dec) |v| try std.testing.expect(std.math.isNan(v));
}

test "0-ULP bit-exact parity between dense and sparse zero-skipping BF16 FC2 across sparsity and batches" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x5A17_2026);
    const rng = prng.random();

    const out_dim: usize = 64;
    const inter_dim: usize = 128;
    const w2_row = try gpa.alloc(u16, out_dim * inter_dim);
    defer gpa.free(w2_row);
    const w2_c = try gpa.alloc(u16, out_dim * inter_dim);
    defer gpa.free(w2_c);
    fillFiniteBf16Weights(rng, w2_row);
    @memcpy(w2_c, w2_row);
    try sr.transposeBf16InPlace(gpa, w2_c, out_dim, inter_dim);

    const x = try gpa.alloc(f32, inter_dim);
    defer gpa.free(x);
    const y_dense = try gpa.alloc(f32, out_dim);
    defer gpa.free(y_dense);
    const y_sparse = try gpa.alloc(f32, out_dim);
    defer gpa.free(y_sparse);

    // Exhaustive sparsity sweep: 0%, 50%, 88%, 99%, and 100% zeros (mixing +0.0 and -0.0).
    const sparsities = [_]usize{ 0, 50, 88, 99, 100 };
    for (sparsities) |pct| {
        fillSparseActivations(rng, x, pct, 7.0);
        try sr.denseOrderedAccumBf16(x, w2_row, out_dim, inter_dim, y_dense);
        const sum = try sr.sparseOrderedAccumBf16(x, w2_c, out_dim, inter_dim, y_sparse);
        if (pct == 100) {
            try std.testing.expectEqual(@as(u32, 0), sum.active_count);
            try std.testing.expectEqual(@as(u32, 10000), sum.sparsity_bps);
        }
        for (0..out_dim) |o| {
            try expectF32BitsEqual(y_dense[o], y_sparse[o]);
        }
    }

    // Extreme dynamic range, subnormals, signed zeros, and exact cancellations (+v then -v).
    @memset(x, -0.0);
    x[3] = @bitCast(@as(u32, 0x0000_0001));
    x[17] = 1e12;
    x[18] = 1e12;
    x[40] = 1e-18;
    x[99] = 49.0;
    // Plant exact opposite weights at k=17 and k=18 for row 0 to test exact cancellation sign.
    w2_row[0 * inter_dim + 17] = sr.f32ToBf16Rne(2.0);
    w2_row[0 * inter_dim + 18] = sr.f32ToBf16Rne(-2.0);
    @memcpy(w2_c, w2_row);
    try sr.transposeBf16InPlace(gpa, w2_c, out_dim, inter_dim);

    try sr.denseOrderedAccumBf16(x, w2_row, out_dim, inter_dim, y_dense);
    _ = try sr.sparseOrderedAccumBf16(x, w2_c, out_dim, inter_dim, y_sparse);
    for (0..out_dim) |o| {
        try expectF32BitsEqual(y_dense[o], y_sparse[o]);
    }

    // Multi-token batches c = 1..8 match per-token dense oracle bit-for-bit.
    for (1..9) |batch_c| {
        const xb = try gpa.alloc(f32, batch_c * inter_dim);
        defer gpa.free(xb);
        const yb = try gpa.alloc(f32, batch_c * out_dim);
        defer gpa.free(yb);
        fillSparseActivations(rng, xb, 88, 7.0);
        _ = try sr.sparseOrderedBatchBf16(xb, w2_c, batch_c, out_dim, inter_dim, yb);
        for (0..batch_c) |t| {
            const xt = xb[t * inter_dim .. (t + 1) * inter_dim];
            const yt = yb[t * out_dim .. (t + 1) * out_dim];
            try sr.denseOrderedAccumBf16(xt, w2_row, out_dim, inter_dim, y_dense);
            for (0..out_dim) |o| {
                try expectF32BitsEqual(y_dense[o], yt[o]);
            }
        }
    }
}

test "0-ULP bit-exact parity between dense and sparse zero-skipping MXFP4 FC2" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x4F4B_E211);
    const rng = prng.random();

    const out_dim: usize = 64;
    const inter_dim: usize = 80;
    const out_blocks = out_dim / sr.mxfp4_group_size;
    const w_row = try gpa.alloc(sr.Mxfp4Block, out_blocks * inter_dim);
    defer gpa.free(w_row);
    const w_col = try gpa.alloc(sr.Mxfp4Block, out_blocks * inter_dim);
    defer gpa.free(w_col);
    fillFiniteMxfp4Blocks(rng, w_row);
    @memcpy(w_col, w_row);
    try sr.transposeMxfp4BlocksInPlace(gpa, w_col, out_dim, inter_dim);

    const x = try gpa.alloc(f32, inter_dim);
    defer gpa.free(x);
    const y_dense = try gpa.alloc(f32, out_dim);
    defer gpa.free(y_dense);
    const y_sparse = try gpa.alloc(f32, out_dim);
    defer gpa.free(y_sparse);

    for ([_]usize{ 0, 50, 88, 99, 100 }) |pct| {
        fillSparseActivations(rng, x, pct, 7.0);
        try sr.denseOrderedAccumMxfp4(x, w_row, out_dim, inter_dim, y_dense);
        _ = try sr.sparseOrderedAccumMxfp4(x, w_col, out_dim, inter_dim, y_sparse);
        for (0..out_dim) |o| {
            try expectF32BitsEqual(y_dense[o], y_sparse[o]);
        }
    }
}

test "fixed-radix 16-lane tree reduction is bit-exact deterministic across batches and runs" {
    const gpa = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x1616_72EE);
    const rng = prng.random();

    const out_dim: usize = 32;
    const inter_dim: usize = 160;
    const w_col = try gpa.alloc(u16, out_dim * inter_dim);
    defer gpa.free(w_col);
    fillFiniteBf16Weights(rng, w_col);

    const x = try gpa.alloc(f32, inter_dim);
    defer gpa.free(x);
    fillSparseActivations(rng, x, 75, 7.0);

    const y1 = try gpa.alloc(f32, out_dim);
    defer gpa.free(y1);
    const y2 = try gpa.alloc(f32, out_dim);
    defer gpa.free(y2);

    const s1 = try sr.sparseTreeAccumBf16(gpa, x, w_col, out_dim, inter_dim, sr.default_lane_radix, y1);
    const s2 = try sr.sparseTreeAccumBf16(gpa, x, w_col, out_dim, inter_dim, sr.default_lane_radix, y2);
    try std.testing.expectEqualDeep(s1, s2);
    for (0..out_dim) |o| {
        try expectF32BitsEqual(y1[o], y2[o]);
    }

    // Zero active inputs produce canonical +0.0 bits.
    @memset(x, -0.0);
    const s0 = try sr.sparseTreeAccumBf16(gpa, x, w_col, out_dim, inter_dim, sr.default_lane_radix, y1);
    try std.testing.expectEqual(@as(u32, 0), s0.active_count);
    for (0..out_dim) |o| try expectF32BitsEqual(0.0, y1[o]);

    // Non-power-of-two radix fails closed.
    try std.testing.expectError(
        error.InvalidShape,
        sr.sparseTreeAccumBf16(gpa, x, w_col, out_dim, inter_dim, 12, y1),
    );
}

test "zero-skipping FC2 fails closed on NaN/Inf weights even at zero-activation columns" {
    const gpa = std.testing.allocator;
    const out_dim: usize = 32;
    const inter_dim: usize = 16;

    const w_col = try gpa.alloc(u16, out_dim * inter_dim);
    defer gpa.free(w_col);
    @memset(w_col, sr.f32ToBf16Rne(1.0));

    var x: [inter_dim]f32 = @splat(0.0);
    x[5] = 2.0;
    var y: [out_dim]f32 = @splat(0.0);

    // Plant NaN BF16 weight at k=0 where x[0] == 0.0: must NOT silently skip.
    w_col[0 * out_dim + 7] = 0x7FC0;
    try std.testing.expectError(error.NonFiniteWeight, sr.sparseOrderedAccumBf16(&x, w_col, out_dim, inter_dim, &y));
    try std.testing.expectError(
        error.NonFiniteWeight,
        sr.sparseTreeAccumBf16(gpa, &x, w_col, out_dim, inter_dim, 16, &y),
    );

    // Plant +Inf BF16 weight at k=0 where x[0] == 0.0: must NOT silently skip.
    w_col[0 * out_dim + 7] = 0x7F80;
    try std.testing.expectError(error.NonFiniteWeight, sr.sparseOrderedAccumBf16(&x, w_col, out_dim, inter_dim, &y));

    // Plant NaN activation: must fail closed before skipping.
    w_col[0 * out_dim + 7] = sr.f32ToBf16Rne(1.0);
    x[2] = std.math.nan(f32);
    try std.testing.expectError(
        error.NonFiniteActivation,
        sr.sparseOrderedAccumBf16(&x, w_col, out_dim, inter_dim, &y),
    );

    // MXFP4 UE8M0 scale=255 (NaN) at zero-activation column k=0 must fail closed.
    const m_col = try gpa.alloc(sr.Mxfp4Block, (out_dim / sr.mxfp4_group_size) * inter_dim);
    defer gpa.free(m_col);
    for (m_col) |*blk| {
        blk.packed_e2m1 = @splat(0x22);
        blk.scale_ue8m0 = 127;
    }
    m_col[0].scale_ue8m0 = 255;
    x[2] = 0.0;
    try std.testing.expectError(error.NonFiniteWeight, sr.sparseOrderedAccumMxfp4(&x, m_col, out_dim, inter_dim, &y));
}

test "LJF grouped dispatch planner preserves conservation, ordering, merging, and OOM safety" {
    const gpa = std.testing.allocator;
    // 6 tokens, top_k=2 across 8 experts; counts: e3=4, e1=3, e5=2, e0=1, e2=1, e7=1.
    const routes = [_]u32{
        3, 1, // token 0
        3, 5, // token 1
        3, 1, // token 2
        1, 0, // token 3
        3, 2, // token 4
        5, 7, // token 5
    };
    var plan = try sr.planLjfGroups(gpa, 8, 6, 2, &routes, 3);
    defer plan.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 6), plan.jobs.len);
    try std.testing.expectEqual(@as(usize, 2), plan.heavy_count);
    try std.testing.expectEqual(@as(usize, 4), plan.merged_small_count);
    try std.testing.expectEqual(@as(usize, 12), plan.total_assignments);

    // Strict LJF descending count with ascending expert_id tie-breaks.
    const want_experts = [_]u32{ 3, 1, 5, 0, 2, 7 };
    const want_counts = [_]u32{ 4, 3, 2, 1, 1, 1 };
    var sum_tokens: usize = 0;
    for (plan.jobs, 0..) |job, i| {
        try std.testing.expectEqual(want_experts[i], job.expert_id);
        try std.testing.expectEqual(want_counts[i], job.token_count);
        try std.testing.expectEqual(job.token_count < 3, job.merged_small);
        sum_tokens += job.token_count;
    }
    try std.testing.expectEqual(plan.total_assignments, sum_tokens);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 4 }, plan.jobTokens(plan.heavyJobs()[0]));
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 3 }, plan.jobTokens(plan.heavyJobs()[1]));
    try std.testing.expectEqualSlices(u32, &.{ 1, 5 }, plan.jobTokens(plan.mergedSmallJobs()[0]));

    // Validation refusals: out-of-range expert, duplicate route on one token, zero config.
    const bad_oob = [_]u32{ 0, 8 };
    try std.testing.expectError(error.ExpertOutOfRange, sr.planLjfGroups(gpa, 8, 1, 2, &bad_oob, 2));
    const bad_dup = [_]u32{ 3, 3 };
    try std.testing.expectError(error.DuplicateExpertRoute, sr.planLjfGroups(gpa, 8, 1, 2, &bad_dup, 2));
    try std.testing.expectError(error.InvalidPlanConfig, sr.planLjfGroups(gpa, 8, 0, 2, &.{}, 2));
    try std.testing.expectError(error.InvalidPlanConfig, sr.planLjfGroups(gpa, 8, 1, 2, &bad_dup, 0));

    // OOM unwind checks across planLjfGroups and in-place transpose.
    const OomProbe = struct {
        fn runPlan(a: std.mem.Allocator) !void {
            var p = try sr.planLjfGroups(a, 8, 6, 2, &routes, 3);
            p.deinit(a);
        }
        fn runTranspose(a: std.mem.Allocator) !void {
            var buf = [_]u16{ 1, 2, 3, 4, 5, 6 };
            try sr.transposeBf16InPlace(a, &buf, 2, 3);
        }
        fn runSplitTranspose(a: std.mem.Allocator) !void {
            var nibs: [6][sr.mxfp4_packed_bytes]u8 = @splat(@splat(0x12));
            var scs = [_]u8{ 127, 128, 129, 130, 131, 132 };
            try sr.transposeMxfp4SplitInPlace(a, &nibs, &scs, 64, 3);
        }
    };
    try std.testing.checkAllAllocationFailures(gpa, OomProbe.runPlan, .{});
    try std.testing.checkAllAllocationFailures(gpa, OomProbe.runTranspose, .{});
    try std.testing.checkAllAllocationFailures(gpa, OomProbe.runSplitTranspose, .{});
}

test "MXFP4 scale=253/254 finite nibbles match dense 0-ULP while overflowing nibbles fail closed" {
    const gpa = std.testing.allocator;
    const out_dim: usize = 32;
    const inter_dim: usize = 4;

    // Exhaustive agreement between hasNonFiniteMxfp4 and decodeMxfp4Block across boundary scales and nibbles.
    for ([_]u8{ 252, 253, 254, 255 }) |scale| {
        for (0..16) |nib_u| {
            const nib: u8 = @intCast(nib_u);
            for ([_]u8{ nib, nib << 4 }) |packed_byte| {
                var blk: sr.Mxfp4Block = .{ .packed_e2m1 = @splat(0), .scale_ue8m0 = scale };
                blk.packed_e2m1[15] = packed_byte;
                var decoded: [sr.mxfp4_group_size]f32 = undefined;
                sr.decodeMxfp4Block(blk, &decoded);
                var any_nonfinite = false;
                for (decoded) |v| {
                    if (!std.math.isFinite(v)) any_nonfinite = true;
                }
                try std.testing.expectEqual(any_nonfinite, sr.w2_col.hasNonFiniteMxfp4(&.{blk}));
            }
        }
    }

    // Finite boundary cases: scale=254 with |v| <= 1.5 (nibbles 0..3, 8..11) and scale=253 with |v| <= 3.0.
    const x = [_]f32{ 0.0, 1.0e-38, 0.0, -1.0e-38 };
    const finite_cases = [_]struct { scale: u8, bytes: [sr.mxfp4_packed_bytes]u8 }{
        .{
            .scale = 254,
            .bytes = .{ 0x10, 0x32, 0x98, 0xBA, 0x21, 0xB3, 0x03, 0x8B, 0x30, 0x12, 0xA9, 0x8A, 0x23, 0x91, 0xB0, 0x3B },
        },
        .{
            .scale = 253,
            .bytes = .{ 0x10, 0x32, 0x54, 0x98, 0xBA, 0xDC, 0x55, 0xDD, 0x45, 0xCD, 0x05, 0x8D, 0x24, 0xAC, 0x35, 0xBD },
        },
    };
    for (finite_cases) |fc| {
        const w_row = try gpa.alloc(sr.Mxfp4Block, inter_dim);
        defer gpa.free(w_row);
        const w_col = try gpa.alloc(sr.Mxfp4Block, inter_dim);
        defer gpa.free(w_col);
        for (0..inter_dim) |k| {
            w_row[k] = .{ .packed_e2m1 = fc.bytes, .scale_ue8m0 = fc.scale };
        }
        try sr.transposeMxfp4BlocksTiled(w_row, w_col, out_dim, inter_dim, 4);
        try std.testing.expect(!sr.w2_col.hasNonFiniteMxfp4(w_row));
        try std.testing.expect(!sr.w2_col.hasNonFiniteMxfp4(w_col));

        var y_dense: [out_dim]f32 = @splat(0.0);
        var y_sparse: [out_dim]f32 = @splat(0.0);
        try sr.denseOrderedAccumMxfp4(&x, w_row, out_dim, inter_dim, &y_dense);
        _ = try sr.sparseOrderedAccumMxfp4(&x, w_col, out_dim, inter_dim, &y_sparse);
        for (0..out_dim) |o| {
            try std.testing.expectEqual(@as(u32, @bitCast(y_dense[o])), @as(u32, @bitCast(y_sparse[o])));
        }
    }

    // Overflowing nibbles (+/-2..6 at scale=254, +/-4..6 at scale=253) at k=0 (x[0]==0) fail closed on both paths.
    const bad_cases = [_]struct { scale: u8, byte: u8 }{
        .{ .scale = 254, .byte = 0x04 },
        .{ .scale = 254, .byte = 0xC0 },
        .{ .scale = 254, .byte = 0x70 },
        .{ .scale = 253, .byte = 0x06 },
        .{ .scale = 253, .byte = 0xE0 },
        .{ .scale = 253, .byte = 0xF0 },
    };
    for (bad_cases) |bc| {
        var w_row: [inter_dim]sr.Mxfp4Block = undefined;
        var w_col: [inter_dim]sr.Mxfp4Block = undefined;
        for (0..inter_dim) |k| {
            w_row[k] = .{ .packed_e2m1 = @splat(0x22), .scale_ue8m0 = 127 };
        }
        w_row[0] = .{ .packed_e2m1 = @splat(0), .scale_ue8m0 = bc.scale };
        w_row[0].packed_e2m1[7] = bc.byte;
        try sr.transposeMxfp4BlocksTiled(&w_row, &w_col, out_dim, inter_dim, 4);

        var y: [out_dim]f32 = @splat(0.0);
        try std.testing.expect(sr.w2_col.hasNonFiniteMxfp4(&w_row));
        try std.testing.expect(sr.w2_col.hasNonFiniteMxfp4(&w_col));
        try std.testing.expectError(
            error.NonFiniteWeight,
            sr.denseOrderedAccumMxfp4(&x, &w_row, out_dim, inter_dim, &y),
        );
        try std.testing.expectError(
            error.NonFiniteWeight,
            sr.sparseOrderedAccumMxfp4(&x, &w_col, out_dim, inter_dim, &y),
        );
    }
}
