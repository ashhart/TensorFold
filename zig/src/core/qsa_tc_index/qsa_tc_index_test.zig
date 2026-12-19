//! Adversarial host tests for QSA BF16 MMA indexer scoring, tile planner, paged parity, and fail-closed guards.
const std = @import("std");
const qsa = @import("root.zig");

const sentinel_bits: u32 = 0xDEAD_BEEF;

fn makeDeterministicBf16(prng: *std.Random.DefaultPrng, out: []u16, scale: f32) void {
    const rand = prng.random();
    for (out) |*dst| {
        const raw: i32 = rand.intRangeAtMost(i32, -64, 64);
        const v: f32 = (@as(f32, @floatFromInt(raw)) / 64.0) * scale;
        dst.* = qsa.f32ToBf16Rne(v);
    }
}

fn fillSentinel(buf: []f32) void {
    const s: f32 = @bitCast(sentinel_bits);
    for (buf) |*v| v.* = s;
}

test "BF16 RNE conversion handles ties-to-even, signed zero, overflow, Inf, and quietens NaN" {
    try std.testing.expectEqual(@as(u16, 0x0000), qsa.f32ToBf16Rne(0.0));
    try std.testing.expectEqual(@as(u16, 0x8000), qsa.f32ToBf16Rne(-0.0));
    try std.testing.expectEqual(@as(u16, 0x3F80), qsa.f32ToBf16Rne(@bitCast(@as(u32, 0x3F80_8000))));
    try std.testing.expectEqual(@as(u16, 0x3F82), qsa.f32ToBf16Rne(@bitCast(@as(u32, 0x3F81_8000))));
    try std.testing.expectEqual(@as(u16, 0x7F80), qsa.f32ToBf16Rne(@bitCast(@as(u32, 0x7F7F_FFFF))));
    try std.testing.expectEqual(@as(u16, 0xFF80), qsa.f32ToBf16Rne(@bitCast(@as(u32, 0xFF7F_FFFF))));
    try std.testing.expectEqual(@as(u16, 0x7F80), qsa.f32ToBf16Rne(std.math.inf(f32)));
    try std.testing.expectEqual(@as(u16, 0xFF80), qsa.f32ToBf16Rne(-std.math.inf(f32)));
    const snan_bf = qsa.f32ToBf16Rne(@bitCast(@as(u32, 0x7F80_0001)));
    try std.testing.expect(!qsa.isFiniteBf16(snan_bf));
    try std.testing.expect((snan_bf & 0x0040) != 0);
}

test "qsa_tile Stack + rev5 matches 32-lane warp_sum butterfly at 0 ULP across adversarial vectors" {
    var prng = std.Random.DefaultPrng.init(0x51A7_10120);
    var q: [qsa.head_dim]u16 = undefined;
    var k: [qsa.head_dim]u16 = undefined;

    for (0..64) |trial| {
        const scale: f32 = switch (trial % 4) {
            0 => 1.0,
            1 => 128.0,
            2 => 1.0e-18,
            else => 32.0,
        };
        makeDeterministicBf16(&prng, &q, scale);
        makeDeterministicBf16(&prng, &k, scale);
        if (trial == 0) {
            // Exact cancellation stress: alternating large +1024 and -1024 terms with tiny tail.
            for (0..qsa.head_dim) |i| {
                q[i] = qsa.f32ToBf16Rne(if ((i & 1) == 0) 1024.0 else -1024.0);
                k[i] = qsa.f32ToBf16Rne(1.0);
            }
            q[127] = qsa.f32ToBf16Rne(0.125);
        } else if (trial == 1) {
            // Signed-zero lanes mixed with subnormals.
            for (0..qsa.head_dim) |i| {
                q[i] = if ((i & 1) == 0) 0x8000 else 0x0001;
                k[i] = if ((i & 2) == 0) 0x0000 else 0x3F80;
            }
        }
        const s_stack = try qsa.dotScalarStack(&q, &k);
        const s_warp = try qsa.dotWarpSumButterfly(&q, &k);
        try std.testing.expectEqual(@as(u32, @bitCast(s_warp)), @as(u32, @bitCast(s_stack)));
    }
}

test "exact-representable BF16 inputs achieve 0-ULP parity across scalar, TC MMA, and f64" {
    const gpa = std.testing.allocator;
    const rows: usize = 33;
    const hi: usize = qsa.default_heads;
    const ratio: usize = 4;
    const top: usize = 4;
    const pos0: usize = 12;
    const cmax = try qsa.completeBlocks(pos0, rows - 1, ratio);
    const nb: usize = cmax + 5;

    const iq = try gpa.alloc(u16, rows * hi * qsa.head_dim);
    defer gpa.free(iq);
    const pooled = try gpa.alloc(u16, cmax * qsa.head_dim);
    defer gpa.free(pooled);

    // Small dyadic values (-1.5..+1.5 in steps of 0.5): 128-element dots are exact in FP32 regardless of order.
    var prng = std.Random.DefaultPrng.init(0xD1AD_10120);
    const vals = [_]f32{ -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5 };
    for (iq) |*x| x.* = qsa.f32ToBf16Rne(vals[prng.random().uintLessThan(usize, vals.len)]);
    for (pooled) |*x| x.* = qsa.f32ToBf16Rne(vals[prng.random().uintLessThan(usize, vals.len)]);

    const sc_scalar = try gpa.alloc(f32, rows * nb);
    defer gpa.free(sc_scalar);
    const sc_tc_fma = try gpa.alloc(f32, rows * nb);
    defer gpa.free(sc_tc_fma);
    const sc_tc_pair = try gpa.alloc(f32, rows * nb);
    defer gpa.free(sc_tc_pair);
    const sc_f64 = try gpa.alloc(f32, rows * nb);
    defer gpa.free(sc_f64);
    fillSentinel(sc_scalar);
    fillSentinel(sc_tc_fma);
    fillSentinel(sc_tc_pair);
    fillSentinel(sc_f64);

    try qsa.scoreScalarBitExact(iq, pooled, sc_scalar, rows, hi, nb, pos0, ratio, top, null);
    try qsa.scoreF64Reference(iq, pooled, sc_f64, rows, hi, nb, pos0, ratio, top, null);

    const cfg: qsa.Config = .{
        .rows = rows,
        .pos0 = pos0,
        .nb = nb,
        .ratio = ratio,
        .top = top,
        .hi = hi,
        .tc_opt_in = true,
        .min_rows_for_tc = 16,
    };
    const plan_fma = try qsa.scoreTcMmaReference(iq, pooled, sc_tc_fma, cfg, null, .k16_fma);
    const plan_pair = try qsa.scoreTcMmaReference(iq, pooled, sc_tc_pair, cfg, null, .k16_pairwise);
    try std.testing.expectEqual(qsa.DispatchKind.tc_mma, plan_fma.dispatch);
    try std.testing.expectEqual(qsa.DispatchKind.tc_mma, plan_pair.dispatch);

    const st_fma = try qsa.compareScores(sc_scalar, sc_tc_fma, rows, nb, pos0, ratio, top);
    const st_pair = try qsa.compareScores(sc_scalar, sc_tc_pair, rows, nb, pos0, ratio, top);
    const st_f64 = try qsa.compareScores(sc_f64, sc_tc_fma, rows, nb, pos0, ratio, top);
    try std.testing.expect(st_fma.checked_cells > 0);
    // Scalar and both TC MMA variants match at 0 ULP; f64 uses 53-bit sqrt(128) so final division is <= 1 ULP.
    try std.testing.expectEqual(@as(u32, 0), st_fma.max_ulp);
    try std.testing.expectEqual(@as(u32, 0), st_pair.max_ulp);
    try std.testing.expect(st_f64.max_ulp <= 1);

    // Every masked cell (rows with complete <= top or blocks b >= complete) must keep exact sentinel bits.
    const m_scalar = try qsa.verifyMaskedUntouched(sc_scalar, rows, nb, pos0, ratio, top, sentinel_bits);
    const m_tc = try qsa.verifyMaskedUntouched(sc_tc_fma, rows, nb, pos0, ratio, top, sentinel_bits);
    try std.testing.expectEqual(m_scalar, m_tc);
    try std.testing.expect(m_scalar > 0);
}

test "TC MMA is 0-ULP invariant across tile shapes (bm, bn, stages) and contiguous vs shuffled paged KV" {
    const gpa = std.testing.allocator;
    const rows: usize = 37;
    const hi: usize = qsa.default_heads;
    const ratio: usize = 4;
    const top: usize = 8;
    const pos0: usize = 25;
    const cmax = try qsa.completeBlocks(pos0, rows - 1, ratio);
    const nb: usize = cmax + 3;

    var prng = std.Random.DefaultPrng.init(0x711E_10120);
    const iq = try gpa.alloc(u16, rows * hi * qsa.head_dim);
    defer gpa.free(iq);
    const pooled = try gpa.alloc(u16, cmax * qsa.head_dim);
    defer gpa.free(pooled);
    makeDeterministicBf16(&prng, iq, 2.0);
    makeDeterministicBf16(&prng, pooled, 2.0);

    // Build a shuffled paged arena (page_tokens = 16 -> 4 pooled blocks/page, padded stride > 4*128).
    const page_tokens: usize = 16;
    const per_page = page_tokens / ratio;
    const num_pages = (cmax + per_page - 1) / per_page;
    const page_stride: usize = per_page * qsa.head_dim + 64;
    const arena_pages = num_pages + 2;
    const arena = try gpa.alloc(u16, arena_pages * page_stride);
    defer gpa.free(arena);
    // Fill unused arena slots with NaN to prove paged indexing never reads past valid block rows.
    for (arena) |*v| v.* = 0x7FC0;

    const pt = try gpa.alloc(i32, num_pages);
    defer gpa.free(pt);
    for (0..num_pages) |p| {
        pt[p] = @intCast(arena_pages - 1 - p);
    }
    const page_table: qsa.PageTable = .{
        .pt = pt,
        .page_stride_elems = page_stride,
        .page_tokens = page_tokens,
    };
    for (0..cmax) |b| {
        const dst_off = try qsa.pooledRowOffset(b, ratio, arena.len, page_table);
        @memcpy(arena[dst_off .. dst_off + qsa.head_dim], pooled[b * qsa.head_dim .. (b + 1) * qsa.head_dim]);
    }

    const sc_base = try gpa.alloc(f32, rows * nb);
    defer gpa.free(sc_base);
    fillSentinel(sc_base);
    const base_cfg: qsa.Config = .{
        .rows = rows,
        .pos0 = pos0,
        .nb = nb,
        .ratio = ratio,
        .top = top,
        .hi = hi,
        .tc_opt_in = true,
        .min_rows_for_tc = 1,
        .bm = 16,
        .bn = 8,
        .stages = 1,
    };
    _ = try qsa.scoreTcMmaReference(iq, pooled, sc_base, base_cfg, null, .k16_pairwise);

    const tile_cfgs = [_]struct { bm: usize, bn: usize, stages: usize, limit: usize }{
        .{ .bm = 32, .bn = 32, .stages = 2, .limit = qsa.smem_3cta_budget_bytes },
        .{ .bm = 32, .bn = 64, .stages = 1, .limit = qsa.smem_3cta_budget_bytes },
        .{ .bm = 64, .bn = 32, .stages = 2, .limit = qsa.smem_3cta_budget_bytes },
        .{ .bm = 64, .bn = 64, .stages = 2, .limit = qsa.smem_2cta_budget_bytes + 4096 },
    };
    const sc_alt = try gpa.alloc(f32, rows * nb);
    defer gpa.free(sc_alt);

    for (tile_cfgs) |tc| {
        fillSentinel(sc_alt);
        var cfg = base_cfg;
        cfg.bm = tc.bm;
        cfg.bn = tc.bn;
        cfg.stages = tc.stages;
        cfg.smem_limit_bytes = tc.limit;
        _ = try qsa.scoreTcMmaReference(iq, arena, sc_alt, cfg, page_table, .k16_pairwise);
        const st = try qsa.compareScores(sc_base, sc_alt, rows, nb, pos0, ratio, top);
        try std.testing.expectEqual(@as(u32, 0), st.max_ulp);
        _ = try qsa.verifyMaskedUntouched(sc_alt, rows, nb, pos0, ratio, top, sentinel_bits);
    }

    // Scalar contiguous vs scalar paged must also be 0-ULP bit-identical.
    const sc_sc_contig = try gpa.alloc(f32, rows * nb);
    defer gpa.free(sc_sc_contig);
    const sc_sc_paged = try gpa.alloc(f32, rows * nb);
    defer gpa.free(sc_sc_paged);
    fillSentinel(sc_sc_contig);
    fillSentinel(sc_sc_paged);
    try qsa.scoreScalarBitExact(iq, pooled, sc_sc_contig, rows, hi, nb, pos0, ratio, top, null);
    try qsa.scoreScalarBitExact(iq, arena, sc_sc_paged, rows, hi, nb, pos0, ratio, top, page_table);
    const st_sc = try qsa.compareScores(sc_sc_contig, sc_sc_paged, rows, nb, pos0, ratio, top);
    try std.testing.expectEqual(@as(u32, 0), st_sc.max_ulp);
}

test "FP32 accumulation bounds against f64 and deterministic top-K agreement with tie-breaking" {
    const gpa = std.testing.allocator;
    const rows: usize = 32;
    const hi: usize = qsa.default_heads;
    const ratio: usize = 4;
    const top: usize = 8;
    const pos0: usize = 64;
    const cmax = try qsa.completeBlocks(pos0, rows - 1, ratio);
    const nb: usize = cmax;

    var prng = std.Random.DefaultPrng.init(0xF640_10120);
    const iq = try gpa.alloc(u16, rows * hi * qsa.head_dim);
    defer gpa.free(iq);
    const pooled = try gpa.alloc(u16, cmax * qsa.head_dim);
    defer gpa.free(pooled);
    makeDeterministicBf16(&prng, iq, 3.0);
    makeDeterministicBf16(&prng, pooled, 3.0);

    // Plant 8 strongly aligned signal blocks so top-K winners are cleanly separated from noise.
    const planted = [_]usize{ 2, 5, 9, 11, 14, 17, 19, 21 };
    for (planted, 0..) |b, rank| {
        const strength: f32 = 4.0 - @as(f32, @floatFromInt(rank)) * 0.25;
        for (0..qsa.head_dim) |d| {
            pooled[b * qsa.head_dim + d] = qsa.f32ToBf16Rne(if ((d & 1) == 0) strength else -strength * 0.5);
        }
    }
    for (0..rows) |r| {
        for (0..hi) |h| {
            const base = (r * hi + h) * qsa.head_dim;
            for (0..qsa.head_dim) |d| {
                iq[base + d] = qsa.f32ToBf16Rne(if ((d & 1) == 0) 1.0 else -0.5);
            }
        }
    }

    const sc_scalar = try gpa.alloc(f32, rows * nb);
    defer gpa.free(sc_scalar);
    const sc_tc = try gpa.alloc(f32, rows * nb);
    defer gpa.free(sc_tc);
    const sc_f64 = try gpa.alloc(f32, rows * nb);
    defer gpa.free(sc_f64);
    fillSentinel(sc_scalar);
    fillSentinel(sc_tc);
    fillSentinel(sc_f64);

    try qsa.scoreScalarBitExact(iq, pooled, sc_scalar, rows, hi, nb, pos0, ratio, top, null);
    try qsa.scoreF64Reference(iq, pooled, sc_f64, rows, hi, nb, pos0, ratio, top, null);
    const cfg: qsa.Config = .{
        .rows = rows,
        .pos0 = pos0,
        .nb = nb,
        .ratio = ratio,
        .top = top,
        .hi = hi,
        .tc_opt_in = true,
    };
    _ = try qsa.scoreTcMmaReference(iq, pooled, sc_tc, cfg, null, .k16_fma);

    const vs_f64_scalar = try qsa.compareScores(sc_f64, sc_scalar, rows, nb, pos0, ratio, top);
    const vs_f64_tc = try qsa.compareScores(sc_f64, sc_tc, rows, nb, pos0, ratio, top);
    try std.testing.expect(vs_f64_scalar.max_rel_err < 1.0e-5);
    try std.testing.expect(vs_f64_tc.max_rel_err < 1.0e-5);

    // Check 100% top-8 rank & set agreement on the final row.
    const last_r = rows - 1;
    const comp = try qsa.completeBlocks(pos0, last_r, ratio);
    var top_scalar: [top]u32 = undefined;
    var top_tc: [top]u32 = undefined;
    try qsa.selectTopKBlocks(gpa, sc_scalar[last_r * nb ..], comp, top, &top_scalar);
    try qsa.selectTopKBlocks(gpa, sc_tc[last_r * nb ..], comp, top, &top_tc);
    const agr = try qsa.compareTopK(&top_scalar, &top_tc);
    try std.testing.expectEqual(top, agr.exact_rank_matches);
    try std.testing.expectEqual(top, agr.set_overlap);

    // Exact ascending-index tie-break check.
    const tied = [_]f32{ 5.0, 10.0, 10.0, 7.0, 10.0, 2.0 };
    var tied_out: [4]u32 = undefined;
    try qsa.selectTopKBlocks(gpa, &tied, tied.len, 4, &tied_out);
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 4, 3 }, &tied_out);
}

test "dispatch planner enforces default-off contract, SMEM carveouts, and overflow guards" {
    // Default tc_opt_in=false MUST select scalar_default even for large 32K prefill rows.
    const p_def = try qsa.planDispatch(.{
        .rows = 128,
        .pos0 = 32768,
        .nb = 16384,
        .ratio = 4,
        .top = 512,
    });
    try std.testing.expectEqual(qsa.DispatchKind.scalar_default, p_def.dispatch);
    try std.testing.expect(!p_def.skip);

    // Short rows below min_rows_for_tc fall back cleanly to scalar_default even when tc_opt_in=true.
    const p_short = try qsa.planDispatch(.{
        .rows = 16,
        .pos0 = 32768,
        .nb = 16384,
        .tc_opt_in = true,
        .min_rows_for_tc = 32,
    });
    try std.testing.expectEqual(qsa.DispatchKind.scalar_default, p_short.dispatch);

    // Context with cmax <= top sets skip=true and avoids TC launch.
    const p_skip = try qsa.planDispatch(.{
        .rows = 64,
        .pos0 = 0,
        .nb = 512,
        .ratio = 4,
        .top = 512,
        .tc_opt_in = true,
    });
    try std.testing.expectEqual(qsa.DispatchKind.scalar_default, p_skip.dispatch);
    try std.testing.expect(p_skip.skip);
    try std.testing.expectEqual(@as(usize, 0), p_skip.active_rows);

    // Valid opt-in 3-CTA SMEM budget: 2*32*128*2B = 16,384 B + 1,024 B reserve = 17,408 B <= 20,821 B.
    const p_tc = try qsa.planDispatch(.{
        .rows = 256,
        .pos0 = 65536,
        .nb = 65536,
        .ratio = 4,
        .top = 512,
        .tc_opt_in = true,
    });
    try std.testing.expectEqual(qsa.DispatchKind.tc_mma, p_tc.dispatch);
    try std.testing.expectEqual(@as(usize, 16_384), p_tc.key_smem_bytes);
    try std.testing.expectEqual(@as(usize, 17_408), p_tc.total_smem_bytes);
    try std.testing.expectEqual(@as(usize, 8), p_tc.grid_m);
    try std.testing.expectEqual((p_tc.cmax + 31) / 32, p_tc.grid_n);

    // Exceeding SMEM carveout (2 * 64 * 128 * 2 = 32,768 B + 1,024 B > 20,821 B) must fail closed.
    try std.testing.expectError(error.SmemBudgetExceeded, qsa.planDispatch(.{
        .rows = 64,
        .pos0 = 32768,
        .nb = 16384,
        .tc_opt_in = true,
        .bn = 64,
        .stages = 2,
        .smem_limit_bytes = qsa.smem_3cta_budget_bytes,
    }));

    // Invalid shapes, tile alignments, non-HI4 TC, and overflows must fail closed.
    try std.testing.expectError(error.InvalidShape, qsa.planDispatch(.{ .rows = 0, .pos0 = 0, .nb = 64 }));
    try std.testing.expectError(error.InvalidRatio, qsa.planDispatch(.{ .rows = 32, .pos0 = 0, .nb = 64, .ratio = 0 }));
    try std.testing.expectError(error.InvalidTileConfig, qsa.planDispatch(.{ .rows = 32, .pos0 = 32768, .nb = 16384, .bm = 24 }));
    try std.testing.expectError(error.InvalidTileConfig, qsa.planDispatch(.{ .rows = 32, .pos0 = 32768, .nb = 16384, .tc_opt_in = true, .hi = 2 }));
    try std.testing.expectError(error.DimensionOverflow, qsa.completeBlocks(std.math.maxInt(usize), 1, 4));
}

test "fail-closed non-finite inputs, dot overflow, invalid page tables, and top-K OOM unwind" {
    const gpa = std.testing.allocator;
    const rows: usize = 16;
    const hi: usize = qsa.default_heads;
    const ratio: usize = 4;
    const top: usize = 2;
    const pos0: usize = 8;
    const cmax = try qsa.completeBlocks(pos0, rows - 1, ratio);
    const nb: usize = cmax;

    const iq = try gpa.alloc(u16, rows * hi * qsa.head_dim);
    defer gpa.free(iq);
    const pooled = try gpa.alloc(u16, cmax * qsa.head_dim);
    defer gpa.free(pooled);
    const sc = try gpa.alloc(f32, rows * nb);
    defer gpa.free(sc);
    for (iq) |*v| v.* = qsa.f32ToBf16Rne(1.0);
    for (pooled) |*v| v.* = qsa.f32ToBf16Rne(1.0);

    const cfg: qsa.Config = .{
        .rows = rows,
        .pos0 = pos0,
        .nb = nb,
        .ratio = ratio,
        .top = top,
        .hi = hi,
        .tc_opt_in = true,
        .min_rows_for_tc = 1,
        .bm = 16,
        .bn = 8,
    };

    // NaN query must fail closed instead of silently clamping via max(NaN, 0) = 0.
    iq[3] = 0x7FC0;
    try std.testing.expectError(error.NonFiniteInput, qsa.scoreScalarBitExact(iq, pooled, sc, rows, hi, nb, pos0, ratio, top, null));
    try std.testing.expectError(error.NonFiniteInput, qsa.scoreTcMmaReference(iq, pooled, sc, cfg, null, .k16_fma));
    try std.testing.expectError(error.NonFiniteInput, qsa.scoreF64Reference(iq, pooled, sc, rows, hi, nb, pos0, ratio, top, null));
    iq[3] = qsa.f32ToBf16Rne(1.0);

    // -Inf pooled key must fail closed on all three paths.
    pooled[qsa.head_dim + 5] = 0xFF80;
    try std.testing.expectError(error.NonFiniteInput, qsa.scoreScalarBitExact(iq, pooled, sc, rows, hi, nb, pos0, ratio, top, null));
    try std.testing.expectError(error.NonFiniteInput, qsa.scoreTcMmaReference(iq, pooled, sc, cfg, null, .k16_pairwise));
    try std.testing.expectError(error.NonFiniteInput, qsa.scoreF64Reference(iq, pooled, sc, rows, hi, nb, pos0, ratio, top, null));

    // Finite BF16 inputs whose product overflows FP32 (0x7F7F ~ 3.39e38) fail closed with NonFiniteOutput.
    for (iq) |*v| v.* = 0x7F7F;
    for (pooled) |*v| v.* = 0x7F7F;
    try std.testing.expectError(error.NonFiniteOutput, qsa.scoreScalarBitExact(iq, pooled, sc, rows, hi, nb, pos0, ratio, top, null));
    try std.testing.expectError(error.NonFiniteOutput, qsa.scoreTcMmaReference(iq, pooled, sc, cfg, null, .k16_fma));
    try std.testing.expectError(error.NonFiniteOutput, qsa.scoreF64Reference(iq, pooled, sc, rows, hi, nb, pos0, ratio, top, null));

    // Negative page-table entry and invalid page_tokens % ratio != 0 must fail closed even at cmax == 0.
    const neg_pt = [_]i32{-1};
    try std.testing.expectError(error.PageTableInvalid, qsa.pooledRowOffset(0, 4, 1024, .{
        .pt = &neg_pt,
        .page_stride_elems = 512,
        .page_tokens = 16,
    }));
    const ok_pt = [_]i32{0};
    for (iq) |*v| v.* = qsa.f32ToBf16Rne(1.0);
    for (pooled) |*v| v.* = qsa.f32ToBf16Rne(1.0);
    try std.testing.expectError(error.PageTableInvalid, qsa.scoreScalarBitExact(iq, pooled, sc, 1, hi, nb, 0, 4, 2, .{
        .pt = &ok_pt,
        .page_stride_elems = 512,
        .page_tokens = 6,
    }));

    // OOM safety on selectTopKBlocks and NaN score refusal.
    const scores = [_]f32{ 1.0, 4.0, 2.0, 3.0, 5.0, 0.5 };
    const OomProbe = struct {
        fn run(a: std.mem.Allocator) !void {
            var out: [3]u32 = undefined;
            try qsa.selectTopKBlocks(a, &scores, scores.len, 3, &out);
        }
    };
    try std.testing.checkAllAllocationFailures(gpa, OomProbe.run, .{});

    var bad_scores = scores;
    bad_scores[2] = std.math.nan(f32);
    var bad_out: [3]u32 = undefined;
    try std.testing.expectError(error.NonFiniteInput, qsa.selectTopKBlocks(gpa, &bad_scores, bad_scores.len, 3, &bad_out));
    try std.testing.expectError(error.InvalidShape, qsa.compareTopK(&.{ 1, 1 }, &.{ 1, 2 }));
}
