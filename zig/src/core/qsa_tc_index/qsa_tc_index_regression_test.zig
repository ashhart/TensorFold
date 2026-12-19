//! Regression tests for ReleaseSafe extreme-usize dispatch bounds and skip-path pooled-key contract.
const std = @import("std");
const qsa = @import("root.zig");

const sentinel_bits: u32 = 0xDEAD_BEEF;

fn fillSentinel(buf: []f32) void {
    const s: f32 = @bitCast(sentinel_bits);
    for (buf) |*v| v.* = s;
}

test "planDispatch handles extreme usize rows, cmax, bm, and bn without ReleaseSafe overflow" {
    const max_u = std.math.maxInt(usize);
    const big_bm = max_u - (max_u % qsa.mma_m);

    // Scalar skip branch with rows == maxInt(usize) must compute grid_m without overflowing rows + 7.
    const p_scalar_skip = try qsa.planDispatch(.{
        .rows = max_u,
        .pos0 = 0,
        .nb = 1,
        .ratio = 4,
        .top = max_u,
    });
    try std.testing.expectEqual(qsa.DispatchKind.scalar_default, p_scalar_skip.dispatch);
    try std.testing.expect(p_scalar_skip.skip);
    try std.testing.expectEqual(@as(usize, 1 + (max_u - 1) / 8), p_scalar_skip.grid_m);
    try std.testing.expectEqual(@as(usize, 0), p_scalar_skip.grid_n);

    // Scalar non-skip branch with cmax == maxInt(usize) must compute grid_n without overflowing cmax + 255.
    const p_scalar_huge = try qsa.planDispatch(.{
        .rows = max_u,
        .pos0 = 0,
        .nb = max_u,
        .ratio = 1,
        .top = 0,
        .tc_opt_in = false,
    });
    try std.testing.expectEqual(qsa.DispatchKind.scalar_default, p_scalar_huge.dispatch);
    try std.testing.expect(!p_scalar_huge.skip);
    try std.testing.expectEqual(@as(usize, 1 + (max_u - 1) / 256), p_scalar_huge.grid_n);

    // TC MMA with huge bm (aligned to mma_m) and bn = 8 must compute grid_m == 1 cleanly without overflow.
    const p_big_bm = try qsa.planDispatch(.{
        .rows = 32,
        .pos0 = 32768,
        .nb = 16384,
        .tc_opt_in = true,
        .bm = big_bm,
        .bn = qsa.mma_n,
        .stages = 1,
    });
    try std.testing.expectEqual(qsa.DispatchKind.tc_mma, p_big_bm.dispatch);
    try std.testing.expectEqual(@as(usize, 1), p_big_bm.grid_m);
    try std.testing.expectEqual(big_bm / qsa.mma_m, p_big_bm.warps_per_cta);

    // TC MMA with huge bm and bn == 256 overflows warp_tiles and must fail closed with DimensionOverflow.
    try std.testing.expectError(error.DimensionOverflow, qsa.planDispatch(.{
        .rows = 32,
        .pos0 = 32768,
        .nb = 16384,
        .tc_opt_in = true,
        .bm = big_bm,
        .bn = 256,
        .stages = 1,
        .smem_limit_bytes = max_u,
    }));

    // TC MMA with cmax == maxInt(usize) must compute grid_n without overflowing cmax + bn - 1.
    const p_huge_cmax = try qsa.planDispatch(.{
        .rows = max_u,
        .pos0 = 0,
        .nb = max_u,
        .ratio = 1,
        .top = 0,
        .tc_opt_in = true,
        .bm = qsa.default_bm,
        .bn = qsa.default_bn,
        .stages = 1,
    });
    try std.testing.expectEqual(qsa.DispatchKind.tc_mma, p_huge_cmax.dispatch);
    try std.testing.expectEqual(@as(usize, 1 + (max_u - 1) / qsa.default_bm), p_huge_cmax.grid_m);
    try std.testing.expectEqual(@as(usize, 1 + (max_u - 1) / qsa.default_bn), p_huge_cmax.grid_n);

    // Executing scoreTcMmaReference with bm == big_bm must not overflow r0 + plan.bm in ReleaseSafe.
    const gpa = std.testing.allocator;
    const rows: usize = 16;
    const hi: usize = qsa.default_heads;
    const ratio: usize = 4;
    const top: usize = 2;
    const pos0: usize = 12;
    const cmax = try qsa.completeBlocks(pos0, rows - 1, ratio);
    const iq = try gpa.alloc(u16, rows * hi * qsa.head_dim);
    defer gpa.free(iq);
    const pooled = try gpa.alloc(u16, cmax * qsa.head_dim);
    defer gpa.free(pooled);
    const sc_scalar = try gpa.alloc(f32, rows * cmax);
    defer gpa.free(sc_scalar);
    const sc_tc = try gpa.alloc(f32, rows * cmax);
    defer gpa.free(sc_tc);
    for (iq) |*v| v.* = qsa.f32ToBf16Rne(0.5);
    for (pooled) |*v| v.* = qsa.f32ToBf16Rne(1.0);
    fillSentinel(sc_scalar);
    fillSentinel(sc_tc);

    try qsa.scoreScalarBitExact(iq, pooled, sc_scalar, rows, hi, cmax, pos0, ratio, top, null);
    const plan_run = try qsa.scoreTcMmaReference(iq, pooled, sc_tc, .{
        .rows = rows,
        .pos0 = pos0,
        .nb = cmax,
        .ratio = ratio,
        .top = top,
        .hi = hi,
        .tc_opt_in = true,
        .min_rows_for_tc = 1,
        .bm = big_bm,
        .bn = qsa.mma_n,
        .stages = 1,
    }, null, .k16_fma);
    try std.testing.expectEqual(qsa.DispatchKind.tc_mma, plan_run.dispatch);
    const st = try qsa.compareScores(sc_scalar, sc_tc, rows, cmax, pos0, ratio, top);
    try std.testing.expectEqual(@as(u32, 0), st.max_ulp);
}

test "skip-path scoring with 0 < cmax <= top accepts empty pooled buffer and leaves sentinel untouched" {
    const gpa = std.testing.allocator;
    const rows: usize = 8;
    const hi: usize = qsa.default_heads;
    const ratio: usize = 4;
    const top: usize = 4;
    const pos0: usize = 0;
    const cmax = try qsa.completeBlocks(pos0, rows - 1, ratio);
    try std.testing.expect(cmax > 0 and cmax <= top);

    // nb < cmax is explicitly permitted on the skip path, and pooled is empty because no keys are read.
    const nb: usize = 1;
    const iq = try gpa.alloc(u16, rows * hi * qsa.head_dim);
    defer gpa.free(iq);
    for (iq) |*v| v.* = qsa.f32ToBf16Rne(1.0);

    const sc = try gpa.alloc(f32, rows * nb);
    defer gpa.free(sc);
    const empty_pooled: []const u16 = &.{};

    fillSentinel(sc);
    try qsa.scoreScalarBitExact(iq, empty_pooled, sc, rows, hi, nb, pos0, ratio, top, null);
    try std.testing.expectEqual(rows * nb, try qsa.verifyMaskedUntouched(sc, rows, nb, pos0, ratio, top, sentinel_bits));

    fillSentinel(sc);
    const cfg: qsa.Config = .{
        .rows = rows,
        .pos0 = pos0,
        .nb = nb,
        .ratio = ratio,
        .top = top,
        .hi = hi,
        .tc_opt_in = true,
        .min_rows_for_tc = 1,
    };
    const plan = try qsa.scoreTcMmaReference(iq, empty_pooled, sc, cfg, null, .k16_fma);
    try std.testing.expect(plan.skip);
    try std.testing.expectEqual(qsa.DispatchKind.scalar_default, plan.dispatch);
    try std.testing.expectEqual(rows * nb, try qsa.verifyMaskedUntouched(sc, rows, nb, pos0, ratio, top, sentinel_bits));

    fillSentinel(sc);
    try qsa.scoreF64Reference(iq, empty_pooled, sc, rows, hi, nb, pos0, ratio, top, null);
    try std.testing.expectEqual(rows * nb, try qsa.verifyMaskedUntouched(sc, rows, nb, pos0, ratio, top, sentinel_bits));

    // Invalid page-table geometry must still fail closed on the skip path even with empty pooled buffer.
    const pt = [_]i32{0};
    try std.testing.expectError(error.PageTableInvalid, qsa.scoreScalarBitExact(iq, empty_pooled, sc, rows, hi, nb, pos0, ratio, top, .{
        .pt = &pt,
        .page_stride_elems = 512,
        .page_tokens = 6,
    }));
}
