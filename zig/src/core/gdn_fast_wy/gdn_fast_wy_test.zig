const std = @import("std");
const gwy = @import("root.zig");

fn lcgNext(state: *u64) f32 {
    state.* = state.* *% 6364136223846793005 +% 1442695040888963407;
    const top: i32 = @intCast((state.* >> 40) & 0x00ffffff);
    return (@as(f32, @floatFromInt(top)) / 8388608.0) - 1.0;
}

fn fillDeterministicProblem(
    seed: u64,
    seq_len: usize,
    dk: usize,
    dv: usize,
    g_min: f32,
    g_max: f32,
    beta_min: f32,
    beta_max: f32,
    q: []f32,
    k: []f32,
    v: []f32,
    g: []f32,
    beta: []f32,
    init_state: []f32,
) void {
    var rng = seed;
    for (0..seq_len) |t| {
        var q_norm_sq: f32 = 1e-6;
        var k_norm_sq: f32 = 1e-6;
        for (0..dk) |d| {
            const qv = lcgNext(&rng);
            const kv = lcgNext(&rng);
            q[t * dk + d] = qv;
            k[t * dk + d] = kv;
            q_norm_sq += qv * qv;
            k_norm_sq += kv * kv;
        }
        const q_inv = 1.0 / (@sqrt(q_norm_sq) * @sqrt(@as(f32, @floatFromInt(dk))));
        const k_inv = 1.0 / @sqrt(k_norm_sq);
        for (0..dk) |d| {
            q[t * dk + d] *= q_inv;
            k[t * dk + d] *= k_inv;
        }
        for (0..dv) |d| v[t * dv + d] = lcgNext(&rng) * 0.5;
        const ug = (lcgNext(&rng) + 1.0) * 0.5;
        const ub = (lcgNext(&rng) + 1.0) * 0.5;
        g[t] = g_min + ug * (g_max - g_min);
        beta[t] = beta_min + ub * (beta_max - beta_min);
    }
    for (init_state) |*sv| sv.* = lcgNext(&rng) * 0.25;
}

test "default-off planner, strict opt-in flag parser, and budget guards fail closed" {
    try std.testing.expectEqual(false, try gwy.parseOptInFlag(null));
    try std.testing.expectEqual(false, try gwy.parseOptInFlag("0"));
    try std.testing.expectEqual(true, try gwy.parseOptInFlag("1"));
    try std.testing.expectError(error.InvalidOptInValue, gwy.parseOptInFlag(""));
    try std.testing.expectError(error.InvalidOptInValue, gwy.parseOptInFlag(" "));
    try std.testing.expectError(error.InvalidOptInValue, gwy.parseOptInFlag("2"));
    try std.testing.expectError(error.InvalidOptInValue, gwy.parseOptInFlag("true"));

    const shape = gwy.GdnShape{ .seq_len = 73, .head_dim_k = 128, .head_dim_v = 128, .num_heads = 8 };
    const off_plan = try gwy.planGdnWyDispatch(shape, .{});
    try std.testing.expectEqual(gwy.DispatchMode.sequential_default, off_plan.mode);
    try std.testing.expect(!off_plan.policy_bit_set);
    try std.testing.expectEqual(@as(usize, 0), off_plan.smem_bytes);

    const short_shape = gwy.GdnShape{ .seq_len = 8, .head_dim_k = 128, .head_dim_v = 128, .num_heads = 4 };
    const short_plan = try gwy.planGdnWyDispatch(short_shape, .{ .enable_fast_wy = true, .chunk_size = 32 });
    try std.testing.expectEqual(gwy.DispatchMode.sequential_default, short_plan.mode);

    for ([_]u32{ 16, 32, 64 }) |cs| {
        const p = try gwy.planGdnWyDispatch(shape, .{
            .enable_fast_wy = true,
            .chunk_size = cs,
            .precision = .tf32,
            .max_smem_bytes = 256 * 1024,
        });
        try std.testing.expectEqual(gwy.DispatchMode.chunkwise_wy, p.mode);
        try std.testing.expectEqual(cs, p.chunk_size);
        try std.testing.expectEqual(shape.seq_len % cs, p.tail_len);
        try std.testing.expect(p.policy_bit_set);
        try std.testing.expect(p.smem_bytes > 0 and p.scratch_bytes > 0);
    }

    const fp32_plan = try gwy.planGdnWyDispatch(shape, .{
        .enable_fast_wy = true,
        .chunk_size = 32,
        .precision = .fp32,
    });
    try std.testing.expect(!fp32_plan.policy_bit_set);

    try std.testing.expectError(
        error.InvalidChunkSize,
        gwy.planGdnWyDispatch(shape, .{ .enable_fast_wy = true, .chunk_size = 24 }),
    );
    try std.testing.expectError(
        error.SmemBudgetExceeded,
        gwy.planGdnWyDispatch(shape, .{ .enable_fast_wy = true, .chunk_size = 64, .max_smem_bytes = 4096 }),
    );
    try std.testing.expectError(
        error.ScratchBudgetExceeded,
        gwy.planGdnWyDispatch(shape, .{ .enable_fast_wy = true, .chunk_size = 32, .max_scratch_bytes = 1024 }),
    );
    try std.testing.expectError(
        error.InvalidShape,
        gwy.planGdnWyDispatch(.{ .seq_len = 0, .head_dim_k = 128, .head_dim_v = 128 }, .{}),
    );
}

test "chunkwise WY matches sequential f64 and f32 across C=16,32,64 with partial tails and distinguishes TF32" {
    const seq_len: usize = 73;
    const dk: usize = 8;
    const dv: usize = 8;
    var q: [seq_len * dk]f32 = undefined;
    var k: [seq_len * dk]f32 = undefined;
    var v: [seq_len * dv]f32 = undefined;
    var g: [seq_len]f32 = undefined;
    var beta: [seq_len]f32 = undefined;
    var init_s: [dk * dv]f32 = undefined;
    fillDeterministicProblem(0x5eed10407, seq_len, dk, dv, -0.45, -0.02, 0.15, 1.65, &q, &k, &v, &g, &beta, &init_s);

    const inp = gwy.Inputs{
        .seq_len = seq_len,
        .dk = dk,
        .dv = dv,
        .q = &q,
        .k = &k,
        .v = &v,
        .g = &g,
        .beta = &beta,
        .init_state = &init_s,
    };

    var out_f64: [seq_len * dv]f64 = undefined;
    var st_f64: [dk * dv]f64 = undefined;
    try gwy.runSequentialF64(inp, &out_f64, &st_f64);

    var out_seq: [seq_len * dv]f32 = undefined;
    var st_seq: [dk * dv]f32 = undefined;
    try gwy.runSequentialF32(inp, &out_seq, &st_seq);

    const seq_vs_64 = try gwy.compareF32AgainstF64(&out_seq, &out_f64);
    try std.testing.expectEqual(@as(usize, 0), seq_vs_64.non_finite_count);
    try std.testing.expect(seq_vs_64.max_abs_err < 1e-5);

    var out_wy: [seq_len * dv]f32 = undefined;
    var st_wy: [dk * dv]f32 = undefined;
    for ([_]usize{ 16, 32, 64 }) |cs| {
        try gwy.runChunkwiseWy(std.testing.allocator, inp, cs, .fp32, &out_wy, &st_wy);
        const o_vs_64 = try gwy.compareF32AgainstF64(&out_wy, &out_f64);
        const s_vs_64 = try gwy.compareF32AgainstF64(&st_wy, &st_f64);
        const o_vs_32 = try gwy.compareOutputs(&out_wy, &out_seq);
        const s_vs_32 = try gwy.compareStates(&st_wy, &st_seq);
        try std.testing.expectEqual(@as(usize, 0), o_vs_64.non_finite_count);
        try std.testing.expectEqual(@as(usize, 0), s_vs_64.non_finite_count);
        try std.testing.expect(o_vs_64.max_abs_err < 1e-5);
        try std.testing.expect(s_vs_64.max_abs_err < 1e-5);
        try std.testing.expect(o_vs_32.max_abs_err < 1e-5);
        try std.testing.expect(s_vs_32.max_abs_err < 1e-5);

        // Simulated TF32 GEMM remains bounded while exhibiting measurable mantissa-truncation error vs FP32.
        var out_tf32: [seq_len * dv]f32 = undefined;
        var st_tf32: [dk * dv]f32 = undefined;
        try gwy.runChunkwiseWy(std.testing.allocator, inp, cs, .tf32, &out_tf32, &st_tf32);
        const tf32_o = try gwy.compareF32AgainstF64(&out_tf32, &out_f64);
        const tf32_s = try gwy.compareF32AgainstF64(&st_tf32, &st_f64);
        try std.testing.expectEqual(@as(usize, 0), tf32_o.non_finite_count);
        try std.testing.expectEqual(@as(usize, 0), tf32_s.non_finite_count);
        try std.testing.expect(tf32_o.max_abs_err < 5e-3);
        try std.testing.expect(tf32_s.max_abs_err < 5e-3);
        try std.testing.expect(tf32_o.max_abs_err > o_vs_64.max_abs_err);
    }
}

test "zero decay, steep decay, and extreme beta boundaries stay stable and match f64" {
    const seq_len: usize = 45;
    const dk: usize = 6;
    const dv: usize = 6;
    var q: [seq_len * dk]f32 = undefined;
    var k: [seq_len * dk]f32 = undefined;
    var v: [seq_len * dv]f32 = undefined;
    var g: [seq_len]f32 = undefined;
    var beta: [seq_len]f32 = undefined;
    var init_s: [dk * dv]f32 = undefined;

    const cases = [_]struct { g_lo: f32, g_hi: f32, b_lo: f32, b_hi: f32 }{
        .{ .g_lo = 0.0, .g_hi = 0.0, .b_lo = 0.2, .b_hi = 1.2 },
        .{ .g_lo = -25.0, .g_hi = -15.0, .b_lo = 0.3, .b_hi = 1.5 },
        .{ .g_lo = -0.3, .g_hi = -0.05, .b_lo = 0.0, .b_hi = 0.0 },
        .{ .g_lo = -0.5, .g_hi = -0.1, .b_lo = 2.0, .b_hi = 2.0 },
    };

    for (cases, 0..) |tc, idx| {
        fillDeterministicProblem(
            0x900d0000 + idx,
            seq_len,
            dk,
            dv,
            tc.g_lo,
            tc.g_hi,
            tc.b_lo,
            tc.b_hi,
            &q,
            &k,
            &v,
            &g,
            &beta,
            &init_s,
        );
        const inp = gwy.Inputs{
            .seq_len = seq_len,
            .dk = dk,
            .dv = dv,
            .q = &q,
            .k = &k,
            .v = &v,
            .g = &g,
            .beta = &beta,
            .init_state = &init_s,
        };
        var out_f64: [seq_len * dv]f64 = undefined;
        var st_f64: [dk * dv]f64 = undefined;
        var out_wy: [seq_len * dv]f32 = undefined;
        var st_wy: [dk * dv]f32 = undefined;
        try gwy.runSequentialF64(inp, &out_f64, &st_f64);
        try gwy.runChunkwiseWy(std.testing.allocator, inp, 32, .fp32, &out_wy, &st_wy);

        const o_st = try gwy.compareF32AgainstF64(&out_wy, &out_f64);
        const s_st = try gwy.compareF32AgainstF64(&st_wy, &st_f64);
        try std.testing.expect(gwy.withinTolerance(o_st, .{
            .max_abs_err = 2e-5,
            .max_rel_err = 1.0,
            .max_ulp = 50000,
        }));
        try std.testing.expectEqual(@as(usize, 0), s_st.non_finite_count);
        try std.testing.expect(s_st.max_abs_err < 2e-5);
    }
}

test "non-finite inputs, positive decay, and out-of-range beta fail closed" {
    var q = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
    var k = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
    var v = [_]f32{ 1.0, 1.0, 1.0, 1.0 };
    var g = [_]f32{ -0.1, -0.2 };
    var beta = [_]f32{ 0.5, 0.5 };
    var init_s = [_]f32{ 0.0, 0.0, 0.0, 0.0 };
    var out: [4]f32 = undefined;
    var st: [4]f32 = undefined;
    const base = gwy.Inputs{
        .seq_len = 2,
        .dk = 2,
        .dv = 2,
        .q = &q,
        .k = &k,
        .v = &v,
        .g = &g,
        .beta = &beta,
        .init_state = &init_s,
    };

    q[0] = std.math.nan(f32);
    try std.testing.expectError(error.NonFiniteValue, gwy.runSequentialF32(base, &out, &st));
    try std.testing.expectError(error.NonFiniteValue, gwy.runChunkwiseWy(std.testing.allocator, base, 16, .fp32, &out, &st));
    q[0] = 0.5;

    g[1] = 0.05;
    try std.testing.expectError(error.DecayPositive, gwy.runSequentialF32(base, &out, &st));
    g[1] = -0.2;

    beta[0] = 2.01;
    try std.testing.expectError(error.BetaOutOfRange, gwy.runSequentialF32(base, &out, &st));
    beta[0] = -0.01;
    try std.testing.expectError(error.BetaOutOfRange, gwy.runSequentialF32(base, &out, &st));
    beta[0] = 0.5;

    init_s[2] = std.math.inf(f32);
    try std.testing.expectError(error.NonFiniteValue, gwy.runChunkwiseWy(std.testing.allocator, base, 16, .fp32, &out, &st));
}

test "roundToTf32 and orderedUlpDiffF32 obey IEEE-754 boundary semantics" {
    try std.testing.expectEqual(@as(f32, 0.0), gwy.roundToTf32(0.0));
    try std.testing.expectEqual(@as(f32, 1.5), gwy.roundToTf32(1.5));
    try std.testing.expect(std.math.isNan(gwy.roundToTf32(std.math.nan(f32))));
    try std.testing.expect(std.math.isInf(gwy.roundToTf32(std.math.inf(f32))));
    const one_bits: u32 = @bitCast(@as(f32, 1.0));
    const tie_even: f32 = @bitCast(one_bits | 0x1000);
    const tie_odd: f32 = @bitCast(one_bits | 0x3000);
    try std.testing.expectEqual(@as(u32, one_bits), @as(u32, @bitCast(gwy.roundToTf32(tie_even))));
    try std.testing.expectEqual(@as(u32, one_bits | 0x4000), @as(u32, @bitCast(gwy.roundToTf32(tie_odd))));

    const tiny = std.math.floatTrueMin(f32);
    try std.testing.expectEqual(@as(u32, 0), gwy.orderedUlpDiffF32(0.0, -0.0));
    try std.testing.expectEqual(@as(u32, 1), gwy.orderedUlpDiffF32(0.0, tiny));
    try std.testing.expectEqual(@as(u32, 1), gwy.orderedUlpDiffF32(0.0, -tiny));
    try std.testing.expectEqual(@as(u32, 1), gwy.orderedUlpDiffF32(-0.0, tiny));
    try std.testing.expectEqual(@as(u32, 1), gwy.orderedUlpDiffF32(-0.0, -tiny));
    try std.testing.expectEqual(@as(u32, 2), gwy.orderedUlpDiffF32(-tiny, tiny));
    try std.testing.expectEqual(@as(u32, 1), gwy.orderedUlpDiffF32(1.0, @bitCast(one_bits + 1)));
    try std.testing.expectEqual(std.math.maxInt(u32), gwy.orderedUlpDiffF32(std.math.nan(f32), 1.0));
}

test "extreme steep decay and mixed-scale decays avoid gamma overflow and match sequential references" {
    const seq_len: usize = 5;
    const dk: usize = 4;
    const dv: usize = 4;
    var q: [seq_len * dk]f32 = undefined;
    var k: [seq_len * dk]f32 = undefined;
    var v: [seq_len * dv]f32 = undefined;
    var g_unused: [seq_len]f32 = undefined;
    var beta: [seq_len]f32 = undefined;
    var init_s: [dk * dv]f32 = undefined;
    fillDeterministicProblem(0x57ee9, seq_len, dk, dv, -0.5, -0.1, 0.25, 1.25, &q, &k, &v, &g_unused, &beta, &init_s);

    const decay_cases = [_][seq_len]f32{
        .{ -1.0e38, -1.0e38, -1.0e38, -1.0e38, -1.0e38 },
        .{ -1000.0, -1.0e-4, -1.0e38, -1.0e-4, -1000.0 },
    };
    for (decay_cases) |g_case| {
        const inp = gwy.Inputs{
            .seq_len = seq_len,
            .dk = dk,
            .dv = dv,
            .q = &q,
            .k = &k,
            .v = &v,
            .g = &g_case,
            .beta = &beta,
            .init_state = &init_s,
        };
        var out_f64: [seq_len * dv]f64 = undefined;
        var st_f64: [dk * dv]f64 = undefined;
        var out_seq: [seq_len * dv]f32 = undefined;
        var st_seq: [dk * dv]f32 = undefined;
        var out_wy: [seq_len * dv]f32 = undefined;
        var st_wy: [dk * dv]f32 = undefined;

        try gwy.runSequentialF64(inp, &out_f64, &st_f64);
        try gwy.runSequentialF32(inp, &out_seq, &st_seq);
        try gwy.runChunkwiseWy(std.testing.allocator, inp, 16, .fp32, &out_wy, &st_wy);

        const o_vs_64 = try gwy.compareF32AgainstF64(&out_wy, &out_f64);
        const s_vs_64 = try gwy.compareF32AgainstF64(&st_wy, &st_f64);
        const o_vs_32 = try gwy.compareOutputs(&out_wy, &out_seq);
        const s_vs_32 = try gwy.compareStates(&st_wy, &st_seq);
        try std.testing.expectEqual(@as(usize, 0), o_vs_64.non_finite_count);
        try std.testing.expectEqual(@as(usize, 0), s_vs_64.non_finite_count);
        try std.testing.expect(o_vs_64.max_abs_err < 1e-5);
        try std.testing.expect(s_vs_64.max_abs_err < 1e-5);
        try std.testing.expect(o_vs_32.max_abs_err < 1e-5);
        try std.testing.expect(s_vs_32.max_abs_err < 1e-5);
    }
}

fn runWyOom(gpa: std.mem.Allocator) !void {
    const seq_len: usize = 20;
    const dk: usize = 4;
    const dv: usize = 4;
    var q: [seq_len * dk]f32 = undefined;
    var k: [seq_len * dk]f32 = undefined;
    var v: [seq_len * dv]f32 = undefined;
    var g: [seq_len]f32 = undefined;
    var beta: [seq_len]f32 = undefined;
    var init_s: [dk * dv]f32 = undefined;
    fillDeterministicProblem(0x12345, seq_len, dk, dv, -0.2, -0.05, 0.2, 1.0, &q, &k, &v, &g, &beta, &init_s);
    var out: [seq_len * dv]f32 = undefined;
    var st: [dk * dv]f32 = undefined;
    try gwy.runChunkwiseWy(gpa, .{
        .seq_len = seq_len,
        .dk = dk,
        .dv = dv,
        .q = &q,
        .k = &k,
        .v = &v,
        .g = &g,
        .beta = &beta,
        .init_state = &init_s,
    }, 16, .fp32, &out, &st);
}

test "chunkwise WY unwinds cleanly on every OOM allocation failure" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, runWyOom, .{});
}
