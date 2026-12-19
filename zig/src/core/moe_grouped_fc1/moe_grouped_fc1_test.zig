//! Deterministic unit, 0-ULP bit-exact parity, refusal, and OOM tests for core(moe_grouped_fc1).
const std = @import("std");
const moe = @import("root.zig");

fn fillSignedF32(rand: std.Random, buf: []f32, scale: f32) void {
    for (buf) |*v| {
        const u = rand.float(f32) * 2.0 - 1.0;
        v.* = u * scale;
    }
}

fn buildMixedRouting(
    rand: std.Random,
    num_experts: u32,
    top_k: u32,
    batch_tokens: u32,
    ids: []u32,
    weights: []f32,
) void {
    const k_u: usize = @intCast(top_k);
    const b_u: usize = @intCast(batch_tokens);
    var singleton_cursor: u32 = num_experts - 1;

    for (0..b_u) |t| {
        const row_ids = ids[t * k_u .. (t + 1) * k_u];
        const row_w = weights[t * k_u .. (t + 1) * k_u];
        var filled: usize = 0;

        row_ids[filled] = 0;
        filled += 1;

        if (k_u >= 2 and t % 2 == 0 and num_experts > 2) {
            row_ids[filled] = 2;
            filled += 1;
        }
        if (k_u >= 3 and t < b_u / 2 + 1 and num_experts > 5) {
            row_ids[filled] = 5;
            filled += 1;
        }
        if (filled < k_u and singleton_cursor > 5) {
            row_ids[filled] = singleton_cursor;
            singleton_cursor -= 1;
            filled += 1;
        }

        while (filled < k_u) {
            const cand = rand.uintLessThan(u32, num_experts);
            var dup = false;
            for (row_ids[0..filled]) |existing| {
                if (existing == cand) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                row_ids[filled] = cand;
                filled += 1;
            }
        }

        var sum_w: f32 = 0.0;
        for (row_w) |*w| {
            const val = 0.1 + rand.float(f32);
            w.* = val;
            sum_w += val;
        }
        for (row_w) |*w| w.* /= sum_w;
    }
}

test "512-expert top-10 LJF plan merges colliding and singleton experts in strict LJF order" {
    const alloc = std.testing.allocator;
    const E: u32 = 512;
    const K: u32 = 10;

    for (1..9) |c_usize| {
        const c: u32 = @intCast(c_usize);
        const total = c_usize * @as(usize, K);
        const ids = try alloc.alloc(u32, total);
        defer alloc.free(ids);
        const weights = try alloc.alloc(f32, total);
        defer alloc.free(weights);

        var next_singleton: u32 = 511;
        for (0..c_usize) |t| {
            const row = ids[t * K .. (t + 1) * K];
            const rw = weights[t * K .. (t + 1) * K];
            row[0] = 400;
            row[1] = if (t < (c_usize + 1) / 2) 250 else 251;
            row[2] = if (t < (c_usize + 1) / 2) 17 else 18;
            for (3..K) |s| {
                row[s] = next_singleton;
                next_singleton -= 1;
            }
            for (rw) |*w| w.* = 0.1;
        }

        const cfg = moe.PlanConfig{
            .num_experts = E,
            .top_k = K,
            .max_tile_m = 16,
            .hidden_dim = 64,
            .inter_dim = 128,
            .elem_bytes = @sizeOf(f32),
        };
        var plan = try moe.buildLjfPlan(alloc, cfg, c, ids, weights);
        defer plan.deinit(alloc);

        try std.testing.expect(plan.validateInvariants());
        try std.testing.expectEqual(@as(u32, c * K), plan.total_assignments);
        if (c == 1) {
            try std.testing.expectEqual(@as(u32, 17), plan.jobs[0].expert_id);
            try std.testing.expectEqual(@as(u32, 1), plan.jobs[0].token_count);
            try std.testing.expectEqual(@as(u32, 250), plan.jobs[1].expert_id);
            try std.testing.expectEqual(@as(u32, 400), plan.jobs[2].expert_id);
        } else {
            try std.testing.expectEqual(@as(u32, 400), plan.jobs[0].expert_id);
            try std.testing.expectEqual(c, plan.jobs[0].token_count);
            try std.testing.expectEqual(moe.selectTileM(c, 16), plan.jobs[0].tile_m);
            try std.testing.expectEqual(@as(u32, 400), plan.tiles[0].expert_id);
        }

        if (c >= 4) {
            if (c % 2 == 0) {
                try std.testing.expectEqual(@as(u32, 17), plan.jobs[1].expert_id);
                try std.testing.expectEqual(@as(u32, 18), plan.jobs[2].expert_id);
                try std.testing.expectEqual(@as(u32, 250), plan.jobs[3].expert_id);
                try std.testing.expectEqual(@as(u32, 251), plan.jobs[4].expert_id);
                try std.testing.expectEqual(c / 2, plan.jobs[1].token_count);
                try std.testing.expectEqual(c / 2, plan.jobs[4].token_count);
            } else {
                try std.testing.expectEqual(@as(u32, 17), plan.jobs[1].expert_id);
                try std.testing.expectEqual(@as(u32, 250), plan.jobs[2].expert_id);
                try std.testing.expectEqual((c + 1) / 2, plan.jobs[1].token_count);
                try std.testing.expectEqual((c + 1) / 2, plan.jobs[2].token_count);
                try std.testing.expectEqual(@as(u32, 18), plan.jobs[3].expert_id);
                try std.testing.expectEqual(@as(u32, 251), plan.jobs[4].expert_id);
            }
            try std.testing.expect(!plan.jobs[0].is_singleton);
            try std.testing.expect(plan.jobs[plan.jobs.len - 1].is_singleton);
            try std.testing.expect(plan.budget.multi_token_experts >= 5);
            try std.testing.expect(plan.budget.singleton_experts >= c * 7);
        }
    }
}

test "multi-tile bucketing splits heavy experts cleanly across tile_m buckets" {
    const alloc = std.testing.allocator;
    const batch: u32 = 19;
    const K: u32 = 2;
    var ids: [batch * K]u32 = undefined;
    var weights: [batch * K]f32 = @splat(0.5);

    for (0..batch) |t| {
        ids[t * K + 0] = 7;
        ids[t * K + 1] = if (t < 10) 3 else @intCast(20 + t);
    }

    var plan16 = try moe.buildLjfPlan(alloc, .{
        .num_experts = 64,
        .top_k = K,
        .max_tile_m = 16,
    }, batch, &ids, &weights);
    defer plan16.deinit(alloc);

    try std.testing.expect(plan16.validateInvariants());
    try std.testing.expectEqual(@as(u32, 7), plan16.jobs[0].expert_id);
    try std.testing.expectEqual(@as(u32, 19), plan16.jobs[0].token_count);
    try std.testing.expectEqual(@as(u16, 16), plan16.jobs[0].tile_m);
    try std.testing.expectEqual(@as(u32, 2), plan16.jobs[0].tile_count);
    try std.testing.expectEqual(@as(u16, 16), plan16.tiles[0].row_len);
    try std.testing.expectEqual(@as(u16, 16), plan16.tiles[0].tile_m);
    try std.testing.expectEqual(@as(u16, 3), plan16.tiles[1].row_len);
    try std.testing.expectEqual(@as(u16, 4), plan16.tiles[1].tile_m);
    try std.testing.expectEqual(@as(u32, 3), plan16.jobs[1].expert_id);
    try std.testing.expectEqual(@as(u32, 10), plan16.jobs[1].token_count);
    try std.testing.expectEqual(@as(u16, 16), plan16.jobs[1].tile_m);

    var plan4 = try moe.buildLjfPlan(alloc, .{
        .num_experts = 64,
        .top_k = K,
        .max_tile_m = 4,
    }, batch, &ids, &weights);
    defer plan4.deinit(alloc);

    try std.testing.expect(plan4.validateInvariants());
    try std.testing.expectEqual(@as(u32, 5), plan4.jobs[0].tile_count);
    try std.testing.expectEqual(@as(u16, 4), plan4.tiles[0].row_len);
    try std.testing.expectEqual(@as(u16, 3), plan4.tiles[4].row_len);
    try std.testing.expectEqual(@as(u16, 4), plan4.tiles[4].tile_m);
    try std.testing.expectEqual(@as(u32, 3), plan4.jobs[1].tile_count);
    try std.testing.expectEqual(@as(u16, 2), plan4.tiles[7].row_len);
    try std.testing.expectEqual(@as(u16, 2), plan4.tiles[7].tile_m);
}

test "0-ULP bit-exact FP32 parity across c=1..8, E in {8,64,128,512}, K in {2,6,8,10}, SwiGLU & Clamped-ReLU2" {
    const alloc = std.testing.allocator;
    const Shape = struct { e: u32, k: u32, h: u32, inter: u32 };
    const shapes = [_]Shape{
        .{ .e = 8, .k = 2, .h = 16, .inter = 12 },
        .{ .e = 64, .k = 6, .h = 12, .inter = 8 },
        .{ .e = 128, .k = 8, .h = 8, .inter = 8 },
        .{ .e = 512, .k = 10, .h = 8, .inter = 6 },
    };
    const activations = [_]moe.Activation{
        .silu,
        .{ .clamped_relu2 = 2.5 },
    };

    var prng = std.Random.DefaultPrng.init(0xC0DE_10409);
    const rand = prng.random();

    for (shapes) |sh| {
        const w_elems: usize = @as(usize, sh.e) * @as(usize, sh.inter) * @as(usize, sh.h);
        const w_gate = try alloc.alloc(f32, w_elems);
        defer alloc.free(w_gate);
        const w_up = try alloc.alloc(f32, w_elems);
        defer alloc.free(w_up);
        fillSignedF32(rand, w_gate, 1.75);
        fillSignedF32(rand, w_up, 1.25);

        const weights = moe.ExpertWeights{
            .num_experts = sh.e,
            .hidden_dim = sh.h,
            .inter_dim = sh.inter,
            .w_gate = w_gate,
            .w_up = w_up,
        };

        for (1..9) |c_usize| {
            const c: u32 = @intCast(c_usize);
            const n_assign = c_usize * @as(usize, sh.k);
            const ids = try alloc.alloc(u32, n_assign);
            defer alloc.free(ids);
            const rw = try alloc.alloc(f32, n_assign);
            defer alloc.free(rw);
            buildMixedRouting(rand, sh.e, sh.k, c, ids, rw);

            const hidden = try alloc.alloc(f32, c_usize * @as(usize, sh.h));
            defer alloc.free(hidden);
            fillSignedF32(rand, hidden, 2.0);
            if (hidden.len > 0) hidden[0] = -0.0;

            const out_elems = n_assign * @as(usize, sh.inter);
            const ref_out = try alloc.alloc(f32, out_elems);
            defer alloc.free(ref_out);
            const ljf_out = try alloc.alloc(f32, out_elems);
            defer alloc.free(ljf_out);

            const max_tile: u16 = if (c_usize % 2 == 0) 4 else 16;
            var plan = try moe.buildLjfPlan(alloc, .{
                .num_experts = sh.e,
                .top_k = sh.k,
                .max_tile_m = max_tile,
                .hidden_dim = sh.h,
                .inter_dim = sh.inter,
            }, c, ids, rw);
            defer plan.deinit(alloc);
            try std.testing.expect(plan.validateInvariants());

            for (activations) |act| {
                for ([_]bool{ false, true }) |apply_rw| {
                    try moe.evalUngroupedFc1(c, sh.k, ids, rw, hidden, weights, act, apply_rw, ref_out);
                    try moe.evalLjfGroupedFc1(alloc, &plan, hidden, weights, act, apply_rw, ljf_out);

                    const report = moe.compareBitExact(ref_out, ljf_out);
                    try std.testing.expect(report.matched);
                    try std.testing.expectEqual(@as(usize, 0), report.mismatch_count);
                    try std.testing.expectEqual(out_elems, report.total_elements);
                }
            }
        }
    }
}

test "clamped_relu2 enforces exact zero floor, square, and upper clamp bounds" {
    const neg = try moe.applyActivationStrict(-3.0, 4.0, .{ .clamped_relu2 = 5.0 });
    try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, 0.0))), @as(u32, @bitCast(neg)));

    const mid = try moe.applyActivationStrict(3.0, 2.0, .{ .clamped_relu2 = 5.0 });
    try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, 18.0))), @as(u32, @bitCast(mid)));

    const clamped = try moe.applyActivationStrict(9.0, 2.0, .{ .clamped_relu2 = 5.0 });
    try std.testing.expectEqual(@as(u32, @bitCast(@as(f32, 50.0))), @as(u32, @bitCast(clamped)));

    const neg_zero = [_]f32{-0.0};
    const pos_zero = [_]f32{0.0};
    const cmp = moe.compareBitExact(&neg_zero, &pos_zero);
    try std.testing.expect(!cmp.matched);
    try std.testing.expectEqual(@as(?usize, 0), cmp.first_mismatch_index);
    try std.testing.expectEqual(@as(u32, 0x8000_0000), cmp.first_expected_bits);
    try std.testing.expectEqual(@as(u32, 0x0000_0000), cmp.first_actual_bits);
}

test "fail-closed refusals cover duplicates, OOB, zero/non-finite weights, overflow, and NaN" {
    const alloc = std.testing.allocator;
    const ids_ok = [_]u32{ 0, 1 };
    const w_ok = [_]f32{ 0.6, 0.4 };

    try std.testing.expectError(
        error.InvalidNumExperts,
        moe.buildLjfPlan(alloc, .{ .num_experts = 0, .top_k = 1 }, 1, &.{0}, &.{1.0}),
    );
    try std.testing.expectError(
        error.InvalidNumExperts,
        moe.buildLjfPlan(alloc, .{ .num_experts = 513, .top_k = 1 }, 1, &.{0}, &.{1.0}),
    );
    try std.testing.expectError(
        error.InvalidTopK,
        moe.buildLjfPlan(alloc, .{ .num_experts = 8, .top_k = 0 }, 1, &.{}, &.{}),
    );
    try std.testing.expectError(
        error.InvalidTopK,
        moe.buildLjfPlan(alloc, .{ .num_experts = 8, .top_k = 9 }, 1, &ids_ok, &w_ok),
    );
    try std.testing.expectError(
        error.InvalidTopK,
        moe.buildLjfPlan(alloc, .{ .num_experts = 32, .top_k = 17 }, 1, &ids_ok, &w_ok),
    );
    try std.testing.expectError(
        error.EmptyBatch,
        moe.buildLjfPlan(alloc, .{ .num_experts = 8, .top_k = 2 }, 0, &.{}, &.{}),
    );
    try std.testing.expectError(
        error.BatchTooLarge,
        moe.buildLjfPlan(alloc, .{ .num_experts = 8, .top_k = 2 }, moe.MAX_BATCH_TOKENS + 1, &ids_ok, &w_ok),
    );
    try std.testing.expectError(
        error.InvalidTileBucket,
        moe.buildLjfPlan(alloc, .{ .num_experts = 8, .top_k = 2, .max_tile_m = 3 }, 1, &ids_ok, &w_ok),
    );
    try std.testing.expectError(
        error.InvalidDimensions,
        moe.buildLjfPlan(alloc, .{ .num_experts = 8, .top_k = 2, .hidden_dim = 0 }, 1, &ids_ok, &w_ok),
    );
    try std.testing.expectError(
        error.LengthMismatch,
        moe.buildLjfPlan(alloc, .{ .num_experts = 8, .top_k = 2 }, 1, &.{0}, &w_ok),
    );
    try std.testing.expectError(
        error.ExpertOutOfRange,
        moe.buildLjfPlan(alloc, .{ .num_experts = 8, .top_k = 2 }, 1, &.{ 0, 8 }, &w_ok),
    );
    try std.testing.expectError(
        error.DuplicateExpertInToken,
        moe.buildLjfPlan(alloc, .{ .num_experts = 8, .top_k = 2 }, 1, &.{ 3, 3 }, &w_ok),
    );

    const bad_weights = [_]f32{ 0.0, -0.0, -0.25, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
    for (bad_weights) |bw| {
        try std.testing.expectError(
            error.InvalidRoutingWeight,
            moe.buildLjfPlan(alloc, .{ .num_experts = 8, .top_k = 2 }, 1, &ids_ok, &.{ 0.5, bw }),
        );
    }

    try std.testing.expectError(
        error.ScratchBudgetOverflow,
        moe.computeScratchBudget(.{
            .num_experts = 8,
            .top_k = 2,
            .hidden_dim = std.math.maxInt(u32),
            .inter_dim = 1,
            .elem_bytes = std.math.maxInt(u32),
        }, std.math.maxInt(u32), 2, 0, 2, 2, 2),
    );
    try std.testing.expectError(
        error.ScratchBudgetExceeded,
        moe.buildLjfPlan(alloc, .{
            .num_experts = 8,
            .top_k = 2,
            .hidden_dim = 64,
            .inter_dim = 64,
            .max_scratch_bytes = 128,
        }, 1, &ids_ok, &w_ok),
    );

    const wg_ok = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const wu_ok = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
    const w_valid = moe.ExpertWeights{
        .num_experts = 2,
        .hidden_dim = 2,
        .inter_dim = 1,
        .w_gate = &wg_ok,
        .w_up = &wu_ok,
    };
    var out_buf: [2]f32 = undefined;
    try std.testing.expectError(
        error.NonFiniteInput,
        moe.evalUngroupedFc1(1, 2, &ids_ok, &w_ok, &.{ std.math.nan(f32), 1.0 }, w_valid, .silu, false, &out_buf),
    );
    var wg_nan = wg_ok;
    wg_nan[3] = std.math.inf(f32);
    const w_nan = moe.ExpertWeights{
        .num_experts = 2,
        .hidden_dim = 2,
        .inter_dim = 1,
        .w_gate = &wg_nan,
        .w_up = &wu_ok,
    };
    try std.testing.expectError(
        error.NonFiniteInput,
        moe.evalUngroupedFc1(1, 2, &ids_ok, &w_ok, &.{ 1.0, 1.0 }, w_nan, .silu, false, &out_buf),
    );
    try std.testing.expectError(
        error.InvalidActivation,
        moe.evalUngroupedFc1(1, 2, &ids_ok, &w_ok, &.{ 1.0, 1.0 }, w_valid, .{ .clamped_relu2 = 0.0 }, false, &out_buf),
    );
    try std.testing.expectError(
        error.NonFiniteOutput,
        moe.applyActivationStrict(1.0e20, 1.0e20, .silu),
    );

    var plan = try moe.buildLjfPlan(alloc, .{ .num_experts = 2, .top_k = 2, .hidden_dim = 2, .inter_dim = 1 }, 1, &ids_ok, &w_ok);
    defer plan.deinit(alloc);
    plan.jobs[1].expert_id = plan.jobs[0].expert_id;
    try std.testing.expect(!plan.validateInvariants());
    try std.testing.expectError(
        error.InvalidPlan,
        moe.evalLjfGroupedFc1(alloc, &plan, &.{ 1.0, 1.0 }, w_valid, .silu, false, &out_buf),
    );
}

test "buildLjfPlan and evalLjfGroupedFc1 are OOM-safe with zero memory leaks" {
    const Runner = struct {
        fn run(alloc: std.mem.Allocator) !void {
            const ids = [_]u32{ 5, 1, 2, 5, 3, 2 };
            const rw = [_]f32{ 0.5, 0.3, 0.2, 0.4, 0.4, 0.2 };
            const hidden = [_]f32{ 0.5, -0.25, 1.0, 0.75, -0.5, 0.25, -1.0, 0.5 };
            const wg: [8 * 2 * 4]f32 = @splat(0.25);
            const wu: [8 * 2 * 4]f32 = @splat(0.5);
            const weights = moe.ExpertWeights{
                .num_experts = 8,
                .hidden_dim = 4,
                .inter_dim = 2,
                .w_gate = &wg,
                .w_up = &wu,
            };

            var plan = try moe.buildLjfPlan(alloc, .{
                .num_experts = 8,
                .top_k = 3,
                .max_tile_m = 4,
                .hidden_dim = 4,
                .inter_dim = 2,
            }, 2, &ids, &rw);
            defer plan.deinit(alloc);

            var out: [6 * 2]f32 = undefined;
            try moe.evalLjfGroupedFc1(alloc, &plan, &hidden, weights, .silu, true, &out);
        }
    };
    try std.testing.checkAllAllocationFailures(std.testing.allocator, Runner.run, .{});
}

test "validateInvariants fails closed on OOB token_count, u32 overflow, and cross-job forged tiles" {
    const alloc = std.testing.allocator;
    const wg = [_]f32{ 1.0, 2.0, 3.0, 4.0 };
    const wu = [_]f32{ 0.5, 0.5, 0.5, 0.5 };
    const weights = moe.ExpertWeights{
        .num_experts = 2,
        .hidden_dim = 2,
        .inter_dim = 1,
        .w_gate = &wg,
        .w_up = &wu,
    };

    // Forged token_count exceeding total_assignments must return false without OOB slice panic.
    var plan_oob = try moe.buildLjfPlan(
        alloc,
        .{ .num_experts = 2, .top_k = 2, .hidden_dim = 2, .inter_dim = 1 },
        1,
        &.{ 0, 1 },
        &.{ 0.6, 0.4 },
    );
    defer plan_oob.deinit(alloc);
    plan_oob.jobs[0].token_count = 5;
    plan_oob.jobs[0].tile_m = 8;
    plan_oob.jobs[0].is_singleton = false;
    plan_oob.expert_offsets[1] = 5;
    try std.testing.expect(!plan_oob.validateInvariants());
    var out2: [2]f32 = undefined;
    try std.testing.expectError(
        error.InvalidPlan,
        moe.evalLjfGroupedFc1(alloc, &plan_oob, &.{ 1.0, 1.0 }, weights, .silu, false, &out2),
    );

    // Forged u32 max token_count on job 1 (cursor=1) must return false without u32 overflow panic.
    var plan_ovf = try moe.buildLjfPlan(
        alloc,
        .{ .num_experts = 2, .top_k = 2, .hidden_dim = 2, .inter_dim = 1 },
        1,
        &.{ 0, 1 },
        &.{ 0.6, 0.4 },
    );
    defer plan_ovf.deinit(alloc);
    plan_ovf.jobs[1].token_count = std.math.maxInt(u32);
    try std.testing.expect(!plan_ovf.validateInvariants());

    // Forged cross-job tiles (row_len=3 on a 2-row job + row_len=1 on job 1) must be rejected.
    var plan_xjob = try moe.buildLjfPlan(
        alloc,
        .{ .num_experts = 2, .top_k = 2, .max_tile_m = 4, .hidden_dim = 2, .inter_dim = 1 },
        2,
        &.{ 0, 1, 0, 1 },
        &.{ 0.5, 0.5, 0.5, 0.5 },
    );
    defer plan_xjob.deinit(alloc);
    try std.testing.expect(plan_xjob.validateInvariants());
    plan_xjob.tiles[0].row_len = 3;
    plan_xjob.tiles[0].tile_m = 4;
    plan_xjob.tiles[1].row_start = 3;
    plan_xjob.tiles[1].row_len = 1;
    plan_xjob.tiles[1].tile_m = 1;
    try std.testing.expect(!plan_xjob.validateInvariants());
    var out4: [4]f32 = undefined;
    try std.testing.expectError(
        error.InvalidPlan,
        moe.evalLjfGroupedFc1(alloc, &plan_xjob, &.{ 1.0, 1.0, 2.0, 2.0 }, weights, .silu, false, &out4),
    );

    // Under-full single-tile job leaking row 1 into job 1 must also be rejected.
    plan_xjob.tiles[0].row_len = 1;
    plan_xjob.tiles[0].tile_m = 1;
    plan_xjob.tiles[1].row_start = 1;
    plan_xjob.tiles[1].row_len = 3;
    plan_xjob.tiles[1].tile_m = 4;
    try std.testing.expect(!plan_xjob.validateInvariants());

    // Non-final tile shorter than max_tile_m and mismatched job.tile_count must be rejected.
    var plan_multi = try moe.buildLjfPlan(
        alloc,
        .{ .num_experts = 2, .top_k = 1, .max_tile_m = 4 },
        6,
        &.{ 0, 0, 0, 0, 0, 0 },
        &.{ 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 },
    );
    defer plan_multi.deinit(alloc);
    try std.testing.expect(plan_multi.validateInvariants());
    plan_multi.tiles[0].row_len = 3;
    plan_multi.tiles[0].tile_m = 4;
    plan_multi.tiles[1].row_start = 3;
    plan_multi.tiles[1].row_len = 3;
    plan_multi.tiles[1].tile_m = 4;
    try std.testing.expect(!plan_multi.validateInvariants());
    plan_multi.jobs[0].tile_count = 3;
    try std.testing.expect(!plan_multi.validateInvariants());
}

test "applyActivationStrict and computeScratchBudget validate inputs fail-closed" {
    const bad_limits = [_]f32{ -5.0, 0.0, -0.0, std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) };
    for (bad_limits) |lim| {
        try std.testing.expectError(
            error.InvalidActivation,
            moe.applyActivationStrict(3.0, 2.0, .{ .clamped_relu2 = lim }),
        );
    }

    try std.testing.expectError(
        error.InvalidDimensions,
        moe.computeScratchBudget(.{ .num_experts = 8, .top_k = 2, .hidden_dim = 0 }, 2, 2, 2, 0, 2, 1),
    );
    try std.testing.expectError(
        error.InvalidDimensions,
        moe.computeScratchBudget(.{ .num_experts = 8, .top_k = 2, .inter_dim = 0 }, 2, 2, 2, 0, 2, 1),
    );
    try std.testing.expectError(
        error.InvalidDimensions,
        moe.computeScratchBudget(.{ .num_experts = 8, .top_k = 2, .elem_bytes = 0 }, 2, 2, 2, 0, 2, 1),
    );
    try std.testing.expectError(
        error.InvalidNumExperts,
        moe.computeScratchBudget(.{ .num_experts = 0, .top_k = 1 }, 1, 1, 1, 0, 1, 1),
    );
    try std.testing.expectError(
        error.InvalidTileBucket,
        moe.computeScratchBudget(.{ .num_experts = 8, .top_k = 2, .max_tile_m = 3 }, 2, 2, 2, 0, 2, 1),
    );
}
