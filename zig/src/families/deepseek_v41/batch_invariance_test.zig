//! Host tests for DeepSeek-V4.1 batch-invariance policy, emitter wiring and lanes.invariance runner (Refs #8506).
const std = @import("std");
const testing = std.testing;
const lanes = @import("lanes");
const inv = lanes.invariance;
const bi = @import("batch_invariance.zig");
const runner_mod = @import("invariance_runner.zig");
const block = @import("block.zig");
const block_moe = @import("block_moe.zig");
const release_dense = @import("release_dense.zig");
const release_moe = @import("release_moe.zig");
const Config = @import("config.zig").Config;

test {
    _ = bi;
}

test "dsv41 batch invariance: audit table covers all surfaces and pins every decode bucket" {
    const surface_count = @typeInfo(bi.Surface).@"enum".field_names.len;
    try testing.expectEqual(surface_count, bi.audit_surfaces.len);
    for (bi.audit_surfaces) |entry| {
        try testing.expect(entry.threshold_rows >= 2);
        try testing.expect(entry.location.len > 0);
        try testing.expect(entry.default_rule.len > 0);
        try testing.expect(entry.invariant_rule.len > 0);
    }
    const opts: bi.DispatchInput = .{ .r1 = true, .release_fp8 = true, .allow_fp8_grp = true, .lin2_enabled = true };
    const leg = bi.verifyDispatchInvariance(.{}, opts, &bi.decode_buckets);
    try testing.expect(leg != null);
    try testing.expectEqual(bi.Surface.router_gemv_tile, leg.?.surface);
    try testing.expectEqual(@as(i64, 2), leg.?.diverging_rows);

    const inv_cfg = bi.Config.invariant();
    try testing.expect(bi.verifyDispatchInvariance(inv_cfg, opts, &bi.decode_buckets) == null);
    const solo_plan = bi.resolveDispatch(1, inv_cfg, opts);
    for (bi.decode_buckets) |bucket| {
        const batch_plan = bi.resolveDispatch(bucket, inv_cfg, opts);
        try testing.expect(bi.isRowCountInvariant(solo_plan, batch_plan));
        try testing.expectEqual(@as(u32, 1), batch_plan.attn_split);
        try testing.expect(!batch_plan.release_grouped_dense);
        try testing.expectEqual([3]i64{ 1, 2, 0 }, batch_plan.router_cfg);
        try testing.expect(!batch_plan.router_fold_group);
        try testing.expectEqual(bi.MoeGroupMode.per_row_canonical, batch_plan.moe_group_mode);
        try testing.expectEqual(bi.MhcPath.per_row_canonical, batch_plan.mhc_path);
    }
}

test "dsv41 batch invariance: block emitter keeps legacy defaults and pins opt-in mode" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cfg: Config = .{};
    var widths: block.Widths = .{};
    try widths.release.put(a, "L0.attn.wo_a.0", .mxfp4);
    try widths.release.put(a, "L0.attn.wo_a.1", .mxfp4);
    try widths.release.put(a, "L3.moe.shared.0.w1", .fp8);
    try widths.release.put(a, "L3.moe.shared.0.w2", .fp8);
    try widths.release.put(a, "L3.moe.shared.0.w3", .fp8);

    // Default (batch_invariant=false): mxfp4_grp at m<=16 and ungrouped split-K at m=24.
    for ([_]i64{ 1, 16, 24 }) |m| {
        var e_def: block.Emitter = .{ .a = a, .cfg = &cfg, .w = &widths, .o = .{ .format = .release_fp8, .world = 4 }, .n = m, .start = 0 };
        const x0 = try e_def.buf("L.o0", .{}, .bf16, &.{ m, 4096 });
        const y = try e_def.buf("L.oa", .{}, .bf16, &.{ m, 4096 });
        try release_dense.fusedWith(&e_def, "o", &.{
            .{ .w = "L0.attn.wo_a.0", .x = x0, .y = y, .col = 0, .k = 4096, .n = 2048 },
            .{ .w = "L0.attn.wo_a.1", .x = x0, .y = y, .col = 2048, .k = 4096, .n = 2048 },
        }, true);
        var saw_grp = false;
        for (e_def.out.items) |c| if (std.mem.eql(u8, c.name, release_dense.ext ++ ".mxfp4_grp")) {
            saw_grp = true;
        };
        try testing.expectEqual(m <= 16, saw_grp);

        // Opt-in (batch_invariant=true): bypasses mxfp4_grp at every row count so m=1,16,24 share split-K.
        var e_inv: block.Emitter = .{ .a = a, .cfg = &cfg, .w = &widths, .o = .{ .format = .release_fp8, .world = 4, .batch_invariant = true }, .n = m, .start = 0 };
        const x1 = try e_inv.buf("L.o0", .{}, .bf16, &.{ m, 4096 });
        const y1 = try e_inv.buf("L.oa", .{}, .bf16, &.{ m, 4096 });
        try release_dense.fusedWith(&e_inv, "o", &.{
            .{ .w = "L0.attn.wo_a.0", .x = x1, .y = y1, .col = 0, .k = 4096, .n = 2048 },
            .{ .w = "L0.attn.wo_a.1", .x = x1, .y = y1, .col = 2048, .k = 4096, .n = 2048 },
        }, true);
        for (e_inv.out.items) |c| try testing.expect(!std.mem.eql(u8, c.name, release_dense.ext ++ ".mxfp4_grp"));
    }

    // Release MoE router tile: default scales rt by ceilPow2(m) / wide(16,8,2), opt-in pins (1,2,0).
    for ([_]i64{ 1, 5, 24 }) |m| {
        var e_def: block.Emitter = .{ .a = a, .cfg = &cfg, .w = &widths, .o = .{ .format = .release_fp8, .world = 4 }, .n = m, .start = 0 };
        try release_moe.body(&e_def, 3, m, try e_def.buf("w.out", .{}, .bf16, &.{ m, cfg.hidden }), "bias", try e_def.buf("L.moe", .{}, .f32, &.{ m, cfg.hidden }));
        const r_def = e_def.out.items[0].args;
        const want_def = bi.routerCfg(m, false);
        try testing.expectEqual(want_def[0], r_def[10].arg.i);
        try testing.expectEqual(want_def[1], r_def[11].arg.i);
        try testing.expectEqual(want_def[2], r_def[12].arg.i);

        var e_inv: block.Emitter = .{ .a = a, .cfg = &cfg, .w = &widths, .o = .{ .format = .release_fp8, .world = 4, .batch_invariant = true }, .n = m, .start = 0 };
        try release_moe.body(&e_inv, 3, m, try e_inv.buf("w.out", .{}, .bf16, &.{ m, cfg.hidden }), "bias", try e_inv.buf("L.moe", .{}, .f32, &.{ m, cfg.hidden }));
        const r_inv = e_inv.out.items[0].args;
        try testing.expectEqual(@as(i64, 1), r_inv[10].arg.i);
        try testing.expectEqual(@as(i64, 2), r_inv[11].arg.i);
        try testing.expectEqual(@as(i64, 0), r_inv[12].arg.i);
    }

    // TFQ attention split & MoE router: verify attnSplit(n, true) == 1 while default flips 4 -> 1.
    try testing.expectEqual(@as(i64, 4), bi.attnSplit(1, false));
    try testing.expectEqual(@as(i64, 4), bi.attnSplit(2, false));
    try testing.expectEqual(@as(i64, 1), bi.attnSplit(3, false));
    try testing.expectEqual(@as(i64, 1), bi.attnSplit(1, true));
    try testing.expectEqual(@as(i64, 1), bi.attnSplit(2, true));
    try testing.expectEqual(@as(i64, 1), bi.attnSplit(3, true));
    try testing.expect(!bi.routerFoldGroup(true, .{ 1, 2, 0 }, 385, true));
    try testing.expect(bi.routerFoldGroup(true, .{ 1, 2, 0 }, 385, false));
    _ = block_moe;
}

test "dsv41 batch invariance: fail-before detects greedy concurrent drift and pass-after hits 0-ULP" {
    const gpa = testing.allocator;
    for ([_]u8{ 2, 4, 8 }) |cohort| {
        // Greedy (keyed=false), DSpark drafts ON with DEPTH_JOINT=2 and copy drafter active.
        const plan = inv.makePlan(cohort, .mid, true, false, false, .length);

        // Fail-before: unpinned dispatch triggers row-count-dependent reassociation and flips greedy output.
        var bad: runner_mod.Harness = .{
            .gpa = gpa,
            .policy = .{},
            .drift = .dispatch_sensitive,
            .joint_mode = 2,
            .plain_streams = 0,
        };
        const maybe_div = try bad.checkLogitInvariance(plan);
        try testing.expect(maybe_div != null);
        const d = maybe_div.?;
        try testing.expectEqualStrings("reference", d.stream_id);
        try testing.expectEqual(cohort, d.cohort_width);
        try testing.expectEqual(bi.DivergenceKind.token_mismatch, d.kind);
        try testing.expect(d.token_solo != d.token_cohort);
        try testing.expect(d.max_abs_diff > 0.0);
        try testing.expect(d.max_ulp_diff >= 1);

        // Pass-after: batch_invariant=true achieves exact 0-ULP / 0-token invariance on the identical workload.
        var good: runner_mod.Harness = .{
            .gpa = gpa,
            .policy = bi.Config.invariant(),
            .drift = .dispatch_sensitive,
            .joint_mode = 2,
            .plain_streams = 0,
        };
        try testing.expect((try good.checkLogitInvariance(plan)) == null);
    }

    // lanes.invariance.checkPlan detects TokenMismatch on unpinned C=8 and shrinks to the minimal failing cohort.
    var tok_a: [64]u32 = undefined;
    var tok_b: [64]u32 = undefined;
    var rng_a: [128]u64 = undefined;
    var rng_b: [128]u64 = undefined;
    var solo: inv.Observation = .{ .tokens = &tok_a, .rng_positions = &rng_a };
    var batch: inv.Observation = .{ .tokens = &tok_b, .rng_positions = &rng_b };
    var failing: runner_mod.Harness = .{ .gpa = gpa, .policy = .{}, .drift = .dispatch_sensitive, .joint_mode = 2 };
    const c8_mid = inv.makePlan(8, .mid, true, false, false, .length);
    try testing.expectError(error.TokenMismatch, inv.checkPlan(failing.runner(), c8_mid, &solo, &batch));
    try testing.expectEqual(@as(u8, 2), failing.last_cohort);
    const c8_before = inv.makePlan(8, .before, true, false, false, .length);
    try testing.expectError(error.TokenMismatch, inv.checkPlan(failing.runner(), c8_before, &solo, &batch));
    try testing.expectEqual(@as(u8, 4), failing.last_cohort);
}

test "dsv41 batch invariance: sub-ULP logit drift without token flip is caught bit-for-bit" {
    const gpa = testing.allocator;
    const plan = inv.makePlan(4, .before, true, false, false, .length);
    var sub: runner_mod.Harness = .{
        .gpa = gpa,
        .policy = .{},
        .drift = .sub_ulp_only,
        .joint_mode = 2,
        .plain_streams = 0,
    };
    const div = (try sub.checkLogitInvariance(plan)) orelse return error.ExpectedLogitDivergence;
    try testing.expectEqualStrings("reference", div.stream_id);
    try testing.expectEqual(@as(u8, 4), div.cohort_width);
    try testing.expectEqual(div.token_solo, div.token_cohort);
    try testing.expect(div.kind == .top1_logit_bits or div.kind == .topk_logit_bits);
    try testing.expect(div.max_abs_diff > 0.0);
    try testing.expect(div.max_ulp_diff >= 1);

    // Enabling batch_invariant clears the bit-level logit drift completely.
    var fixed: runner_mod.Harness = .{
        .gpa = gpa,
        .policy = bi.Config.invariant(),
        .drift = .sub_ulp_only,
        .joint_mode = 2,
        .plain_streams = 0,
    };
    try testing.expect((try fixed.checkLogitInvariance(plan)) == null);
}

test "dsv41 batch invariance: full lanes.invariance matrix passes across cohorts 2, 4, 8" {
    const gpa = testing.allocator;
    var tok_a: [64]u32 = undefined;
    var tok_b: [64]u32 = undefined;
    var rng_a: [128]u64 = undefined;
    var rng_b: [128]u64 = undefined;
    var solo: inv.Observation = .{ .tokens = &tok_a, .rng_positions = &rng_a };
    var batch: inv.Observation = .{ .tokens = &tok_b, .rng_positions = &rng_b };
    var harness: runner_mod.Harness = .{
        .gpa = gpa,
        .policy = bi.Config.invariant(),
        .drift = .dispatch_sensitive,
        .joint_mode = 2,
        .plain_streams = 0,
    };
    try inv.check(harness.runner(), &solo, &batch);

    // Verify bit-exact top-k logits across cohorts 2, 4, 8, phases, drafts off/on, and plain_streams=3.
    for ([_]usize{ 0, 3 }) |plain_cut| {
        harness.plain_streams = plain_cut;
        for ([_]u8{ 2, 4, 8 }) |cohort| {
            for ([_]inv.Phase{ .before, .mid, .finish }) |phase| {
                for ([_]bool{ false, true }) |drafts| {
                    for ([_]bool{ false, true }) |keyed| {
                        for ([_]bool{ false, true }) |restored| {
                            for ([_]inv.Stop{ .length, .natural }) |stop| {
                                const p = inv.makePlan(cohort, phase, drafts, keyed, restored, stop);
                                try testing.expect((try harness.checkLogitInvariance(p)) == null);
                            }
                        }
                    }
                }
            }
        }
    }

    // Strict mode (decoupled per-stream depth) also achieves 0-ULP / 0-token invariance.
    var strict: runner_mod.Harness = .{
        .gpa = gpa,
        .policy = bi.Config.invariantStrict(),
        .drift = .dispatch_sensitive,
        .joint_mode = 2,
        .plain_streams = 3,
    };
    for ([_]u8{ 2, 4, 8 }) |cohort| {
        const p = inv.makePlan(cohort, .mid, true, false, false, .length);
        try testing.expect((try strict.checkLogitInvariance(p)) == null);
    }
}

test "dsv41 batch invariance: compareTraces reports every divergence kind accurately" {
    var a_steps: [4]bi.StepRecord = .{
        .{ .token = 5, .top1_logit = 4.0, .topk_ids = .{ 5, 1, 2, 3 }, .topk_logits = .{ 4.0, 3.5, 2.0, 1.0 }, .row_bucket = 1 },
        .{ .token = 9, .top1_logit = 3.0, .topk_ids = .{ 9, 4, 2, 1 }, .topk_logits = .{ 3.0, 2.5, 1.5, 0.5 }, .row_bucket = 1 },
        .{},
        .{},
    };
    var b_steps = a_steps;
    b_steps[1].row_bucket = 8;
    var ta: bi.StreamTrace = .{ .stream_id = "s0", .steps = &a_steps, .count = 2, .reason_tag = 1 };
    var tb: bi.StreamTrace = .{ .stream_id = "s0", .steps = &b_steps, .count = 2, .reason_tag = 1 };
    try testing.expect(bi.compareTraces(&ta, &tb, 4) == null);

    // 1-ULP shift on top-k logit k=2.
    b_steps[1].topk_logits[2] = std.math.nextAfter(f32, b_steps[1].topk_logits[2], 2.0);
    const d_topk = bi.compareTraces(&ta, &tb, 4).?;
    try testing.expectEqual(bi.DivergenceKind.topk_logit_bits, d_topk.kind);
    try testing.expectEqual(@as(usize, 1), d_topk.step);
    try testing.expectEqual(@as(u32, 1), d_topk.max_ulp_diff);
    try testing.expectEqual(@as(u32, 1), d_topk.solo_bucket);
    try testing.expectEqual(@as(u32, 8), d_topk.cohort_bucket);

    // Top-k id swap without token mismatch.
    b_steps[1].topk_logits[2] = a_steps[1].topk_logits[2];
    b_steps[1].topk_ids[2] = 7;
    try testing.expectEqual(bi.DivergenceKind.topk_id_mismatch, bi.compareTraces(&ta, &tb, 4).?.kind);

    // 1-ULP shift on top-1 logit.
    b_steps[1].topk_ids[2] = a_steps[1].topk_ids[2];
    b_steps[1].top1_logit = std.math.nextAfter(f32, b_steps[1].top1_logit, 4.0);
    try testing.expectEqual(bi.DivergenceKind.top1_logit_bits, bi.compareTraces(&ta, &tb, 4).?.kind);

    // Step count and stop reason mismatches.
    b_steps[1].top1_logit = a_steps[1].top1_logit;
    tb.count = 1;
    try testing.expectEqual(bi.DivergenceKind.step_count_mismatch, bi.compareTraces(&ta, &tb, 4).?.kind);
    tb.count = 2;
    tb.reason_tag = 2;
    try testing.expectEqual(bi.DivergenceKind.stop_reason_mismatch, bi.compareTraces(&ta, &tb, 4).?.kind);
}

test "dsv41 batch invariance: a peer-only logit defect preserves reference scheduling but is detected" {
    var h: runner_mod.Harness = .{
        .gpa = testing.allocator,
        .drift = .sub_ulp_only,
        .drift_stream = 1,
    };
    const p = inv.makePlan(4, .mid, true, false, false, .length);
    var tok_a: [64]u32 = undefined;
    var tok_b: [64]u32 = undefined;
    var rng_a: [128]u64 = undefined;
    var rng_b: [128]u64 = undefined;
    var a: inv.Observation = .{ .tokens = &tok_a, .rng_positions = &rng_a };
    var b: inv.Observation = .{ .tokens = &tok_b, .rng_positions = &rng_b };
    try h.execute(p, &a, null);
    h.policy = bi.Config.invariant();
    try h.execute(p, &b, null);
    try testing.expectEqualSlices(u32, a.tokens[0..a.token_count], b.tokens[0..b.token_count]);
    try testing.expectEqualSlices(u64, a.rng_positions[0..a.rng_count], b.rng_positions[0..b.rng_count]);
    try testing.expectEqualSlices(u64, &a.join_rounds, &b.join_rounds);
    try testing.expectEqualSlices(u64, &a.leave_rounds, &b.leave_rounds);
    h.policy = .{};
    const d = (try h.checkLogitInvariance(p)) orelse return error.ExpectedPeerDivergence;
    try testing.expectEqualStrings("peer1", d.stream_id);
    try testing.expectEqual(bi.DivergenceKind.top1_logit_bits, d.kind);
    try testing.expectEqual(d.token_solo, d.token_cohort);
    try testing.expect(d.max_ulp_diff > 0);
    h.policy = bi.Config.invariant();
    try testing.expect((try h.checkLogitInvariance(p)) == null);
}

test "dsv41 batch invariance: terminal trace overflow cannot return truncated equality" {
    var h: runner_mod.Harness = .{ .gpa = testing.allocator, .policy = bi.Config.invariant() };
    var p = inv.makePlan(1, .mid, false, false, false, .length);
    p.reference_max_new = 4;
    var tokens: [64]u32 = undefined;
    var rng: [128]u64 = undefined;
    var out: inv.Observation = .{ .tokens = &tokens, .rng_positions = &rng };
    var steps: [3]bi.StepRecord = undefined;
    var tr: bi.StreamTrace = .{ .steps = &steps };
    try testing.expectError(error.TraceBufferTooSmall, h.execute(p, &out, &tr));
}

test "dsv41 batch invariance: direct APIs reject invalid cohorts before any allocation" {
    var failing = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = 0 });
    var h: runner_mod.Harness = .{ .gpa = failing.allocator(), .policy = bi.Config.invariant() };
    var tok: [64]u32 = undefined;
    var rng: [128]u64 = undefined;
    var out: inv.Observation = .{ .tokens = &tok, .rng_positions = &rng };
    for ([_]u8{ 0, runner_mod.max_cohort + 1, 255 }) |cohort| {
        const p = inv.makePlan(cohort, .mid, true, false, false, .length);
        try testing.expectError(error.BadCohort, h.execute(p, &out, null));
        try testing.expectError(error.BadCohort, h.checkLogitInvariance(p));
    }
    try testing.expectEqual(@as(usize, 0), failing.alloc_index);
}

fn allocationCase(gpa: std.mem.Allocator, drafts: bool, check_logits: bool) !void {
    const fail: *testing.FailingAllocator = @ptrCast(@alignCast(gpa.ptr));
    var h: runner_mod.Harness = .{ .gpa = gpa, .policy = bi.Config.invariant() };
    var p = inv.makePlan(2, .mid, drafts, true, true, .length);
    p.reference_max_new = 4;
    p.peer_max_new[1] = 3;
    p.joins[1] = 0;
    if (check_logits) {
        try testing.expect((try h.checkLogitInvariance(p)) == null);
    } else {
        var tok: [64]u32 = undefined;
        var rng: [128]u64 = undefined;
        var steps: [4]bi.StepRecord = undefined;
        var tr: bi.StreamTrace = .{ .steps = &steps };
        var out: inv.Observation = .{ .tokens = &tok, .rng_positions = &rng };
        try h.execute(p, &out, &tr);
        try testing.expectEqual(@as(usize, 4), out.token_count);
    }
    // Arena capacity resets may recover from OOM; validate success above, then let the checker verify cleanup.
    if (fail.has_induced_failure) return error.OutOfMemory;
}

test "dsv41 batch invariance: execute and all-stream comparison unwind every allocation failure" {
    // Disable in-place growth so allocation indices are stable across allocator address layouts.
    var backing = testing.FailingAllocator.init(testing.allocator, .{ .resize_fail_index = 0 });
    for ([_]bool{ false, true }) |drafts| {
        for ([_]bool{ false, true }) |check_logits| {
            try testing.checkAllAllocationFailures(backing.allocator(), allocationCase, .{ drafts, check_logits });
        }
    }
}

test "dsv41 batch invariance: trace validation rejects missing excess and mismatched records" {
    var steps: [2]bi.StepRecord = .{ .{ .token = 3 }, .{ .token = 4 } };
    var tr: bi.StreamTrace = .{ .steps = &steps, .count = 1 };
    try testing.expectError(error.TraceCountMismatch, tr.verifyEmitted(&.{ 3, 4 }));
    tr.count = 2;
    try testing.expectError(error.TraceCountMismatch, tr.verifyEmitted(&.{3}));
    try testing.expectError(error.TraceTokenMismatch, tr.verifyEmitted(&.{ 3, 5 }));
    try tr.verifyEmitted(&.{ 3, 4 });
}

test "dsv41 batch invariance: caller trace capacities at every boundary with drafts and keyed sampling" {
    var h: runner_mod.Harness = .{ .gpa = testing.allocator, .policy = bi.Config.invariant() };
    var tok: [64]u32 = undefined;
    var rng: [128]u64 = undefined;
    var out: inv.Observation = .{ .tokens = &tok, .rng_positions = &rng };
    var steps: [4]bi.StepRecord = undefined;
    for ([_]bool{ false, true }) |drafts| {
        var p = inv.makePlan(2, .mid, drafts, true, true, .length);
        p.reference_max_new = 4;
        p.peer_max_new[1] = 3;
        for (0..steps.len) |capacity| {
            var tr: bi.StreamTrace = .{ .steps = steps[0..capacity] };
            try testing.expectError(error.TraceBufferTooSmall, h.execute(p, &out, &tr));
            try testing.expectEqual(@as(usize, 0), out.token_count);
        }
        var tr: bi.StreamTrace = .{ .steps = &steps };
        try h.execute(p, &out, &tr);
        try testing.expectEqual(@as(usize, 4), tr.count);
        try tr.verifyEmitted(out.tokens[0..out.token_count]);
    }
}
