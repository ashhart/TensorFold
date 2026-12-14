//! Host tests proving concurrent==solo bitwise equality across 1..96 lanes, 5 shuffles, and planted faults.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const policy = @import("policy.zig");
const plan = @import("plan.zig");
const exec = @import("executor.zig");

fn mix64(v: u64) u64 {
    var x = v;
    x ^= x >> 30;
    x *%= 0xBF58476D1CE4E5B9;
    x ^= x >> 27;
    x *%= 0x94D049BB133111EB;
    return x ^ (x >> 31);
}

fn fillDeterministic(buf: []f32, seed: u64, scale: f32) void {
    for (buf, 0..) |*slot, i| {
        const bits = mix64(seed ^ (@as(u64, @intCast(i)) *% 0x9E3779B97F4A7C15));
        const raw: i32 = @as(i32, @intCast(bits & 0x3FF)) - 512;
        slot.* = @as(f32, @floatFromInt(raw)) * scale;
    }
}

fn makeLaneRoutes(out: []plan.Route, lane_id: usize, experts: usize, top_k: usize) void {
    var picked: [plan.max_top_k]u32 = undefined;
    var count: usize = 0;
    var probe: u64 = 0;
    while (count < top_k) : (probe += 1) {
        const h = mix64(0xCAFE_0000 ^ (@as(u64, @intCast(lane_id)) *% 0xD1B54A32D192ED03) ^ probe);
        const cand: u32 = @intCast(h % experts);
        var dup = false;
        for (picked[0..count]) |p| if (p == cand) {
            dup = true;
            break;
        };
        if (dup) continue;
        picked[count] = cand;
        count += 1;
    }
    var sum: f32 = 0.0;
    for (0..top_k) |k| {
        const b = mix64(0xBEEF_0000 ^ (@as(u64, @intCast(lane_id)) << 8) ^ k);
        const w: f32 = 0.1 + @as(f32, @floatFromInt(b & 0xFF)) / 255.0;
        out[k] = .{ .expert_id = picked[k], .weight = w };
        sum += w;
    }
    for (0..top_k) |k| out[k].weight /= sum;
}

fn shuffleOrder(order: []usize, seed: u64) void {
    for (order, 0..) |*slot, i| slot.* = i;
    var i: usize = order.len;
    while (i > 1) {
        i -= 1;
        const j: usize = @intCast(mix64(seed ^ @as(u64, @intCast(i))) % (i + 1));
        std.mem.swap(usize, &order[i], &order[j]);
    }
}

test "CUDA batch-invariant MoE: default off isolation and pre-MOSS-Image startup refusals" {
    try t.expectEqual(false, try policy.enabled());
    for ([_][]const u8{ "qwen4_moe", "qwen4_exp", "", "moss_image", "qwen4", "qwen4_text", "nemotron_h", "glm5_next", "qwen3_5", "lfm2_vl", "unlimited-ocr" }) |model| {
        for ([_]bool{ false, true }) |moss| {
            const why = policy.refusalFor(model, moss).?;
            try t.expect(std.mem.indexOf(u8, why, policy.switch_name) != null);
        }
    }
}

test "CUDA batch-invariant MoE: overflow-safe sizing, shape-only K-schedule and route validation" {
    const valid: plan.Shape = .{ .hidden = 64, .intermediate = 128, .experts = 32, .top_k = 4 };
    const l96 = try plan.ScratchLayout.compute(valid, 96);
    try t.expectEqual(@as(usize, 384), l96.max_assignments);
    try t.expect(l96.total_bytes > l96.per_route_out_bytes);

    try t.expectError(error.InvalidShape, plan.ScratchLayout.compute(valid, 0));
    try t.expectError(error.InvalidShape, plan.ScratchLayout.compute(valid, plan.max_lanes + 1));
    try t.expectError(error.InvalidShape, plan.ScratchLayout.compute(.{ .hidden = 0, .intermediate = 64, .experts = 8, .top_k = 2 }, 4));
    try t.expectError(error.Overflow, plan.ScratchLayout.compute(.{ .hidden = std.math.maxInt(usize) / 2, .intermediate = 64, .experts = 8, .top_k = 2 }, 4));

    // KSchedule depends strictly on (k_dim, tile) alone and stays identical for any lane count.
    const k64 = try plan.KSchedule.fixed(64, plan.k_tile_size);
    const k128 = try plan.KSchedule.fixed(128, plan.k_tile_size);
    const k256 = try plan.KSchedule.fixed(256, plan.k_tile_size);
    try t.expectEqual(@as(usize, 1), k64.split_k);
    try t.expectEqual(@as(usize, 2), k128.split_k);
    try t.expectEqual(@as(usize, 4), k256.split_k);
    try t.expectError(error.InvalidShape, plan.KSchedule.fixed(0, 64));

    const dup_routes = [_]plan.Route{ .{ .expert_id = 3, .weight = 0.5 }, .{ .expert_id = 3, .weight = 0.5 } };
    try t.expectError(error.DuplicateExpertRoute, plan.buildGroupedBatch(a, .{ .hidden = 8, .intermediate = 8, .experts = 8, .top_k = 2 }, &dup_routes, 1));
    const oor_routes = [_]plan.Route{ .{ .expert_id = 0, .weight = 0.5 }, .{ .expert_id = 8, .weight = 0.5 } };
    try t.expectError(error.ExpertOutOfRange, plan.buildGroupedBatch(a, .{ .hidden = 8, .intermediate = 8, .experts = 8, .top_k = 2 }, &oor_routes, 1));
    const nan_routes = [_]plan.Route{ .{ .expert_id = 0, .weight = std.math.nan(f32) }, .{ .expert_id = 1, .weight = 0.5 } };
    try t.expectError(error.NonFiniteRouteWeight, plan.buildGroupedBatch(a, .{ .hidden = 8, .intermediate = 8, .experts = 8, .top_k = 2 }, &nan_routes, 1));
}

test "CUDA batch-invariant MoE: concurrent==solo bitwise equality across 1, 4, 16, 64, 96 lanes and 5 shuffles" {
    const shape: plan.Shape = .{ .hidden = 128, .intermediate = 128, .experts = 16, .top_k = 4 };
    const vocab: usize = 32;
    const max_test_lanes: usize = 96;

    const gate_w = try a.alloc(f32, shape.experts * shape.intermediate * shape.hidden);
    defer a.free(gate_w);
    const up_w = try a.alloc(f32, shape.experts * shape.intermediate * shape.hidden);
    defer a.free(up_w);
    const down_w = try a.alloc(f32, shape.experts * shape.hidden * shape.intermediate);
    defer a.free(down_w);
    const lm_head = try a.alloc(f32, vocab * shape.hidden);
    defer a.free(lm_head);
    fillDeterministic(gate_w, 0x101, 0.0025);
    fillDeterministic(up_w, 0x202, 0.0025);
    fillDeterministic(down_w, 0x303, 0.0025);
    fillDeterministic(lm_head, 0x404, 0.01);
    const weights: exec.ExpertWeights = .{ .gate = gate_w, .up = up_w, .down = down_w };

    const all_inputs = try a.alloc(f32, max_test_lanes * shape.hidden);
    defer a.free(all_inputs);
    fillDeterministic(all_inputs, 0x505, 0.005);
    const all_routes = try a.alloc(plan.Route, max_test_lanes * shape.top_k);
    defer a.free(all_routes);
    for (0..max_test_lanes) |lane| {
        makeLaneRoutes(all_routes[lane * shape.top_k ..][0..shape.top_k], lane, shape.experts, shape.top_k);
    }

    // Compute exact solo baseline hidden state and token for every lane 0..95.
    const solo_hidden = try a.alloc(f32, max_test_lanes * shape.hidden);
    defer a.free(solo_hidden);
    var solo_tokens: [max_test_lanes]u32 = undefined;
    for (0..max_test_lanes) |lane| {
        try exec.executeSolo(
            a,
            weights,
            all_inputs[lane * shape.hidden ..][0..shape.hidden],
            all_routes[lane * shape.top_k ..][0..shape.top_k],
            shape,
            solo_hidden[lane * shape.hidden ..][0..shape.hidden],
        );
        solo_tokens[lane] = exec.argmaxToken(solo_hidden[lane * shape.hidden ..][0..shape.hidden], lm_head, vocab);
    }

    const batch_sizes = [_]usize{ 1, 4, 16, 64, 96 };
    const shuffle_seeds = [_]u64{ 11, 222, 3333, 44444, 555555 };
    var order_buf: [max_test_lanes]usize = undefined;

    for (batch_sizes) |batch| {
        const b_in = try a.alloc(f32, batch * shape.hidden);
        defer a.free(b_in);
        const b_routes = try a.alloc(plan.Route, batch * shape.top_k);
        defer a.free(b_routes);
        const b_out = try a.alloc(f32, batch * shape.hidden);
        defer a.free(b_out);

        for (shuffle_seeds, 0..) |s_seed, sh_idx| {
            const order = order_buf[0..batch];
            shuffleOrder(order, s_seed);
            for (order, 0..) |lane_id, row| {
                @memcpy(b_in[row * shape.hidden ..][0..shape.hidden], all_inputs[lane_id * shape.hidden ..][0..shape.hidden]);
                // Also permute per-row route arrival order to prove canonical ascending scatter-reduce invariance.
                for (0..shape.top_k) |k| {
                    const src_k = (k + sh_idx) % shape.top_k;
                    b_routes[row * shape.top_k + k] = all_routes[lane_id * shape.top_k + src_k];
                }
            }
            const stats = try exec.executeGrouped(a, weights, b_in, b_routes, batch, shape, b_out, .{});
            try t.expectEqual(batch, stats.active_lanes);
            try t.expectEqual(@as(usize, 2), stats.gate_split_k);
            try t.expectEqual(@as(usize, 2), stats.down_split_k);
            if (batch == 96) try t.expect(stats.avgLanesPerActiveExpert() > 4.0);

            for (order, 0..) |lane_id, row| {
                const want = solo_hidden[lane_id * shape.hidden ..][0..shape.hidden];
                const got = b_out[row * shape.hidden ..][0..shape.hidden];
                for (want, got) |w_val, g_val| {
                    try t.expectEqual(@as(u32, @bitCast(w_val)), @as(u32, @bitCast(g_val)));
                }
                try t.expectEqual(solo_tokens[lane_id], exec.argmaxToken(got, lm_head, vocab));
            }
        }
    }
}

test "CUDA batch-invariant MoE: planted mutations (non-ascending scatter, batch K-split, overflow) are caught" {
    const shape: plan.Shape = .{ .hidden = 128, .intermediate = 128, .experts = 8, .top_k = 4 };
    const gate_w = try a.alloc(f32, shape.experts * shape.intermediate * shape.hidden);
    defer a.free(gate_w);
    const up_w = try a.alloc(f32, shape.experts * shape.intermediate * shape.hidden);
    defer a.free(up_w);
    const down_w = try a.alloc(f32, shape.experts * shape.hidden * shape.intermediate);
    defer a.free(down_w);
    fillDeterministic(gate_w, 0x701, 0.005);
    fillDeterministic(up_w, 0x702, 0.005);
    fillDeterministic(down_w, 0x703, 0.005);
    const weights: exec.ExpertWeights = .{ .gate = gate_w, .up = up_w, .down = down_w };

    const batch: usize = 4;
    const inputs = try a.alloc(f32, batch * shape.hidden);
    defer a.free(inputs);
    fillDeterministic(inputs, 0x704, 0.01);
    const routes = try a.alloc(plan.Route, batch * shape.top_k);
    defer a.free(routes);
    for (0..batch) |r| makeLaneRoutes(routes[r * shape.top_k ..][0..shape.top_k], r, shape.experts, shape.top_k);

    const solo_ref = try a.alloc(f32, batch * shape.hidden);
    defer a.free(solo_ref);
    for (0..batch) |r| {
        try exec.executeSolo(a, weights, inputs[r * shape.hidden ..][0..shape.hidden], routes[r * shape.top_k ..][0..shape.top_k], shape, solo_ref[r * shape.hidden ..][0..shape.hidden]);
    }

    // Mutation 1: non-ascending expert-ID scatter-reduce breaks bitwise equality.
    const bad_scatter = try a.alloc(f32, batch * shape.hidden);
    defer a.free(bad_scatter);
    _ = try exec.executeGrouped(a, weights, inputs, routes, batch, shape, bad_scatter, .{ .non_ascending_scatter = true });
    var scatter_diffs: usize = 0;
    for (solo_ref, bad_scatter) |w_val, g_val| {
        if (@as(u32, @bitCast(w_val)) != @as(u32, @bitCast(g_val))) scatter_diffs += 1;
    }
    try t.expect(scatter_diffs > 0);

    // Mutation 2: batch-size-dependent K-split breaks bitwise equality vs solo.
    const bad_ksplit = try a.alloc(f32, batch * shape.hidden);
    defer a.free(bad_ksplit);
    _ = try exec.executeGrouped(a, weights, inputs, routes, batch, shape, bad_ksplit, .{ .batch_dependent_k_split = true });
    var ksplit_diffs: usize = 0;
    for (solo_ref, bad_ksplit) |w_val, g_val| {
        if (@as(u32, @bitCast(w_val)) != @as(u32, @bitCast(g_val))) ksplit_diffs += 1;
    }
    try t.expect(ksplit_diffs > 0);

    // Mutation 3: overflow-inducing buffer sizing is caught by checked std.math.mul.
    try t.expectError(error.Overflow, plan.ScratchLayout.compute(.{ .hidden = std.math.maxInt(usize) / 4, .intermediate = 128, .experts = 8, .top_k = 4 }, 16));
}

test "CUDA batch-invariant MoE: K-schedule ceiling rejects overflowing padded extents" {
    const max = std.math.maxInt(usize);
    try t.expectError(error.Overflow, plan.KSchedule.fixed(max, 64));
    try t.expectError(error.Overflow, plan.KSchedule.fixed(max, 1));
    try t.expectError(error.Overflow, plan.KSchedule.fixed(max - 1, max));
}

test "CUDA batch-invariant MoE: checked split bounds and exact largest aligned schedule" {
    const max = std.math.maxInt(usize);
    const k = max - 255;
    const schedule = try plan.KSchedule.fixed(k, 64);
    var previous: usize = 0;
    for (0..schedule.split_k) |split| {
        const bounds = try schedule.sliceBounds(split);
        try t.expectEqual(previous, bounds.start);
        try t.expect(bounds.end >= bounds.start and bounds.end <= k);
        previous = bounds.end;
    }
    try t.expectEqual(k, previous);
    try t.expectError(error.InvalidSplit, schedule.sliceBounds(max));
    var bad = schedule;
    bad.tile = max;
    try t.expectError(error.Overflow, bad.sliceBounds(0));
    bad = schedule;
    bad.tiles_per_split = max;
    try t.expectError(error.Overflow, bad.sliceBounds(1));
    try t.expectError(error.InvalidShape, schedule.withSplits(0));
    try t.expectError(error.InvalidShape, schedule.withSplits(9));
    bad.total_tiles = max;
    try t.expectError(error.Overflow, bad.withSplits(4));
    try t.expectError(error.Overflow, plan.add(max, 1));
    try t.expectError(error.Overflow, plan.mul(max, 2));
    const small = try plan.KSchedule.fixed(1, 1);
    try t.expectError(error.InvalidShape, exec.fixedDotF32(&.{1}, &.{1}, small, 0));
    try t.expectError(error.InvalidShape, exec.fixedDotF32(&.{1}, &.{1}, small, 9));
}

test "CUDA batch-invariant MoE: maximum grouping remains bounded across every expert" {
    const shape: plan.Shape = .{ .hidden = 1, .intermediate = 1, .experts = plan.max_experts, .top_k = plan.max_top_k };
    var routes: [plan.max_lanes * plan.max_top_k]plan.Route = undefined;
    for (&routes, 0..) |*route, index| route.* = .{ .expert_id = @intCast(index % shape.experts), .weight = 1 };
    var grouped = try plan.buildGroupedBatch(a, shape, &routes, plan.max_lanes);
    defer grouped.deinit();
    try t.expectEqual(@as(usize, 2048), grouped.items.len);
    try t.expectEqual(@as(u32, 2048), grouped.expert_offsets[shape.experts]);
    for (0..shape.experts) |expert| try t.expectEqual(@as(usize, 4), (try grouped.expertSlice(expert)).len);
    try t.expectEqual(shape.top_k, (try grouped.rowCanonicalRoutes(plan.max_lanes - 1)).len);
    try t.expectError(error.ExpertOutOfRange, grouped.expertSlice(std.math.maxInt(usize)));
    try t.expectError(error.InvalidRow, grouped.rowCanonicalRoutes(std.math.maxInt(usize)));
    try t.expectError(error.InvalidBatchSize, plan.buildGroupedBatch(a, shape, &routes, std.math.maxInt(usize)));
}
