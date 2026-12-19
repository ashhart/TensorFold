//! Shader contract, decoder 0-ULP, GPU routing plan, and decode/prefill parity tests for Qwen4 Metal SF MoE.
const std = @import("std");
const t = std.testing;
const plan_mod = @import("metal_safetensors_moe_plan.zig");
const oracle = plan_mod.oracle;
const km = @import("metal_safetensors_moe_kernels.zig");
const exp_mod = @import("metal_safetensors_experts.zig");
const sim = @import("metal_safetensors_experts_sim.zig");
const control = @import("metal_control.zig");

fn fillNvfp4Weights(rng: std.Random, w: []u8, s: []u8) void {
    const valid_scales = [_]u8{ 0x38, 0x3C, 0x40, 0x30, 0x28, 0xB8, 0x34, 0x44 };
    for (w) |*b| b.* = rng.int(u8);
    for (s) |*b| b.* = valid_scales[rng.uintLessThan(usize, valid_scales.len)];
}

fn fillFp8Weights(rng: std.Random, w: []u8, s: []u8, is_bf16: bool) void {
    const valid_codes = [_]u8{ 0x00, 0x20, 0x28, 0x30, 0x38, 0x40, 0xA8, 0xB0, 0xB8, 0xC0 };
    for (w) |*b| b.* = valid_codes[rng.uintLessThan(usize, valid_codes.len)];
    if (is_bf16) {
        var i: usize = 0;
        while (i < s.len) : (i += 2) {
            const v: f32 = 0.0625 * @as(f32, @floatFromInt(1 + rng.uintLessThan(usize, 8)));
            std.mem.writeInt(u16, s[i..][0..2], sim.bf16FromF32(v), .little);
        }
    } else {
        var i: usize = 0;
        while (i < s.len) : (i += 4) {
            const v: f32 = 0.0625 * @as(f32, @floatFromInt(1 + rng.uintLessThan(usize, 8)));
            std.mem.writeInt(u32, s[i..][0..4], @bitCast(v), .little);
        }
    }
}

test "Qwen4 Metal SF experts: shader contract, ABI layout, and 35B byte accounting" {
    try control.audit(km.source);
    try t.expect(std.mem.startsWith(u8, km.source, "#include <metal_stdlib>\n"));
    try t.expect(std.mem.indexOf(u8, km.source, "#pragma METAL fp contract(off)") != null);
    for (km.pipe_names) |name| {
        const decl = try std.fmt.allocPrint(t.allocator, "void {s}(", .{name});
        defer t.allocator.free(decl);
        try t.expectEqual(@as(usize, 1), std.mem.count(u8, km.source, decl));
    }

    const g35b: exp_mod.Geometry = .{ .layers = 40, .experts = 256, .top_k = 8, .hidden = 2048, .intermediate = 512, .max_rows = 16 };
    const nv = try exp_mod.byteBudget(.nvfp4_g16, .f32, g35b);
    try t.expectEqual(@as(u64, 18_119_516_160), nv.expert_bytes.total_model_bytes);
    try t.expectEqual(@as(u64, 40 * 256 * 64), nv.descriptor_bytes);
    try t.expectEqual(nv.expert_bytes.total_model_bytes + nv.descriptor_bytes + nv.plan_scratch_bytes, nv.total_device_bytes);

    const fp8 = try exp_mod.byteBudget(.fp8_block128, .f32, g35b);
    try t.expectEqual(@as(u64, 32_220_119_040), fp8.expert_bytes.total_model_bytes);
    try t.expectEqual(@as(u64, 40 * 256 * 64), fp8.descriptor_bytes);
    try t.expect(fp8.total_device_bytes > nv.total_device_bytes);
}

test "Qwen4 Metal SF experts: exhaustive E2M1 and E4M3 decoder 0-ULP parity vs oracle" {
    for (0..16) |n| {
        const nib: u4 = @intCast(n);
        try t.expectEqual(@as(u32, @bitCast(oracle.decodeE2m1(nib))), @as(u32, @bitCast(sim.simDecodeE2m1(nib))));
    }
    for (0..256) |c| {
        const code: u8 = @intCast(c);
        const got = sim.simDecodeE4m3(code);
        const want = oracle.decodeE4m3(code);
        if (!oracle.isE4m3Finite(code)) {
            try t.expect(std.math.isNan(got));
            try t.expect(std.math.isNan(want));
        } else {
            try t.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
        }
    }
}

test "Qwen4 Metal SF experts: GPU routing plan matches host Plan.build and flags faults" {
    const a = t.allocator;
    const num_experts: usize = 8;
    const top_k: usize = 3;
    for ([_]usize{ 1, 2, 5, 13 }) |num_tokens| {
        var prng = std.Random.DefaultPrng.init(0x7695_0001 +% num_tokens);
        const rng = prng.random();
        const total_pairs = num_tokens * top_k;
        const picks = try a.alloc(u32, total_pairs);
        defer a.free(picks);
        const weights = try a.alloc(f32, total_pairs);
        defer a.free(weights);
        for (0..num_tokens) |tok| {
            var used: [num_experts]bool = @splat(false);
            for (0..top_k) |s| {
                var e = rng.uintLessThan(usize, num_experts);
                while (used[e]) e = (e + 1) % num_experts;
                used[e] = true;
                picks[tok * top_k + s] = @intCast(e);
                weights[tok * top_k + s] = 0.25 + 0.1 * @as(f32, @floatFromInt(s));
            }
        }
        var host_plan = try plan_mod.Plan.build(a, num_tokens, top_k, num_experts, picks, weights);
        defer host_plan.deinit(a);
        var gpu_plan = try sim.SimPlanBuffers.alloc(a, num_tokens, top_k, num_experts);
        defer gpu_plan.deinit(a);
        const layout = try km.ScratchLayout.init(num_tokens, top_k, num_experts);
        sim.simPlan(picks, weights, .{
            .num_tokens = @intCast(num_tokens),
            .top_k = @intCast(top_k),
            .num_experts = @intCast(num_experts),
            .tile_pairs = @intCast(layout.plan.tile_pairs),
            .max_tiles = @intCast(layout.plan.max_tiles),
        }, &gpu_plan);
        try t.expectEqual(@as(u32, 0), gpu_plan.status);
        try t.expectEqualSlices(u32, host_plan.expert_offsets, gpu_plan.expert_offsets);
        try t.expectEqualSlices(u32, host_plan.bucket_tokens, gpu_plan.bucket_tokens);
        try t.expectEqualSlices(u32, host_plan.bucket_pairs, gpu_plan.bucket_pairs);
        try t.expectEqualSlices(f32, host_plan.bucket_weights, gpu_plan.bucket_weights);
        try t.expectEqual(@as(u32, @intCast(host_plan.active_experts.len)), gpu_plan.plan_counts[0]);
        try t.expectEqual(@as(u32, @intCast(host_plan.tiles.len)), gpu_plan.plan_counts[1]);
        try t.expectEqualSlices(u32, host_plan.active_experts, gpu_plan.active_experts[0..gpu_plan.plan_counts[0]]);
        for (host_plan.tiles, 0..) |ht, i| {
            try t.expectEqual(km.DeviceTile.fromDispatchTile(ht), gpu_plan.tiles[i]);
        }
    }

    var fault_plan = try sim.SimPlanBuffers.alloc(a, 1, 2, 4);
    defer fault_plan.deinit(a);
    sim.simPlan(&.{ 0, 4 }, &.{ 0.5, 0.5 }, .{ .num_tokens = 1, .top_k = 2, .num_experts = 4, .tile_pairs = 1, .max_tiles = 2 }, &fault_plan);
    try t.expect((fault_plan.status & km.fault_expert_oob) != 0);
    sim.simPlan(&.{ 2, 2 }, &.{ 0.5, 0.5 }, .{ .num_tokens = 1, .top_k = 2, .num_experts = 4, .tile_pairs = 1, .max_tiles = 2 }, &fault_plan);
    try t.expect((fault_plan.status & km.fault_dup_expert) != 0);
    sim.simPlan(&.{ 0, 1 }, &.{ std.math.nan(f32), 0.5 }, .{ .num_tokens = 1, .top_k = 2, .num_experts = 4, .tile_pairs = 1, .max_tiles = 2 }, &fault_plan);
    try t.expect((fault_plan.status & km.fault_nonfinite) != 0);
    sim.simPlan(&.{ 0, 1 }, &.{ 0.5, 0.5 }, .{ .num_tokens = 1, .top_k = 2, .num_experts = 4, .tile_pairs = 1, .max_tiles = 1 }, &fault_plan);
    try t.expect((fault_plan.status & km.fault_plan_overflow) != 0);
}

test "Qwen4 Metal SF experts: NVFP4 and Block-FP8 decode == 4-pair prefill 0-ULP, oracle, and faults" {
    const a = t.allocator;
    const cases = [_]struct { fmt: oracle.QuantFormat, hidden: usize, inter: usize }{
        .{ .fmt = .nvfp4_g16, .hidden = 64, .inter = 32 },
        .{ .fmt = .fp8_block128, .hidden = 256, .inter = 128 },
    };
    for (cases, 0..) |cs, ci| {
        var prng = std.Random.DefaultPrng.init(0x7695_1000 +% ci);
        const rng = prng.random();
        const experts_n: usize = 4;
        const top_k: usize = 2;
        const num_tokens: usize = 7;

        var arena = std.heap.ArenaAllocator.init(a);
        defer arena.deinit();
        const mem = arena.allocator();
        const descs = try mem.alloc(km.ExpertDesc, experts_n);
        var e0_gs_mut: []u8 = undefined;
        for (0..experts_n) |ei| {
            if (cs.fmt == .nvfp4_g16) {
                const gw = try mem.alloc(u8, cs.inter * (cs.hidden / 2));
                const gs = try mem.alloc(u8, cs.inter * (cs.hidden / 16));
                const uw = try mem.alloc(u8, cs.inter * (cs.hidden / 2));
                const us = try mem.alloc(u8, cs.inter * (cs.hidden / 16));
                const dw = try mem.alloc(u8, cs.hidden * (cs.inter / 2));
                const ds = try mem.alloc(u8, cs.hidden * (cs.inter / 16));
                fillNvfp4Weights(rng, gw, gs);
                fillNvfp4Weights(rng, uw, us);
                fillNvfp4Weights(rng, dw, ds);
                if (ei == 0) e0_gs_mut = gs;
                descs[ei] = .{
                    .gate_w = @intFromPtr(gw.ptr),
                    .gate_s = @intFromPtr(gs.ptr),
                    .up_w = @intFromPtr(uw.ptr),
                    .up_s = @intFromPtr(us.ptr),
                    .down_w = @intFromPtr(dw.ptr),
                    .down_s = @intFromPtr(ds.ptr),
                    .gate_s2 = 0.125,
                    .up_s2 = 0.25,
                    .down_s2 = 0.0625,
                    .scale_flags = 0,
                };
            } else {
                const bf_gate = (ei % 2 == 0);
                const gw = try mem.alloc(u8, cs.inter * cs.hidden);
                const gs = try mem.alloc(u8, (cs.inter / 128) * (cs.hidden / 128) * (if (bf_gate) @as(usize, 2) else 4));
                const uw = try mem.alloc(u8, cs.inter * cs.hidden);
                const us = try mem.alloc(u8, (cs.inter / 128) * (cs.hidden / 128) * 4);
                const dw = try mem.alloc(u8, cs.hidden * cs.inter);
                const ds = try mem.alloc(u8, (cs.hidden / 128) * (cs.inter / 128) * 2);
                fillFp8Weights(rng, gw, gs, bf_gate);
                fillFp8Weights(rng, uw, us, false);
                fillFp8Weights(rng, dw, ds, true);
                if (ei == 0) e0_gs_mut = gw;
                descs[ei] = .{
                    .gate_w = @intFromPtr(gw.ptr),
                    .gate_s = @intFromPtr(gs.ptr),
                    .up_w = @intFromPtr(uw.ptr),
                    .up_s = @intFromPtr(us.ptr),
                    .down_w = @intFromPtr(dw.ptr),
                    .down_s = @intFromPtr(ds.ptr),
                    .gate_s2 = 1.0,
                    .up_s2 = 1.0,
                    .down_s2 = 1.0,
                    .scale_flags = (if (bf_gate) km.scale_flag_gate_bf16 else 0) | km.scale_flag_down_bf16,
                };
            }
        }

        const x = try mem.alloc(u16, num_tokens * cs.hidden);
        for (x) |*v| v.* = sim.bf16FromF32((rng.float(f32) * 2.0 - 1.0) * 0.5);
        const picks = [_]u32{ 3, 0, 1, 0, 2, 0, 0, 3, 0, 1, 3, 2, 0, 2 };
        const weights = [_]f32{ 0.6, 0.4, 0.3, 0.7, 0.55, 0.45, 0.2, 0.8, 0.5, 0.5, 0.65, 0.35, 0.75, 0.25 };
        const shared_out = try mem.alloc(u16, num_tokens * cs.hidden);
        for (shared_out) |*v| v.* = sim.bf16FromF32((rng.float(f32) * 2.0 - 1.0) * 0.25);
        const shared_scales = [_]f32{ 0.5, 0.25, 0.75, 0.4, 0.6, 0.3, 0.8 };

        var batch_plan = try sim.SimPlanBuffers.alloc(mem, num_tokens, top_k, experts_n);
        const batch_layout = try km.ScratchLayout.init(num_tokens, top_k, experts_n);
        sim.simPlan(&picks, &weights, .{
            .num_tokens = num_tokens,
            .top_k = top_k,
            .num_experts = experts_n,
            .tile_pairs = @intCast(batch_layout.plan.tile_pairs),
            .max_tiles = @intCast(batch_layout.plan.max_tiles),
        }, &batch_plan);
        try t.expectEqual(@as(u32, 0), batch_plan.status);

        const batch_act = try mem.alloc(u16, num_tokens * top_k * cs.inter);
        const batch_pair_out = try mem.alloc(f32, num_tokens * top_k * cs.hidden);
        const batch_out = try mem.alloc(u16, num_tokens * cs.hidden);
        var batch_status: u32 = 0;
        const exp_args: km.ExpertArgs = .{
            .num_tokens = num_tokens,
            .top_k = top_k,
            .num_experts = experts_n,
            .hidden = @intCast(cs.hidden),
            .moe_inter = @intCast(cs.inter),
            .max_tiles = @intCast(batch_layout.plan.max_tiles),
        };
        sim.simGateUp(cs.fmt, x, descs, &batch_plan, batch_act, exp_args, &batch_status);
        sim.simDown(cs.fmt, batch_act, descs, &batch_plan, batch_pair_out, exp_args, &batch_status);
        sim.simCombine(batch_pair_out, &picks, &weights, shared_out, &shared_scales, batch_out, .{
            .num_tokens = num_tokens,
            .top_k = top_k,
            .num_experts = experts_n,
            .hidden = @intCast(cs.hidden),
            .has_shared = 1,
        }, &batch_status);
        try t.expectEqual(@as(u32, 0), batch_status);

        // Verify combine matches Plan.accumulateTokenOutputs at 0-ULP when has_shared = 0.
        var host_plan = try plan_mod.Plan.build(mem, num_tokens, top_k, experts_n, &picks, &weights);
        const host_tok_f32 = try mem.alloc(f32, num_tokens * cs.hidden);
        try host_plan.accumulateTokenOutputs(cs.hidden, batch_pair_out, host_tok_f32);
        const sim_noshare = try mem.alloc(u16, num_tokens * cs.hidden);
        var noshare_status: u32 = 0;
        sim.simCombine(batch_pair_out, &picks, &weights, shared_out, &shared_scales, sim_noshare, .{
            .num_tokens = num_tokens,
            .top_k = top_k,
            .num_experts = experts_n,
            .hidden = @intCast(cs.hidden),
            .has_shared = 0,
        }, &noshare_status);
        try t.expectEqual(@as(u32, 0), noshare_status);
        for (host_tok_f32, sim_noshare) |want_f, got_bf| {
            try t.expectEqual(sim.bf16FromF32(want_f), got_bf);
        }

        // Verify decode_1tok is 0-ULP identical to 4-pair grouped prefill for every token and pair.
        for (0..num_tokens) |tok| {
            var dec_plan = try sim.SimPlanBuffers.alloc(mem, 1, top_k, experts_n);
            const dec_picks = picks[tok * top_k ..][0..top_k];
            const dec_weights = weights[tok * top_k ..][0..top_k];
            sim.simPlan(dec_picks, dec_weights, .{ .num_tokens = 1, .top_k = top_k, .num_experts = experts_n, .tile_pairs = 1, .max_tiles = top_k }, &dec_plan);
            const dec_act = try mem.alloc(u16, top_k * cs.inter);
            const dec_pair = try mem.alloc(f32, top_k * cs.hidden);
            const dec_out = try mem.alloc(u16, cs.hidden);
            var dec_status: u32 = 0;
            const dec_args: km.ExpertArgs = .{ .num_tokens = 1, .top_k = top_k, .num_experts = experts_n, .hidden = @intCast(cs.hidden), .moe_inter = @intCast(cs.inter), .max_tiles = top_k };
            sim.simGateUp(cs.fmt, x[tok * cs.hidden ..][0..cs.hidden], descs, &dec_plan, dec_act, dec_args, &dec_status);
            sim.simDown(cs.fmt, dec_act, descs, &dec_plan, dec_pair, dec_args, &dec_status);
            sim.simCombine(dec_pair, dec_picks, dec_weights, shared_out[tok * cs.hidden ..][0..cs.hidden], shared_scales[tok .. tok + 1], dec_out, .{
                .num_tokens = 1,
                .top_k = top_k,
                .num_experts = experts_n,
                .hidden = @intCast(cs.hidden),
                .has_shared = 1,
            }, &dec_status);
            try t.expectEqual(@as(u32, 0), dec_status);
            try t.expectEqualSlices(u16, dec_out, batch_out[tok * cs.hidden ..][0..cs.hidden]);
            for (0..top_k * cs.hidden) |idx| {
                try t.expectEqual(@as(u32, @bitCast(dec_pair[idx])), @as(u32, @bitCast(batch_pair_out[tok * top_k * cs.hidden + idx])));
            }
        }

        // Swapping top_k routing slots keeps combine output 0-ULP identical.
        var swapped_picks: [picks.len]u32 = undefined;
        var swapped_weights: [weights.len]f32 = undefined;
        const swapped_pair_out = try mem.alloc(f32, batch_pair_out.len);
        for (0..num_tokens) |tok| {
            swapped_picks[tok * 2] = picks[tok * 2 + 1];
            swapped_picks[tok * 2 + 1] = picks[tok * 2];
            swapped_weights[tok * 2] = weights[tok * 2 + 1];
            swapped_weights[tok * 2 + 1] = weights[tok * 2];
            @memcpy(swapped_pair_out[(tok * 2) * cs.hidden ..][0..cs.hidden], batch_pair_out[(tok * 2 + 1) * cs.hidden ..][0..cs.hidden]);
            @memcpy(swapped_pair_out[(tok * 2 + 1) * cs.hidden ..][0..cs.hidden], batch_pair_out[(tok * 2) * cs.hidden ..][0..cs.hidden]);
        }
        const swapped_out = try mem.alloc(u16, num_tokens * cs.hidden);
        var swap_status: u32 = 0;
        sim.simCombine(swapped_pair_out, &swapped_picks, &swapped_weights, shared_out, &shared_scales, swapped_out, .{
            .num_tokens = num_tokens,
            .top_k = top_k,
            .num_experts = experts_n,
            .hidden = @intCast(cs.hidden),
            .has_shared = 1,
        }, &swap_status);
        try t.expectEqual(@as(u32, 0), swap_status);
        try t.expectEqualSlices(u16, batch_out, swapped_out);

        // Planted E4M3 NaN byte (0x7F) in expert 0 scale/weight sets fault_nonfinite deterministically.
        e0_gs_mut[0] = 0x7F;
        var nan_status: u32 = 0;
        sim.simGateUp(cs.fmt, x, descs, &batch_plan, batch_act, exp_args, &nan_status);
        try t.expect((nan_status & km.fault_nonfinite) != 0);

        // Malformed tile bucket bounds fail closed with fault_bad_shape before bucket reads.
        const saved_tile = batch_plan.tiles[0];
        batch_plan.tiles[0].bucket_begin = @intCast(num_tokens * top_k);
        var bad_tile_status: u32 = 0;
        sim.simGateUp(cs.fmt, x, descs, &batch_plan, batch_act, exp_args, &bad_tile_status);
        try t.expect((bad_tile_status & km.fault_bad_shape) != 0);
        bad_tile_status = 0;
        sim.simDown(cs.fmt, batch_act, descs, &batch_plan, batch_pair_out, exp_args, &bad_tile_status);
        try t.expect((bad_tile_status & km.fault_bad_shape) != 0);
        batch_plan.tiles[0] = saved_tile;
    }
}
