//! Host unit tests for Qwen4 Metal zero-copy safetensors MoE page alignment, routing plan, and FP32 oracle.
const std = @import("std");
const plan_mod = @import("metal_safetensors_moe_plan.zig");
const oracle = plan_mod.oracle;

const testing = std.testing;

fn f32Bytes(v: f32) [4]u8 {
    var out: [4]u8 = undefined;
    std.mem.writeInt(u32, &out, @bitCast(v), .little);
    return out;
}

fn bf16Bytes(raw: u16) [2]u8 {
    var out: [2]u8 = undefined;
    std.mem.writeInt(u16, &out, raw, .little);
    return out;
}

test "Qwen4 Metal SF plan: 16 KiB page-alignment windows, tail rounding, and u64 overflow guards" {
    const page = plan_mod.page_size;
    const base: u64 = 0x1_0000_0000;
    const file_size: u64 = 3 * page + 123;
    const mapped_len: u64 = 4 * page;

    const w0 = try plan_mod.computeNoCopyWindow(base, file_size, mapped_len, 0, page);
    try testing.expectEqual(base, w0.buffer_base_addr);
    try testing.expectEqual(@as(u64, 0), w0.window_offset);
    try testing.expectEqual(page, w0.window_len);
    try testing.expectEqual(@as(u64, 0), w0.tensor_offset_in_buffer);
    try testing.expectEqual(@as(u64, 0), w0.tail_padding_bytes);

    const w_unaligned = try plan_mod.computeNoCopyWindow(base, file_size, mapped_len, 16383, 2);
    try testing.expectEqual(base, w_unaligned.buffer_base_addr);
    try testing.expectEqual(@as(u64, 0), w_unaligned.window_offset);
    try testing.expectEqual(2 * page, w_unaligned.window_len);
    try testing.expectEqual(@as(u64, 16383), w_unaligned.tensor_offset_in_buffer);
    try testing.expectEqual(page - 1, w_unaligned.tail_padding_bytes);

    const w_tail = try plan_mod.computeNoCopyWindow(base, file_size, mapped_len, 2 * page + 7, page + 116);
    try testing.expectEqual(base + 2 * page, w_tail.buffer_base_addr);
    try testing.expectEqual(2 * page, w_tail.window_offset);
    try testing.expectEqual(2 * page, w_tail.window_len);
    try testing.expectEqual(@as(u64, 7), w_tail.tensor_offset_in_buffer);
    try testing.expectEqual(page - 123, w_tail.tail_padding_bytes);
    try testing.expect(w_tail.tensor_offset_in_buffer + w_tail.tensor_byte_len <= w_tail.window_len);

    const w_st = try plan_mod.computeSafetensorsWindow(base, file_size, mapped_len, 8 + 4096, page - 4104, 2 * page - 4104 + 10);
    try testing.expectEqual(page, w_st.window_offset);
    try testing.expectEqual(@as(u64, 0), w_st.tensor_offset_in_buffer);
    try testing.expectEqual(2 * page, w_st.window_len);
    try testing.expectEqual(page - 10, w_st.tail_padding_bytes);

    try testing.expectEqual(@as(u64, 0), try plan_mod.alignUpPage(0));
    try testing.expectEqual(page, try plan_mod.alignUpPage(1));
    try testing.expectEqual(page, try plan_mod.alignUpPage(page));
    try testing.expectEqual(2 * page, try plan_mod.alignUpPage(page + 1));

    const max_u64 = std.math.maxInt(u64);
    try testing.expectError(error.IntegerOverflow, plan_mod.alignUpPage(max_u64 - 10));
    try testing.expectError(error.NullMappingBase, plan_mod.computeNoCopyWindow(0, file_size, mapped_len, 0, 64));
    try testing.expectError(error.BasePointerUnaligned, plan_mod.computeNoCopyWindow(base + 4096, file_size, mapped_len, 0, 64));
    try testing.expectError(error.MappingLengthUnaligned, plan_mod.computeNoCopyWindow(base, file_size, mapped_len - 1, 0, 64));
    try testing.expectError(error.TailExceedsMapping, plan_mod.computeNoCopyWindow(base, file_size, 3 * page, 0, 64));
    try testing.expectError(error.EmptySlab, plan_mod.computeNoCopyWindow(base, file_size, mapped_len, 16, 0));
    try testing.expectError(error.EmptySlab, plan_mod.computeSafetensorsWindow(base, file_size, mapped_len, 64, 128, 128));
    try testing.expectError(error.EmptySlab, plan_mod.computeSafetensorsWindow(base, file_size, mapped_len, 64, 256, 128));
    try testing.expectError(error.OutOfBounds, plan_mod.computeNoCopyWindow(base, file_size, mapped_len, file_size, 1));
    try testing.expectError(error.OutOfBounds, plan_mod.computeNoCopyWindow(base, file_size, mapped_len, file_size - 10, 11));
    try testing.expectError(error.IntegerOverflow, plan_mod.computeNoCopyWindow(base, file_size, mapped_len, max_u64 - 8, 16));
    try testing.expectError(error.IntegerOverflow, plan_mod.computeNoCopyWindow(max_u64 - page + 1, file_size, mapped_len, 0, 16));
    try testing.expectError(error.IntegerOverflow, plan_mod.computeSafetensorsWindow(base, file_size, mapped_len, max_u64 - 4, 8, 16));
}

test "Qwen4 Metal SF plan: unified-memory residency budget, shard page coalescing, and 35B sizing" {
    const page = plan_mod.page_size;
    const gib: u64 = 1 << 30;

    const exact_budget: plan_mod.ResidencyBudget = .{
        .recommended_max_working_set = 32 * gib,
        .already_resident_bytes = 6 * gib,
        .os_headroom_bytes = 4 * gib,
        .active_scratch_bytes = 2 * gib,
    };
    const exact_rep = try plan_mod.validateResidencyBudget(exact_budget, 20 * gib);
    try testing.expectEqual(@as(u64, 12 * gib), exact_rep.fixed_bytes);
    try testing.expectEqual(@as(u64, 20 * gib), exact_rep.available_for_experts);
    try testing.expectEqual(@as(u64, 0), exact_rep.remaining_headroom_bytes);
    try testing.expectError(error.InsufficientUnifiedMemory, plan_mod.validateResidencyBudget(exact_budget, 20 * gib + 1));

    try testing.expectError(error.InvalidMemoryBudget, plan_mod.validateResidencyBudget(.{
        .recommended_max_working_set = 0,
        .already_resident_bytes = 0,
        .os_headroom_bytes = 0,
        .active_scratch_bytes = 0,
    }, 0));
    try testing.expectError(error.IntegerOverflow, plan_mod.validateResidencyBudget(.{
        .recommended_max_working_set = 32 * gib,
        .already_resident_bytes = std.math.maxInt(u64) - 10,
        .os_headroom_bytes = 100,
        .active_scratch_bytes = 0,
    }, 0));

    const spans = [_]plan_mod.ShardWindowRef{
        .{ .shard_id = 1, .window_offset = 4 * page, .window_len = 2 * page },
        .{ .shard_id = 0, .window_offset = 2 * page, .window_len = 3 * page },
        .{ .shard_id = 0, .window_offset = 0, .window_len = 3 * page },
        .{ .shard_id = 0, .window_offset = 10 * page, .window_len = page },
        .{ .shard_id = 1, .window_offset = 6 * page, .window_len = page },
    };
    const summary = try plan_mod.planShardResidency(testing.allocator, &spans, .{
        .recommended_max_working_set = 16 * page,
        .already_resident_bytes = 2 * page,
        .os_headroom_bytes = 2 * page,
        .active_scratch_bytes = page,
    });
    try testing.expectEqual(@as(u64, 9 * page), summary.unique_resident_bytes);
    try testing.expectEqual(@as(u64, 10 * page), summary.raw_window_bytes);
    try testing.expectEqual(@as(usize, 3), summary.merged_spans);
    try testing.expectEqual(@as(u64, 2 * page), summary.report.remaining_headroom_bytes);

    try testing.expectError(error.BasePointerUnaligned, plan_mod.planShardResidency(testing.allocator, &.{
        .{ .shard_id = 0, .window_offset = 128, .window_len = page },
    }, exact_budget));

    const nvfp4_35b = try oracle.estimateModelExpertBytes(.nvfp4_g16, .f32, 40, 256, 2048, 512);
    const fp8_35b = try oracle.estimateModelExpertBytes(.fp8_block128, .f32, 40, 256, 2048, 512);
    _ = try plan_mod.validateResidencyBudget(exact_budget, nvfp4_35b.total_model_bytes);
    try testing.expectError(error.InsufficientUnifiedMemory, plan_mod.validateResidencyBudget(exact_budget, fp8_35b.total_model_bytes));
    _ = try plan_mod.validateResidencyBudget(.{
        .recommended_max_working_set = 64 * gib,
        .already_resident_bytes = 6 * gib,
        .os_headroom_bytes = 6 * gib,
        .active_scratch_bytes = 2 * gib,
    }, fp8_35b.total_model_bytes);
}

test "Qwen4 Metal SF plan: decode vs 4-pair prefill dispatch, canonical order, and permutation invariance" {
    const decode_ids = [_]u32{ 7, 2, 5, 0 };
    const decode_w = [_]f32{ 0.1, 0.4, 0.2, 0.3 };
    var decode_plan = try plan_mod.Plan.build(testing.allocator, 1, 4, 8, &decode_ids, &decode_w);
    defer decode_plan.deinit(testing.allocator);
    try testing.expectEqual(plan_mod.DispatchMode.decode_1tok, decode_plan.mode);
    try testing.expectEqual(@as(usize, 1), decode_plan.tile_pairs);
    try testing.expectEqualSlices(u32, &.{ 0, 2, 5, 7 }, decode_plan.active_experts);
    try testing.expectEqual(@as(usize, 4), decode_plan.tiles.len);
    for (decode_plan.tiles, [_]u32{ 0, 2, 5, 7 }, 0..) |tile, eid, idx| {
        try testing.expectEqual(eid, tile.expert_id);
        try testing.expectEqual(@as(u32, @intCast(idx)), tile.bucket_begin);
        try testing.expectEqual(@as(u16, 1), tile.pair_count);
        try testing.expectEqual(@as(u32, 0), tile.tile_index_in_expert);
    }

    const base_ids = [_]u32{
        3, 1, 0, 5,
        5, 0, 3, 2,
        0, 3, 5, 1,
        3, 5, 2, 0,
        5, 3, 0, 4,
    };
    const base_w = [_]f32{
        1.0,  0.25, -1.0, 0.5,
        0.75, 0.5,  1.25, 0.25,
        0.5,  0.25, 0.75, 1.0,
        0.5,  1.5,  0.25, -0.5,
        0.25, 0.75, 1.0,  0.5,
    };
    var p_base = try plan_mod.Plan.build(testing.allocator, 5, 4, 6, &base_ids, &base_w);
    defer p_base.deinit(testing.allocator);
    try testing.expectEqual(plan_mod.DispatchMode.prefill_4pair, p_base.mode);
    try testing.expectEqual(@as(usize, 4), p_base.tile_pairs);
    try testing.expectEqualSlices(u32, &.{ 0, 5, 7, 9, 14, 15, 20 }, p_base.expert_offsets);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 4 }, p_base.bucket_tokens[0..5]);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 4 }, p_base.bucket_tokens[9..14]);

    try testing.expectEqual(@as(usize, 9), p_base.tiles.len);
    try testing.expect(p_base.tiles.len <= try plan_mod.maxDispatchTiles(5, 4, 6));
    try testing.expectEqual(@as(u16, 4), p_base.tiles[0].pair_count);
    try testing.expectEqual(@as(u16, 1), p_base.tiles[1].pair_count);
    try testing.expectEqual(@as(u32, 1), p_base.tiles[1].tile_index_in_expert);

    const hidden: usize = 3;
    var pair_out_base: [20 * hidden]f32 = undefined;
    const expert_vals = [_][hidden]f32{
        .{ 1.0e7, -0.125, 3.0 },
        .{ 1.0, 1.0e6, -2.5 },
        .{ -1.0e7, 0.5, 1.0e-3 },
        .{ 0.25, -1.0e6, 0.75 },
        .{ 1.0e-3, 2.0, -4.0 },
        .{ -0.5, 0.25, 1.0e5 },
    };
    for (0..20) |pair_idx| {
        const eid = base_ids[pair_idx];
        const tok_scale: f32 = @floatFromInt(1 + (pair_idx / 4));
        for (0..hidden) |d| {
            pair_out_base[pair_idx * hidden + d] = expert_vals[eid][d] * tok_scale;
        }
    }
    var tok_out_base: [5 * hidden]f32 = undefined;
    try p_base.accumulateTokenOutputs(hidden, &pair_out_base, &tok_out_base);

    const perms = [_][4]usize{
        .{ 3, 2, 1, 0 },
        .{ 2, 0, 3, 1 },
        .{ 1, 3, 0, 2 },
    };
    for (perms) |perm| {
        var perm_ids: [20]u32 = undefined;
        var perm_w: [20]f32 = undefined;
        var pair_out_perm: [20 * hidden]f32 = undefined;
        for (0..5) |tok| {
            for (0..4) |slot| {
                const src_slot = perm[slot];
                const dst_pair = tok * 4 + slot;
                const src_pair = tok * 4 + src_slot;
                perm_ids[dst_pair] = base_ids[src_pair];
                perm_w[dst_pair] = base_w[src_pair];
                @memcpy(
                    pair_out_perm[dst_pair * hidden ..][0..hidden],
                    pair_out_base[src_pair * hidden ..][0..hidden],
                );
            }
        }
        var p_perm = try plan_mod.Plan.build(testing.allocator, 5, 4, 6, &perm_ids, &perm_w);
        defer p_perm.deinit(testing.allocator);
        try testing.expectEqualSlices(u32, p_base.expert_offsets, p_perm.expert_offsets);
        try testing.expectEqualSlices(u32, p_base.bucket_tokens, p_perm.bucket_tokens);
        try testing.expectEqualSlices(f32, p_base.bucket_weights, p_perm.bucket_weights);
        try testing.expectEqualSlices(u32, p_base.active_experts, p_perm.active_experts);
        try testing.expectEqualSlices(plan_mod.DispatchTile, p_base.tiles, p_perm.tiles);

        var tok_out_perm: [5 * hidden]f32 = undefined;
        try p_perm.accumulateTokenOutputs(hidden, &pair_out_perm, &tok_out_perm);
        for (tok_out_base, tok_out_perm) |a_val, b_val| {
            try testing.expectEqual(@as(u32, @bitCast(a_val)), @as(u32, @bitCast(b_val)));
        }
    }

    const layout = try plan_mod.planBufferLayout(64, 8, 256);
    try testing.expectEqual(plan_mod.DispatchMode.prefill_4pair, layout.mode);
    try testing.expect(layout.expert_offsets_off % 16 == 0);
    try testing.expect(layout.bucket_tokens_off % 16 == 0);
    try testing.expect(layout.bucket_pairs_off % 16 == 0);
    try testing.expect(layout.bucket_weights_off % 16 == 0);
    try testing.expect(layout.tiles_off % 16 == 0);
    try testing.expect(layout.active_experts_off % 16 == 0);
    try testing.expect(layout.total_bytes % 16 == 0);
    try testing.expect(layout.active_experts_off < layout.total_bytes);

    try testing.expectError(error.InvalidRoutingShape, plan_mod.maxDispatchTiles(0, 8, 256));
    try testing.expectError(error.TopKExceedsExperts, plan_mod.maxDispatchTiles(1, 9, 8));
    try testing.expectError(error.RoutingLengthMismatch, plan_mod.Plan.build(testing.allocator, 1, 2, 4, &.{0}, null));
    try testing.expectError(error.ExpertIdOutOfRange, plan_mod.Plan.build(testing.allocator, 1, 2, 4, &.{ 0, 4 }, null));
    try testing.expectError(error.DuplicateExpertInToken, plan_mod.Plan.build(testing.allocator, 1, 2, 4, &.{ 2, 2 }, null));
    try testing.expectError(error.NonFiniteRoutingWeight, plan_mod.Plan.build(testing.allocator, 1, 2, 4, &.{ 0, 1 }, &.{ 1.0, std.math.nan(f32) }));
    try testing.expectError(error.NonFiniteRoutingWeight, plan_mod.Plan.build(testing.allocator, 1, 2, 4, &.{ 0, 1 }, &.{ 1.0, std.math.inf(f32) }));
}

test "Qwen4 Metal SF plan: NVFP4 g16 descriptor, E2M1/E4M3 codecs, and 0-ULP FP32 matvec oracle" {
    const expected_e2m1 = [_]f32{
        0.0,  0.5,  1.0,  1.5,  2.0,  3.0,  4.0,  6.0,
        -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    };
    for (expected_e2m1, 0..) |want, idx| {
        const got = oracle.decodeE2m1(@intCast(idx));
        try testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(got)));
    }

    try testing.expectEqual(@as(u32, @bitCast(@as(f32, 0.0))), @as(u32, @bitCast(oracle.decodeE4m3(0x00))));
    try testing.expectEqual(@as(u32, @bitCast(@as(f32, -0.0))), @as(u32, @bitCast(oracle.decodeE4m3(0x80))));
    try testing.expectEqual(@as(f32, 1.0 / 512.0), oracle.decodeE4m3(0x01));
    try testing.expectEqual(@as(f32, 1.0), oracle.decodeE4m3(0x38));
    try testing.expectEqual(@as(f32, -1.0), oracle.decodeE4m3(0xB8));
    try testing.expectEqual(@as(f32, 448.0), oracle.decodeE4m3(0x7E));
    try testing.expectEqual(@as(f32, -448.0), oracle.decodeE4m3(0xFE));
    try testing.expect(!oracle.isE4m3Finite(0x7F));
    try testing.expect(!oracle.isE4m3Finite(0xFF));
    try testing.expect(std.math.isNan(oracle.decodeE4m3(0x7F)));
    try testing.expect(std.math.isNan(oracle.decodeE4m3(0xFF)));

    const desc = try oracle.Nvfp4Descriptor.init(2, 32);
    try testing.expectEqual(@as(usize, 32), desc.weight_bytes);
    try testing.expectEqual(@as(usize, 4), desc.scale_bytes);
    try testing.expectEqual(@as(usize, 4), desc.global_scale_bytes);
    const loc_even = try desc.nibbleOffset(1, 18);
    const loc_odd = try desc.nibbleOffset(1, 19);
    try testing.expectEqual(@as(usize, 25), loc_even.byte_index);
    try testing.expectEqual(@as(u3, 0), loc_even.shift);
    try testing.expectEqual(@as(usize, 25), loc_odd.byte_index);
    try testing.expectEqual(@as(u3, 4), loc_odd.shift);
    try testing.expectEqual(@as(usize, 3), try desc.scaleOffset(1, 19));

    var weight: [32]u8 = @splat(0);
    weight[0] = (0x0A << 4) | 0x02;
    weight[8] = (0x00 << 4) | 0x07;
    weight[16] = (0x05 << 4) | 0x01;
    weight[24] = (0x0C << 4) | 0x04;
    const scale = [_]u8{ 0x38, 0x30, 0x40, 0xB8 };
    const global_scale = f32Bytes(0.25);

    try testing.expectEqual(@as(f32, 0.25), try desc.dequantElement(&weight, &scale, &global_scale, 0, 0));
    try testing.expectEqual(@as(f32, -0.25), try desc.dequantElement(&weight, &scale, &global_scale, 0, 1));
    try testing.expectEqual(@as(f32, 0.75), try desc.dequantElement(&weight, &scale, &global_scale, 0, 16));
    try testing.expectEqual(@as(f32, 0.25), try desc.dequantElement(&weight, &scale, &global_scale, 1, 0));
    try testing.expectEqual(@as(f32, 1.5), try desc.dequantElement(&weight, &scale, &global_scale, 1, 1));
    try testing.expectEqual(@as(f32, -0.5), try desc.dequantElement(&weight, &scale, &global_scale, 1, 16));
    try testing.expectEqual(@as(f32, 0.5), try desc.dequantElement(&weight, &scale, &global_scale, 1, 17));

    var mat: [64]f32 = undefined;
    try desc.dequantMatrix(&weight, &scale, &global_scale, &mat);
    for (0..desc.rows) |r| {
        for (0..desc.cols) |c| {
            const elem = try desc.dequantElement(&weight, &scale, &global_scale, r, c);
            try testing.expectEqual(@as(u32, @bitCast(elem)), @as(u32, @bitCast(mat[r * desc.cols + c])));
        }
    }
    var x: [32]f32 = @splat(0.0);
    x[0] = 2.0;
    x[1] = 4.0;
    x[16] = 8.0;
    x[17] = -6.0;
    var y: [2]f32 = undefined;
    try desc.matvecF32(&weight, &scale, &global_scale, &x, &y);
    try testing.expectEqual(@as(u32, @bitCast(@as(f32, 5.5))), @as(u32, @bitCast(y[0])));
    try testing.expectEqual(@as(u32, @bitCast(@as(f32, -0.5))), @as(u32, @bitCast(y[1])));

    try testing.expectError(error.InvalidGroupGeometry, oracle.Nvfp4Descriptor.init(4, 24));
    try testing.expectError(error.InvalidTensorShape, oracle.Nvfp4Descriptor.init(0, 32));
    try testing.expectError(error.IndexOutOfBounds, desc.nibbleOffset(2, 0));
    try testing.expectError(error.WeightBufferSizeMismatch, desc.matvecF32(weight[0..31], &scale, &global_scale, &x, &y));
    try testing.expectError(error.ScaleBufferSizeMismatch, desc.matvecF32(&weight, scale[0..3], &global_scale, &x, &y));
    try testing.expectError(error.GlobalScaleSizeMismatch, desc.matvecF32(&weight, &scale, global_scale[0..3], &x, &y));
    try testing.expectError(error.NonPositiveGlobalScale, desc.matvecF32(&weight, &scale, &f32Bytes(0.0), &x, &y));
    try testing.expectError(error.NonPositiveGlobalScale, desc.matvecF32(&weight, &scale, &f32Bytes(-1.0), &x, &y));
    try testing.expectError(error.NonFiniteScale, desc.matvecF32(&weight, &scale, &f32Bytes(std.math.nan(f32)), &x, &y));
    try testing.expectError(error.NonFiniteScale, desc.matvecF32(&weight, &scale, &f32Bytes(std.math.inf(f32)), &x, &y));
    const bad_scale = [_]u8{ 0x38, 0x7F, 0x40, 0xB8 };
    try testing.expectError(error.NonFiniteScale, desc.matvecF32(&weight, &bad_scale, &global_scale, &x, &y));
    var bad_x = x;
    bad_x[3] = std.math.nan(f32);
    try testing.expectError(error.NonFiniteInput, desc.matvecF32(&weight, &scale, &global_scale, &bad_x, &y));
    try testing.expectError(error.NonFiniteDequant, desc.dequantElement(&weight, &scale, &f32Bytes(std.math.floatMax(f32)), 1, 1));
}

test "Qwen4 Metal SF plan: Block-FP8 [128,128] descriptor and F32/BF16 reference oracle" {
    const desc_f32 = try oracle.BlockFp8Descriptor.init(256, 256, .f32);
    try testing.expectEqual(@as(usize, 65536), desc_f32.weight_bytes);
    try testing.expectEqual(@as(usize, 16), desc_f32.scale_bytes);
    try testing.expectEqual(@as(usize, 0), try desc_f32.scaleBlockIndex(0, 0));
    try testing.expectEqual(@as(usize, 1), try desc_f32.scaleBlockIndex(127, 128));
    try testing.expectEqual(@as(usize, 2), try desc_f32.scaleBlockIndex(128, 127));
    try testing.expectEqual(@as(usize, 3), try desc_f32.scaleBlockIndex(255, 255));
    try testing.expectEqual(@as(usize, 12), try desc_f32.scaleByteOffset(255, 255));

    const weight = try testing.allocator.alloc(u8, desc_f32.weight_bytes);
    defer testing.allocator.free(weight);
    @memset(weight, 0x00);
    weight[0 * 256 + 0] = 0x40;
    weight[0 * 256 + 128] = 0x38;
    weight[128 * 256 + 0] = 0xB8;
    weight[128 * 256 + 128] = 0x44;

    var scales_f32: [16]u8 = undefined;
    const block_vals = [_]f32{ 0.5, 2.0, 0.25, 4.0 };
    for (block_vals, 0..) |sv, idx| {
        @memcpy(scales_f32[idx * 4 ..][0..4], &f32Bytes(sv));
    }

    try testing.expectEqual(@as(f32, 1.0), try desc_f32.dequantElement(weight, &scales_f32, 0, 0));
    try testing.expectEqual(@as(f32, 2.0), try desc_f32.dequantElement(weight, &scales_f32, 0, 128));
    try testing.expectEqual(@as(f32, -0.25), try desc_f32.dequantElement(weight, &scales_f32, 128, 0));
    try testing.expectEqual(@as(f32, 12.0), try desc_f32.dequantElement(weight, &scales_f32, 128, 128));

    const mat_fp8 = try testing.allocator.alloc(f32, desc_f32.weight_bytes);
    defer testing.allocator.free(mat_fp8);
    try desc_f32.dequantMatrix(weight, &scales_f32, mat_fp8);
    try testing.expectEqual(@as(f32, 1.0), mat_fp8[0]);
    try testing.expectEqual(@as(f32, 2.0), mat_fp8[128]);
    try testing.expectEqual(@as(f32, -0.25), mat_fp8[128 * 256]);
    try testing.expectEqual(@as(f32, 12.0), mat_fp8[128 * 256 + 128]);

    var x: [256]f32 = @splat(0.0);
    x[0] = 4.0;
    x[128] = -3.0;
    var y: [256]f32 = undefined;
    try desc_f32.matvecF32(weight, &scales_f32, &x, &y);
    try testing.expectEqual(@as(u32, @bitCast(@as(f32, -2.0))), @as(u32, @bitCast(y[0])));
    try testing.expectEqual(@as(u32, @bitCast(@as(f32, -37.0))), @as(u32, @bitCast(y[128])));
    try testing.expectEqual(@as(u32, @bitCast(@as(f32, 0.0))), @as(u32, @bitCast(y[1])));

    const desc_bf16 = try oracle.BlockFp8Descriptor.init(256, 256, .bf16);
    try testing.expectEqual(@as(usize, 8), desc_bf16.scale_bytes);
    try testing.expectEqual(@as(usize, 6), try desc_bf16.scaleByteOffset(255, 255));
    var scales_bf16: [8]u8 = undefined;
    const bf16_raws = [_]u16{ 0x3F00, 0x4000, 0x3E80, 0x4080 };
    for (bf16_raws, 0..) |raw, idx| {
        @memcpy(scales_bf16[idx * 2 ..][0..2], &bf16Bytes(raw));
    }
    var y_bf16: [256]f32 = undefined;
    try desc_bf16.matvecF32(weight, &scales_bf16, &x, &y_bf16);
    try testing.expectEqualSlices(f32, &y, &y_bf16);

    try testing.expectError(error.InvalidBlockGeometry, oracle.BlockFp8Descriptor.init(128, 192, .f32));
    try testing.expectError(error.InvalidBlockGeometry, oracle.BlockFp8Descriptor.init(64, 128, .bf16));
    try testing.expectError(error.IndexOutOfBounds, desc_f32.weightOffset(256, 0));

    weight[1] = 0x7F;
    try testing.expectError(error.NonFiniteWeight, desc_f32.matvecF32(weight, &scales_f32, &x, &y));
    weight[1] = 0x00;

    var bad_bf16 = scales_bf16;
    @memcpy(bad_bf16[2..4], &bf16Bytes(0x7FC0));
    try testing.expectError(error.NonFiniteScale, desc_bf16.matvecF32(weight, &bad_bf16, &x, &y));
    @memcpy(bad_bf16[2..4], &bf16Bytes(0x7F80));
    try testing.expectError(error.NonFiniteScale, desc_bf16.matvecF32(weight, &bad_bf16, &x, &y));
}

test "Qwen4 Metal SF plan: OOM allocation failure cleanup for routing plan and shard residency" {
    const oom_routing = struct {
        fn run(allocator: std.mem.Allocator) !void {
            const ids = [_]u32{ 5, 2, 0, 7, 1, 5, 7, 3, 2, 7, 1, 0 };
            const weights = [_]f32{ 0.25, 0.25, 0.25, 0.25, 0.4, 0.3, 0.2, 0.1, 0.5, 0.2, 0.2, 0.1 };
            var p = try plan_mod.Plan.build(allocator, 3, 4, 8, &ids, &weights);
            defer p.deinit(allocator);
            try testing.expectEqual(plan_mod.DispatchMode.prefill_4pair, p.mode);
            try testing.expectEqual(@as(u32, 12), p.expert_offsets[8]);
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, oom_routing.run, .{});

    const oom_residency = struct {
        fn run(allocator: std.mem.Allocator) !void {
            const page = plan_mod.page_size;
            const spans = [_]plan_mod.ShardWindowRef{
                .{ .shard_id = 2, .window_offset = 2 * page, .window_len = 2 * page },
                .{ .shard_id = 0, .window_offset = 0, .window_len = 3 * page },
                .{ .shard_id = 0, .window_offset = page, .window_len = 3 * page },
            };
            const sum = try plan_mod.planShardResidency(allocator, &spans, .{
                .recommended_max_working_set = 32 * page,
                .already_resident_bytes = 4 * page,
                .os_headroom_bytes = 2 * page,
                .active_scratch_bytes = page,
            });
            try testing.expectEqual(@as(u64, 6 * page), sum.unique_resident_bytes);
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, oom_residency.run, .{});
}

fn bruteMaxDispatchTiles(num_tokens: usize, experts_left: usize, pairs_left: usize, tile_pairs: usize) usize {
    if (experts_left == 1) return (pairs_left + tile_pairs - 1) / tile_pairs;
    const min_per_expert = pairs_left -| (experts_left - 1) * num_tokens;
    const max_per_expert = @min(num_tokens, pairs_left);
    var best: usize = 0;
    for (min_per_expert..max_per_expert + 1) |count| {
        const tiles = (count + tile_pairs - 1) / tile_pairs;
        const rest = bruteMaxDispatchTiles(num_tokens, experts_left - 1, pairs_left - count, tile_pairs);
        best = @max(best, tiles + rest);
    }
    return best;
}

test "Qwen4 Metal SF plan: exact capacity equals exhaustive capped expert-count histograms" {
    const shapes = [_][4]usize{
        .{ 4, 4, 4, 4 },
        .{ 5, 4, 6, 9 },
        .{ 1, 4, 4, 4 },
        .{ 8, 8, 8, 16 },
        .{ 7, 3, 5, 9 },
    };
    for (shapes) |shape| {
        const tokens, const top_k, const experts, const expected = shape;
        const tile_pairs = plan_mod.selectDispatchMode(tokens).tilePairs();
        try testing.expectEqual(expected, bruteMaxDispatchTiles(tokens, experts, tokens * top_k, tile_pairs));
        try testing.expectEqual(expected, try plan_mod.maxDispatchTiles(tokens, top_k, experts));
        try testing.expectEqual(expected, (try plan_mod.planBufferLayout(tokens, top_k, experts)).max_tiles);
    }
    for (1..10) |tokens| {
        for (1..7) |experts| {
            for (1..experts + 1) |top_k| {
                const tile_pairs = plan_mod.selectDispatchMode(tokens).tilePairs();
                const expected = bruteMaxDispatchTiles(tokens, experts, tokens * top_k, tile_pairs);
                try testing.expectEqual(expected, try plan_mod.maxDispatchTiles(tokens, top_k, experts));
            }
        }
    }

    const max = std.math.maxInt(usize);
    try testing.expectEqual(max, try plan_mod.maxDispatchTiles(1, max, max));
    try testing.expectEqual(max, try plan_mod.maxDispatchTiles(max, 1, max));
    try testing.expectEqual((max - 1) / 4 + 1, try plan_mod.maxDispatchTiles(max, 1, 1));
    try testing.expectError(error.IntegerOverflow, plan_mod.maxDispatchTiles(max, 2, 2));
}

test {
    _ = plan_mod.prefill_tiles;
}
