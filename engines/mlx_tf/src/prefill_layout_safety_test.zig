const std = @import("std");
const model = @import("model.zig");
const w_mod = @import("weights.zig");
const mtl = @import("metal4.zig");
const layout = @import("model_prefill_layout.zig");

fn dummyRef(byte: *u8) mtl.BufferRef {
    return .{
        .buf_id = @ptrCast(byte),
        .offset = 0,
        .gpu_addr = 0,
        .ptr = @ptrCast(byte),
    };
}

fn baseSwigluCfg() model.ModelConfig {
    return .{
        .arch = .qwen35_hybrid,
        .hidden_size = 96,
        .intermediate_size = 192,
        .num_layers = 2,
        .vocab_size = 256,
        .num_heads = 4,
        .num_kv_heads = 2,
        .head_dim = 24,
        .moe_style = .swiglu_softmax,
        .n_routed_experts = 8,
        .num_experts_per_tok = 2,
        .moe_intermediate_size = 160,
        .has_shared_expert = false,
        .rms_eps = 1e-6,
        .rope_dims = 24,
        .rope_theta = 1_000_000.0,
    };
}

test "prefill layout: groupsForDim rounds non-64-aligned dimensions up and preserves multiples of 64" {
    try std.testing.expectEqual(@as(usize, 0), layout.groupsForDim(0));
    try std.testing.expectEqual(@as(usize, 1), layout.groupsForDim(1));
    try std.testing.expectEqual(@as(usize, 1), layout.groupsForDim(64));
    try std.testing.expectEqual(@as(usize, 2), layout.groupsForDim(65));
    try std.testing.expectEqual(@as(usize, 2), layout.groupsForDim(96));
    try std.testing.expectEqual(@as(usize, 3), layout.groupsForDim(160));
    try std.testing.expectEqual(@as(usize, 32), layout.groupsForDim(2048));
    const max_u = std.math.maxInt(usize);
    try std.testing.expectEqual((max_u - 1) / 64 + 1, layout.groupsForDim(max_u));
    try std.testing.expectEqual((max_u - 63 - 1) / 64 + 1, layout.groupsForDim(max_u - 63));
}

test "prefill layout: moeScratch rounds non-64-aligned group sums up instead of truncating" {
    const cfg = baseSwigluCfg();
    const sb = layout.moeScratch(cfg, 16);
    const max_slots: usize = 16 * cfg.num_experts_per_tok;
    const sums_stride: usize = ((max_slots + 15) / 16) * 16;
    const expected_groups: usize = (cfg.moe_intermediate_size + 63) / 64;
    try std.testing.expectEqual(@as(usize, 3), expected_groups);
    try std.testing.expectEqual(expected_groups * sums_stride * @sizeOf(f32), sb.sums);

    var hidden_larger = cfg;
    hidden_larger.hidden_size = 200;
    hidden_larger.moe_intermediate_size = 128;
    const sb_hidden = layout.moeScratch(hidden_larger, 16);
    try std.testing.expectEqual(@as(usize, 4) * sums_stride * @sizeOf(f32), sb_hidden.sums);
}

test "prefill layout: aligned 64-element dimensions match exact baseline byte counts" {
    var cfg = baseSwigluCfg();
    cfg.hidden_size = 2048;
    cfg.moe_intermediate_size = 512;
    cfg.n_routed_experts = 256;
    cfg.num_experts_per_tok = 8;
    cfg.has_shared_expert = true;
    const sb = layout.moeScratch(cfg, 128);
    const max_slots: usize = 128 * 8;
    try std.testing.expectEqual(@as(usize, 32) * max_slots * @sizeOf(f32), sb.sums);
    try std.testing.expectEqual(@as(usize, 128) * 2048 * 2, sb.shared_out);
}

test "prefill layout: sharedMoeExtent and moeScratchForLayers infer undeclared shared experts" {
    var dummy: u8 = 0;
    const ref = dummyRef(&dummy);
    var cfg = baseSwigluCfg();
    cfg.hidden_size = 128;
    cfg.moe_intermediate_size = 256;
    cfg.moe_shared_intermediate_size = 0;
    cfg.has_shared_expert = false;

    const layers = [_]w_mod.LayerWeights{
        .{
            .kind = .full,
            .is_moe = false,
            .input_norm = ref,
            .post_attn_norm = ref,
        },
        .{
            .kind = .full,
            .is_moe = true,
            .input_norm = ref,
            .post_attn_norm = ref,
            .swiglu_moe = .{
                .gate_weight = ref,
                .gate_codes = ref,
                .gate_scales = ref,
                .gate_biases = ref,
                .up_codes = ref,
                .up_scales = ref,
                .up_biases = ref,
                .down_codes = ref,
                .down_scales = ref,
                .down_biases = ref,
                .has_shared = true,
                .shared_gate_up = .{ .bf16 = .{ .ref = ref, .n = 768, .k = 128 } },
                .shared_down = .{ .bf16 = .{ .ref = ref, .n = 128, .k = 384 } },
            },
        },
    };

    const extent = layout.sharedMoeExtent(cfg, &layers);
    try std.testing.expect(extent.has_shared);
    try std.testing.expectEqual(@as(usize, 384), extent.inter);

    const sb = layout.moeScratchForLayers(cfg, 32, &layers);
    try std.testing.expectEqual(@as(usize, 32) * cfg.hidden_size * 2, sb.shared_out);
}

test "prefill layout: long-context 64K-96K FlashAttention scratch stays O(1) and KV layout rejects overflow" {
    var cfg = baseSwigluCfg();
    cfg.hidden_size = 4096;
    cfg.num_layers = 32;
    for (0..32) |i| cfg.layer_kinds[i] = if (i % 4 == 3) .full else .linear;
    cfg.num_heads = 32;
    cfg.num_kv_heads = 8;
    cfg.head_dim = 128;
    try std.testing.expectEqual(@as(usize, 8), cfg.numFullLayers());

    const s4k = try layout.kvScratchChecked(cfg, 4096, 256, 128, 32);
    const s64k = try layout.kvScratchChecked(cfg, 65536, 256, 128, 32);
    const s96k = try layout.kvScratchChecked(cfg, 98304, 256, 128, 32);

    // Tiled FlashAttention scratch buffers must remain strictly O(max_rows + max_splits), independent of context.
    try std.testing.expectEqual(s4k.attn_q_bytes, s64k.attn_q_bytes);
    try std.testing.expectEqual(s4k.attn_q_bytes, s96k.attn_q_bytes);
    try std.testing.expectEqual(s4k.partial_acc_bytes, s96k.partial_acc_bytes);
    try std.testing.expectEqual(s4k.partial_ml_bytes, s96k.partial_ml_bytes);
    try std.testing.expectEqual(s4k.kv_tmp_bytes, s96k.kv_tmp_bytes);

    // KV cache scales strictly linearly with context length and matches exact 256B-aligned stride.
    const expected_stride_96k = try layout.align256Checked(@as(usize, 98304) * cfg.maxKvWidth() * 2);
    try std.testing.expectEqual(expected_stride_96k, s96k.kv_layer_stride);
    try std.testing.expectEqual(cfg.numFullLayers() * expected_stride_96k, s96k.kv_cache_bytes);
    try std.testing.expectEqual(s64k.kv_layer_stride * 3 / 2, s96k.kv_layer_stride);

    // Zero context or rows, and usize-overflowing KV dimensions, must fail cleanly with LayoutOverflow.
    try std.testing.expectError(error.LayoutOverflow, layout.kvScratchChecked(cfg, 0, 256, 128, 32));
    try std.testing.expectError(error.LayoutOverflow, layout.kvScratchChecked(cfg, 65536, 0, 128, 32));
    var huge = cfg;
    huge.num_kv_heads = std.math.maxInt(usize) / 256;
    try std.testing.expectError(error.LayoutOverflow, layout.kvScratchChecked(huge, 65536, 256, 128, 32));
}

test "prefill layout: checkForwardContext guards long-context KV writes against overshoot and u32 wrap" {
    try layout.checkForwardContext(0, 98304, 98304);
    try layout.checkForwardContext(65535, 1, 65536);
    try std.testing.expectError(error.ContextLengthExceeded, layout.checkForwardContext(65536, 1, 65536));
    try std.testing.expectError(error.ContextLengthExceeded, layout.checkForwardContext(90000, 8305, 98304));
    try std.testing.expectError(error.ContextLengthExceeded, layout.checkForwardContext(0, 0, 65536));
    try std.testing.expectError(error.ContextLengthExceeded, layout.checkForwardContext(std.math.maxInt(u32), 1, 98304));

    // Verify model_init and model_forward wire the checked KV layout and context admission guard.
    const init_src = @embedFile("model_init.zig");
    const fwd_src = @embedFile("model_forward.zig");
    try std.testing.expect(std.mem.indexOf(u8, init_src, "kvScratchChecked(") != null);
    try std.testing.expect(std.mem.indexOf(u8, fwd_src, "checkForwardContext(") != null);
}

test {
    _ = layout;
}
