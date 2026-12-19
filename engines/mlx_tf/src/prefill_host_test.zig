const std = @import("std");
const model = @import("model.zig");
const model_layer_gdn = @import("model_layer_gdn.zig");
const model_mamba2 = @import("model_mamba2.zig");
const layout = @import("model_prefill_layout.zig");
const shaders = @import("shaders");

test "prefill controls preserve current defaults and exclude activation codecs" {
    try std.testing.expectEqual(@as(u32, 128), (model.Options{}).max_rows);
    try std.testing.expect(!model.Model.use_nosplit);
    try std.testing.expect(!model.Model.use_batched_moe);
    for ([_][]const u8{ "qk_64_nosplit", "moe_swiglu_qk64_batched" }) |entry| {
        try std.testing.expect(std.mem.indexOf(u8, shaders.qk_prefill, entry) != null);
    }
    try std.testing.expect(std.mem.indexOf(u8, shaders.qk, "qk_64_nosplit") == null);
    try std.testing.expect(std.mem.indexOf(u8, shaders.qk_prefill, "attn_nax_") == null);
    try std.testing.expect(std.mem.indexOf(u8, shaders.qk_prefill, "x_quant_i8_g64") == null);
    try std.testing.expect(std.mem.indexOf(u8, shaders.qk_prefill, "qk_w4a8") == null);
}

test "prefill GDN workspace grows independently of the fixed verification rows" {
    var cfg: model.ModelConfig = undefined;
    cfg.gdn_k_heads = 2;
    cfg.gdn_v_heads = 4;
    cfg.gdn_k_dim = 128;
    cfg.gdn_v_dim = 128;
    const verify = layout.gdn(cfg, 128);
    const prefill = layout.gdn(cfg, 1024);
    try std.testing.expectEqual(verify.layer_stride * 8, prefill.layer_stride);
    const ranges = [_][2]usize{
        .{ prefill.q_off, prefill.k_off },           .{ prefill.k_off, prefill.v_off },
        .{ prefill.v_off, prefill.decay_off },       .{ prefill.decay_off, prefill.mix_off },
        .{ prefill.mix_off, prefill.qkv_off },       .{ prefill.qkv_off, prefill.corr_off },
        .{ prefill.corr_off, prefill.layer_stride },
    };
    for (ranges) |v| {
        try std.testing.expect(v[0] < v[1]);
        try std.testing.expectEqual(@as(usize, 0), v[0] % 256);
    }
}

test "row-owned kernels keep four K partitions instead of a reassociated chain" {
    @setFloatMode(.strict);
    const groups = [_]f32{ 16777216, 1, 1, -16777216, 0, 0, 0, 0 };
    var roots: [4]f32 = @splat(0);
    for (&roots, 0..) |*root, i| for (groups[groups.len * i / 4 .. groups.len * (i + 1) / 4]) |v| {
        root.* += v;
    };
    var split: f32 = roots[0];
    for (roots[1..]) |v| split += v;
    var chain: f32 = 0;
    for (groups) |v| chain += v;
    try std.testing.expectEqual(@as(f32, 1), split);
    try std.testing.expectEqual(@as(f32, 0), chain);
    try std.testing.expectEqual(@as(usize, 3), std.mem.count(u8, shaders.qk_prefill, "float4 roots[SK]"));
}

test "swiglu MoE batched prefill allocates full bucket, gather, and sums workspaces" {
    var cfg: model.ModelConfig = .{
        .arch = .qwen35_hybrid,
        .hidden_size = 2048,
        .intermediate_size = 5120,
        .num_layers = 4,
        .vocab_size = 1024,
        .num_heads = 16,
        .num_kv_heads = 2,
        .head_dim = 128,
        .moe_style = .swiglu_softmax,
        .n_routed_experts = 256,
        .num_experts_per_tok = 8,
        .moe_intermediate_size = 512,
        .has_shared_expert = true,
        .rms_eps = 1e-6,
        .rope_dims = 64,
        .rope_theta = 1_000_000.0,
    };
    for ([_]u32{ 128, 1024 }) |max_rows| {
        const sb = layout.moeScratch(cfg, max_rows);
        const total_slots: usize = @as(usize, max_rows) * cfg.num_experts_per_tok;
        const sums_stride: usize = ((total_slots + 15) / 16) * 16;
        const max_g: usize = @max(cfg.hidden_size, cfg.moe_intermediate_size) / 64;
        try std.testing.expectEqual(total_slots * @sizeOf(u32), sb.buckets);
        try std.testing.expectEqual(total_slots * @sizeOf(u32), sb.inds);
        try std.testing.expectEqual(total_slots * @sizeOf(f32), sb.weights);
        try std.testing.expectEqual(total_slots * cfg.hidden_size * 2, sb.x);
        try std.testing.expectEqual(total_slots * cfg.moe_intermediate_size * 2, sb.act);
        try std.testing.expectEqual(total_slots * cfg.hidden_size * 2, sb.out);
        try std.testing.expectEqual(max_g * sums_stride * @sizeOf(f32), sb.sums);
        try std.testing.expectEqual(cfg.n_routed_experts * @sizeOf(u32), sb.offsets);
        try std.testing.expectEqual(cfg.n_routed_experts * @sizeOf(u32), sb.counts);
        try std.testing.expectEqual(@as(usize, max_rows) * cfg.hidden_size * 2, sb.shared_out);
    }

    cfg.arch = .qwen2_dense;
    cfg.moe_style = .none;
    cfg.has_shared_expert = false;
    const dense_sb = layout.moeScratch(cfg, 128);
    try std.testing.expectEqual(@as(usize, 256), dense_sb.buckets);
    try std.testing.expectEqual(@as(usize, 256), dense_sb.x);
    try std.testing.expectEqual(@as(usize, 256), dense_sb.sums);
    try std.testing.expect(std.mem.indexOf(u8, shaders.moe, "threadgroup uint cnt[512];") != null);
    try std.testing.expectEqual(@as(usize, 512), layout.moe_bucket_max_experts);
}

test "GDN ChunkWY/NAX and fused Mamba-2 default off for bit-exact paths and respect opt-in flags" {
    try std.testing.expect(!model_layer_gdn.chunkGdnEnabled(null, null));
    try std.testing.expect(!model_layer_gdn.chunkGdnEnabled("0", null));
    try std.testing.expect(!model_layer_gdn.chunkGdnEnabled("false", null));
    try std.testing.expect(model_layer_gdn.chunkGdnEnabled("1", null));
    try std.testing.expect(model_layer_gdn.chunkGdnEnabled("1", "0"));
    try std.testing.expect(!model_layer_gdn.chunkGdnEnabled("1", "1"));
    try std.testing.expect(!model_layer_gdn.shouldUseChunkGdn(64, true, 0, 128, 128, true, null, null));
    try std.testing.expect(model_layer_gdn.shouldUseChunkGdn(64, true, 0, 128, 128, true, "1", null));
    try std.testing.expect(!model_layer_gdn.shouldUseChunkGdn(16, true, 0, 128, 128, true, "1", null));
    try std.testing.expect(!model_layer_gdn.shouldUseChunkGdn(64, true, 0, 128, 128, true, "1", "1"));

    try std.testing.expect(!model_mamba2.fusedMambaEnabled(null, null));
    try std.testing.expect(!model_mamba2.fusedMambaEnabled("0", null));
    try std.testing.expect(!model_mamba2.fusedMambaEnabled("false", null));
    try std.testing.expect(model_mamba2.fusedMambaEnabled("1", null));
    try std.testing.expect(model_mamba2.fusedMambaEnabled("1", "0"));
    try std.testing.expect(!model_mamba2.fusedMambaEnabled("1", "1"));
    try std.testing.expect(!model_mamba2.shouldUseFusedMamba(1, true, 128, 512, true, null, null));
    try std.testing.expect(model_mamba2.shouldUseFusedMamba(1, true, 128, 512, true, "1", null));
    try std.testing.expect(!model_mamba2.shouldUseFusedMamba(2, true, 128, 512, true, "1", null));
    try std.testing.expect(!model_mamba2.shouldUseFusedMamba(1, true, 128, 512, true, "1", "1"));
}

test {
    _ = model;
}
