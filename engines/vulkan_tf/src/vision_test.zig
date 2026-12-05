//! Operations moved from vision.zig; bodies are unchanged.
const owner = @import("vision.zig");
const std = @import("std");
const spv = @import("spv.zig");
const VisionConfig = owner.VisionConfig;
const buildVitLayerNorm = owner.buildVitLayerNorm;
const buildVitLinearAct = owner.buildVitLinearAct;
const buildVitAddBf16 = owner.buildVitAddBf16;
const buildVitApplyRopeQk = owner.buildVitApplyRopeQk;
const buildVitBidirAttn = owner.buildVitBidirAttn;
const buildVitGemma3PoolRmsNorm = owner.buildVitGemma3PoolRmsNorm;
const computeQwenPosEmbed = owner.computeQwenPosEmbed;
const computeQwenRopeTables = owner.computeQwenRopeTables;

test "vision spirv kernels validate and qwen 2d pos/rope tables" {
    const a = std.testing.allocator;

    const k1 = try buildVitLayerNorm(a);
    defer a.free(k1);
    try spv.validateModule(k1);

    const k2 = try buildVitLinearAct(a);
    defer a.free(k2);
    try spv.validateModule(k2);

    const k3 = try buildVitAddBf16(a);
    defer a.free(k3);
    try spv.validateModule(k3);

    const k4 = try buildVitApplyRopeQk(a);
    defer a.free(k4);
    try spv.validateModule(k4);

    const k5 = try buildVitBidirAttn(a);
    defer a.free(k5);
    try spv.validateModule(k5);

    const k6 = try buildVitGemma3PoolRmsNorm(a);
    defer a.free(k6);
    try spv.validateModule(k6);

    const vc = VisionConfig{
        .kind = .qwen35_vl,
        .hidden_size = 64,
        .num_heads = 4,
        .spatial_merge_size = 2,
        .num_position_embeddings = 16,
    };
    const pos_f32 = try a.alloc(f32, 16 * 64);
    defer a.free(pos_f32);
    for (pos_f32, 0..) |*v, i| v.* = @floatFromInt(i % 17);
    const pos_out = try a.alloc(u16, 4 * 64);
    defer a.free(pos_out);
    computeQwenPosEmbed(vc, pos_f32, pos_out, 2, 2);

    const cos_t = try a.alloc(f32, 4 * 8);
    defer a.free(cos_t);
    const sin_t = try a.alloc(f32, 4 * 8);
    defer a.free(sin_t);
    computeQwenRopeTables(vc, cos_t, sin_t, 2, 2);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), cos_t[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), sin_t[0], 1e-6);
}

test "vision config out-of-range numeric fields fall back instead of panicking" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);

    // Token ids within u32 parse normally.
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\"},\"image_token_id\":12345}" });
    const ok = (try VisionConfig.load(a, dir)).?;
    try std.testing.expectEqual(@as(u32, 12345), ok.image_token_id);

    const bad = [_][]const u8{
        // Token ids wider than u32 keep their defaults.
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\"},\"image_token_id\":5000000000}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\"},\"vision_start_token_id\":5000000000}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\"},\"vision_end_token_id\":5000000000}",
        // Gemma3 spellings.
        "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\"},\"image_token_index\":5000000000}",
        "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\"},\"boi_token_index\":1e300}",
        // Numeric fields carrying out-of-range floats keep their defaults.
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"hidden_size\":1e300}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\"},\"hidden_size\":1e300}",
    };
    for (bad) |body| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = body });
        const cfg = (try VisionConfig.load(a, dir)).?;
        try std.testing.expect(cfg.kind != .none);
    }
}
