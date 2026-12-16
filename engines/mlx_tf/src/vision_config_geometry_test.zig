//! Host geometry-refusal and published-model parity tests for VisionConfig.load without Metal.
const std = @import("std");
const vision_config = @import("vision_config.zig");
const VisionConfig = vision_config.VisionConfig;
const VisionKind = vision_config.VisionKind;

fn loadFromJson(a: std.mem.Allocator, body: []const u8) !?VisionConfig {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = body });
    return VisionConfig.load(a, dir);
}

test "vision config geometry: Qwen refuses zero merge/temporal/dims, overflow, and non-square pos_embed" {
    const a = std.testing.allocator;
    const bad = [_][]const u8{
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"spatial_merge_size\":0}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"temporal_patch_size\":0}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"num_position_embeddings\":0}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"num_position_embeddings\":3}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"num_position_embeddings\":2305}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"hidden_size\":0}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"intermediate_size\":0}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"out_hidden_size\":0}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"depth\":0}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"hidden_size\":8,\"num_heads\":12}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"patch_size\":100000,\"spatial_merge_size\":100000}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"patch_size\":5000000000}}",
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\",\"layer_norm_eps\":-1e-6}}",
    };
    for (bad) |body| {
        try std.testing.expectEqual(@as(?VisionConfig, null), try loadFromJson(a, body));
    }
}

test "vision config geometry: Gemma3 SigLIP refuses zero, misaligned, non-square, and overflowing grids" {
    const a = std.testing.allocator;
    const bad = [_][]const u8{
        "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\",\"image_size\":0}}",
        "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\",\"image_size\":10,\"patch_size\":14}}",
        "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\",\"image_size\":897,\"patch_size\":14}}",
        "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\",\"image_size\":5000000000,\"patch_size\":14}}",
        "{\"model_type\":\"gemma3\",\"mm_tokens_per_image\":0,\"vision_config\":{\"model_type\":\"siglip\"}}",
        "{\"model_type\":\"gemma3\",\"mm_tokens_per_image\":200,\"vision_config\":{\"model_type\":\"siglip\"}}",
        "{\"model_type\":\"gemma3\",\"mm_tokens_per_image\":9,\"vision_config\":{\"model_type\":\"siglip\",\"image_size\":896,\"patch_size\":14}}",
        "{\"model_type\":\"gemma3\",\"mm_tokens_per_image\":16384,\"vision_config\":{\"model_type\":\"siglip\",\"image_size\":896,\"patch_size\":14}}",
        "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\",\"hidden_size\":0}}",
        "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\",\"intermediate_size\":0}}",
        "{\"model_type\":\"gemma3\",\"hidden_size\":0,\"vision_config\":{\"model_type\":\"siglip\"}}",
        "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\",\"num_hidden_layers\":0}}",
        "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\",\"hidden_size\":8,\"num_attention_heads\":16}}",
        "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\",\"layer_norm_eps\":-0.01}}",
    };
    for (bad) |body| {
        try std.testing.expectEqual(@as(?VisionConfig, null), try loadFromJson(a, body));
    }
}

test "vision config geometry: published Qwen3.5-VL and Gemma3 SigLIP geometries stay accepted" {
    const a = std.testing.allocator;
    const qwen_27b =
        "{\"model_type\":\"qwen3_5\",\"text_config\":{\"hidden_size\":5120},\"vision_config\":{" ++
        "\"model_type\":\"qwen3_5_vision\",\"hidden_size\":1152,\"intermediate_size\":4304,\"depth\":27," ++
        "\"num_heads\":16,\"patch_size\":16,\"temporal_patch_size\":2,\"spatial_merge_size\":2," ++
        "\"num_position_embeddings\":2304,\"out_hidden_size\":5120,\"layer_norm_eps\":1e-6}}";
    const q = (try loadFromJson(a, qwen_27b)) orelse return error.UnexpectedRefusal;
    try std.testing.expectEqual(VisionKind.qwen35_vl, q.kind);
    try std.testing.expectEqual(@as(usize, 72), q.headDim());
    try std.testing.expectEqual(@as(usize, 2), q.spatial_merge_size);
    try std.testing.expectEqual(@as(usize, 2304), q.num_position_embeddings);

    const qwen_small =
        "{\"model_type\":\"qwen3_vl\",\"vision_config\":{\"model_type\":\"qwen3_vl\"," ++
        "\"num_position_embeddings\":576,\"spatial_merge_size\":2,\"patch_size\":14}}";
    const qs = (try loadFromJson(a, qwen_small)) orelse return error.UnexpectedRefusal;
    try std.testing.expectEqual(@as(usize, 576), qs.num_position_embeddings);

    const gemma_small =
        "{\"model_type\":\"gemma3\",\"mm_tokens_per_image\":64,\"text_config\":{\"hidden_size\":2560}," ++
        "\"vision_config\":{\"model_type\":\"siglip\",\"hidden_size\":1152,\"image_size\":448," ++
        "\"intermediate_size\":4304,\"num_attention_heads\":16,\"num_hidden_layers\":27,\"patch_size\":14}}";
    const gs = (try loadFromJson(a, gemma_small)) orelse return error.UnexpectedRefusal;
    try std.testing.expectEqual(VisionKind.gemma3_siglip, gs.kind);
    try std.testing.expectEqual(@as(usize, 64), gs.mm_tokens_per_image);
    try std.testing.expectEqual(@as(usize, 448), gs.image_size);
}
