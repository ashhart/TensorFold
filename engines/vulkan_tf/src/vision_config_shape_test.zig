const std = @import("std");
const config = @import("vision_config.zig");
const t = std.testing;

fn load(extra: []const u8) !?config.VisionConfig {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(dir);
    const json = try std.fmt.allocPrint(a, "{{\"model_type\":\"qwen3_vl\",\"vision_config\":{{\"model_type\":\"qwen3_vl\"{s}}}}}", .{extra});
    defer a.free(json);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = json });
    return config.VisionConfig.load(a, dir);
}

test "vision geometry: zero spatial merge is refused before division in position tables" {
    try t.expect((try load(",\"spatial_merge_size\":0")) == null);
}

test "vision geometry: zero temporal patch is refused before collapsing patch weights" {
    try t.expect((try load(",\"temporal_patch_size\":0")) == null);
}

test "vision geometry: empty positions are refused before subtracting from the position side" {
    try t.expect((try load(",\"num_position_embeddings\":0")) == null);
}

test "vision geometry: nonsquare positions are refused before interpolation indexes a square" {
    for ([_]usize{ 2, 3, 7, 2305 }) |count| {
        const extra = try std.fmt.allocPrint(t.allocator, ",\"num_position_embeddings\":{d}", .{count});
        defer t.allocator.free(extra);
        try t.expect((try load(extra)) == null);
    }
}

test "vision geometry: published defaults and supported square grids retain their fields" {
    const base = (try load("")).?;
    try t.expectEqual(@as(usize, 2304), base.num_position_embeddings);
    try t.expectEqual(@as(usize, 2), base.spatial_merge_size);
    try t.expectEqual(@as(usize, 2), base.temporal_patch_size);
    for ([_]usize{ 1, 4, 9, 16, 2304 }) |count| {
        const extra = try std.fmt.allocPrint(t.allocator, ",\"num_position_embeddings\":{d}", .{count});
        defer t.allocator.free(extra);
        var expected = base;
        expected.num_position_embeddings = count;
        try t.expectEqualDeep(expected, (try load(extra)).?);
    }
    for ([_]usize{ 1, 2, 4 }) |size| {
        const extra = try std.fmt.allocPrint(t.allocator, ",\"spatial_merge_size\":{d},\"temporal_patch_size\":{d}", .{ size, size });
        defer t.allocator.free(extra);
        var expected = base;
        expected.spatial_merge_size = size;
        expected.temporal_patch_size = size;
        try t.expectEqualDeep(expected, (try load(extra)).?);
    }
}

test "vision geometry: Qwen-only constraints leave Gemma marker and image geometry intact" {
    const a = t.allocator;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);
    defer a.free(dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"gemma3\",\"vision_config\":{\"model_type\":\"siglip\",\"spatial_merge_size\":0,\"temporal_patch_size\":0,\"num_position_embeddings\":0}}" });
    const c = (try config.VisionConfig.load(a, dir)).?;
    try t.expectEqual(config.VisionKind.gemma3_siglip, c.kind);
    try t.expectEqual(@as(usize, 1152), c.hidden_size);
    try t.expectEqual(@as(usize, 14), c.patch_size);
    try t.expectEqual(@as(u32, 262144), c.image_token_id);
}

test "vision patch shape: rejects empty, mismatched, unaligned, over-budget and overflowing grids" {
    const qwen = config.VisionConfig{ .kind = .qwen35_vl, .hidden_size = 1152, .patch_size = 16, .spatial_merge_size = 2, .max_pixels = 1_048_576 };
    const patch_k: usize = 3 * 16 * 16;
    try t.expectEqual(@as(usize, 4), try qwen.validatePatchShape(4 * patch_k, 2, 2));
    try t.expectEqual(@as(usize, 4096), try qwen.validatePatchShape(4096 * patch_k, 64, 64));
    try t.expectError(error.InvalidPatchShape, qwen.validatePatchShape(0, 0, 0));
    try t.expectError(error.InvalidPatchShape, qwen.validatePatchShape(0, 2, 2));
    try t.expectError(error.InvalidPatchShape, qwen.validatePatchShape(4 * patch_k - 1, 2, 2));
    try t.expectError(error.InvalidPatchShape, qwen.validatePatchShape(4 * patch_k + 1, 2, 2));
    try t.expectError(error.InvalidPatchShape, qwen.validatePatchShape(9 * patch_k, 3, 3));
    try t.expectError(error.InvalidPatchShape, qwen.validatePatchShape(4356 * patch_k, 66, 66));
    try t.expectError(error.InvalidPatchShape, qwen.validatePatchShape(patch_k, 100_000, 100_000));

    var unbounded = qwen;
    unbounded.max_pixels = 0;
    try t.expectError(error.InvalidPatchShape, unbounded.validatePatchShape(4_000_000 * patch_k, 2000, 2000));

    const siglip = config.VisionConfig{ .kind = .gemma3_siglip, .hidden_size = 1152, .patch_size = 14, .image_size = 896, .mm_tokens_per_image = 256 };
    const spk: usize = 3 * 14 * 14;
    try t.expectEqual(@as(usize, 64 * 64), try siglip.validatePatchShape(64 * 64 * spk, 64, 64));
    try t.expectError(error.InvalidPatchShape, siglip.validatePatchShape(32 * 32 * spk, 32, 32));
    try t.expectError(error.InvalidPatchShape, siglip.validatePatchShape(64 * 64 * spk - 1, 64, 64));
}
