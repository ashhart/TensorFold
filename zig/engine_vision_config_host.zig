//! Published vision config acceptance through either native engine's actual parser.
const std = @import("std");
const VisionConfig = @import("vision_config").VisionConfig;

test "published Qwen3.5 2B vision geometry is accepted" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    const json = @embedFile("src/families/qwen3_5/backend/vulkan/qwen35_2b_config.json");
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = json });
    const config = (try VisionConfig.load(a, dir)) orelse return error.UnexpectedRefusal;
    try std.testing.expectEqual(@as(usize, 16), config.num_heads);
    try std.testing.expectEqual(@as(usize, 16), config.patch_size);
}
