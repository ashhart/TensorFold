//! Default tower reads ignore the optional video processor; explicit callers validate and use it.
const std = @import("std");
const v = @import("qwen_cuda.zig");
const cfg = @import("core").qwen_vl.config;
const io = std.testing.io;
const allocator = std.testing.allocator;

fn fixture(tmp: std.testing.TmpDir) !void {
    const config = try std.fmt.allocPrint(allocator, "{s}, \"text_config\": {{\"rope_parameters\": {{\"mrope_interleaved\": true, \"mrope_section\": [11,11,10]}}}}}}", .{cfg.sample_config[0 .. cfg.sample_config.len - 1]});
    defer allocator.free(config);
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
    try tmp.dir.writeFile(io, .{ .sub_path = "preprocessor_config.json", .data = cfg.sample_preprocessor });
    try tmp.dir.writeFile(io, .{ .sub_path = "processor_config.json", .data = cfg.sample_processor });
}

fn directory(tmp: std.testing.TmpDir, buffer: *[96]u8) ![]const u8 {
    return std.fmt.bufPrint(buffer, ".zig-cache/tmp/{s}", .{tmp.sub_path});
}

test "Qwen video settings: default reader never opens the optional processor" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try fixture(tmp);
    var buffer: [96]u8 = undefined;
    const path = try directory(tmp, &buffer);
    const before = (try v.Settings.read(allocator, io, path)).?;
    try tmp.dir.createDirPath(io, "video_preprocessor_config.json");
    const blocked_file = (try v.Settings.read(allocator, io, path)).?;
    try std.testing.expectEqual(before, blocked_file);
    try tmp.dir.deleteDir(io, "video_preprocessor_config.json");
    try tmp.dir.writeFile(io, .{ .sub_path = "video_preprocessor_config.json", .data = "not JSON" });
    try std.testing.expectEqual(before, (try v.Settings.read(allocator, io, path)).?);
}

test "Qwen video settings: selected reader retains missing-file fallback, video bounds and invalid-file refusals" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try fixture(tmp);
    var buffer: [96]u8 = undefined;
    const path = try directory(tmp, &buffer);
    const before = (try v.Settings.read(allocator, io, path)).?;
    try std.testing.expectEqual(before, (try v.Settings.readWithVideo(allocator, io, path, true)).?);
    const text = "{\"patch_size\":16,\"temporal_patch_size\":2,\"merge_size\":2,\"size\":{\"shortest_edge\":4096,\"longest_edge\":25165824}}";
    try tmp.dir.writeFile(io, .{ .sub_path = "video_preprocessor_config.json", .data = text });
    const selected = (try v.Settings.readWithVideo(allocator, io, path, true)).?;
    try std.testing.expect(selected.processor.video_pad_frames);
    try std.testing.expect(!before.processor.video_pad_frames);
    try std.testing.expectEqual(@as(?u64, 4096), selected.processor.video_min_pixels);
    try std.testing.expectEqual(@as(?u64, 25165824), selected.processor.video_max_pixels);
    try std.testing.expectEqual(before.tower, selected.tower);
    try std.testing.expectEqual(before.processor.patches(), selected.processor.patches());
    try std.testing.expectEqual(before, (try v.Settings.readWithVideo(allocator, io, path, false)).?);
    for ([_][]const u8{ "not JSON", "{\"patch_size\":14}" }) |bad| {
        try tmp.dir.writeFile(io, .{ .sub_path = "video_preprocessor_config.json", .data = bad });
        try std.testing.expectEqual(before, (try v.Settings.read(allocator, io, path)).?);
        try std.testing.expectError(error.UnsupportedQwenVision, v.Settings.readWithVideo(allocator, io, path, true));
    }
}
