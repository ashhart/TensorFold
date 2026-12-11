//! Tessa's own geometry and text-only storage bypass the legacy root-shard loader.
const std = @import("std");
const q = @import("core").qwen27;
test "Tessa EXLR8 admission: its geometry and empty root use only the EXLR8 mappings" {
    const a = std.testing.allocator;
    const path = @import("tessa_inputs").packet;
    if (path.len == 0) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const gpa = arena.allocator();
    const text = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, gpa, .limited(4 << 20));
    const p = try std.json.parseFromSliceLeaky(std.json.Value, gpa, text, .{});
    const c = try q.config.parse(a, p.object.get("small").?.object.get("config.json").?.string, null);
    try q.exlr8_weights.admitRelease(c, 1, q.exlr8_weights.releases.tessa);
    try std.testing.expectError(error.QwenExlr8Geometry, q.exlr8_weights.admit(c, 1));
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const files = try q.exlr8_weights.shardFiles(a, std.testing.io, dir, true);
    defer a.free(files);
    try std.testing.expectEqual(@as(usize, 0), files.len);
    try std.testing.expectError(error.NoSafetensors, q.exlr8_weights.shardFiles(a, std.testing.io, dir, false));
}
