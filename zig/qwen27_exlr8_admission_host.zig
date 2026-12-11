//! The real release's CPU admission must choose the manifest path before the affine parser or a device exists.
const std = @import("std");
const q = @import("core").qwen27;
const inputs = @import("qwen27_exlr8_inputs");
test "qwen27 EXLR8 admission: supplied raw release passes the served CPU geometry and width selection" {
    if (inputs.config.len == 0) return error.SkipZigTest;
    const a = std.testing.allocator;
    const text = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, inputs.config, a, .limited(1 << 20));
    defer a.free(text);
    const c = try q.config.parse(a, text, null);
    var widths = if (comptime @hasDecl(q, "exlr8_weights")) blk: {
        try q.exlr8_weights.admit(c, 1);
        break :blk try q.exlr8_weights.scaffold(a, c);
    } else try q.widths.Widths.resolveModel(a, text, c);
    defer widths.deinit();
    try std.testing.expectEqual(@as(usize, 64), widths.layers.len);
}
test "qwen27 EXLR8 admission: the published release folder opens through the reader, with no top-level shards" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try @import("qwen27_exlr8_release_layout.zig").write(tmp.dir, io);
    const root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(root);
    try std.testing.expect(try q.exlr8_weights.Reader.probe(a, io, root));
    const files = try q.exlr8_weights.shardFiles(a, io, root, true);
    defer @import("core").checkpoint_host.freeShardFiles(a, files);
    try std.testing.expectEqual(@as(usize, 0), files.len);
    // a plain checkpoint is not a release and lists its shards as before
    var plain = std.testing.tmpDir(.{});
    defer plain.cleanup();
    try plain.dir.writeFile(io, .{ .sub_path = "model.safetensors", .data = "{}" });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{plain.sub_path});
    defer a.free(dir);
    try std.testing.expect(!try q.exlr8_weights.Reader.probe(a, io, dir));
    const shards = try q.exlr8_weights.shardFiles(a, io, dir, false);
    defer @import("core").checkpoint_host.freeShardFiles(a, shards);
    try std.testing.expectEqual(@as(usize, 1), shards.len);
}
