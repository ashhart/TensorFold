//! Detect split TFQ routed-expert shard packs for `tensorfold info` without reading shard weights.
const std = @import("std");
const info = @import("info.zig");

const exlr8_manifest = "manifests/exlr8-manifest-home.json";

fn isSplitShardName(name: []const u8) bool {
    const prefix = "moe_L";
    if (!std.mem.startsWith(u8, name, prefix)) return false;
    const suffix: []const u8 = if (std.mem.endsWith(u8, name, ".tffp6"))
        ".tffp6"
    else if (std.mem.endsWith(u8, name, ".tffp5"))
        ".tffp5"
    else
        return false;
    if (name.len <= prefix.len + suffix.len) return false;
    const layer = name[prefix.len .. name.len - suffix.len];
    return std.mem.indexOfNone(u8, layer, "0123456789") == null;
}

/// True when `path` holds split TFQ moe_L<digits>.tffp5/.tffp6 files and no EXLR8 home manifest.
pub fn hasSplitShards(io: std.Io, path: []const u8) bool {
    var dir = std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true }) catch return false;
    defer dir.close(io);
    const manifest: ?std.Io.File.Stat = dir.statFile(io, exlr8_manifest, .{}) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return false,
    };
    if (manifest != null) return false;

    var entries = dir.iterate();
    while (entries.next(io) catch return false) |entry| {
        if (!isSplitShardName(entry.name)) continue;
        const stat = dir.statFile(io, entry.name, .{}) catch continue;
        if (stat.kind == .file) return true;
    }
    return false;
}

test "info prints family and TFQ format for split GLM-5.3 TFQ checkpoints" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);

    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"glm_moe_dsa\",\"max_position_embeddings\":1048576}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "pw_v5_tables.bin", .data = "01234567" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L00.tffp5", .data = "0123456789abcdef" });

    var out: std.Io.Writer.Allocating = .init(a);
    try t.expectEqual(@as(u8, 0), try info.run(a, t.io, &out.writer, null, null, dir));
    try t.expect(std.mem.indexOf(u8, out.written(), "glm_moe_dsa") != null);
    try t.expect(std.mem.indexOf(u8, out.written(), "format: TFQ\n") != null);
    try t.expect(std.mem.indexOf(u8, out.written(), "format: full precision") == null);
}

test "info prints family full precision when EXLR8 manifest or malformed TFQ names appear" {
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", a);

    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"model_type\":\"glm_moe_dsa\"}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L.tffp5", .data = "" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L01a.tffp6", .data = "" });
    try tmp.dir.createDirPath(t.io, "moe_L00.tffp5");
    try t.expect(!hasSplitShards(t.io, dir));

    try tmp.dir.writeFile(t.io, .{ .sub_path = "moe_L01.tffp5", .data = "" });
    try t.expect(hasSplitShards(t.io, dir));

    try tmp.dir.createDirPath(t.io, "manifests");
    try tmp.dir.writeFile(t.io, .{ .sub_path = exlr8_manifest, .data = "{}" });
    try t.expect(!hasSplitShards(t.io, dir));
}
