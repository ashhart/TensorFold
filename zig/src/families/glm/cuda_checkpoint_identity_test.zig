//! CPU-only sidecar identity regressions with synthetic detection headers, never device uploads.
const std = @import("std");
const identity = @import("cuda_checkpoint_identity.zig");
const loader = @import("cuda_tfq3.zig");
const ranks = @import("cuda_ranks.zig");
const fmt = @import("cuda").tfq3_format;
const t = std.testing;

fn checkpoint(dir: std.Io.Dir) !void {
    try dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{}" });
    const head = "{\"x\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}";
    var bytes: [8 + head.len + 1]u8 = undefined;
    std.mem.writeInt(u64, bytes[0..8], head.len, .little);
    @memcpy(bytes[8..][0..head.len], head);
    bytes[bytes.len - 1] = 9;
    try dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = &bytes });
}

fn record(dir: std.Io.Dir, name: []const u8, magic: u32) !void {
    var bytes: [16]u8 = @splat(0);
    std.mem.writeInt(u32, bytes[0..4], magic, .little);
    std.mem.writeInt(u32, bytes[4..8], fmt.format_version, .little);
    std.mem.writeInt(u32, bytes[8..12], 1, .little);
    std.mem.writeInt(u32, bytes[12..16], 1, .little);
    try dir.writeFile(t.io, .{ .sub_path = name, .data = &bytes });
}

fn digest(dir: []const u8, world: usize) ![32]u8 {
    return identity.of(t.allocator, t.io, dir, world, loader.isTfq3(t.allocator, t.io, dir));
}

test "CUDA TFQ3: every TP table and shard content binds identity, TP1 remains main" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try checkpoint(tmp.dir);
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);
    const main = try ranks.artifact(t.allocator, t.io, path);
    const files = [_][]const u8{ "pw_v3_tables.bin", "pw_v4_e8p_tables.bin", "pw_v5_tables.bin", "nonmoe.tffpw", "layer_03.tffpw", "moe_L03.tffp5", "dense.tffp5" };
    for (files[0..3]) |name| try tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = "synthetic tables" });
    try record(tmp.dir, "nonmoe.tffpw", fmt.magic_tfpn);
    try record(tmp.dir, "layer_03.tffpw", fmt.magic_tfpw);
    for (files[5..]) |name| try tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = "synthetic shard" });
    try t.expect(loader.isTfq3(t.allocator, t.io, path));
    for (files) |name| {
        const before = try digest(path, 2);
        const old = try tmp.dir.readFileAlloc(t.io, name, t.allocator, .limited(1024));
        defer t.allocator.free(old);
        const edited = try t.allocator.dupe(u8, old);
        defer t.allocator.free(edited);
        edited[edited.len - 1] ^= 1;
        try tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = edited });
        const after = try digest(path, 2);
        try t.expect(!std.mem.eql(u8, &before, &after));
        try t.expectEqual(after, try digest(path, 4));
        try t.expectEqual(main, try digest(path, 1));
        try t.expectEqual(main, try identity.of(t.allocator, t.io, path, 4, false));
        try tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = old });
        try t.expectEqual(before, try digest(path, 2));
    }
}

test "CUDA TFQ3: TFQ4 and TFQ5 without v3 tables bind their own sidecars" {
    for ([_][]const u8{ "pw_v4_e8p_tables.bin", "pw_v5_tables.bin" }) |table| {
        var tmp = t.tmpDir(.{});
        defer tmp.cleanup();
        try checkpoint(tmp.dir);
        try tmp.dir.writeFile(t.io, .{ .sub_path = table, .data = "synthetic table" });
        const shard = if (std.mem.eql(u8, table, "pw_v5_tables.bin")) "moe_L03.tffp5" else "layer_03.tffpw";
        try record(tmp.dir, shard, fmt.magic_tfpw);
        const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
        defer t.allocator.free(path);
        try t.expect(loader.isTfq3(t.allocator, t.io, path));
        const before = try digest(path, 2);
        try tmp.dir.writeFile(t.io, .{ .sub_path = table, .data = "SYNTHETIC table" });
        const table_changed = try digest(path, 2);
        try t.expect(!std.mem.eql(u8, &before, &table_changed));
        var changed: [16]u8 = undefined;
        const file = try tmp.dir.openFile(t.io, shard, .{});
        defer file.close(t.io);
        try t.expectEqual(changed.len, try file.readPositionalAll(t.io, &changed, 0));
        changed[changed.len - 1] ^= 1;
        try tmp.dir.writeFile(t.io, .{ .sub_path = shard, .data = &changed });
        try t.expect(loader.isTfq3(t.allocator, t.io, path));
        const shard_changed = try digest(path, 2);
        try t.expect(!std.mem.eql(u8, &table_changed, &shard_changed));
    }
}

test "CUDA TFQ3: non TFQ and orphan tables keep main identity at TP1 TP2 TP4" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try checkpoint(tmp.dir);
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);
    const main = try ranks.artifact(t.allocator, t.io, path);
    for ([_][]const u8{ "pw_v3_tables.bin", "pw_v4_e8p_tables.bin", "pw_v5_tables.bin" }) |name| {
        try tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = "orphan tables" });
        try t.expect(!loader.isTfq3(t.allocator, t.io, path));
        for ([_]usize{ 1, 2, 4 }) |world| try t.expectEqual(main, try digest(path, world));
    }
}

test "CUDA TFQ3: TP identity binds sidecar names membership and not checkpoint folder" {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try checkpoint(tmp.dir);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "pw_v3_tables.bin", .data = "synthetic table" });
    try record(tmp.dir, "nonmoe.tffpw", fmt.magic_tfpn);
    const path = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(path);
    const before = try digest(path, 2);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "extra.tffpw", .data = "added shard" });
    const added = try digest(path, 2);
    try t.expect(!std.mem.eql(u8, &before, &added));
    try tmp.dir.rename("extra.tffpw", tmp.dir, "renamed.tffpw", t.io);
    const renamed = try digest(path, 2);
    try t.expect(!std.mem.eql(u8, &added, &renamed));
    try tmp.dir.deleteFile(t.io, "renamed.tffpw");
    try t.expectEqual(before, try digest(path, 2));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "unrelated.bin", .data = "ignored" });
    try tmp.dir.createDir(t.io, "ignored.tffp5", .default_dir);
    try t.expectEqual(before, try digest(path, 2));
    try tmp.dir.createDir(t.io, "copy", .default_dir);
    var copy = try tmp.dir.openDir(t.io, "copy", .{});
    defer copy.close(t.io);
    for ([_][]const u8{ "config.json", "model.safetensors", "pw_v3_tables.bin", "nonmoe.tffpw" }) |name| {
        const bytes = try tmp.dir.readFileAlloc(t.io, name, t.allocator, .limited(1024));
        defer t.allocator.free(bytes);
        try copy.writeFile(t.io, .{ .sub_path = name, .data = bytes });
    }
    const other = try copy.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(other);
    try t.expectEqual(before, try digest(other, 2));
}
