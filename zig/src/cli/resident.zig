//! A checkpoint's bytes the engine holds in GPU memory: its files, less the lookup tables it reads in place.
const std = @import("std");
const Allocator = std.mem.Allocator;
const st = @import("core").safetensors;

/// Families whose per-layer n-gram tables stay memory-mapped (qwen4 device_weights `take` skips every table role).
const mapped_families = [_][]const u8{ "qwen4", "qwen4_text" };
const ngram_table = ".ple.ple_embedding.ngram_embedding.";

/// The bytes of `dir`'s safetensors tensors that `model_type`'s engine leaves in their files; 0 for other families.
pub fn mappedBytes(a: Allocator, io: std.Io, dir: []const u8, model_type: []const u8) !u64 {
    for (mapped_families) |f| {
        if (std.mem.eql(u8, f, model_type)) break;
    } else return 0;
    var d = std.Io.Dir.cwd().openDir(io, dir, .{ .iterate = true }) catch return 0;
    defer d.close(io);
    var total: u64 = 0;
    var it = d.iterate();
    while (try it.next(io)) |entry| {
        if (entry.name[0] == '.' or !std.mem.endsWith(u8, entry.name, ".safetensors")) continue;
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        const path = try std.fs.path.join(a, &.{ dir, entry.name });
        defer a.free(path);
        var meta = st.Metadata.read(a, io, path) catch continue;
        defer meta.deinit();
        var names = meta.names.iterator();
        while (names.next()) |n| if (std.mem.indexOf(u8, n.key_ptr.*, ngram_table) != null) {
            total += n.value_ptr.end - n.value_ptr.begin;
        };
    }
    return total;
}

/// `on_disk` (the snapshot's size) less the tables left mapped: what `tensorfold device` compares with the budget.
pub fn residentBytes(a: Allocator, io: std.Io, dir: []const u8, model_type: []const u8, on_disk: u64) !u64 {
    return on_disk -| try mappedBytes(a, io, dir, model_type);
}

/// Test fixture: writes `name`, a BF16 safetensors file holding `tensors` (name, byte length) as zeros.
pub fn shard(a: Allocator, io: std.Io, dir: std.Io.Dir, name: []const u8, tensors: []const struct { []const u8, usize }) !void {
    var header: std.Io.Writer.Allocating = .init(a);
    defer header.deinit();
    try header.writer.writeByte('{');
    var at: usize = 0;
    for (tensors, 0..) |t, i| {
        try header.writer.print("{s}\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[{d}],\"data_offsets\":[{d},{d}]}}", .{ if (i > 0) "," else "", t[0], t[1] / 2, at, at + t[1] });
        at += t[1];
    }
    try header.writer.writeByte('}');
    const text = header.written();
    const bytes = try a.alloc(u8, 8 + text.len + at);
    defer a.free(bytes);
    std.mem.writeInt(u64, bytes[0..8], text.len, .little);
    @memcpy(bytes[8..][0..text.len], text);
    @memset(bytes[8 + text.len ..], 0);
    try dir.writeFile(io, .{ .sub_path = name, .data = bytes });
}

test "resident bytes: a Qwen4 pack's mapped PLE n-gram shards leave the budget, everything else stays" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    const pre = "model.language_model.layers.1.ple.ple_embedding.";
    try shard(a, io, tmp.dir, "model-00001-of-00003.safetensors", &.{ .{ pre ++ "ngram_embedding.shard_0.weight", 4096 }, .{ pre ++ "ngram_embedding.shard_1.weight", 2048 } });
    try shard(a, io, tmp.dir, "nonmoe-00001-of-00003.safetensors", &.{ .{ "model.language_model.embed_tokens.weight", 512 }, .{ pre ++ "ngram_heads_offsets", 16 }, .{ "model.language_model.layers.1.ple.key_proj.weight", 256 } });
    try tmp.dir.writeFile(io, .{ .sub_path = "experts.tffp6", .data = "not a safetensors file" });
    try tmp.dir.writeFile(io, .{ .sub_path = ".hidden.safetensors", .data = "skipped" });
    try std.testing.expectEqual(@as(u64, 6144), try mappedBytes(a, io, dir, "qwen4"));
    try std.testing.expectEqual(@as(u64, 6144), try mappedBytes(a, io, dir, "qwen4_text"));
    try std.testing.expectEqual(@as(u64, 10000 - 6144), try residentBytes(a, io, dir, "qwen4", 10000));
    // Other families keep their whole size, even with the same tensor names.
    try std.testing.expectEqual(@as(u64, 0), try mappedBytes(a, io, dir, "qwen4_exp"));
    try std.testing.expectEqual(@as(u64, 10000), try residentBytes(a, io, dir, "nemotron_h", 10000));
    // A missing folder holds nothing mapped, and the subtraction cannot wrap.
    try std.testing.expectEqual(@as(u64, 0), try mappedBytes(a, io, "missing-snapshot-dir", "qwen4"));
    try std.testing.expectEqual(@as(u64, 0), try residentBytes(a, io, dir, "qwen4", 100));
}
