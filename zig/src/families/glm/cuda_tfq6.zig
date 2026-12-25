//! Routed experts from TFQ v6 shards (moe_LNN.tffp6) beside a ModelOpt checkpoint, each cut by width to the rank.
const std = @import("std");
const cuda = @import("cuda");
const cfg = @import("config.zig");
const shard = @import("cuda_shard.zig");

/// Where a load finds the shards.
pub const Source = struct { io: std.Io, dir: []const u8 };

/// Whether the first MoE layer of the checkpoint in `dir` has a shard; the loader then wants one of every body layer.
pub fn has(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config) bool {
    return c.dense_layers < c.layers and cuda.tfq6.hasMoeLayer(gpa, io, dir, c.dense_layers);
}

/// The kernels, with scratch for experts `width` wide: a prompt chunk goes through in launches of default_batch_slots.
pub fn kernels(d: *const cuda.Driver, width: usize) !cuda.tfq6.Kernels {
    var k = try cuda.tfq6.Kernels.load(d);
    errdefer k.unload();
    try k.reserveMoe(cuda.tfq6.moe_rt.default_batch_slots * width);
    return k;
}

/// Layer `i`'s shard. Null for an MTP layer (index `layers`) without one: it keeps the safetensors' experts.
fn shardOf(gpa: std.mem.Allocator, from: Source, i: u32, layers: u32) !?[]u8 {
    if (try cuda.tfq6.findMoeShard(gpa, from.io, from.dir, i)) |path| return path;
    return if (i == layers) null else error.MissingTfq6Shard;
}

/// Layer `i`'s experts at the rank's width `cut`; null without a source, or for an MTP layer that keeps its own.
pub fn load(L: anytype, i: u32, cut: shard.Span) !?cuda.tfq6.MoeLayer {
    const from: Source = L.tfq6 orelse return null;
    const c = &L.w.config;
    const path = (shardOf(L.gpa, from, i, c.layers) catch |e| {
        std.log.err("layer {d}: {t}: no moe_L{d:0>2}.tffp6 in {s}, whose first MoE layer has one", .{ i, e, i, from.dir });
        return e;
    }) orelse return null;
    defer L.gpa.free(path);
    var f = try std.Io.Dir.cwd().openFile(from.io, path, .{});
    defer f.close(from.io);
    const len = std.math.cast(usize, (try f.stat(from.io)).size) orelse return error.InvalidTfq6Shard;
    var map = try std.Io.File.MemoryMap.create(from.io, f, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
    defer map.destroy(from.io);
    const own = try cuda.tfq6.moe_width.upload(L.gpa, L.d, path, map.memory, @intCast(c.experts), c.hidden, c.moe_inter, @intCast(cut.lo), @intCast(cut.len()));
    const layer = own.layer;
    var kept: usize = 0;
    var parts = [_]?cuda.DeviceBuffer{ own.words, own.scales, own.metas, own.su_sv };
    errdefer for (parts[kept..]) |*p| if (p.*) |*b| b.free();
    const keep = @import("cuda_upload_owner.zig").keep;
    inline for (.{ "words", "scales", "metas", "su_sv" }, 0..) |name, j| if (parts[j]) |b| {
        kept = j + 1; // keep frees its buffer itself when it fails
        _ = try keep(L, b, "layers.{d}.moe.tfq6." ++ name, .{i});
    };
    return layer;
}

test "GLM TFQ6: shards are found by the first MoE layer, and a body layer without one is refused by name" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [128]u8 = undefined;
    const dir = try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const c: cfg.Config = .{ .layers = 5, .dense_layers = 3 };
    try std.testing.expect(!has(gpa, io, dir, &c));
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L04.tffp6", .data = "" });
    try std.testing.expect(!has(gpa, io, dir, &c));
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L03.tffp6", .data = "" });
    try std.testing.expect(has(gpa, io, dir, &c));
    const from: Source = .{ .io = io, .dir = dir };
    const path = (try shardOf(gpa, from, 4, c.layers)).?;
    defer gpa.free(path);
    try std.testing.expect(std.mem.endsWith(u8, path, "moe_L04.tffp6"));
    try std.testing.expectEqual(null, try shardOf(gpa, from, 5, c.layers)); // the MTP layer
    try tmp.dir.deleteFile(io, "moe_L04.tffp6");
    try std.testing.expectError(error.MissingTfq6Shard, shardOf(gpa, from, 4, c.layers));
}
