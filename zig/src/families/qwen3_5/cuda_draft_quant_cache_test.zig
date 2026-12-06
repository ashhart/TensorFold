//! Loader-selected file identity, cache hits/misses and the public default-off boundary without GPU work.
const std = @import("std");
const t = std.testing;
const draft = @import("cuda_draft_weights.zig");
const Shape = draft.Shape;
const shape: Shape = .{ .hidden = 64, .intermediate = 128, .layers = 1, .vocab = 128, .q_width = 64, .kv_width = 64, .head_dim = 64, .dynamic = 4, .rank = 64, .taps = 1 };
const version = draft.affine_prepare_version;

fn seed(comptime open: anytype, dir: []const u8, root: []const u8) ![32]u8 {
    var key: [32]u8 = undefined;
    var writer = try open(t.allocator, t.io, dir, shape, version, &key, root);
    defer writer.deinit();
    if (!writer.reading()) {
        const words: [32]u8 = @splat(0x12);
        writer.record(1, 64, .{ &words, &.{ 0, 0x3c }, &.{ 0, 0 } });
        writer.finish(key);
    }
    var hit = try open(t.allocator, t.io, dir, shape, version, &key, root);
    defer hit.deinit();
    try t.expect(hit.reading());
    try t.expect(hit.next(1, 64) != null);
    return key;
}

pub fn indexed(comptime open: anytype) !void {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    const root = try std.fs.path.join(t.allocator, &.{ dir, "prepared" });
    defer t.allocator.free(root);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = "unused model" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model-01.safetensors", .data = "first shard" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model-02.safetensors", .data = "second shard" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"a\":\"model-01.safetensors\",\"b\":\"model-02.safetensors\"}}" });
    const original = try seed(open, dir, root);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = "changed unused file only" });
    var key: [32]u8 = undefined;
    var unused = try open(t.allocator, t.io, dir, shape, version, &key, root);
    defer unused.deinit();
    try t.expect(unused.reading());
    try t.expectEqualSlices(u8, &original, &key);
    for ([_][]const u8{ "model-01.safetensors", "model-02.safetensors" }) |name| {
        const before = try seed(open, dir, root);
        try tmp.dir.writeFile(t.io, .{ .sub_path = name, .data = "changed indexed shard contents" });
        var changed = try open(t.allocator, t.io, dir, shape, version, &key, root);
        defer changed.deinit();
        try t.expect(!changed.reading());
        try t.expect(!std.mem.eql(u8, &before, &key));
    }
    _ = try seed(open, dir, root);
    var bumped = try open(t.allocator, t.io, dir, shape, version + 1, &key, root);
    defer bumped.deinit();
    try t.expect(!bumped.reading());
    _ = try seed(open, dir, root);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"metadata\":{\"revision\":2},\"weight_map\":{\"a\":\"model-01.safetensors\",\"b\":\"model-02.safetensors\"}}" });
    var index = try open(t.allocator, t.io, dir, shape, version, &key, root);
    defer index.deinit();
    try t.expect(!index.reading());
}

/// A nested indexed shard beside an unused root file of its basename: the nested one is the identity, the decoy not.
pub fn nested(comptime open: anytype) !void {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    const root = try std.fs.path.join(t.allocator, &.{ dir, "prepared" });
    defer t.allocator.free(root);
    try tmp.dir.createDirPath(t.io, "shards");
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "shards/model-01.safetensors", .data = "nested shard" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model-01.safetensors", .data = "unused root decoy" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors.index.json", .data = "{\"weight_map\":{\"a\":\"shards/model-01.safetensors\"}}" });
    const original = try seed(open, dir, root);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model-01.safetensors", .data = "the decoy changed, a longer file" });
    var key: [32]u8 = undefined;
    var decoy = try open(t.allocator, t.io, dir, shape, version, &key, root);
    defer decoy.deinit();
    try t.expect(decoy.reading()); // hit: only the unused decoy changed
    try t.expectEqualSlices(u8, &original, &key);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "shards/model-01.safetensors", .data = "the nested shard changed, longer" });
    var changed = try open(t.allocator, t.io, dir, shape, version, &key, root);
    defer changed.deinit();
    try t.expect(!changed.reading()); // miss: the selected nested shard changed
    try t.expect(!std.mem.eql(u8, &original, &key));
}

pub fn single(comptime open: anytype) !void {
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(dir);
    const root = try std.fs.path.join(t.allocator, &.{ dir, "prepared" });
    defer t.allocator.free(root);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{}" });
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = "single file" });
    const before = try seed(open, dir, root);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "model.safetensors", .data = "changed single file" });
    var key: [32]u8 = undefined;
    var changed = try open(t.allocator, t.io, dir, shape, version, &key, root);
    defer changed.deinit();
    try t.expect(!changed.reading());
    try t.expect(!std.mem.eql(u8, &before, &key));
    _ = try seed(open, dir, root);
    try tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = "{\"updated\":true}" });
    var config = try open(t.allocator, t.io, dir, shape, version, &key, root);
    defer config.deinit();
    try t.expect(!config.reading());
}

extern "c" fn setenv([*:0]const u8, [*:0]const u8, c_int) c_int;
extern "c" fn unsetenv([*:0]const u8) c_int;
const Env = struct {
    name: [:0]const u8,
    old: ?[:0]u8,
    fn save(name: [:0]const u8) !Env {
        const old = std.c.getenv(name);
        return .{ .name = name, .old = if (old) |p| try t.allocator.dupeSentinel(u8, std.mem.span(p), 0) else null };
    }
    fn restore(e: Env) void {
        if (e.old) |old| {
            _ = setenv(e.name, old, 1);
            t.allocator.free(old);
        } else _ = unsetenv(e.name);
    }
};

pub fn boundary(comptime open: anytype) !void {
    const flag = try Env.save("TF_X_DRAFT_CACHE");
    defer flag.restore();
    try t.expectEqual(@as(c_int, 0), unsetenv("TF_X_DRAFT_CACHE"));
    var key: [32]u8 = @splat(0xa5);
    const off = try open(t.allocator, undefined, "no checkpoint", shape, version, &key);
    try t.expect(off == null);
    const sentinel: [32]u8 = @splat(0xa5);
    try t.expectEqualSlices(u8, &sentinel, &key);
    try t.expectEqual(@as(c_int, 0), setenv("TF_X_DRAFT_CACHE", "1", 1));
    const skipped = try open(t.allocator, t.io, "no checkpoint", shape, version, &key);
    try t.expect(skipped == null);
    try t.expectEqualSlices(u8, &sentinel, &key);
}
