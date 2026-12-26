//! A checkpoint index assigns each selected tensor to its actual mapped shard, before any tensor bytes are used.
const std = @import("std");
const st = @import("safetensors.zig");

/// `check` against the index `text`, for a caller that holds its stamped bytes (Checkpoint.openModelBound).
pub fn validateText(scratch: std.mem.Allocator, text: []const u8, names: []const []const u8, files: []const st.File, prefixes: []const []const u8) !void {
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, scratch, text, .{});
    return check(scratch, try st.index.weightMap(parsed), names, files, prefixes);
}

/// `files` (one per name, opened with `prefixes`) hold each selected tensor of `map` in its shard, and no other.
pub fn check(scratch: std.mem.Allocator, map: std.json.ObjectMap, names: []const []const u8, files: []const st.File, prefixes: []const []const u8) !void {
    const Position = struct { file: usize, matched: usize = 0 };
    var positions: std.StringHashMapUnmanaged(Position) = .empty;
    for (names, 0..) |name, i| try positions.put(scratch, name, .{ .file = i });
    for (map.keys(), map.values()) |name, shard| {
        if (!selected(name, prefixes)) continue;
        const position = positions.getPtr(shard.string) orelse return error.IndexTensorShardMismatch;
        if (!files[position.file].names.contains(name)) return mismatch(name, shard.string);
        position.matched += 1;
    }
    for (names, files, 0..) |name, f, i| {
        const position = positions.get(name).?;
        // The index has unique keys, so an equal count proves every header name was checked.
        if (position.file == i and position.matched == f.names.count()) continue;
        for (f.names.keys()) |tensor| {
            const shard = map.get(tensor) orelse return mismatch(tensor, name);
            if (!std.mem.eql(u8, shard.string, name)) return mismatch(tensor, shard.string);
        }
    }
}

fn selected(name: []const u8, prefixes: []const []const u8) bool {
    if (prefixes.len == 0) return true;
    for (prefixes) |prefix| if (std.mem.startsWith(u8, name, prefix)) return true;
    return false;
}

fn mismatch(tensor: []const u8, shard: []const u8) error{IndexTensorShardMismatch} {
    if (!@import("builtin").is_test) std.log.err("checkpoint index: tensor {s} is not bound to its declared shard {s}", .{ tensor, shard });
    return error.IndexTensorShardMismatch;
}

test "shard binding preserves checks on unmatched header names with prefixes" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const text =
        \\{"weight_map":{"text.a":"a.safetensors","vision.a":"a.safetensors","text.b":"b.safetensors"}}
    ;
    const parsed = try std.json.parseFromSliceLeaky(std.json.Value, a, text, .{});
    const map = try st.index.weightMap(parsed);
    const names = [_][]const u8{ "a.safetensors", "b.safetensors" };
    var files: [2]st.File = undefined;
    for (&files) |*file| file.names = .empty;
    const entry: st.Entry = .{ .dtype = .u8, .rank = 1, .shape = @splat(1), .begin = 0, .end = 1 };
    try files[0].names.put(a, "text.a", entry);
    try files[1].names.put(a, "text.b", entry);
    try check(a, map, &names, &files, &.{"text."});
    try files[0].names.put(a, "vision.a", entry);
    try check(a, map, &names, &files, &.{"text."});
    try check(a, map, &names, &files, &.{});

    try files[1].names.put(a, "vision.a", entry);
    try std.testing.expectError(error.IndexTensorShardMismatch, check(a, map, &names, &files, &.{"text."}));
    files[1].names.clearRetainingCapacity();
    try files[1].names.put(a, "text.b", entry);
    try files[1].names.put(a, "vision.extra", entry);
    try std.testing.expectError(error.IndexTensorShardMismatch, check(a, map, &names, &files, &.{"text."}));

    files[1].names.clearRetainingCapacity();
    try files[1].names.put(a, "text.a", entry);
    try std.testing.expectError(error.IndexTensorShardMismatch, check(a, map, &names, &files, &.{"text."}));
}
