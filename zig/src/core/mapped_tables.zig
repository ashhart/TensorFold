//! Payload bytes left in mapped Qwen4 lexical tables, shared by serving admission and checkpoint reports.
const std = @import("std");

pub fn qwen4(name: []const u8) bool {
    return std.mem.indexOf(u8, name, ".ple.ple_embedding.ngram_embedding.") != null;
}

pub fn bytes(header: anytype) !u64 {
    var total: u64 = 0;
    var it = header.iterator();
    while (it.next()) |entry| {
        if (!qwen4(entry.key_ptr.*)) continue;
        const tensor = entry.value_ptr;
        if (tensor.end < tensor.begin) return error.MappedTableRange;
        total = try std.math.add(u64, total, tensor.end - tensor.begin);
    }
    return total;
}

test "mapped tables: count the lexical tensor rule without counting embeddings or projections" {
    const Range = struct { begin: u64, end: u64 };
    var header: std.StringHashMapUnmanaged(Range) = .{};
    defer header.deinit(std.testing.allocator);
    for ([_][]const u8{
        "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight",
        "model.embed_tokens.weight",
        "model.layers.1.ple.key_proj.weight",
    }, [_]u64{ 4096, 2048, 512, 1024 }) |name, size| {
        try header.put(std.testing.allocator, name, .{ .begin = 64, .end = 64 + size });
    }
    try std.testing.expectEqual(@as(u64, 6144), try bytes(header));
    try std.testing.expect(!qwen4("model.layers.1.ple.ple_embedding.ngram_heads_offsets"));
}

test "mapped tables: malformed ranges and aggregate overflow are refused" {
    const Range = struct { begin: u64, end: u64 };
    var header: std.StringHashMapUnmanaged(Range) = .{};
    defer header.deinit(std.testing.allocator);
    const a = std.testing.allocator;
    const first = "model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight";
    try header.put(a, first, .{ .begin = 2, .end = 1 });
    try std.testing.expectError(error.MappedTableRange, bytes(header));
    try header.put(a, first, .{ .begin = 0, .end = std.math.maxInt(u64) });
    try header.put(a, "model.layers.1.ple.ple_embedding.ngram_embedding.shard_1.weight", .{ .begin = 0, .end = 1 });
    try std.testing.expectError(error.Overflow, bytes(header));
}
