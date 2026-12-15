//! Standalone host safety tests for mlx_tf tokenizer.json bounds, sparse IDs, empty specials, and merge priority.
const std = @import("std");
const Tokenizer = @import("tokenizer.zig").Tokenizer;

fn loadFromJson(a: std.mem.Allocator, body: []const u8) !Tokenizer {
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(dir);
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = body });
    return Tokenizer.load(a, dir);
}

test "tokenizer safety: sparse vocab IDs remain decodable and oversized IDs refuse cleanly" {
    const a = std.testing.allocator;

    // Sparse vocab IDs above vocab.count() must still populate id_to_bytes.
    var tok = try loadFromJson(a, "{\"model\":{\"vocab\":{\"a\":0,\"b\":50}}}");
    defer tok.deinit();
    try std.testing.expectEqualStrings("a", tok.decodeToken(0));
    try std.testing.expectEqualStrings("b", tok.decodeToken(50));

    // Unbounded vocab or added_tokens IDs must return InvalidTokenizer instead of multi-GiB allocation.
    try std.testing.expectError(
        error.InvalidTokenizer,
        loadFromJson(a, "{\"model\":{\"vocab\":{\"a\":0}},\"added_tokens\":[{\"id\":2147483647,\"content\":\"x\"}]}"),
    );
    try std.testing.expectError(
        error.InvalidTokenizer,
        loadFromJson(a, "{\"model\":{\"vocab\":{\"a\":2147483647}}}"),
    );
}

test "tokenizer safety: empty added_tokens content never loops infinitely on encode" {
    const a = std.testing.allocator;
    var tok = try loadFromJson(
        a,
        "{\"model\":{\"vocab\":{\"<\":0,\"a\":1}},\"added_tokens\":[{\"id\":2,\"content\":\"\",\"special\":true}]}",
    );
    defer tok.deinit();

    // Empty specials must be ignored so encoding '<' or '[' makes forward progress.
    try std.testing.expectEqual(@as(usize, 0), tok.specials.items.len);
    var bounded = std.testing.FailingAllocator.init(a, .{ .fail_index = 64 });
    const ids = try tok.encode(bounded.allocator(), "<a");
    defer bounded.allocator().free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, ids);
}

test "tokenizer safety: duplicate merge entries preserve the earliest highest-priority rank" {
    const a = std.testing.allocator;
    var tok = try loadFromJson(
        a,
        "{\"model\":{\"vocab\":{\"a\":0,\"b\":1,\"c\":2,\"ab\":3,\"bc\":4},\"merges\":[[\"a\",\"b\"],[\"b\",\"c\"],[\"a\",\"b\"]]}}",
    );
    defer tok.deinit();

    // Rank 0 ("a","b") must beat rank 1 ("b","c") even when ("a","b") repeats later at rank 2.
    const ids = try tok.encode(a, "abc");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 3, 2 }, ids);
}
