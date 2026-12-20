//! Grammar-only HF ByteLevel metadata builder for Mistral Tekken v15 tokenizers.
const std = @import("std");
const unicode = @import("unicode.zig");
const steps = @import("steps.zig");
const tekken = @import("tekken.zig");
const Allocator = std.mem.Allocator;

/// Build grammar-only HF ByteLevel metadata with every piece at its native Tekken id.
pub fn grammarTokenizerJson(t: *const tekken.Tekken, a: Allocator) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    const w = &out.writer;
    var encoded: std.ArrayList(u8) = .empty;
    defer encoded.deinit(a);
    try w.writeAll("{\"model\":{\"type\":\"BPE\",\"vocab\":{");
    var first = true;
    for (t.vocab_bytes, t.num_special..) |bytes, id| {
        if (bytes.len == 0) continue;
        if (!first) try w.writeByte(',');
        first = false;
        encoded.clearRetainingCapacity();
        for (bytes) |byte| try unicode.appendCodepoint(&encoded, a, steps.byte_chars[byte]);
        try std.json.Stringify.encodeJsonString(encoded.items, .{}, w);
        try w.print(":{d}", .{id});
    }
    try w.writeAll("}},\"added_tokens\":[");
    first = true;
    for (0..t.num_special) |id| {
        const bytes = t.replyBytes(@intCast(id)) orelse continue;
        if (bytes.len == 0) continue;
        if (!first) try w.writeByte(',');
        first = false;
        encoded.clearRetainingCapacity();
        for (bytes) |byte| try unicode.appendCodepoint(&encoded, a, steps.byte_chars[byte]);
        try w.print("{{\"id\":{d},\"content\":", .{id});
        try std.json.Stringify.encodeJsonString(encoded.items, .{}, w);
        try w.writeAll(",\"special\":false}");
    }
    try w.writeAll("],\"decoder\":{\"type\":\"ByteLevel\"},\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false}}");
    return out.toOwnedSlice();
}

test "Tekken grammar metadata keeps raw bytes and visible marker ids" {
    const a = std.testing.allocator;
    var bytes = [_][]const u8{ "\x00", "\xff" };
    var specials = [_]tekken.Special{
        .{ .rank = 0, .str = "</s>", .is_control = true },
        .{ .rank = 1, .str = "[TOOL_CALLS]", .is_control = true },
        .{ .rank = 2, .str = "[THINK]", .is_control = false },
    };
    const t: tekken.Tekken = .{
        .arena = undefined,
        .num_special = 3,
        .vocab_size = 5,
        .vocab_bytes = &bytes,
        .specials = &specials,
        .ranks = .{},
        .named_specials = &.{},
        .special_lookup = .{},
        .digest = undefined,
    };
    const raw = try t.grammarTokenizerJson(a);
    defer a.free(raw);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    const vocab = parsed.value.object.get("model").?.object.get("vocab").?.object;
    try std.testing.expectEqual(@as(i64, 3), vocab.get("Ā").?.integer);
    try std.testing.expectEqual(@as(i64, 4), vocab.get("ÿ").?.integer);
    const added = parsed.value.object.get("added_tokens").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), added.len);
    try std.testing.expectEqual(@as(i64, 1), added[0].object.get("id").?.integer);
    try std.testing.expectEqualStrings("[TOOL_CALLS]", added[0].object.get("content").?.string);
    try std.testing.expectEqualStrings("[THINK]", added[1].object.get("content").?.string);
}
