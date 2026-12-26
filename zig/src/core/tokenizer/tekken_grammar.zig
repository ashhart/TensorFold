//! Grammar-only HF ByteLevel metadata builder for Mistral Tekken v15 tokenizers.
const std = @import("std");
const steps = @import("steps.zig");
const tekken = @import("tekken.zig");
const Allocator = std.mem.Allocator;

// The ByteLevel alphabet has no controls and fits in two UTF-8 bytes.
const json_bytes: [256][2]u8 = blk: {
    @setEvalBranchQuota(5000);
    var table: [256][2]u8 = undefined;
    for (steps.byte_chars, &table) |cp, *entry| {
        if (cp < 0x20 or cp >= 0x800) @compileError("ByteLevel alphabet out of JSON table range");
        entry.* = if (cp == '"' or cp == '\\')
            .{ '\\', @intCast(cp) }
        else if (cp < 0x80)
            .{ @intCast(cp), 0 }
        else
            std.unicode.utf8EncodeComptime(cp);
    }
    break :blk table;
};

fn writePiece(w: *std.Io.Writer, bytes: []const u8) std.Io.Writer.Error!void {
    try w.writeByte('"');
    var remaining = bytes;
    while (remaining.len != 0) {
        const n: usize = @min(remaining.len, 64);
        const out = try w.writableSliceGreedy(2 * n);
        var end: usize = 0;
        for (remaining[0..n]) |byte| {
            const encoded = json_bytes[byte];
            out[end..][0..2].* = encoded;
            end += 1 + @as(usize, @intFromBool(encoded[1] != 0));
        }
        w.advance(end);
        remaining = remaining[n..];
    }
    try w.writeByte('"');
}

/// Build grammar-only HF ByteLevel metadata with every piece at its native Tekken id.
pub fn grammarTokenizerJson(t: *const tekken.Tekken, a: Allocator) ![]u8 {
    var out: std.Io.Writer.Allocating = .init(a);
    errdefer out.deinit();
    const w = &out.writer;
    try w.writeAll("{\"model\":{\"type\":\"BPE\",\"vocab\":{");
    var first = true;
    for (t.vocab_bytes, t.num_special..) |bytes, id| {
        if (bytes.len == 0) continue;
        if (!first) try w.writeByte(',');
        first = false;
        try writePiece(w, bytes);
        try w.print(":{d}", .{id});
    }
    try w.writeAll("}},\"added_tokens\":[");
    first = true;
    for (0..t.num_special) |id| {
        const bytes = t.replyBytes(@intCast(id)) orelse continue;
        if (bytes.len == 0) continue;
        if (!first) try w.writeByte(',');
        first = false;
        try w.print("{{\"id\":{d},\"content\":", .{id});
        try writePiece(w, bytes);
        try w.writeAll(",\"special\":false}");
    }
    try w.writeAll("],\"decoder\":{\"type\":\"ByteLevel\"},\"pre_tokenizer\":{\"type\":\"ByteLevel\",\"add_prefix_space\":false}}");
    return out.toOwnedSlice();
}

test "Tekken grammar metadata keeps raw bytes and visible marker ids" {
    const a = std.testing.allocator;
    var all: [1024]u8 = undefined;
    for (&all, 0..) |*byte, i| byte.* = @truncate(i);
    var bytes = [_][]const u8{ "\x00", "\xff", &all };
    var specials = [_]tekken.Special{
        .{ .rank = 0, .str = "</s>", .is_control = true },
        .{ .rank = 1, .str = "[TOOL_CALLS]", .is_control = true },
        .{ .rank = 2, .str = "[THINK]", .is_control = false },
    };
    const t: tekken.Tekken = .{
        .arena = undefined,
        .num_special = 3,
        .vocab_size = 6,
        .vocab_bytes = &bytes,
        .specials = &specials,
        .ranks = .{},
        .named_specials = &.{},
        .special_lookup = .{},
        .digest = undefined,
    };
    // Fits the output, but not a second encoded copy of the long piece.
    var storage: [3072]u8 = undefined;
    var buffer = std.heap.FixedBufferAllocator.init(&storage);
    const raw = try t.grammarTokenizerJson(buffer.allocator());
    const parsed = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
    defer parsed.deinit();
    const vocab = parsed.value.object.get("model").?.object.get("vocab").?.object;
    try std.testing.expectEqual(@as(i64, 3), vocab.get("Ā").?.integer);
    try std.testing.expectEqual(@as(i64, 4), vocab.get("ÿ").?.integer);
    var expected: std.ArrayList(u8) = .empty;
    defer expected.deinit(a);
    for (all) |byte| try @import("unicode.zig").appendCodepoint(&expected, a, steps.byte_chars[byte]);
    try std.testing.expectEqual(@as(i64, 5), vocab.get(expected.items).?.integer);
    const added = parsed.value.object.get("added_tokens").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), added.len);
    try std.testing.expectEqual(@as(i64, 1), added[0].object.get("id").?.integer);
    try std.testing.expectEqualStrings("[TOOL_CALLS]", added[0].object.get("content").?.string);
    try std.testing.expectEqualStrings("[THINK]", added[1].object.get("content").?.string);
}
