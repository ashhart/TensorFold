//! SentencePiece ModelProto: a synthetic model with a real charsmap trie, its encoding, and every corrupt shape.
const std = @import("std");
const proto = @import("spiece_proto.zig");
const precompiled = @import("precompiled.zig");
const fixture = @import("precompiled_fixture.zig");
const spiece = @import("spiece_fixture.zig");
const tokenizer = @import("tokenizer.zig");

test "a synthetic model parses its pieces, trainer and normalizer exactly" {
    const a = std.testing.allocator;
    const entries = [_]fixture.Entry{.{ .key = "Ａ", .text = "A" }};
    const charsmap = try fixture.buildMap(a, &entries);
    defer a.free(charsmap);
    const pieces = [_]spiece.Piece{
        .{ .text = "<unk>", .kind = 2 },
        .{ .text = "<s>", .kind = 3 },
        .{ .text = "</s>", .kind = 3 },
        .{ .text = "▁", .score = -2 },
        .{ .text = "A", .score = -2 },
        .{ .text = "Hello", .score = -1.5 },
        .{ .text = "▁A", .score = -1 },
        .{ .text = "▁Hello", .score = -3 },
        .{ .text = "<0xE4>", .kind = 6 },
        .{ .text = "<0xBD>", .kind = 6 },
        .{ .text = "<0xA0>", .kind = 6 },
    };
    const bytes = try spiece.buildModel(a, &pieces, .{ .byte_fallback = true }, .{ .charsmap = charsmap });
    defer a.free(bytes);
    const parsed = try proto.parse(a, bytes);
    defer parsed.deinit(a);
    try std.testing.expectEqual(@as(usize, 11), parsed.pieces.len);
    try std.testing.expectEqual(proto.Kind.unknown, parsed.pieces[0].kind);
    try std.testing.expectEqual(proto.Kind.byte, parsed.pieces[8].kind);
    try std.testing.expectEqual(@as(f32, -1.5), parsed.pieces[5].score);
    try std.testing.expect(parsed.trainer.byte_fallback);
    try std.testing.expectEqual(@as(i32, -1), parsed.trainer.pad_id);
    try std.testing.expectEqualStrings("nmt_nfkc", parsed.normalizer.name);
    try std.testing.expectEqualSlices(u8, charsmap, parsed.normalizer.charsmap);
    try std.testing.expect(parsed.normalizer.add_dummy_prefix and parsed.normalizer.escape_whitespaces);
}

test "split SentencePiece specs keep omitted fields and replace explicit ones" {
    const a = std.testing.allocator;
    const first = try spiece.buildModel(a, &.{.{ .text = "a" }}, .{
        .model_type = 2,
        .byte_fallback = true,
    }, .{
        .add_dummy_prefix = false,
        .remove_extra_whitespaces = false,
    });
    defer a.free(first);
    const trainer = "\x12\x03\x98\x02\x00"; // byte_fallback = false
    const normalizer = "\x1a\x02\x20\x01"; // remove_extra_whitespaces = true
    const bytes = try std.mem.concat(a, u8, &.{ first, trainer, normalizer });
    defer a.free(bytes);
    const parsed = try proto.parse(a, bytes);
    defer parsed.deinit(a);
    try std.testing.expectEqual(@as(u8, 2), parsed.trainer.model_type);
    try std.testing.expect(!parsed.trainer.byte_fallback);
    try std.testing.expect(!parsed.normalizer.add_dummy_prefix);
    try std.testing.expect(parsed.normalizer.remove_extra_whitespaces);
    try std.testing.expectError(error.UnsupportedModel, tokenizer.parseSpiece(a, bytes));
}

test "a parsed model tokenizes through the tokenizer with its charsmap, bytes and Metaspace" {
    const a = std.testing.allocator;
    const entries = [_]fixture.Entry{.{ .key = "Ａ", .text = "A" }};
    const charsmap = try fixture.buildMap(a, &entries);
    defer a.free(charsmap);
    const pieces = [_]spiece.Piece{
        .{ .text = "<unk>", .kind = 2 },
        .{ .text = "<s>", .kind = 3 },
        .{ .text = "</s>", .kind = 3 },
        .{ .text = "▁", .score = -2 },
        .{ .text = "A", .score = -2 },
        .{ .text = "Hello", .score = -1.5 },
        .{ .text = "▁A", .score = -1 },
        .{ .text = "▁Hello", .score = -3 },
        .{ .text = "<0xE4>", .kind = 6 },
        .{ .text = "<0xBD>", .kind = 6 },
        .{ .text = "<0xA0>", .kind = 6 },
    };
    const bytes = try spiece.buildModel(a, &pieces, .{ .byte_fallback = true }, .{ .charsmap = charsmap });
    defer a.free(bytes);
    var t = try tokenizer.parseSpiece(a, bytes);
    defer t.deinit();
    const ids = try t.encode(a, "ＡHello");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 6, 5 }, ids);
    const text = try t.decode(a, ids, false);
    defer a.free(text);
    try std.testing.expectEqualStrings("AHello", text);
    const unknown = try t.encode(a, "你");
    defer a.free(unknown);
    try std.testing.expectEqualSlices(u32, &.{ 3, 8, 9, 10 }, unknown);
    const rebuilt = try t.decode(a, unknown, false);
    defer a.free(rebuilt);
    try std.testing.expectEqualStrings("你", rebuilt);
    const skipped = try t.decode(a, &.{ 1, 6, 5 }, true);
    defer a.free(skipped);
    try std.testing.expectEqualStrings("AHello", skipped);
    try std.testing.expectEqual(@as(?u32, 0), t.unk_id);
}

test "special, byte and unused spellings are not consumed as their ids" {
    const a = std.testing.allocator;
    const pieces = [_]spiece.Piece{
        .{ .text = "<unk>", .kind = 2 },
        .{ .text = "</s>", .kind = 3 },
        .{ .text = "<0x41>", .kind = 6 },
        .{ .text = "UNUSEDWORD", .kind = 5, .score = -1 },
        .{ .text = "UDWORD", .kind = 4, .score = -100 },
        .{ .text = "▁", .score = -2 },
    };
    const bytes = try spiece.buildModel(a, &pieces, .{}, .{});
    defer a.free(bytes);
    var t = try tokenizer.parseSpiece(a, bytes);
    defer t.deinit();
    const ids = try t.encode(a, "UNUSEDWORD");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{ 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 }, ids);
    const used = try t.encode(a, "UDWORD");
    defer a.free(used);
    try std.testing.expectEqualSlices(u32, &.{ 5, 4 }, used);
    const unk = try t.encode(a, "<unk>");
    defer a.free(unk);
    try std.testing.expectEqualSlices(u32, &.{ 5, 0, 0, 0, 0, 0 }, unk);
    const eos = try t.encode(a, "</s>");
    defer a.free(eos);
    try std.testing.expectEqualSlices(u32, &.{ 5, 0, 0, 0, 0 }, eos);
    const fallback = try spiece.buildModel(a, &pieces, .{ .byte_fallback = true }, .{});
    defer a.free(fallback);
    var u = try tokenizer.parseSpiece(a, fallback);
    defer u.deinit();
    const spelling = try u.encode(a, "<0x41>");
    defer a.free(spelling);
    try std.testing.expectEqualSlices(u32, &.{ 5, 0, 0, 0, 0, 0, 0 }, spelling);
}

test "decoder flags follow add_dummy_prefix and escape_whitespaces" {
    const a = std.testing.allocator;
    const pieces = [_]spiece.Piece{
        .{ .text = "<unk>", .kind = 2 },
        .{ .text = "▁A", .score = -1 },
    };
    const plain = try spiece.buildModel(a, &pieces, .{}, .{ .name = "identity", .add_dummy_prefix = false, .remove_extra_whitespaces = false });
    defer a.free(plain);
    var t = try tokenizer.parseSpiece(a, plain);
    defer t.deinit();
    const ids = try t.encode(a, " A");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{1}, ids);
    const text = try t.decode(a, ids, false);
    defer a.free(text);
    try std.testing.expectEqualStrings(" A", text);
    const literal = try spiece.buildModel(a, &pieces, .{}, .{ .name = "identity", .add_dummy_prefix = false, .remove_extra_whitespaces = false, .escape_whitespaces = false });
    defer a.free(literal);
    var u = try tokenizer.parseSpiece(a, literal);
    defer u.deinit();
    const marker = try u.encode(a, "▁A");
    defer a.free(marker);
    try std.testing.expectEqualSlices(u32, &.{1}, marker);
    const kept = try u.decode(a, marker, false);
    defer a.free(kept);
    try std.testing.expectEqualStrings("▁A", kept);
}

test "a charsmap-less nfkc spec normalizes, and the flags reach the normalizer" {
    const a = std.testing.allocator;
    const pieces = [_]spiece.Piece{
        .{ .text = "<unk>", .kind = 2 },
        .{ .text = "▁A", .score = -1 },
        .{ .text = "A", .score = -1 },
    };
    const bytes = try spiece.buildModel(a, &pieces, .{}, .{ .name = "nfkc", .add_dummy_prefix = false });
    defer a.free(bytes);
    var t = try tokenizer.parseSpiece(a, bytes);
    defer t.deinit();
    const ids = try t.encode(a, "Ａ");
    defer a.free(ids);
    try std.testing.expectEqualSlices(u32, &.{2}, ids);
    const text = try t.decode(a, ids, false);
    defer a.free(text);
    try std.testing.expectEqualStrings("A", text);
}

test "truncated, miswired and overflowing messages are refused" {
    const a = std.testing.allocator;
    const pieces = [_]spiece.Piece{.{ .text = "a", .score = -1 }};
    const bytes = try spiece.buildModel(a, &pieces, .{}, .{});
    defer a.free(bytes);
    try std.testing.expectError(error.TruncatedProtobuf, proto.parse(a, bytes[0..1]));
    try std.testing.expectError(error.LengthOverflow, proto.parse(a, bytes[0..3]));
    const wire7 = [_]u8{0x0f};
    try std.testing.expectError(error.BadWireType, proto.parse(a, &wire7));
    const group = [_]u8{0x0b};
    try std.testing.expectError(error.BadWireType, proto.parse(a, &group));
    const overflow = [_]u8{ 0x0a, 0xff, 0xff, 0xff, 0xff, 0x0f };
    try std.testing.expectError(error.LengthOverflow, proto.parse(a, &overflow));
    const bad_tag = [_]u8{0x00};
    try std.testing.expectError(error.BadProtobufTag, proto.parse(a, &bad_tag));
    const huge_tag = [_]u8{ 0xff, 0xff, 0xff, 0xff, 0xff, 0x0f };
    try std.testing.expectError(error.BadProtobufTag, proto.parse(a, &huge_tag));
    const endless: [11]u8 = @splat(0x80);
    try std.testing.expectError(error.BadVarint, proto.parse(a, &endless));
}

test "an invalid piece spelling or type is refused" {
    const a = std.testing.allocator;
    const bad_utf8 = try spiece.buildModel(a, &.{.{ .text = "\xff", .score = -1 }}, .{}, .{});
    defer a.free(bad_utf8);
    try std.testing.expectError(error.InvalidUtf8, proto.parse(a, bad_utf8));
    const bad_type = try spiece.buildModel(a, &.{.{ .text = "a", .score = -1, .kind = 9 }}, .{}, .{});
    defer a.free(bad_type);
    try std.testing.expectError(error.BadPieceType, proto.parse(a, bad_type));
}

test "an empty model and a non-Unigram model are refused by the tokenizer" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.NoPieces, proto.parse(a, ""));
    const pieces = [_]spiece.Piece{.{ .text = "a", .score = -1 }};
    const bpe = try spiece.buildModel(a, &pieces, .{ .model_type = 2 }, .{});
    defer a.free(bpe);
    try std.testing.expectError(error.UnsupportedModel, tokenizer.parseSpiece(a, bpe));
    const no_unk = try spiece.buildModel(a, &pieces, .{ .unk_id = -1 }, .{});
    defer a.free(no_unk);
    var t = try tokenizer.parseSpiece(a, no_unk);
    defer t.deinit();
    try std.testing.expectEqual(@as(?u32, null), t.unk_id);
    const wrong_unk = try spiece.buildModel(a, &pieces, .{ .unk_id = 5 }, .{});
    defer a.free(wrong_unk);
    try std.testing.expectError(error.InvalidTokenizer, tokenizer.parseSpiece(a, wrong_unk));
}

test "a corrupt charsmap in the normalizer is refused, never read out of bounds" {
    const a = std.testing.allocator;
    const entries = [_]fixture.Entry{.{ .key = "a", .text = "x" }};
    const charsmap = try fixture.buildMap(a, &entries);
    defer a.free(charsmap);
    const pieces = [_]spiece.Piece{.{ .text = "a", .score = -1 }};
    const truncated_map = try spiece.buildModel(a, &pieces, .{}, .{ .charsmap = charsmap[0 .. charsmap.len - 1] });
    defer a.free(truncated_map);
    try std.testing.expectError(error.InvalidTokenizer, tokenizer.parseSpiece(a, truncated_map));
    const unterminated = try a.dupe(u8, charsmap);
    defer a.free(unterminated);
    unterminated[unterminated.len - 1] = 'a';
    const bad_map = try spiece.buildModel(a, &pieces, .{}, .{ .charsmap = unterminated });
    defer a.free(bad_map);
    try std.testing.expectError(error.InvalidTokenizer, tokenizer.parseSpiece(a, bad_map));
    const shifted = try a.dupe(u8, charsmap);
    defer a.free(shifted);
    std.mem.writeInt(u32, shifted[0..4], @intCast(1 << 30), .little);
    const bad_trie = try spiece.buildModel(a, &pieces, .{}, .{ .charsmap = shifted });
    defer a.free(bad_trie);
    try std.testing.expectError(error.InvalidTokenizer, tokenizer.parseSpiece(a, bad_trie));
    const beyond = try a.dupe(u8, charsmap);
    defer a.free(beyond);
    std.mem.writeInt(u32, beyond[4..8], 0xfffffc00, .little);
    const bad_index = try spiece.buildModel(a, &pieces, .{}, .{ .charsmap = beyond });
    defer a.free(bad_index);
    var t = try tokenizer.parseSpiece(a, bad_index);
    defer t.deinit();
    try std.testing.expectError(error.InvalidTokenizer, t.encode(a, "a"));
    const map = try precompiled.Map.parse(charsmap);
    try std.testing.expect((try map.longest("a", 0)) != null);
}

test "spiece_proto SIMD ASCII fast path validates offsets 0..35 and rejects invalid high bytes" {
    const a = std.testing.allocator;
    var buf: [40]u8 = undefined;
    for (0..36) |n| {
        @memset(buf[0..n], 'a');
        const ok_pieces = [_]spiece.Piece{.{ .text = buf[0..n], .score = -1.5 }};
        const ok_raw = try spiece.buildModel(a, &ok_pieces, .{}, .{});
        defer a.free(ok_raw);
        const parsed = try proto.parse(a, ok_raw);
        defer parsed.deinit(a);
        try std.testing.expectEqualStrings(buf[0..n], parsed.pieces[0].piece);

        if (n > 0) {
            buf[n - 1] = 0xfe;
            const bad_pieces = [_]spiece.Piece{.{ .text = buf[0..n], .score = -1.5 }};
            const bad_raw = try spiece.buildModel(a, &bad_pieces, .{}, .{});
            defer a.free(bad_raw);
            try std.testing.expectError(error.InvalidUtf8, proto.parse(a, bad_raw));
        }
    }
}
