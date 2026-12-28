//! PrecompiledCharsmap tests on a double-array trie built here, plus the corrupt maps a model must refuse.
const std = @import("std");
const precompiled = @import("precompiled.zig");
const fixture = @import("precompiled_fixture.zig");

test "a built charsmap replaces the longest prefix and copies unmatched characters" {
    const a = std.testing.allocator;
    const entries = [_]fixture.Entry{
        .{ .key = "a", .text = "x" },
        .{ .key = "ab", .text = "y" },
        .{ .key = "E", .text = "e" },
        .{ .key = "Ａ", .text = "A" },
    };
    const blob = try fixture.buildMap(a, &entries);
    defer a.free(blob);
    const map = try precompiled.Map.parse(blob);
    try std.testing.expectEqual(@as(usize, 2), (try map.longest("abc", 0)).?.len);
    try std.testing.expectEqual(@as(u32, 3), (try map.longest("abc", 0)).?.value);
    const out = try map.apply(a, "abacＡ");
    defer a.free(out);
    try std.testing.expectEqualStrings("yxcA", out);
    const kept = try map.apply(a, "zz");
    defer a.free(kept);
    try std.testing.expectEqualStrings("zz", kept);
}

test "the SentencePiece normalizer removes, escapes and prefixes spaces" {
    const a = std.testing.allocator;
    const entries = [_]fixture.Entry{ .{ .key = "Ａ", .text = "A" }, .{ .key = "\u{3000}", .text = " " } };
    const blob = try fixture.buildMap(a, &entries);
    defer a.free(blob);
    const map = try precompiled.Map.parse(blob);
    const spec = precompiled.SentencePiece{ .map = map };
    const cases = [_][2][]const u8{
        .{ "  Ａ  b  ", "▁A▁b" },
        .{ "Ａ", "▁A" },
        .{ "a\u{3000}b", "▁a▁b" },
        .{ "hello▁", "▁hello▁" },
    };
    for (cases) |case| {
        const out = try spec.apply(a, case[0]);
        defer a.free(out);
        try std.testing.expectEqualStrings(case[1], out);
    }
    const kept = precompiled.SentencePiece{ .map = map, .remove_extra_whitespaces = false, .escape_whitespaces = false };
    const doubled = try kept.apply(a, " a  b ");
    defer a.free(doubled);
    try std.testing.expectEqualStrings("  a  b ", doubled);
    try std.testing.expectEqualStrings("", try spec.apply(a, "   "));
}

test "map parsing and traversal refuse truncated or out-of-bounds blobs" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidTokenizer, precompiled.Map.parse(&.{}));
    try std.testing.expectError(error.InvalidTokenizer, precompiled.Map.parse(&.{ 0, 0, 0, 0, 0, 0, 0, 0 }));
    const short = [_]u8{ 4, 0, 0, 0, 0, 0, 0, 0 };
    try std.testing.expectError(error.InvalidTokenizer, precompiled.Map.parse(&short));
    const unterminated = [_]u8{ 4, 0, 0, 0, 0, 0, 0, 0, 'a' };
    try std.testing.expectError(error.InvalidTokenizer, precompiled.Map.parse(&unterminated));
    const empty_units = [_]u8{ 4, 0, 0, 0, 0, 0, 0, 0, 0 };
    const map = try precompiled.Map.parse(&empty_units);
    try std.testing.expectError(error.InvalidTokenizer, map.longest("a", 0));
    try std.testing.expectError(error.InvalidTokenizer, map.apply(a, "a"));
    const entries = [_]fixture.Entry{.{ .key = "a", .text = "x" }};
    const good = try fixture.buildMap(a, &entries);
    defer a.free(good);
    try std.testing.expectError(error.InvalidTokenizer, precompiled.Map.parse(good[0 .. good.len - 1]));
}

test "a leaf unit never matches an input byte, whatever its low bits" {
    const a = std.testing.allocator;
    var units: [128]u32 = @splat(0);
    units[0] = 2 << 10; // root base 2
    units[99] = (35 << 10) | (1 << 8) | 0x61; // 'a' child at 2^0x61, base 64
    units[64] = 1 << 31; // 'a's leaf, the empty replacement at offset 0
    units[34] = (1 << 31) | 0x62; // a leaf whose low byte spells 'b', at 64^0x62
    var blob: [4 + 128 * 4 + 1]u8 = undefined;
    std.mem.writeInt(u32, blob[0..4], 128 * 4, .little);
    for (units, 0..) |unit, i| std.mem.writeInt(u32, blob[4 + i * 4 ..][0..4], unit, .little);
    blob[blob.len - 1] = 0;
    const map = try precompiled.Map.parse(&blob);
    const hit = (try map.longest("ab", 0)).?;
    try std.testing.expectEqual(@as(usize, 1), hit.len);
    try std.testing.expectEqual(@as(u32, 0), hit.value);
    const out = try map.apply(a, "ab");
    defer a.free(out);
    try std.testing.expectEqualStrings("b", out);
}

test "invalid UTF-8 is lossy in a map and refused by a charsmap-less spec" {
    const a = std.testing.allocator;
    const entries = [_]fixture.Entry{.{ .key = "a", .text = "x" }};
    const blob = try fixture.buildMap(a, &entries);
    defer a.free(blob);
    const map = try precompiled.Map.parse(blob);
    const nfkc = precompiled.SentencePiece{ .nfkc = true };
    const plain = precompiled.SentencePiece{};
    for ([_][]const u8{ "\x80", "\xE4", "\xE4\xBD" }) |raw| {
        const out = try map.apply(a, raw);
        defer a.free(out);
        try std.testing.expectEqualStrings("\u{fffd}", out);
        try std.testing.expectError(error.InvalidTokenizer, nfkc.apply(a, raw));
        try std.testing.expectError(error.InvalidTokenizer, plain.apply(a, raw));
    }
}

test "base64 charsmap text decodes, and bad text is refused" {
    const a = std.testing.allocator;
    const entries = [_]fixture.Entry{.{ .key = "a", .text = "x" }};
    const blob = try fixture.buildMap(a, &entries);
    defer a.free(blob);
    const encoder = std.base64.standard.Encoder;
    const text = try a.alloc(u8, encoder.calcSize(blob.len));
    defer a.free(text);
    _ = encoder.encode(text, blob);
    const decoded = try precompiled.Map.decodeBase64(a, text);
    defer a.free(decoded);
    try std.testing.expectEqualSlices(u8, blob, decoded);
    try std.testing.expectError(error.InvalidTokenizer, precompiled.Map.decodeBase64(a, "!!!!"));
}

test "table-accelerated Map.apply preserves bulk ASCII, multi-byte hits, NUL, and invalid UTF-8" {
    const a = std.testing.allocator;
    const entries = [_]fixture.Entry{
        .{ .key = "Ａ", .text = "A" },
        .{ .key = "\u{3000}", .text = " " },
        .{ .key = "ﬀ", .text = "ff" },
    };
    const blob = try fixture.buildMap(a, &entries);
    defer a.free(blob);
    const map = try precompiled.Map.parse(blob);
    const pad = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
    const input = pad ++ " Ａ \u{3000} ﬀ hello\x00world \x80 日本語";
    const out = try map.apply(a, input);
    defer a.free(out);
    try std.testing.expectEqualStrings(
        pad ++ " A   ff hello\x00world \u{fffd} 日本語",
        out,
    );
}

test "SentencePiece.apply preserves all flag combinations and trailing metaspace edge cases" {
    const a = std.testing.allocator;
    const entries = [_]fixture.Entry{ .{ .key = "Ａ", .text = "A" }, .{ .key = "\u{3000}", .text = " " } };
    const blob = try fixture.buildMap(a, &entries);
    defer a.free(blob);
    const map = try precompiled.Map.parse(blob);

    const trailing = precompiled.SentencePiece{ .map = map };
    const t_out = try trailing.apply(a, "  hello▁  world   ");
    defer a.free(t_out);
    try std.testing.expectEqualStrings("▁hello▁▁world", t_out);

    const no_dummy = precompiled.SentencePiece{ .map = map, .add_dummy_prefix = false };
    const nd_out = try no_dummy.apply(a, "  hello   world  ");
    defer a.free(nd_out);
    try std.testing.expectEqualStrings("hello▁world", nd_out);

    const all_spaces_kept = precompiled.SentencePiece{ .map = map, .remove_extra_whitespaces = false };
    const sp_out = try all_spaces_kept.apply(a, "  ");
    defer a.free(sp_out);
    try std.testing.expectEqualStrings("▁▁▁", sp_out);

    const plain_raw = precompiled.SentencePiece{
        .add_dummy_prefix = false,
        .remove_extra_whitespaces = false,
        .escape_whitespaces = false,
    };
    const pr_out = try plain_raw.apply(a, "  a  b  ");
    defer a.free(pr_out);
    try std.testing.expectEqualStrings("  a  b  ", pr_out);
}

test "Map.apply and SentencePiece.apply leak nothing on allocation failure" {
    const a = std.testing.allocator;
    const entries = [_]fixture.Entry{ .{ .key = "Ａ", .text = "A" }, .{ .key = "\u{3000}", .text = " " } };
    const blob = try fixture.buildMap(a, &entries);
    defer a.free(blob);
    const map = try precompiled.Map.parse(blob);
    const spec = precompiled.SentencePiece{ .map = map };
    const sample = "   hello world a b c d e f g h a b c d e f g h a b c d e f g h a b c d e f g h a b c d e f g h a b c d e f g h a b c d e f g h a b c d e f g h a b c d e f g h a b c d e f g h a b c d e f g h a b c d e f g h Ａ \u{3000} test   ";

    var i: usize = 0;
    while (true) : (i += 1) {
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = i });
        const fa = failing.allocator();
        if (spec.apply(fa, sample)) |out| fa.free(out) else |err| if (!failing.has_induced_failure) return err;
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        if (!failing.has_induced_failure) break;
    }
    try std.testing.expect(i >= 2);
}
