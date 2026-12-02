//! Phrase search with ASCII casing and the seven Spanish accented-capital pairs, preserving UTF-8 byte offsets.
const std = @import("std");

pub fn findIgnoreCasePos(text: []const u8, from: usize, needle: []const u8) ?usize {
    const ascii = for (needle) |c| {
        if (!std.ascii.isAscii(c)) break false;
    } else true;
    if (ascii) return std.ascii.findIgnoreCasePos(text, from, needle);
    if (needle.len > text.len) return null;
    var at = from;
    while (at <= text.len - needle.len) : (at += 1) {
        const candidate = text[at..][0..needle.len];
        for (needle, 0..) |_, i| {
            if (fold(candidate, i) != fold(needle, i)) break;
        } else return at;
    }
    return null;
}

fn fold(text: []const u8, i: usize) u8 {
    const c = text[i];
    if (i > 0 and text[i - 1] == 0xc3) return switch (c) {
        0x81, 0x89, 0x8d, 0x93, 0x9a, 0x9c, 0x91 => c + 0x20,
        else => std.ascii.toLower(c),
    };
    return std.ascii.toLower(c);
}

test "all seven Spanish pairs match in either direction and preserve the byte offset" {
    for ([_][2][]const u8{ .{ "Á", "á" }, .{ "É", "é" }, .{ "Í", "í" }, .{ "Ó", "ó" }, .{ "Ú", "ú" }, .{ "Ü", "ü" }, .{ "Ñ", "ñ" } }) |pair| {
        try std.testing.expectEqual(@as(?usize, 0), findIgnoreCasePos(pair[0], 0, pair[1]));
        try std.testing.expectEqual(@as(?usize, 0), findIgnoreCasePos(pair[1], 0, pair[0]));
    }
    try std.testing.expectEqual(@as(?usize, 2), findIgnoreCasePos("¿ÚLTIMA versión?", 0, "última VERSIÓN"));
    try std.testing.expectEqual(@as(?usize, null), findIgnoreCasePos("¿ÚLTIMA versión?", 3, "última VERSIÓN"));
}

test "ASCII behavior, other accents and malformed UTF-8 remain distinct" {
    try std.testing.expectEqual(@as(?usize, 4), findIgnoreCasePos("see RELEASE Notes", 0, "release notes"));
    try std.testing.expectEqual(@as(?usize, null), findIgnoreCasePos("À", 0, "à"));
    try std.testing.expectEqual(@as(?usize, null), findIgnoreCasePos("é", 0, "e"));
    try std.testing.expectEqual(@as(?usize, null), findIgnoreCasePos("\xc3", 0, "á"));
    try std.testing.expectEqual(@as(?usize, null), findIgnoreCasePos("\x81", 0, "á"));
    try std.testing.expectEqual(@as(?usize, null), findIgnoreCasePos("Á", 1, "\xa1"));
}
