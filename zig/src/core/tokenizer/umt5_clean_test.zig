//! UMT5 prompt cleaning: HTML references (twice), trimming, and whitespace runs collapsed to one space.
const std = @import("std");
const clean = @import("umt5_clean.zig");

fn basic(a: std.mem.Allocator, text: []const u8) ![]u8 {
    return clean.basicClean(a, text);
}

fn spaced(a: std.mem.Allocator, text: []const u8) ![]u8 {
    return clean.whitespaceClean(a, text);
}

test "basic_clean decodes named, decimal and hex references" {
    const a = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "Tom &amp; Jerry &lt;3 &gt; 2", "Tom & Jerry <3 > 2" },
        .{ "&quot;quoted&quot; &#39;single&#39;", "\"quoted\" 'single'" },
        .{ "&#65;&#x42;&#X43;", "ABC" },
        .{ "&#65", "A" },
        .{ "caf&eacute; na&iuml;ve", "café naïve" },
        .{ "&hellip; &mdash; &nbsp;x", "… — \u{a0}x" },
        .{ "&#128;&#153;", "€™" },
        .{ "&#0;&#xD800;&#1114112;", "\u{fffd}\u{fffd}\u{fffd}" },
        .{ "&bogus; & alone", "&bogus; & alone" },
        .{ "&#x1F600;", "😀" },
    };
    for (cases) |case| {
        const out = try basic(a, case[0]);
        defer a.free(out);
        try std.testing.expectEqualStrings(case[1], out);
    }
}

test "basic_clean drops numeric references to controls and noncharacters like html.unescape" {
    const a = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "red&#11;blue&#x7f;!", "redblue!" },
        .{ "a&#1;&#8;&#14;&#31;b", "ab" },
        .{ "a&#xFDD0;&#xFDEF;&#xFFFE;&#x1FFFF;&#x10FFFF;b", "ab" },
        .{ "a&amp;#x1fffe;b", "ab" },
        .{ "a&#9;&#10;&#12;&#13;&#32;&#128;&#129;b", "a\t\n\x0c\r \u{20ac}\u{81}b" },
        .{ "a&#xFDCF;&#xFDF0;&#x10FFFD;b", "a\u{fdcf}\u{fdf0}\u{10fffd}b" },
    };
    for (cases) |case| {
        const out = try basic(a, case[0]);
        defer a.free(out);
        try std.testing.expectEqualStrings(case[1], out);
    }
}

test "basic_clean unescapes twice and trims" {
    const a = std.testing.allocator;
    const out = try basic(a, "  &amp;lt;tag&amp;gt;  ");
    defer a.free(out);
    try std.testing.expectEqualStrings("<tag>", out);
    const empty = try basic(a, "   \t\n ");
    defer a.free(empty);
    try std.testing.expectEqualStrings("", empty);
    const cjk = try basic(a, "  你好，世界 😀  ");
    defer a.free(cjk);
    try std.testing.expectEqualStrings("你好，世界 😀", cjk);
}

test "huge numeric references saturate to U+FFFD and invalid UTF-8 is preserved, never read past" {
    const a = std.testing.allocator;
    const refs = [_][2][]const u8{
        .{ "&#99999999999;", "\u{fffd}" },
        .{ "&#x100000000;", "\u{fffd}" },
        .{ "&#xFFFFFFFFFFFFFFFF;", "\u{fffd}" },
    };
    for (refs) |case| {
        const out = try basic(a, case[0]);
        defer a.free(out);
        try std.testing.expectEqualStrings(case[1], out);
    }
    for ([_][]const u8{ "\x80", "\xE4", "\xE4\xBD" }) |raw| {
        const kept = try basic(a, raw);
        defer a.free(kept);
        try std.testing.expectEqualStrings(raw, kept);
        const collapsed = try spaced(a, raw);
        defer a.free(collapsed);
        try std.testing.expectEqualStrings(raw, collapsed);
    }
}

test "whitespace_clean collapses runs and trims without touching other characters" {
    const a = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "  a\t\n b   c  ", "a b c" },
        .{ "a\u{a0}b\u{3000}c", "a b c" },
        .{ "a\n\r\nb", "a b" },
        .{ "", "" },
        .{ " \t\n\u{a0}\u{3000} ", "" },
        .{ "你好 😀 世界", "你好 😀 世界" },
        .{ "one", "one" },
    };
    for (cases) |case| {
        const out = try spaced(a, case[0]);
        defer a.free(out);
        try std.testing.expectEqualStrings(case[1], out);
    }
}

test "basic_clean plain fast path makes one allocation and whitespace_clean SIMD matches ASCII boundaries" {
    var one = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 1 });
    const plain = try basic(one.allocator(), "   plain ascii prompt without ampersands   ");
    defer one.allocator().free(plain);
    try std.testing.expectEqualStrings("plain ascii prompt without ampersands", plain);
    try std.testing.expectEqual(@as(usize, 1), one.alloc_index);

    // Non-space control bytes (0x01, 0x07, 0x7f) stay intact while 0x1c..0x1f collapse to ASCII space.
    const a = std.testing.allocator;
    const ctrl = try spaced(a, "  0123456789abcdef012345\x1c\x1d\x1e\x1f0123456789abcdef\x07end  ");
    defer a.free(ctrl);
    try std.testing.expectEqualStrings("0123456789abcdef012345 0123456789abcdef\x07end", ctrl);

    // SIMD word-run boundary offsets 0..35 with trailing whitespace and UTF-8.
    var buf: [64]u8 = undefined;
    for (0..36) |n| {
        @memset(buf[0..n], 'x');
        buf[n] = '\t';
        buf[n + 1] = ' ';
        buf[n + 2] = 'y';
        const got = try spaced(a, buf[0 .. n + 3]);
        defer a.free(got);
        if (n == 0) {
            try std.testing.expectEqualStrings("y", got);
        } else {
            try std.testing.expectEqual(n + 2, got.len);
            try std.testing.expectEqual(@as(u8, ' '), got[n]);
            try std.testing.expectEqual(@as(u8, 'y'), got[n + 1]);
        }
    }
}
