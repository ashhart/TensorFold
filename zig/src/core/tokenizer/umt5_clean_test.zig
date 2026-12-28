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
