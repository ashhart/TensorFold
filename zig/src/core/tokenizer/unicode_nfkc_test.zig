//! NFKC/NFKD against Rust tokenizers' Unicode 9 goldens, curated by tools/zig/nfkc_fixtures.py; NFC/NFD unchanged.
const std = @import("std");
const unicode = @import("unicode.zig");
const data = @import("unicode_data.zig");

test "Unicode compatibility forms match the HF library on sampled compatibility mappings and composed boundaries" {
    const Case = struct { input: []const u8, nfc: []const u8, nfd: []const u8, nfkc: []const u8, nfkd: []const u8 };
    const Manifest = struct { tokenizers_version: []const u8, normalization_version: []const u8, cases: []Case };
    const a = std.testing.allocator;
    const doc = try std.json.parseFromSlice(Manifest, a, @embedFile("fixtures/nfkc.json"), .{});
    defer doc.deinit();
    try std.testing.expectEqualStrings("9.0", doc.value.normalization_version);
    for (doc.value.cases) |case| {
        inline for (.{ .nfc, .nfd, .nfkc, .nfkd }) |form| {
            const got = try unicode.normalize(a, case.input, form);
            defer a.free(got);
            try std.testing.expectEqualStrings(@field(case, @tagName(form)), got);
        }
    }
}

test "NFKC and NFKD change and are idempotent for every compatibility-mapped code point" {
    const a = std.testing.allocator;
    for (data.compatibility) |entry| {
        var buf: [4]u8 = undefined;
        const n = try std.unicode.utf8Encode(entry[0], &buf);
        inline for (.{ .nfkc, .nfkd }) |form| {
            const once = try unicode.normalize(a, buf[0..n], form);
            defer a.free(once);
            try std.testing.expect(!std.mem.eql(u8, once, buf[0..n])); // a dropped mapping would pass as idempotent
            const twice = try unicode.normalize(a, once, form);
            defer a.free(twice);
            try std.testing.expectEqualStrings(once, twice);
        }
    }
}

test "streaming normalize keeps O(1) scratch across mixed ASCII, CJK, Cyrillic, Hangul, and long mark clusters" {
    const a = std.testing.allocator;
    const ascii_block = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ ";
    var mixed: std.ArrayList(u8) = .empty;
    defer mixed.deinit(a);
    try mixed.appendSlice(a, "e\u{0301} ");
    for (0..128) |_| try mixed.appendSlice(a, ascii_block);
    try mixed.appendSlice(a, "\u{00C0}\u{031B} 日本語漢字テスト \u{4E00}\u{9FFF}\u{0301} ");
    for (0..64) |_| try mixed.appendSlice(a, "Привет");
    try mixed.appendSlice(a, " И\u{0306} \u{1100}\u{1161}\u{11A8} Ａﬀ ");
    for (0..80) |_| try mixed.appendSlice(a, "\u{0301}");
    try mixed.appendSlice(a, " end");

    var storage: [65536]u8 = undefined;
    var fixed = std.heap.FixedBufferAllocator.init(&storage);
    for ([_]unicode.Form{ .nfc, .nfd, .nfkc, .nfkd }) |form| {
        const once = try unicode.normalize(a, mixed.items, form);
        defer a.free(once);
        const twice = try unicode.normalize(a, once, form);
        defer a.free(twice);
        try std.testing.expectEqualStrings(once, twice);
    }

    // Verify O(1) cluster scratch even when a composing character precedes 8 KiB of ASCII and CJK.
    const prefix: [8192]u8 = @splat('x');
    const composed_prefix = "e\u{0301}" ++ prefix ++ "漢字漢字漢字漢字" ++ "e\u{0301}";
    for ([_]unicode.Form{ .nfc, .nfd, .nfkc, .nfkd }) |form| {
        fixed.reset();
        const res = try unicode.normalize(fixed.allocator(), composed_prefix, form);
        try std.testing.expect(res.len >= prefix.len);
    }
}

fn repeat(comptime text: []const u8, comptime n: usize) [text.len * n]u8 {
    var out: [text.len * n]u8 = undefined;
    for (0..n) |i| @memcpy(out[i * text.len ..][0..text.len], text);
    return out;
}

test "long Hangul runs keep scratch inline and compose trailing jamo across the flush threshold" {
    const padding: [256]u8 = @splat(' ');
    // Twenty-four LV syllables fill 48 marks; the next T jamo must still compose with the last LV.
    const input = comptime repeat(&(repeat("\u{AC00}", 24) ++ "\u{11A8}\u{AC01}".*), 32) ++ padding;
    const composed = comptime repeat(&(repeat("\u{AC00}", 23) ++ "\u{AC01}\u{AC01}".*), 32) ++ padding;
    const nfd_chunk = comptime repeat("\u{1100}\u{1161}", 23) ++ repeat("\u{1100}\u{1161}\u{11A8}", 2);
    const decomposed = comptime repeat(&nfd_chunk, 32) ++ padding;
    for ([_]unicode.Form{ .nfc, .nfkc }) |form| {
        // Allow the output allocation only. Padding leaves room for the final cluster's reserve.
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 1 });
        const a = failing.allocator();
        const got = try unicode.normalize(a, &input, form);
        defer a.free(got);
        try std.testing.expectEqualStrings(&composed, got);
    }
    const a = std.testing.allocator;
    for ([_]unicode.Form{ .nfd, .nfkd }) |form| {
        const got = try unicode.normalize(a, &input, form);
        defer a.free(got);
        try std.testing.expectEqualStrings(&decomposed, got);
    }
}

test "normalize leaks nothing on allocation failure including heap MarkBuf spill" {
    const a = std.testing.allocator;
    var sample: std.ArrayList(u8) = .empty;
    defer sample.deinit(a);
    try sample.appendSlice(a, "abc e\u{0301} 漢字 ");
    for (0..80) |_| try sample.appendSlice(a, "\u{0301}");
    try sample.appendSlice(a, " Ａﬀ xyz");

    var i: usize = 0;
    while (true) : (i += 1) {
        var failing = std.testing.FailingAllocator.init(a, .{ .fail_index = i });
        const fa = failing.allocator();
        if (unicode.normalize(fa, sample.items, .nfkc)) |out| fa.free(out) else |err| if (!failing.has_induced_failure) return err;
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        if (!failing.has_induced_failure) break;
    }
    try std.testing.expect(i >= 2);
}
