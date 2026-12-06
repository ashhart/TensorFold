//! Specification digests at 4376bd61 cover each codebook and width without using reference loader source.
const std = @import("std");
const codec = @import("exlr8_codec.zig");
const vectors = @import("exlr8_v4_vectors.zig");
const Sha = std.crypto.hash.sha2.Sha256;

fn hex(h: *Sha) [64]u8 {
    var out: [32]u8 = undefined;
    h.final(&out);
    return std.fmt.bytesToHex(out, .lower);
}
test "EXLR8 v4: every specified codebook table matches its full digest" {
    if (comptime @hasDecl(codec, "Trellis")) try tables() else return error.MissingExlr8V4Codebooks;
}
fn tables() !void {
    const Book = codec.Trellis.Book;
    inline for (vectors.tables) |case| {
        const book = try Book.parse(case[0]);
        var raw = Sha.init(.{});
        var rounded = Sha.init(.{});
        for (0..book.states()) |state| for (0..if (book.pair()) @as(usize, 2) else 1) |odd| {
            var b: [2]u8 = undefined;
            std.mem.writeInt(u16, &b, @bitCast(book.raw(@intCast(state), odd != 0)), .little);
            raw.update(&b);
            rounded.update(&.{codec.e4m3FromF32(book.value(@intCast(state), odd != 0))});
        };
        try std.testing.expectEqualStrings(case[1], &hex(&raw));
        try std.testing.expectEqualStrings(case[2], &hex(&rounded));
    }
    inline for (.{
        .{ Book.mul1_f16, "85abd370a7531193db8b9df21a70a0a4dd870464ea74d7f33fff5db3213b929b" },
        .{ Book.pmul1x_f16, "1371509153e88d27e56616f2aadff81a2c3e3c5043f8fd1829606198cc9cd9a8" },
    }) |case| {
        var hash = Sha.init(.{});
        for (0..case[0].states()) |state| for (0..if (case[0].pair()) @as(usize, 2) else 1) |odd| {
            var b: [2]u8 = undefined;
            std.mem.writeInt(i16, &b, case[0].integer(@intCast(state), odd != 0), .little);
            hash.update(&b);
        };
        try std.testing.expectEqualStrings(case[1], &hex(&hash));
    }
}
test "EXLR8 v4: every published tile digest covers ring states, rounding and placement" {
    if (comptime @hasDecl(codec, "Trellis")) try tiles() else return error.MissingExlr8V4Widths;
}
fn tiles() !void {
    const T = codec.Trellis;
    inline for (vectors.tiles) |case| {
        const t = try T.init(case[1], try T.Book.parse(case[0]));
        var bytes: [192]u8 = undefined;
        for (&bytes, 0..) |*b, i| b.* = @truncate(37 * i + 11);
        var values: [256]f32 = undefined;
        try t.decode(bytes[0..t.tileBytes()], &values, 16);
        var hash = Sha.init(.{});
        for (values) |v| {
            var b: [4]u8 = undefined;
            std.mem.writeInt(u32, &b, @bitCast(v), .little);
            hash.update(&b);
        }
        try std.testing.expectEqualStrings(case[2], hex(&hash)[0..16]);
    }
    for ([_]u8{ 0, 1, 3, 11, 12, 13 }) |h| {
        try std.testing.expectError(error.UnsupportedExlr8Width, T.init(h, .mcg));
    }
    try std.testing.expectError(error.UnsupportedExlr8Width, T.init(12, .pmcgx));
    try std.testing.expectError(error.UnsupportedExlr8Codebook, T.Book.parse("unknown"));
}
test "EXLR8 v4: planted wrong rounding and swapped codebook controls are detected" {
    if (comptime @hasDecl(codec, "Trellis")) try controls() else return error.MissingExlr8V4Controls;
}
fn controls() !void {
    const B = codec.Trellis.Book;
    var wrong_rounding: usize = 0;
    var wrong_book: usize = 0;
    for (0..65536) |s| {
        const state: u32 = @intCast(s);
        if (B.mcg.value(state, false) != @as(f32, B.mcg.raw(state, false))) wrong_rounding += 1;
        if (B.mcg.value(state, false) != B.mul1.value(state, false)) wrong_book += 1;
    }
    try std.testing.expect(wrong_rounding > 50000 and wrong_book > 50000);
    try std.testing.expectEqual(@as(i16, -510), B.mul1_f16.integer(0, false));
    try std.testing.expectEqual(@as(i16, 242), B.pmul1x_f16.integer(1, false));
    try std.testing.expectEqual(@as(i16, -104), B.pmul1x_f16.integer(1, true));
}
