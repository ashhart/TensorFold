//! Canonical input refusals and Unicode scalar interoperability with the Worker.
const std = @import("std");
const crypto = @import("hive_crypto.zig");
const t = std.testing;
const a = t.allocator;

test "hive: negative zero is refused in every signed number representation" {
    try t.expectError(error.InvalidNumber, crypto.number(.{ .float = -0.0 }));
    for ([_][]const u8{ "-0", "-0.0", "-0e0", "-1e-999" }) |text| {
        try t.expectError(error.InvalidNumber, crypto.number(.{ .number_string = text }));
        const raw = try std.fmt.allocPrint(a, "{{\"extra\":[{{\"n\":{s}}}],\"gain_pct\":{s}}}", .{ text, text });
        defer a.free(raw);
        var doc = try crypto.parse(a, raw, 1024);
        defer doc.deinit();
        try t.expectError(error.InvalidNumber, crypto.signingMessage(a, doc.value));
        try t.expectError(error.InvalidNumber, crypto.voteMessage(a, doc.value));
    }
    try t.expectEqual(@as(u64, 0), @as(u64, @bitCast(try crypto.number(.{ .float = 0.0 }))));
    try t.expectEqual(@as(f64, 0), try crypto.number(.{ .integer = 0 }));
    try t.expectEqual(@as(f64, 0), try crypto.number(.{ .number_string = "0.0" }));
}

test "hive: lone surrogates are refused without replacing scalar strings" {
    for ([_][]const u8{
        "{\"x\":\"\\ud800\"}",      "{\"x\":\"\\udfff\"}",
        "{\"x\":\"\\ud800x\"}",     "{\"x\":\"\\ud800\\ud800\"}",
        "{\"x\":\"\xed\xa0\x80\"}", "{\"x\":\"\xed\xbf\xbf\"}",
    }) |raw| try t.expectError(error.SyntaxError, crypto.parse(a, raw, 1024));
    var doc = try crypto.parse(a, "{\"x\":\"\\ud83d\\ude00\"}", 1024);
    defer doc.deinit();
    const message = try crypto.signingMessage(a, doc.value);
    defer a.free(message);
    try t.expectEqualStrings("myelin.pckg.v2\n{s78:sf09f9880}", message);
    for ([_][]const u8{ "\xed\xa0\x80", "\xed\xbf\xbf" }) |invalid| {
        try doc.value.object.put(doc.arena.allocator(), "x", .{ .string = invalid });
        try t.expectError(error.InvalidUtf8, crypto.signingMessage(a, doc.value));
        try doc.value.object.put(doc.arena.allocator(), "chip_norm", .{ .string = invalid });
        try t.expectError(error.InvalidUtf8, crypto.voteMessage(a, doc.value));
    }
}
