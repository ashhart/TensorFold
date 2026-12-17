const std = @import("std");
const t = std.testing;
const banner = @import("banner.zig");

const summary: banner.Summary = .{ .hardware = "Example GPU", .decode_gain_bps = 234, .prefill_gain_bps = 560 };

test "startup banner and JSON have deterministic decimal percentages and exact spelling" {
    var buf: [512]u8 = undefined;
    try t.expectEqualStrings("Auto-tuned for Example GPU (+2.3% decode, +5.6% prefill, SHA-256 exact)", try summary.banner(&buf));
    try t.expectEqualStrings(
        "{\"hardware\":\"Example GPU\",\"decode_gain_percent\":2.3,\"prefill_gain_percent\":5.6,\"exactness\":\"SHA-256 exact\"}",
        try summary.json(&buf),
    );
    var s = summary;
    s.decode_gain_bps = 0;
    s.prefill_gain_bps = 10_000;
    try t.expectEqualStrings("Auto-tuned for Example GPU (+0.0% decode, +100.0% prefill, SHA-256 exact)", try s.banner(&buf));
}

test "JSON round trips every ASCII control quote slash and backslash without literal control bytes" {
    var name: [128]u8 = undefined;
    for (&name, 0..) |*c, i| c.* = @intCast(i);
    var s = summary;
    s.hardware = &name;
    var buf: [2048]u8 = undefined;
    const text = try s.json(&buf);
    for (text) |c| try t.expect(c >= 0x20);
    const doc = try std.json.parseFromSlice(std.json.Value, t.allocator, text, .{});
    defer doc.deinit();
    try t.expectEqualStrings(&name, doc.value.object.get("hardware").?.string);
    const human = try s.banner(&buf);
    try t.expect(std.mem.indexOfScalar(u8, human, '\n') == null);
    try t.expect(std.mem.indexOfScalar(u8, human, '\r') == null);
    try t.expect(std.mem.indexOfScalar(u8, human, 0) == null);
    s.hardware = "\"\\\x08\x0c\n\r\t\x01";
    try t.expect(std.mem.indexOf(u8, try s.json(&buf), "\\\"\\\\\\b\\f\\n\\r\\t\\u0001") != null);
}

test "valid UTF8 boundary scalars and non ASCII hardware names remain exact" {
    const names = [_][]const u8{ "", "GPU é 日本 🚀", "\x7f\xc2\x80\xdf\xbf\xe0\xa0\x80\xef\xbf\xbf\xf0\x90\x80\x80\xf4\x8f\xbf\xbf" };
    var buf: [1024]u8 = undefined;
    for (names) |name| {
        var s = summary;
        s.hardware = name;
        const text = try s.json(&buf);
        try t.expect(std.unicode.utf8ValidateSlice(text));
        const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, text, .{});
        defer parsed.deinit();
        try t.expectEqualStrings(name, parsed.value.object.get("hardware").?.string);
        try t.expect(std.unicode.utf8ValidateSlice(try s.banner(&buf)));
    }
}

test "malformed UTF8 overlong surrogate truncated and out of range sequences are refused before writes" {
    const invalid = [_][]const u8{
        "\x80",             "\xc0\xaf",         "\xc2", "\xe0\x80\x80", "\xed\xa0\x80", "\xf0\x80\x80\x80",
        "\xf4\x90\x80\x80", "\xf5\x80\x80\x80", "\xff", "\xe2\x82",     "\xe2\x28\xa1",
    };
    for (invalid) |name| {
        var s = summary;
        s.hardware = name;
        var buf: [256]u8 = @splat(0xa5);
        try t.expectError(error.InvalidUtf8, s.json(&buf));
        try t.expectError(error.InvalidUtf8, s.banner(&buf));
        for (buf) |c| try t.expectEqual(@as(u8, 0xa5), c);
    }
}

test "every undersized output buffer fails safely and exact sized buffers succeed without truncation" {
    var s = summary;
    s.hardware = "GPU \"🚀\"\n";
    for ([_]bool{ false, true }) |json| {
        var full: [1024]u8 = undefined;
        const wanted = if (json) try s.json(&full) else try s.banner(&full);
        for (0..wanted.len + 1) |len| {
            var guarded: [1024]u8 = @splat(0xa5);
            const dest = guarded[1..][0..len];
            if (len < wanted.len) {
                if (json) try t.expectError(error.NoSpaceLeft, s.json(dest)) else try t.expectError(error.NoSpaceLeft, s.banner(dest));
            } else {
                try t.expectEqualStrings(wanted, if (json) try s.json(dest) else try s.banner(dest));
            }
            try t.expectEqual(@as(u8, 0xa5), guarded[0]);
            for (guarded[len + 1 ..]) |c| try t.expectEqual(@as(u8, 0xa5), c);
        }
    }
}

test "invalid gains cannot overflow numeric rendering or emit non JSON numbers" {
    for ([_]u32{ 10_001, std.math.maxInt(u32) }) |gain| {
        var s = summary;
        s.decode_gain_bps = gain;
        var buf: [512]u8 = undefined;
        try t.expectError(error.BadGain, s.json(&buf));
        try t.expectError(error.BadGain, s.banner(&buf));
        s = summary;
        s.prefill_gain_bps = gain;
        try t.expectError(error.BadGain, s.json(&buf));
    }
}
