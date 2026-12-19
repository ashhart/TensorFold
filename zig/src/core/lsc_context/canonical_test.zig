//! Deterministic host tests for canonical JSON tool replay, assistant byte seals, and frozen session clocks.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const lsc = @import("root.zig");

test "LSC canonical JSON: reordered tool schemas and arguments yield byte-identical output and digest" {
    const schema_a =
        \\{
        \\  "type": "function",
        \\  "function": {
        \\    "parameters": {
        \\      "required": ["path", "line"],
        \\      "type": "object",
        \\      "properties": {
        \\        "line": { "type": "integer", "minimum": 1 },
        \\        "path": { "description": "File path", "type": "string" }
        \\      }
        \\    },
        \\    "name": "read_file"
        \\  }
        \\}
    ;
    const schema_b =
        \\{"function":{"name":"read_file","parameters":{"properties":{"path":{"type":"string","description":"File path"},"line":{"minimum":1,"type":"integer"}},"required":["path","line"],"type":"object"}},"type":"function"}
    ;

    var res_a = try lsc.canonicalizeToolJson(a, schema_a, .{});
    defer res_a.deinit(a);
    var res_b = try lsc.canonicalizeToolJson(a, schema_b, .{});
    defer res_b.deinit(a);

    try t.expectEqualStrings(res_a.bytes, res_b.bytes);
    try t.expectEqualSlices(u8, &res_a.digest, &res_b.digest);
    const want =
        \\{"function":{"name":"read_file","parameters":{"properties":{"line":{"minimum":1,"type":"integer"},"path":{"description":"File path","type":"string"}},"required":["path","line"],"type":"object"}},"type":"function"}
    ;
    try t.expectEqualStrings(want, res_a.bytes);
}

test "LSC canonical JSON: escapes, UTF-16 surrogates, numbers, arrays, and duplicate-key modes" {
    var eq1 = try lsc.canonicalizeJson(a, " { \"b\" : \"\\u0061\\/\\uD83D\\uDE00\" , \"a\" : [ -0 , 9007199254740993 , 1e-5 , true , false , null ] } ", .{});
    defer eq1.deinit(a);
    var eq2 = try lsc.canonicalizeJson(a, "{\"a\":[-0,9007199254740993,1e-5,true,false,null],\"b\":\"a/\xF0\x9F\x98\x80\"}", .{});
    defer eq2.deinit(a);

    try t.expectEqualStrings(eq1.bytes, eq2.bytes);
    try t.expectEqualSlices(u8, &eq1.digest, &eq2.digest);

    var ctrl = try lsc.canonicalizeJson(a, "\"\\u0000\\b\\f\\n\\r\\t\\u001F\\\"\\\\\"", .{});
    defer ctrl.deinit(a);
    try t.expectEqualStrings("\"\\u0000\\b\\f\\n\\r\\t\\u001f\\\"\\\\\"", ctrl.bytes);

    try t.expectError(error.DuplicateObjectKey, lsc.canonicalizeJson(a, "{\"k\":1,\"k\":2}", .{}));
    var last_wins = try lsc.canonicalizeJson(a, "{\"b\":0,\"k\":1,\"a\":3,\"k\":2}", .{ .reject_duplicate_keys = false });
    defer last_wins.deinit(a);
    try t.expectEqualStrings("{\"a\":3,\"b\":0,\"k\":2}", last_wins.bytes);
}

test "LSC canonical JSON: fails closed on malformed JSON, bad surrogates, non-object tools, and depth limit" {
    try t.expectError(error.ExpectedJsonObject, lsc.canonicalizeToolJson(a, "[1,2,3]", .{}));
    try t.expectError(error.TrailingData, lsc.canonicalizeJson(a, "{} trailing", .{}));
    try t.expectError(error.InvalidJson, lsc.canonicalizeJson(a, "{\"a\":01}", .{}));
    try t.expectError(error.InvalidJson, lsc.canonicalizeJson(a, "{\"a\":1,}", .{}));
    try t.expectError(error.UnescapedControlChar, lsc.canonicalizeJson(a, "\"line1\nline2\"", .{}));
    try t.expectError(error.InvalidSurrogate, lsc.canonicalizeJson(a, "\"\\uD800\"", .{}));
    try t.expectError(error.InvalidSurrogate, lsc.canonicalizeJson(a, "\"\\uDC00\"", .{}));
    try t.expectError(error.InvalidSurrogate, lsc.canonicalizeJson(a, "\"\\uD800\\u0041\"", .{}));
    try t.expectError(error.InvalidUtf8, lsc.canonicalizeJson(a, "\"\xff\"", .{}));
    try t.expectError(error.InvalidEscape, lsc.canonicalizeJson(a, "\"\\q\"", .{}));

    var depth_ok = try lsc.canonicalizeJson(a, "[[[]]]", .{ .max_depth = 3 });
    defer depth_ok.deinit(a);
    try t.expectEqualStrings("[[[]]]", depth_ok.bytes);
    try t.expectError(error.MaxDepthExceeded, lsc.canonicalizeJson(a, "[[[[]]]]", .{ .max_depth = 3 }));
}

test "LSC canonical JSON: truncated and bad-delimiter objects fail closed without double-free" {
    const malformed = [_][]const u8{
        "{\"a\":1",
        "{\"a\":1 \"b\":2}",
        "{\"a\":1]",
        "{\"outer\":{\"a\":1",
        "{\"a\":1,\"b\":2",
        "{\"a\":\"x\",\"b\":[1,2]",
    };
    for (malformed) |raw| {
        try t.expectError(error.InvalidJson, lsc.canonicalizeJson(a, raw, .{}));
        try t.expectError(error.InvalidJson, lsc.canonicalizeToolJson(a, raw, .{}));
    }
}

test "LSC assistant preservation: seals verify exact raw bytes and reject silent whitespace drift" {
    const raw1 = "Let me check `build.zig`.\n\n```zig\nconst x = 1;\n```\n";
    const raw2 = "Done.  ";
    const seals = [_]lsc.ReplySeal{
        lsc.sealAssistantReply(raw1),
        lsc.sealAssistantReply(raw2),
    };

    try lsc.verifyAssistantReply(seals[0], raw1);
    try t.expectError(error.AssistantReplyMutated, lsc.verifyAssistantReply(seals[0], raw1[0 .. raw1.len - 1]));
    try t.expectError(error.AssistantReplyMutated, lsc.verifyAssistantReply(seals[1], "Done."));

    const good_transcript = [_]lsc.Message{
        .{ .role = .system, .tokens = 10, .bytes = "sys" },
        .{ .role = .user, .tokens = 10, .bytes = "u1" },
        .{ .role = .assistant, .tokens = 20, .bytes = raw1 },
        .{ .role = .user, .tokens = 10, .bytes = "u2" },
        .{ .role = .assistant, .tokens = 5, .bytes = raw2 },
    };
    try lsc.verifyTranscriptReplies(&seals, &good_transcript);
    try t.expectError(error.SealCountMismatch, lsc.verifyTranscriptReplies(seals[0..1], &good_transcript));

    var mutated = good_transcript;
    mutated[4].bytes = "Done. ";
    try t.expectError(error.AssistantReplyMutated, lsc.verifyTranscriptReplies(&seals, &mutated));
}

test "LSC frozen session timestamp: calendar edge cases, strftime directives, and multi-turn stability" {
    const cases = [_]struct { epoch: i64, iso: []const u8, wday: u8, yday: u16 }{
        .{ .epoch = 0, .iso = "1970-01-01T00:00:00Z", .wday = 4, .yday = 1 },
        .{ .epoch = -1, .iso = "1969-12-31T23:59:59Z", .wday = 3, .yday = 365 },
        .{ .epoch = 951782400, .iso = "2000-02-29T00:00:00Z", .wday = 2, .yday = 60 },
        .{ .epoch = 1709251199, .iso = "2024-02-29T23:59:59Z", .wday = 4, .yday = 60 },
        .{ .epoch = 1709251200, .iso = "2024-03-01T00:00:00Z", .wday = 5, .yday = 61 },
        .{ .epoch = 1797649200, .iso = "2026-12-19T03:00:00Z", .wday = 6, .yday = 353 },
        .{ .epoch = 4107542400, .iso = "2100-03-01T00:00:00Z", .wday = 1, .yday = 60 },
    };

    for (cases) |c| {
        const ts = try lsc.FrozenTimestamp.fromUnixSeconds(c.epoch);
        var buf: [20]u8 = undefined;
        try t.expectEqualStrings(c.iso, ts.iso8601Buf(&buf));
        try t.expectEqual(c.wday, ts.weekday);
        try t.expectEqual(c.yday, ts.yearday);
    }

    var clock = try lsc.SessionClock.bindUnixSeconds(1797649200);
    const fmt = "%A, %B %e, %Y (%a %b %d %y) %F %T %I:%M:%S %p j=%j w=%w u=%u s=%s %z %Z %%";
    const want = "Saturday, December 19, 2026 (Sat Dec 19 26) 2026-12-19 03:00:00 03:00:00 AM j=353 w=6 u=6 s=1797649200 +0000 UTC %";
    const render1 = try clock.strftimeNow(a, fmt);
    defer a.free(render1);
    const render2 = try clock.strftimeNow(a, fmt);
    defer a.free(render2);
    try t.expectEqualStrings(want, render1);
    try t.expectEqualStrings(render1, render2);
    try t.expectEqual(@as(u64, 2), clock.render_calls);

    var small: [8]u8 = undefined;
    try t.expectError(error.BufferTooSmall, clock.frozen.formatStrftimeBuf("%F %T", &small));
    var exact: [19]u8 = undefined;
    const direct = try clock.frozen.formatStrftimeBuf("%F %T", &exact);
    try t.expectEqualStrings("2026-12-19 03:00:00", direct);

    try t.expectError(error.UnsupportedFormatSpecifier, clock.strftimeNow(a, "%Q"));
    try t.expectError(error.UnsupportedFormatSpecifier, clock.strftimeNow(a, "date %"));
    try t.expectError(error.TimestampOutOfRange, lsc.FrozenTimestamp.fromUnixSeconds(std.math.maxInt(i64)));
    try t.expectError(error.TimestampOutOfRange, lsc.FrozenTimestamp.fromUnixSeconds(std.math.minInt(i64)));

    const sun_noon = try lsc.FrozenTimestamp.fromUnixSeconds(1797768000);
    var sun_buf: [64]u8 = undefined;
    const sun_str = try sun_noon.formatStrftimeBuf("%a %e %I:%M %p w=%w u=%u", &sun_buf);
    try t.expectEqualStrings("Sun 20 12:00 PM w=0 u=7", sun_str);

    const jan1 = try lsc.FrozenTimestamp.fromUnixSeconds(0);
    var jan_buf: [64]u8 = undefined;
    const jan_str = try jan1.formatStrftimeBuf("%a %e %I:%M %p", &jan_buf);
    try t.expectEqualStrings("Thu  1 12:00 AM", jan_str);
}
