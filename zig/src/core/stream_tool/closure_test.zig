const std = @import("std");
const t = @import("stream_tool_test.zig");
const parser = @import("parser.zig");
const events = @import("events.zig");
const testing = std.testing;

const xml = "<function_calls><invoke name=\"f\"><parameter name=\"n\" string=\"false\">";
const end = "</parameter></invoke></function_calls>";
const json = "<tool_call>{\"name\":\"f\",\"arguments\":";

test "closure: held raw JSON newline propagates rejection before the next byte" {
    for ([_][]const u8{ "\"a\nb\"", "{\"a\":\"x\n\ny\"}", "\"a\n" }) |value| {
        const input = try std.mem.concat(testing.allocator, u8, &.{ xml, value, end });
        defer testing.allocator.free(input);
        var c = try t.expectInvariant(testing.allocator, .{}, input);
        defer c.deinit();
        try testing.expectEqual(@as(usize, 0), c.count(.tool_call_end));
        try testing.expectEqual(@as(usize, 1), c.count(.truncated));
    }
}

test "closure: raw sink events have identical boundaries and immediate codepoint latency" {
    var c = try t.expectInvariant(testing.allocator, .{}, "ab<think>é😀</think>" ++ json ++ "{\"x\":\"€\"}}</tool_call>");
    defer c.deinit();
    try testing.expectEqual(@as(usize, 1), c.raw.items[0].len);
    try testing.expectEqualStrings("a", c.raw_bytes.items[c.raw.items[0].start..][0..c.raw.items[0].len]);
    try testing.expectEqualStrings("b", c.raw_bytes.items[c.raw.items[1].start..][0..c.raw.items[1].len]);
    var p = try parser.StreamParser.init(testing.allocator, .{});
    defer p.deinit();
    var live = events.Collector.init(testing.allocator);
    defer live.deinit();
    try p.feed("x", live.sink());
    try testing.expectEqual(@as(usize, 1), live.events);
}

test "closure: malformed UTF8 is rejected in every channel and XML key" {
    const bad = [_][]const u8{ "\xff", "\x80", "\xc0\xaf", "\xe0\x80\x80", "\xed\xa0\x80", "\xf4\x90\x80\x80", "\xe2\x82", "\xf0x" };
    for (bad) |bytes| for ([_][2][]const u8{
        .{ "ok", "" },
        .{ "<think>ok", "</think>" },
        .{ json ++ "{\"x\":\"", "\"}}</tool_call>" },
        .{ "<function_calls><invoke name=\"f\"><parameter name=\"", "\">v" ++ end },
        .{ "<tool_call>{\"name\":\"", "\",\"arguments\":{}}</tool_call>" },
        .{ xml ++ "\"", "\"" ++ end },
    }) |wrap| {
        const input = try std.mem.concat(testing.allocator, u8, &.{ wrap[0], bytes, wrap[1] });
        defer testing.allocator.free(input);
        var c = try t.expectInvariant(testing.allocator, .{}, input);
        defer c.deinit();
        try testing.expectEqual(@as(usize, 0), c.bad_utf8_deltas);
        try testing.expectEqual(@as(usize, 0), c.count(.tool_call_end));
        try testing.expectEqual(@as(usize, 1), c.count(.truncated));
        try testing.expectEqualStrings("malformed_utf8", c.segments.items[c.segments.items.len - 1].bytes.items);
    };
}

test "closure: argument budgets count JSON and synthesized XML bytes at every boundary" {
    const cases = [_][2][]const u8{
        .{ json ++ "{\"x\":\"é😀\"}}</tool_call>", "{\"x\":\"é😀\"}" },
        .{ "<tool_call><function=f><parameter=x>\"\\é😀</parameter></function></tool_call>", "{\"x\":\"\\\"\\\\é😀\"}" },
        .{ xml ++ "[1,true]" ++ end, "{\"n\":[1,true]}" },
        .{ "<tool_call>{\"name\":\"f\"}</tool_call>", "{}" },
    };
    for (cases) |case| for (0..case[1].len + 2) |limit| {
        var c = try t.expectInvariant(testing.allocator, .{ .max_argument_bytes = limit }, case[0]);
        defer c.deinit();
        try testing.expectEqual(@as(usize, @intFromBool(limit >= case[1].len)), c.count(.tool_call_end));
        var size: usize = 0;
        for (c.raw.items) |s| if (s.kind == .tool_call_args_delta) {
            size += s.len;
        };
        try testing.expect(size <= limit);
        if (limit < case[1].len) {
            try testing.expectEqualStrings("argument_limit", c.segments.items[c.segments.items.len - 1].bytes.items);
        } else try t.expectEndedArgsAreJson(&c);
    };
    var c = try t.expectInvariant(testing.allocator, .{ .max_argument_bytes = 2 }, "<tool_call>{\"name\":\"f\"}</tool_call><tool_call>{\"name\":\"g\"}</tool_call>");
    defer c.deinit();
    try testing.expectEqual(@as(usize, 2), c.count(.tool_call_end));
}

test "closure: OOM every failure index covers refusal and malformed paths without resize" {
    const cases = [_]struct { input: []const u8, cfg: parser.Config = .{} }{
        .{ .input = xml ++ "\"a\nb\"" ++ end },
        .{ .input = json ++ "{\"x\":\"\xff\"}}</tool_call>" },
        .{ .input = json ++ "{\"x\":123}}</tool_call>", .cfg = .{ .max_argument_bytes = 6 } },
    };
    for (cases) |case| {
        var reference = try t.parseChunks(testing.allocator, case.cfg, case.input, .{ .fixed = 1 });
        defer reference.deinit();
        var i: usize = 0;
        while (true) : (i += 1) {
            var fa = testing.FailingAllocator.init(testing.allocator, .{ .fail_index = i, .resize_fail_index = 0 });
            if (t.parseChunks(fa.allocator(), case.cfg, case.input, .{ .fixed = 1 })) |got| {
                var c = got;
                defer c.deinit();
                try testing.expect(!fa.has_induced_failure);
                try testing.expect(c.eql(&reference));
                break;
            } else |e| {
                try testing.expectEqual(error.OutOfMemory, e);
                try testing.expect(fa.has_induced_failure);
            }
        }
    }
}

test "closure: disconnect propagates at every raw event boundary" {
    const Cut = struct {
        left: usize,
        fn emit(ctx: *anyopaque, _: events.StreamEvent) events.Sink.Error!void {
            const s: *@This() = @ptrCast(@alignCast(ctx));
            if (s.left == 0) return error.Disconnected;
            s.left -= 1;
        }
    };
    const input = "abc<think>é</think>" ++ json ++ "{\"x\":\"😀\"}}</tool_call>";
    var c = try t.parseChunks(testing.allocator, .{}, input, .{ .fixed = 1 });
    defer c.deinit();
    for (0..c.events) |i| {
        var cut: Cut = .{ .left = i };
        var p = try parser.StreamParser.init(testing.allocator, .{});
        defer p.deinit();
        const sink: events.Sink = .{ .ctx = &cut, .emitFn = Cut.emit };
        const result = blk: {
            p.feed(input, sink) catch |e| break :blk e;
            p.finish(sink) catch |e| break :blk e;
            break :blk @as(events.Sink.Error!void, {});
        };
        try testing.expectError(error.Disconnected, result);
    }
}

test "closure: key limits reject before a codepoint and stop strings require valid UTF8" {
    const input = "<function_calls><invoke name=\"f\"><parameter name=\"é😀\">v</parameter></invoke></function_calls>";
    for (1..8) |limit| {
        var c = try t.expectInvariant(testing.allocator, .{ .max_name_bytes = limit }, input);
        defer c.deinit();
        try testing.expectEqual(@as(usize, 0), c.bad_utf8_deltas);
        try testing.expectEqual(@as(usize, @intFromBool(limit >= 6)), c.count(.tool_call_end));
    }
    try testing.expectError(error.InvalidStopUtf8, parser.StreamParser.init(testing.allocator, .{ .stop_sequences = &.{"\x80"} }));
}
