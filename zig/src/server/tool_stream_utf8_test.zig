//! Streamed tool-call argument chunks hold incomplete UTF-8 tails across 1-byte boundaries.
const std = @import("std");
const json = @import("json");
const stream = @import("tool_stream.zig");
const Streamer = stream.Streamer;
const Value = json.Value;
const Allocator = std.mem.Allocator;

fn streamByByte(a: Allocator, tools: []const Value, full: []const u8) ![]Value {
    var s = try Streamer.init(a, tools);
    var out: std.ArrayList(Value) = .empty;
    var i: usize = 1;
    while (i <= full.len) : (i += 1) {
        try s.feed(full[0..i], &out);
    }
    try s.finish(full, &out);
    return out.items;
}

fn joinViaSseWire(a: Allocator, deltas: []const Value) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (deltas) |d| {
        for (d.get("tool_calls").?.array) |one| {
            const frag = one.get("function").?.get("arguments").?.string;
            try std.testing.expect(std.unicode.utf8ValidateSlice(frag));
        }
        const wire = try json.stringify(a, d, .{});
        const decoded = (try json.parse(a, wire)).ok;
        for (decoded.get("tool_calls").?.array) |one| {
            try out.appendSlice(a, one.get("function").?.get("arguments").?.string);
        }
    }
    return out.items;
}

test "tool_stream_test. 1-byte UTF-8 chunks across XML, DSML, and GLM preserve multi-byte arguments through SSE JSON" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(
        a,
        "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"properties\":{\"q\":{\"type\":\"string\"},\"meta\":{\"type\":\"object\"}}}}}]",
    )).ok.array;
    const expected_q = "caf\xc3\xa9 \xe4\xb8\xad \xf0\x9f\x9a\x80 \xe2\x80\x94";
    const cases = [_][]const u8{
        "<tool_call>\n<function=lookup>\n<parameter=q>\n" ++ expected_q ++ "\n</parameter>\n<parameter=meta>\n{\"k\":\"" ++ expected_q ++ "\"}\n</parameter>\n</function>\n</tool_call>",
        "<｜DSML｜tool_calls><｜DSML｜invoke name=\"lookup\"><｜DSML｜parameter name=\"q\" string=\"true\">" ++ expected_q ++ "</｜DSML｜parameter><｜DSML｜parameter name=\"meta\" string=\"false\">{\"k\":\"" ++ expected_q ++ "\"}</｜DSML｜parameter></｜DSML｜invoke></｜DSML｜tool_calls>",
        "<｜DSML｜ calls><｜DSML｜ invoke name=\"lookup\"><｜DSML｜ parameter name=\"q\" string=\"true\">" ++ expected_q ++ "</｜DSML｜ parameter><｜DSML｜ parameter name=\"meta\" string=\"false\">{\"k\":\"" ++ expected_q ++ "\"}</｜DSML｜ parameter></｜DSML｜ invoke></｜DSML｜ calls>",
        "<tool_call>lookup<arg_key>q</arg_key><arg_value>" ++ expected_q ++ "</arg_value><arg_key>meta</arg_key><arg_value>{\"k\":\"" ++ expected_q ++ "\"}</arg_value></tool_call>",
        "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"" ++ expected_q ++ "\",\"meta\":{\"k\":\"" ++ expected_q ++ "\"}}}</tool_call>",
    };
    for (cases) |full| {
        const deltas = try streamByByte(a, tools, full);
        const args_json = try joinViaSseWire(a, deltas);
        const parsed = (try json.parse(a, args_json)).ok;
        try std.testing.expectEqualStrings(expected_q, parsed.get("q").?.string);
        try std.testing.expectEqualStrings(expected_q, parsed.get("meta").?.get("k").?.string);
    }
}

test "tool_stream_test. 1-byte chunks with ASCII control value and split XML closer match whole-buffer parse" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}}]")).ok.array;
    const xml = "<tool_call>\n<function=lookup>\n<parameter=q>\nplain ascii text\n</parameter>\n</function>\n</tool_call>";
    const deltas = try streamByByte(a, tools, xml);
    const args_json = try joinViaSseWire(a, deltas);
    const parsed = (try json.parse(a, args_json)).ok;
    try std.testing.expectEqualStrings("plain ascii text", parsed.get("q").?.string);
}

test "tool_stream_test. completePrefix trims truncated valid UTF-8 tails without stalling on invalid bytes" {
    const u = @import("tool_stream_utf8.zig");
    try std.testing.expectEqual(@as(usize, 0), u.completePrefix(""));
    try std.testing.expectEqual(@as(usize, 3), u.completePrefix("abc"));
    try std.testing.expectEqual(@as(usize, 3), u.completePrefix("abc\xc3"));
    try std.testing.expectEqual(@as(usize, 5), u.completePrefix("abc\xc3\xa9"));
    try std.testing.expectEqual(@as(usize, 1), u.completePrefix("a\xe4"));
    try std.testing.expectEqual(@as(usize, 1), u.completePrefix("a\xe4\xb8"));
    try std.testing.expectEqual(@as(usize, 4), u.completePrefix("a\xe4\xb8\xad"));
    try std.testing.expectEqual(@as(usize, 1), u.completePrefix("a\xf0"));
    try std.testing.expectEqual(@as(usize, 1), u.completePrefix("a\xf0\x9f"));
    try std.testing.expectEqual(@as(usize, 1), u.completePrefix("a\xf0\x9f\x9a"));
    try std.testing.expectEqual(@as(usize, 5), u.completePrefix("a\xf0\x9f\x9a\x80"));
    for ([_][]const u8{ "\x80", "\xff", "a\xc0", "a\xe0\x80", "a\xed\xa0", "a\xf4\x90" }) |invalid| {
        try std.testing.expectEqual(invalid.len, u.completePrefix(invalid));
    }
}
