//! The closer-bound tests for #6031: a stray opener keeps its text and the real call still parses.
const std = @import("std");
const json = @import("json");
const tool_parse = @import("tool_parse.zig");
const parse = tool_parse.parse;
const closeCall = tool_parse.closeCall;

test "a complete call survives an earlier <tool_call> opener that never closed" {
    // #6031: one leaked envelope in a long tool loop merged a later call's closer into its own.
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"pgrep\",\"parameters\":{\"properties\":{\"pattern\":{\"type\":\"string\"}}}}}]")).ok.array;
    const cases = [_]struct { text: []const u8, args: []const u8 }{
        .{
            .text = "notes <tool_call>stray(no closer) <tool_call>pgrep<arg_key>pattern</arg_key><arg_value>micronucleus</arg_value></tool_call>",
            .args = "{\"pattern\":\"micronucleus\"}",
        },
        .{
            .text = "<tool_call>first<arg_key>pattern</arg_key><arg_value>a</arg_value></tool_call> mid <tool_call>pgrep<arg_key>pattern</arg_key><arg_value>micronucleus</arg_value></tool_call>",
            .args = "{\"pattern\":\"micronucleus\"}",
        },
    };
    for (cases) |c| {
        const r = try parse(a, c.text, tools, null);
        try std.testing.expect(r.calls != null);
        try std.testing.expectEqualStrings(c.args, r.calls.?[r.calls.?.len - 1].get("function").?.get("arguments").?.string);
    }
    // an opener that never closes keeps its text and goes on counting nothing
    const r = try parse(a, cases[0].text, tools, null);
    try std.testing.expectEqualStrings("notes <tool_call>stray(no closer)", r.content);
}

test "a stray <tool_call> opener in prose no longer swallows the real call" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"properties\":{\"n\":{\"type\":\"integer\"}}}}}]")).ok.array;
    const reply = "Trying <tool_call> tags.<tool_call>{\"name\":\"lookup\"}";
    try std.testing.expectEqualStrings("</tool_call>", try closeCall(a, reply, tools));
    const r = try parse(a, try std.mem.concat(a, u8, &.{ reply, "</tool_call>" }), tools, null);
    try std.testing.expectEqualStrings("{}", r.calls.?[r.calls.?.len - 1].get("function").?.get("arguments").?.string);
    try std.testing.expectEqualStrings("Trying <tool_call> tags.", r.content);
}

const pc = "</parameter>";

test "an unclosed fence inside a first call's parameter does not hide the second call" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"properties\":{\"q\":{\"type\":\"string\"}}}}}]")).ok.array;
    const first = "<tool_call>\n<function=lookup>\n<parameter=q>\n";
    const second = "<tool_call>\n<function=lookup>\n<parameter=q>\nsecond\n</parameter>\n</function>\n</tool_call>";
    const cases = [_][]const u8{
        try std.mem.concat(a, u8, &.{ first, "```xml\ncode\n</parameter>\n</function>\n</tool_call>\n\nBetween.\n\n", second }),
        try std.mem.concat(a, u8, &.{ first, "```xml\n<note>hi</note>\n</parameter>\n</function>\n</tool_call>\n\nBetween.\n\n", second }),
        try std.mem.concat(a, u8, &.{ first, "~~~\n<note>hi\n</parameter>\n</function>\n</tool_call>\n\nBetween.\n\n", second }),
        try std.mem.concat(a, u8, &.{ first, "```\n<note>hi\n</parameter>\n</function>\n</tool_call>\n\nBetween <b>bold</b>.\n\n", second }),
    };
    for (cases) |text| {
        const r = try parse(a, text, tools, null);
        try std.testing.expect(r.calls != null);
        try std.testing.expectEqual(@as(usize, 2), r.calls.?.len);
        try std.testing.expectEqualStrings("{\"q\":\"second\"}", r.calls.?[1].get("function").?.get("arguments").?.string);
        try std.testing.expect(std.mem.indexOf(u8, r.content, "<tool_call") == null);
    }
}

test "an unclosed fence inside a namespaced JSON argument does not hide the second call" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}}]")).ok.array;
    const first = "<tools:tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"```xml\\n<note>hi\"}}";
    const second = "<tools:tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"second\"}}</tools:tool_call>";
    const text = try std.mem.concat(a, u8, &.{ first, "</tools:tool_call>\n\nBetween.\n\n", second });
    const r = try parse(a, text, tools, null);
    try std.testing.expect(r.calls != null);
    try std.testing.expectEqual(@as(usize, 2), r.calls.?.len);
    try std.testing.expectEqualStrings("{\"q\":\"second\"}", r.calls.?[1].get("function").?.get("arguments").?.string);
    try std.testing.expect(std.mem.indexOf(u8, r.content, ":tool_call") == null);
}

test "the reply's open call is the last unclosed opener, not the first (#6031's cut path)" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"properties\":{\"q\":{\"type\":\"string\"}}}}}]")).ok.array;
    // a stray opener's text ends where the real call's opener starts: the cut call is the second one's
    const junked = "<tool_call>stray(no closer)<tool_call>lookup<arg_key>q</arg_key><arg_value>ok";
    try std.testing.expectEqual(std.mem.indexOf(u8, junked, "<tool_call>lookup").?, tool_parse.openCall(junked).?);
    try std.testing.expectEqualStrings("</arg_value></tool_call>", try closeCall(a, junked, tools));
    // a ``<tool_call>`` inside an open call's JSON string is data: the outer call is the open one
    const quoted = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"<tool_call>oops";
    try std.testing.expectEqual(@as(usize, 0), tool_parse.openCall(quoted).?);
}
