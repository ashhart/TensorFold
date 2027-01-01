//! GLM's streamed arguments join to the whole reply's call, byte for byte.
const std = @import("std");
const json = @import("json");
const pre = @import("stream_preflight_test.zig");
const tool_parse = @import("tool_parse.zig");
const stream = @import("tool_stream.zig");
const TestText = pre.TestText;
const CallEngine = pre.CallEngine;
const sendWith = pre.sendWith;
const Streamer = stream.Streamer;
const Value = json.Value;
const Allocator = std.mem.Allocator;

/// The tools these cases offer: string, integer, array and object parameters.
const tools_text = "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\"," ++
    "\"properties\":{\"q\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"},\"tags\":{\"type\":\"array\"},\"obj\":{\"type\":\"object\"}}}}}," ++
    "{\"type\":\"function\",\"function\":{\"name\":\"write_file\",\"parameters\":{\"type\":\"object\"," ++
    "\"properties\":{\"path\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"},\"limit\":{\"type\":\"integer\"}}}}}]";

/// A chat request's tools, before its body closes: the whole and streamed replies share it.
const chat_tools = "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]," ++
    "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\"," ++
    "\"properties\":{\"q\":{\"type\":\"string\"},\"n\":{\"type\":\"integer\"},\"tags\":{\"type\":\"array\"},\"obj\":{\"type\":\"object\"}}}}}," ++
    "{\"type\":\"function\",\"function\":{\"name\":\"write_file\",\"parameters\":{\"type\":\"object\"," ++
    "\"properties\":{\"path\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"}}}}}]";

fn toolsOf(a: Allocator) ![]const Value {
    return (try json.parse(a, tools_text)).ok.array;
}

/// The deltas a streamer sends while the reply grows through ``pieces``.
fn streamed(a: Allocator, tools: []const Value, pieces: []const []const u8) ![]Value {
    var s = try Streamer.init(a, tools);
    var out: std.ArrayList(Value) = .empty;
    for (pieces) |p| try s.feed(p, &out);
    if (pieces.len > 0) try s.finish(pieces[pieces.len - 1], &out);
    return out.items;
}

/// The arguments a client joins from streamed deltas.
fn joined(a: Allocator, deltas: []const Value) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (deltas) |d| for (d.get("tool_calls").?.array) |one| {
        try out.appendSlice(a, one.get("function").?.get("arguments").?.string);
    };
    return out.items;
}

/// How many deltas open a call.
fn headers(deltas: []const Value) usize {
    var n: usize = 0;
    for (deltas) |d| for (d.get("tool_calls").?.array) |one| {
        n += @intFromBool(one.get("id") != null);
    };
    return n;
}

/// The whole reply's calls' arguments joined, or "" when it makes none.
fn whole(a: Allocator, tools: []const Value, text: []const u8) ![]const u8 {
    const calls = (try tool_parse.parse(a, text, tools, null)).calls orelse return "";
    var out: std.ArrayList(u8) = .empty;
    for (calls) |c| try out.appendSlice(a, c.get("function").?.get("arguments").?.string);
    return out.items;
}

/// ``<tool_call>\n<function=NAME>\n<parameter=q>\nVALUE\n</parameter>\n</function>\n</tool_call>``.
fn xmlCall(a: Allocator, name: []const u8, value: []const u8) ![]const u8 {
    return std.mem.concat(a, u8, &.{ "<tool_call>\n<function=", name, ">\n<parameter=q>\n", value, "\n</parameter>\n</function>\n</tool_call>" });
}

/// ``<tool_call>NAME<arg_key>q</arg_key><arg_value>VALUE</arg_value></tool_call>``.
fn glmCall(a: Allocator, name: []const u8, value: []const u8) ![]const u8 {
    return std.mem.concat(a, u8, &.{ "<tool_call>", name, "<arg_key>q</arg_key><arg_value>", value, "</arg_value></tool_call>" });
}

test "a GLM call's two thousand byte value commits only after its envelope closes" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try toolsOf(a);
    const value = try a.alloc(u8, 2000);
    @memset(value, 'x');
    const text = try std.mem.concat(a, u8, &.{
        "<tool_call>write_file<arg_key>path</arg_key><arg_value>notes.txt</arg_value>",
        "<arg_key>content</arg_key><arg_value>",
        value,
        "</arg_value></tool_call>",
    });
    var s = try Streamer.init(a, tools);
    var out: std.ArrayList(Value) = .empty;
    var early: usize = 0;
    var at: usize = 0;
    while (at < text.len) : (at += 3) {
        const end = @min(at + 3, text.len);
        try s.feed(text[0..end], &out);
        if (end < text.len) early = out.items.len;
    }
    try std.testing.expectEqual(@as(usize, 1), headers(out.items));
    try std.testing.expect(out.items.len > 2);
    try std.testing.expectEqual(@as(usize, 0), early);
    try std.testing.expectEqualStrings(try whole(a, tools, text), try joined(a, out.items));
    try std.testing.expect(!s.open());
}

test "a GLM call's stream survives every byte boundary" {
    const texts = [_][]const u8{
        "<tool_call>\nlookup<arg_key>q</arg_key><arg_value>h\u{e9}llo < 2 \"fast\"</arg_value>" ++
            "<arg_key>n</arg_key><arg_value>3</arg_value></tool_call>",
        "<tool_call>lookup<arg_key>tags</arg_key><arg_value>[\"a\", \"b\"]</arg_value>" ++
            "<arg_key>obj</arg_key><arg_value>{\"k\": 1, \"j\": [1, 2]}</arg_value> key</arg_key><arg_value>3</arg_value></tool_call>",
        // a lone closer repairGlmKeys leaves unrepaired (no closers to spare): the stream must not make it a key
        "<tool_call>lookup<arg_key>a<arg_key>b</arg_key><arg_value>1</arg_value> w</arg_key><arg_value>2</arg_value></tool_call>",
    };
    for (texts) |text| for (0..text.len + 1) |boundary| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const tools = try toolsOf(a);
        const expected = try whole(a, tools, text);
        const one = try streamed(a, tools, &.{text});
        const pieces = try streamed(a, tools, &.{ text[0..boundary], text });
        try std.testing.expectEqual(@as(usize, 1), headers(pieces));
        try std.testing.expectEqual(headers(one), headers(pieces));
        try std.testing.expectEqualStrings(expected, try joined(a, pieces));
    };
}

test "GLM cases stream the arguments the whole reply parses" {
    const cases = [_][]const u8{
        // two arguments: a string and an integer
        "<tool_call>lookup<arg_key>q</arg_key><arg_value>fast</arg_value><arg_key>n</arg_key><arg_value>3</arg_value></tool_call>",
        // typed values keep the spaces they were written with
        "<tool_call>lookup<arg_key>tags</arg_key><arg_value>[\"a\", \"b\"]</arg_value>" ++
            "<arg_key>obj</arg_key><arg_value>{\"k\": 1, \"j\": [1, 2]}</arg_value></tool_call>",
        // newlines after the name and between every tag
        "<tool_call>\nlookup\n<arg_key>\nq\n</arg_key>\n<arg_value>\nfast\n</arg_value>\n</tool_call>",
        // junk between pairs, a literal less-than included
        "<tool_call>lookup<arg_key>q</arg_key><arg_value>fast</arg_value> and 1 < 2\n<arg_key>n</arg_key><arg_value>3</arg_value></tool_call>",
        // a key the JSON needs to escape
        "<tool_call>lookup<arg_key>a\"b</arg_key><arg_value>x</arg_value></tool_call>",
        // a value outside ASCII
        "<tool_call>lookup<arg_key>q</arg_key><arg_value>h\u{e9}llo \u{1f600}</arg_value></tool_call>",
        // a lone </arg_key> repairGlmKeys reads as the key
        "<tool_call>lookup<arg_key>q</arg_key><arg_value>fast</arg_value> key</arg_key><arg_value>3</arg_value></tool_call>",
        // a whole call, then prose
        "<tool_call>lookup<arg_key>q</arg_key><arg_value>a</arg_value></tool_call> then some prose",
        // a key whose value never came: the envelope's closer ends the call with no pair
        "<tool_call>lookup<arg_key>q</arg_key></tool_call>",
        // the same after a pair that did come
        "<tool_call>lookup<arg_key>q</arg_key><arg_value>a</arg_value><arg_key>n</arg_key></tool_call>",
    };
    for (cases) |text| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const tools = try toolsOf(a);
        const expected = try whole(a, tools, text);
        const one = try streamed(a, tools, &.{text});
        try std.testing.expectEqual(@as(usize, 1), headers(one));
        try std.testing.expectEqualStrings(expected, try joined(a, one));
        var boundary: usize = 0;
        while (boundary < text.len + 1) : (boundary += 7) {
            const pieces = try streamed(a, tools, &.{ text[0..boundary], text });
            try std.testing.expectEqualStrings(expected, try joined(a, pieces));
        }
    }
}

test "a repeated GLM key commits the final value; XML keeps its existing pair deltas" {
    const cases = [_][]const u8{
        // GLM: the same key twice
        "<tool_call>lookup<arg_key>q</arg_key><arg_value>a</arg_value>" ++
            "<arg_key>q</arg_key><arg_value>b</arg_value></tool_call>",
        // XML: the same parameter twice, the gap both formats share
        "<tool_call>\n<function=lookup>\n<parameter=q>\na\n</parameter>\n" ++
            "<parameter=q>\nb\n</parameter>\n</function>\n</tool_call>",
    };
    for (cases, 0..) |text, i| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const tools = try toolsOf(a);
        const deltas = try streamed(a, tools, &.{text});
        try std.testing.expectEqual(@as(usize, 1), headers(deltas));
        try std.testing.expectEqualStrings(if (i == 0) "{\"q\":\"b\"}" else "{\"q\":\"a\",\"q\":\"b\"}", try joined(a, deltas));
        try std.testing.expectEqualStrings("{\"q\":\"b\"}", try whole(a, tools, text));
    }
}

test "a GLM envelope the stream cannot stream sends nothing and leaves the finish its calls" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try toolsOf(a);
    const cases = [_][]const u8{
        "<tool_call>launch<arg_key>q</arg_key><arg_value>x</arg_value></tool_call>", // not offered
        "<tool_call>lookup</tool_call>", // no argument
        "<tool_call>call:lookup{q}</tool_call>", // Gemma's call
        "<tool_call>look<up<arg_key>q</arg_key>x<arg_value>y</arg_value></tool_call>", // a name with <
    };
    for (cases) |text| {
        var s = try Streamer.init(a, tools);
        var out: std.ArrayList(Value) = .empty;
        try s.feed(text, &out);
        try std.testing.expect(!s.streamed);
        try std.testing.expectEqual(@as(usize, 0), out.items.len);
    }
    // the finish then sends what the whole reply parses: nothing for an unoffered name, {} for no arguments
    try std.testing.expectEqualStrings("", try whole(a, tools, cases[0]));
    try std.testing.expectEqualStrings("{}", try whole(a, tools, cases[1]));
}

test "a GLM call after a DSML block streams nothing, as today, and the finish still gives both calls" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try toolsOf(a);
    const text = "<\u{ff5c}DSML\u{ff5c}tool_calls><\u{ff5c}DSML\u{ff5c}invoke name=\"lookup\">" ++
        "<\u{ff5c}DSML\u{ff5c}parameter name=\"q\" string=\"true\">a</\u{ff5c}DSML\u{ff5c}parameter>" ++
        "</\u{ff5c}DSML\u{ff5c}invoke></\u{ff5c}DSML\u{ff5c}tool_calls>" ++
        "<tool_call>lookup<arg_key>q</arg_key><arg_value>fast</arg_value></tool_call>";
    const deltas = try streamed(a, tools, &.{text});
    const expected = "{\"q\":\"a\"}{\"q\":\"fast\"}";
    try std.testing.expectEqual(@as(usize, 2), headers(deltas));
    try std.testing.expectEqualStrings(expected, try joined(a, deltas));
    try std.testing.expectEqualStrings(expected, try whole(a, tools, text));
}

test "a GLM call the end token left open completes as its closing markup completes it" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try toolsOf(a);
    const open = "<tool_call>write_file<arg_key>path</arg_key><arg_value>notes.txt</arg_value>" ++
        "<arg_key>content</arg_key><arg_value>The history";
    const tail = try tool_parse.closeCall(a, open, tools);
    try std.testing.expectEqualStrings("</arg_value></tool_call>", tail);
    const closed = try std.mem.concat(a, u8, &.{ open, tail });
    const deltas = try streamed(a, tools, &.{ open, closed });
    try std.testing.expectEqual(@as(usize, 1), headers(deltas));
    try std.testing.expectEqualStrings("{\"path\":\"notes.txt\",\"content\":\"The history\"}", try joined(a, deltas));
    try std.testing.expectEqualStrings(try whole(a, tools, closed), try joined(a, deltas));
}

test "a cut GLM value replays from the stream as tool_glm_cut cuts it" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try toolsOf(a);
    const cases = [_]struct { []const u8, []const u8 }{
        .{ "<tool_call>write_file<arg_key>path</arg_key><arg_value>notes.txt</arg_value><arg_key>content</arg_key><arg_value>The history of", "{\"path\":\"notes.txt\",\"content\":\"The history of" },
        .{ "<tool_call>write_file<arg_key>limit</arg_key><arg_value>12", "{\"limit\":12" },
    };
    for (cases) |case| {
        var s = try Streamer.init(a, tools);
        var out: std.ArrayList(Value) = .empty;
        try s.finishCut(case[0], &out);
        try std.testing.expect(s.open());
        try std.testing.expectEqualStrings(case[1], try joined(a, out.items));
    }
}

/// ``reply``'s whole and streamed chat replies agree, less a cut unparseable call the whole one withholds.
fn expectAgree(a: Allocator, reply: []const u8, max_tokens: usize) !void {
    const tokens = try TestText.encode(undefined, a, reply, false);
    const body = try std.fmt.allocPrint(a, "{s},\"max_tokens\":{d}", .{ chat_tools, max_tokens });
    for ([_]bool{ false, true }) |batched| {
        var backend: CallEngine = .{ .tokens = tokens, .batched = batched };
        const whole_reply = try sendWith(backend.engine(), .chat, try std.mem.concat(a, u8, &.{ body, ",\"stream\":false}" }), .{});
        const stream_reply = try sendWith(backend.engine(), .chat, try std.mem.concat(a, u8, &.{ body, ",\"stream\":true}" }), .{});
        try std.testing.expectEqual(@as(?u16, 200), whole_reply.status);
        try std.testing.expect(stream_reply.opened and stream_reply.status == null);
        const last = stream_reply.arguments[stream_reply.last_at..stream_reply.arguments_len];
        const withheld = stream_reply.finish == .length and stream_reply.calls > 0 and !try std.json.validate(a, last);
        try std.testing.expectEqual(whole_reply.calls + @intFromBool(withheld), stream_reply.calls);
        try std.testing.expectEqualStrings(whole_reply.arguments[0..whole_reply.arguments_len], stream_reply.arguments[0 .. stream_reply.arguments_len - if (withheld) last.len else 0]);
        try std.testing.expectEqualStrings(whole_reply.content(), stream_reply.content());
        try std.testing.expectEqual(whole_reply.finish, stream_reply.finish);
        try std.testing.expectEqual(@as(i64, 0), stream_reply.preparing);
    }
}

test "whole and streamed chat replies agree on GLM calls and on the envelopes around them" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // a GLM call with prose before it
    try expectAgree(a, try std.mem.concat(a, u8, &.{ "Writing it.\n", try glmCall(a, "write_file", "notes.txt") }), 2000);
    // two GLM calls
    try expectAgree(a, try std.mem.concat(a, u8, &.{ try glmCall(a, "lookup", "a"), "\n", try glmCall(a, "lookup", "b") }), 2000);
    // E1: an unoffered XML call between two the reply makes
    try expectAgree(a, try std.mem.concat(a, u8, &.{ try xmlCall(a, "lookup", "a"), try xmlCall(a, "other", "b"), try xmlCall(a, "lookup", "c") }), 2000);
    // E2: an XML call, a GLM call, an XML call
    try expectAgree(a, try std.mem.concat(a, u8, &.{ try xmlCall(a, "lookup", "a"), try glmCall(a, "lookup", "b"), try xmlCall(a, "lookup", "c") }), 2000);
    // D1/D2: typed XML values as the whole reply's compact JSON
    try expectAgree(a, "<tool_call>\n<function=lookup>\n<parameter=tags>\n[\"a\", \"b\"]\n</parameter>\n" ++
        "<parameter=obj>\n{\"k\": 1, \"j\": [1, 2]}\n</parameter>\n</function>\n</tool_call>", 2000);
    // a GLM call max_tokens cuts inside a value
    const cut_reply = try std.mem.concat(a, u8, &.{ "Writing it.\n", try glmCall(a, "write_file", "The history of the bicycle") });
    try expectAgree(a, cut_reply, std.mem.indexOf(u8, cut_reply, " the bicycle").?);
    // a GLM call with no argument, and one whose key never got a value
    try expectAgree(a, "<tool_call>lookup</tool_call>", 2000);
    try expectAgree(a, "<tool_call>lookup<arg_key>q</arg_key></tool_call>", 2000);
    // canonical GLM JSON envelopes: simple, nested and two calls in one turn
    try expectAgree(a, "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"a\"}}</tool_call>", 2000);
    try expectAgree(a, "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"obj\":{\"k\":[1,{\"s\":\"x\"}]},\"n\":2}}</tool_call>", 2000);
    try expectAgree(a, "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"a\"}}</tool_call><tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"b\"}}</tool_call>", 2000);
}

test "random replies of prose and GLM calls agree whole and streamed" {
    const prose = [_][]const u8{ "Checking.\n", "`", "``", "```\n", "~~~\n", "\n\n", "a < b ", "<", "x", " ", "\n", "<b>", "</tool_call>" };
    const values = [_][]const u8{ "a", "pgrep -f x", "1 < 2", "`tick`", "```", "\n", "" };
    var prng: std.Random.DefaultPrng = .init(0x6031);
    const r = prng.random();
    for (0..400) |_| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        var reply: std.ArrayList(u8) = .empty;
        var made: usize = 0;
        var quoted = false; // code markers or a stray closer may rightly keep a call as text
        for (0..r.uintLessThan(usize, 16)) |_| {
            if (r.boolean()) {
                const p = prose[r.uintLessThan(usize, prose.len)];
                quoted = quoted or std.mem.indexOfAny(u8, p, "`~") != null or std.mem.indexOf(u8, p, "tool_call") != null;
                try reply.appendSlice(a, p);
            } else {
                const name = if (r.boolean()) "lookup" else "write_file";
                const v = values[r.uintLessThan(usize, values.len)];
                quoted = quoted or std.mem.indexOfAny(u8, v, "`~") != null;
                try reply.appendSlice(a, try glmCall(a, name, v));
                made += 1;
            }
        }
        errdefer std.debug.print("reply: {f}\n", .{std.zig.fmtString(reply.items)});
        if (!quoted) {
            const calls = (try tool_parse.parse(a, reply.items, try toolsOf(a), null)).calls;
            try std.testing.expectEqual(made, if (calls) |c| c.len else 0);
        }
        try expectAgree(a, reply.items, 2000);
    }
}

test "GLM JSON fallback calls after a streamed call agree whole and streamed" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const first = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"a\"}}</tool_call>";
    for ([_][]const u8{
        "<tool_call>{\"name\":\"lookup\"}</tool_call>",
        "<tool_call>{\"name\":\"lookup\",\"args\":{\"q\":\"b\"}}</tool_call>",
        "<tool_call>{\"name\":\"lookup\",\"parameters\":{\"q\":\"b\"}}</tool_call>",
        "<tool_call>{\"function\":{\"name\":\"lookup\",\"arguments\":{\"q\":\"b\"}}}</tool_call>",
    }) |second| {
        try expectAgree(a, try std.mem.concat(a, u8, &.{ first, second }), 2000);
    }
}

test "GLM JSON non-whitespace tails stay content and stream no calls" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const first = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"a\"}}</tool_call>";
    const malformed = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"b\"}} junk</tool_call>";
    try expectAgree(a, malformed, 2000);
    try expectAgree(a, try std.mem.concat(a, u8, &.{ first, malformed }), 2000);
}

test "GLM JSON alias-named second cut call agrees whole and streamed" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const first = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"a\"}}</tool_call>";
    const cut = try std.mem.concat(a, u8, &.{
        first,
        "<tool_call>{\"tool\":\"lookup\",\"arguments\":{\"q\":\"Par",
    });
    const tools = try toolsOf(a);
    const expected = (try @import("tool_json_cut.zig").cutCalls(a, cut, tools)).?;
    const actual = (try stream.cutCalls(a, cut, tools)).?;
    try std.testing.expectEqual(expected.len, actual.len);
    for (expected, actual) |want, got| {
        try std.testing.expectEqualStrings(want.get("function").?.strField("name").?, got.get("function").?.strField("name").?);
        try std.testing.expectEqualStrings(want.get("function").?.strField("arguments").?, got.get("function").?.strField("arguments").?);
    }
    const reply = try std.mem.concat(a, u8, &.{ cut, "x" });
    try expectAgree(a, reply, cut.len - 1);
}

test "a GLM value that runs into the next pair or never closes is text, whole and streamed" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // #2801: a value that runs into the next pair, and a last value the envelope ends before its closer
    const replies = [_][]const u8{
        "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":}}</tool_call>",
        "<tool_call>lookup<arg_key>q</arg_key><arg_value>a<arg_key>n</arg_key><arg_value>1</arg_value></tool_call>",
        "<tool_call>lookup<arg_key>q</arg_key><arg_value>a</tool_call>",
    };
    for (replies) |reply| {
        const tokens = try TestText.encode(undefined, a, reply, false);
        const body = try std.fmt.allocPrint(a, "{s},\"max_tokens\":2000", .{chat_tools});
        for ([_]bool{ false, true }) |batched| {
            var backend: CallEngine = .{ .tokens = tokens, .batched = batched };
            const whole_reply = try sendWith(backend.engine(), .chat, try std.mem.concat(a, u8, &.{ body, ",\"stream\":false}" }), .{});
            const stream_reply = try sendWith(backend.engine(), .chat, try std.mem.concat(a, u8, &.{ body, ",\"stream\":true}" }), .{});
            try std.testing.expectEqual(@as(?u16, 200), whole_reply.status);
            try std.testing.expect(stream_reply.opened and stream_reply.status == null);
            try std.testing.expectEqual(@as(usize, 0), whole_reply.calls);
            try std.testing.expectEqual(@as(usize, 0), stream_reply.calls);
            try std.testing.expectEqual(.stop, whole_reply.finish.?);
            const window = whole_reply.text.len; // Seen keeps this many of the reply's first bytes
            try std.testing.expectEqualStrings(reply[0..@min(window, reply.len)], whole_reply.content());
            try std.testing.expectEqual(.stop, stream_reply.finish.?);
            try std.testing.expectEqualStrings(whole_reply.content(), stream_reply.content());
        }
    }
}

fn jsonCall(a: Allocator, arguments: []const u8) ![]const u8 {
    return std.fmt.allocPrint(a, "<tool_call>{{\"name\":\"lookup\",\"arguments\":{s}}}</tool_call>", .{arguments});
}

test "GLM JSON arguments stream at the closer after their tail validates" {
    for ([_][]const u8{ "{\"q\":\"a\"}", "{\"obj\":{\"k\":[1,{\"s\":\"x\"}]},\"n\":2}" }) |arguments| {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const text = try jsonCall(a, arguments);
        const closer = std.mem.indexOf(u8, text, "</tool_call>").?;
        var s = try Streamer.init(a, try toolsOf(a));
        var out: std.ArrayList(Value) = .empty;
        for (1..closer + 1) |end| try s.feed(text[0..end], &out);
        try std.testing.expectEqual(@as(usize, 0), out.items.len);
        try s.feed(text, &out);
        try std.testing.expectEqual(@as(usize, 2), out.items.len);
        const first = out.items[0].get("tool_calls").?.array[0];
        try std.testing.expectEqual(@as(i64, 0), first.get("index").?.int64().?);
        try std.testing.expect(first.strField("id").?.len > 0);
        try std.testing.expectEqualStrings("function", first.strField("type").?);
        try std.testing.expectEqualStrings("lookup", first.get("function").?.strField("name").?);
        try std.testing.expectEqualStrings("", first.get("function").?.strField("arguments").?);
        const second = out.items[1].get("tool_calls").?.array[0];
        try std.testing.expect(second.get("id") == null);
        try std.testing.expectEqualStrings(arguments, second.get("function").?.strField("arguments").?);
        try std.testing.expect((try json.parseText(a, try joined(a, out.items))) == .ok);
    }
}

test "GLM JSON two calls keep their own indices and incremental arguments" {
    const arguments = [_][]const u8{ "{\"q\":\"a\"}", "{\"obj\":{\"k\":[1,{\"s\":\"x\"}]},\"n\":2}" };
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const text = try std.mem.concat(a, u8, &.{ try jsonCall(a, arguments[0]), try jsonCall(a, arguments[1]) });
    var s = try Streamer.init(a, try toolsOf(a));
    var out: std.ArrayList(Value) = .empty;
    for (1..text.len + 1) |end| try s.feed(text[0..end], &out);
    var got: [2]std.ArrayList(u8) = .{ .empty, .empty };
    var headers_seen: usize = 0;
    for (out.items) |delta| {
        const one = delta.get("tool_calls").?.array[0];
        const index: usize = @intCast(one.get("index").?.int64().?);
        if (one.strField("id")) |id| {
            try std.testing.expect(id.len > 0);
            try std.testing.expectEqual(headers_seen, index);
            try std.testing.expectEqualStrings("function", one.strField("type").?);
            try std.testing.expectEqualStrings("lookup", one.get("function").?.strField("name").?);
            headers_seen += 1;
        } else try got[index].appendSlice(a, one.get("function").?.strField("arguments").?);
    }
    try std.testing.expectEqual(@as(usize, 2), headers_seen);
    for (arguments, got) |want, actual| try std.testing.expectEqualStrings(want, actual.items);
}

fn expectSameCalls(expected: ?[]Value, actual: ?[]Value) !void {
    const want = expected orelse {
        try std.testing.expect(actual == null);
        return;
    };
    const got = actual orelse return error.ExpectedRecoveredCalls;
    try std.testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| {
        try std.testing.expectEqualStrings(w.get("function").?.strField("name").?, g.get("function").?.strField("name").?);
        try std.testing.expectEqualStrings(w.get("function").?.strField("arguments").?, g.get("function").?.strField("arguments").?);
    }
}

test "GLM cut keeps a complete second JSON payload without its envelope closer" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try toolsOf(a);
    const cut = try std.mem.concat(a, u8, &.{
        try jsonCall(a, "{\"q\":\"a\"}"),
        "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"b\"}}",
    });
    const expected = try @import("tool_json_cut.zig").cutCalls(a, cut, tools);
    try expectSameCalls(expected, try stream.cutCalls(a, cut, tools));
    try std.testing.expectEqual(@as(usize, 2), expected.?.len);
    try expectAgree(a, try std.mem.concat(a, u8, &.{ cut, "x" }), cut.len);
}

test "GLM cut preserves generic refusal of an unoffered second JSON payload" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try toolsOf(a);
    const cut = try std.mem.concat(a, u8, &.{
        try jsonCall(a, "{\"q\":\"a\"}"),
        "<tool_call>{\"name\":\"other\",\"arguments\":{\"q\":\"b\"}}",
    });
    try std.testing.expect(try @import("tool_json_cut.zig").cutCalls(a, cut, tools) == null);
    try expectSameCalls(null, try stream.cutCalls(a, cut, tools));
    try expectAgree(a, try std.mem.concat(a, u8, &.{ cut, "x" }), cut.len);
}

test "GLM cut retains production repeated-key semantics before a JSON cut" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try toolsOf(a);
    const cut = "<tool_call>lookup<arg_key>q</arg_key><arg_value>a</arg_value>" ++
        "<arg_key>q</arg_key><arg_value>b</arg_value></tool_call>" ++
        "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"Par";
    const expected = (try @import("tool_json_cut.zig").cutCalls(a, cut, tools)).?;
    try std.testing.expectEqual(@as(usize, 2), expected.len);
    try std.testing.expectEqualStrings("{\"q\":\"b\"}", expected[0].get("function").?.strField("arguments").?);
    try expectSameCalls(expected, try stream.cutCalls(a, cut, tools));
}

test "GLM JSON two-call recovery agrees at every cut position" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try toolsOf(a);
    const reply = try std.mem.concat(a, u8, &.{ try jsonCall(a, "{\"q\":\"a\"}"), try jsonCall(a, "{\"q\":\"b\"}") });
    for (0..reply.len + 1) |end| {
        const prefix = reply[0..end];
        const expected = try @import("tool_json_cut.zig").cutCalls(a, prefix, tools);
        try expectSameCalls(expected, try stream.cutCalls(a, prefix, tools));
        const calls = expected orelse continue;
        var s = try Streamer.init(a, tools);
        var out: std.ArrayList(Value) = .empty;
        try s.finishCut(prefix, &out);
        try std.testing.expectEqual(calls.len, headers(out.items));
        try std.testing.expectEqualStrings(
            try joined(a, try tool_parse.deltas(a, calls)),
            try joined(a, out.items),
        );
    }
}

test "GLM SIMD JSON scanner and stack lowercase match byte-chunked streaming across 16B boundaries" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try toolsOf(a);
    const body = "0123456789abcdef0123456789abcdef\\\"quoted\\\"\\\\tail[1,{2},3]0123456789abcdef";
    const json_reply = "<tool_call>{\"note\":\"0123456789abcdef\\\"hdr\\\"\",\"name\":\"write_file\"," ++
        "\"arguments\":{\"path\":\"notes.txt\",\"content\":\"" ++ body ++ "\",\"limit\":42}}</tool_call>";
    const parsed_whole = try tool_parse.parse(a, json_reply, tools, null);
    const whole_args = try joined(a, try tool_parse.deltas(a, parsed_whole.calls.?));
    for ([_]usize{ 1, 7, 15, 16, 17, 33, json_reply.len }) |step| {
        var s = try Streamer.init(a, tools);
        var out: std.ArrayList(Value) = .empty;
        var pos: usize = 0;
        while (pos < json_reply.len) {
            pos = @min(pos + step, json_reply.len);
            try s.feed(json_reply[0..pos], &out);
        }
        try s.finish(json_reply, &out);
        try std.testing.expectEqualStrings(whole_args, try joined(a, out.items));
    }
    const mixed = "<tool_call>  WrItE_FiLe  <arg_key>path</arg_key><arg_value>a.txt</arg_value></tool_call>";
    const mixed_deltas = try streamed(a, tools, &.{mixed});
    try std.testing.expectEqualStrings("{\"path\":\"a.txt\"}", try joined(a, mixed_deltas));
}
