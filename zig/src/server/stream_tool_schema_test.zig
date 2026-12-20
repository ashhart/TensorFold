//! Incremental tool SSE types `<parameter=K>` values by the offered schemas exactly as the whole reply does.
const std = @import("std");
const json = @import("json");
const endpoint = @import("stream_tool_endpoint_test.zig");
const A = std.mem.Allocator;
const expect = std.testing.expect;
const expectEqualStrings = std.testing.expectEqualStrings;

const properties =
    \\{"tags":{"type":"array","items":{"type":"string"}},
    \\"spans":{"type":"array","items":{"type":"object","properties":{"start":{"type":"integer"},"end":{"type":"integer"}}}},
    \\"opts":{"type":"object"},"count":{"type":"integer"},"ratio":{"type":"number"},"flag":{"type":"boolean"},
    \\"maybe":{"anyOf":[{"type":"array"},{"type":"null"}]},"py":{"type":"array"},
    \\"query":{"type":"string"},"id":{"type":"string"},"word":{"type":"string"},"list_text":{"type":"string"}}
;
const typed_schema = "{\"type\":\"object\",\"properties\":" ++ properties ++ "}";

const reply =
    \\<tool_call>
    \\<function=lookup>
    \\<parameter=tags>
    \\["a", "b"]
    \\</parameter>
    \\<parameter=spans>
    \\[{"start": 1, "end": 2}]
    \\</parameter>
    \\<parameter=opts>
    \\{"deep": true, "n": [1]}
    \\</parameter>
    \\<parameter=count>
    \\3
    \\</parameter>
    \\<parameter=ratio>
    \\0.5
    \\</parameter>
    \\<parameter=flag>
    \\true
    \\</parameter>
    \\<parameter=py>
    \\['x', None, True]
    \\</parameter>
    \\<parameter=query>
    \\say "hi"
    \\</parameter>
    \\<parameter=id>
    \\123
    \\</parameter>
    \\<parameter=word>
    \\true
    \\</parameter>
    \\<parameter=list_text>
    \\[1,2]
    \\</parameter>
    \\</function>
    \\</tool_call>
    \\<tool_call>
    \\<function=lookup>
    \\<parameter=tags>
    \\not json [
    \\</parameter>
    \\<parameter=count>
    \\3.5
    \\</parameter>
    \\<parameter=maybe>
    \\null
    \\</parameter>
    \\<parameter=extra>
    \\7
    \\</parameter>
    \\</function>
    \\</tool_call>
;

const typed_args = "{\"tags\":[\"a\",\"b\"],\"spans\":[{\"start\":1,\"end\":2}],\"opts\":{\"deep\":true,\"n\":[1]},\"count\":3," ++
    "\"ratio\":0.5,\"flag\":true,\"py\":[\"x\",null,true],\"query\":\"say \\\"hi\\\"\",\"id\":\"123\",\"word\":\"true\"," ++
    "\"list_text\":\"[1,2]\"}" ++ "{\"tags\":\"not json [\",\"count\":\"3.5\",\"maybe\":null,\"extra\":\"7\"}";

const untyped_args = "{\"tags\":\"[\\\"a\\\", \\\"b\\\"]\",\"spans\":\"[{\\\"start\\\": 1, \\\"end\\\": 2}]\"," ++
    "\"opts\":\"{\\\"deep\\\": true, \\\"n\\\": [1]}\",\"count\":\"3\",\"ratio\":\"0.5\",\"flag\":\"true\"," ++
    "\"py\":\"['x', None, True]\",\"query\":\"say \\\"hi\\\"\",\"id\":\"123\",\"word\":\"true\",\"list_text\":\"[1,2]\"}" ++
    "{\"tags\":\"not json [\",\"count\":\"3.5\",\"maybe\":\"null\",\"extra\":\"7\"}";

/// A request offering `lookup` with the JSON schema `parameters` and the tool fields `extra`, streamed or not.
fn body(a: A, messages: bool, stream: bool, parameters: []const u8, extra: []const u8) ![]const u8 {
    const tool = if (messages)
        try std.fmt.allocPrint(a, "{{\"name\":\"lookup\",\"input_schema\":{s}{s}}}", .{ parameters, extra })
    else
        try std.fmt.allocPrint(a, "{{\"type\":\"function\",\"function\":{{\"name\":\"lookup\",\"parameters\":{s}{s}}}}}", .{ parameters, extra });
    return std.fmt.allocPrint(a, "{{\"model\":\"m\",\"stream\":{},\"max_tokens\":1500000,\"messages\":[{{\"role\":\"user\",\"content\":\"x\"}}],\"tools\":[{s}]}}", .{ stream, tool });
}

const Case = struct {
    parameters: []const u8,
    raw: []const u8 = reply,
    extra: []const u8 = "",

    /// The non-streamed reply's call arguments, each as the compact JSON text the endpoint sends, concatenated.
    fn whole(c: Case, a: A, messages: bool) ![]const u8 {
        const wire = (try endpoint.send(a, messages, try body(a, messages, false, c.parameters, c.extra), c.raw, c.raw.len, std.math.maxInt(usize))).bytes.items;
        try expect(std.mem.startsWith(u8, wire, "HTTP/1.1 200"));
        const start = (std.mem.indexOf(u8, wire, "\r\n\r\n") orelse return error.NoBody) + 4;
        const v = (try json.parse(a, wire[start..])).ok;
        var out: std.ArrayList(u8) = .empty;
        if (messages) {
            for (v.get("content").?.array) |block| if (std.mem.eql(u8, block.strField("type").?, "tool_use")) {
                try out.appendSlice(a, try json.stringify(a, block.get("input").?, .{ .ascii = false, .compact = true }));
            };
        } else for (v.get("choices").?.array[0].get("message").?.get("tool_calls").?.array) |call| {
            try out.appendSlice(a, call.get("function").?.strField("arguments").?);
        }
        return out.items;
    }

    /// The streamed reply, one byte per token, checked to be the same at every other stride.
    fn streamed(c: Case, a: A, messages: bool) !endpoint.Seen {
        const request = try body(a, messages, true, c.parameters, c.extra);
        const first = try endpoint.inspect(a, messages, (try endpoint.send(a, messages, request, c.raw, c.raw.len, std.math.maxInt(usize))).bytes.items);
        try std.testing.expectEqual(@as(usize, 0), first.bad_utf8);
        for ([_]usize{ 1, 2, 7, 0 }) |stride| {
            const other = try endpoint.inspect(a, messages, (try endpoint.send(a, messages, request, c.raw, stride, std.math.maxInt(usize))).bytes.items);
            try expectEqualStrings(first.canonical.items, other.canonical.items);
            try std.testing.expectEqual(@as(usize, 0), other.bad_utf8);
        }
        return first;
    }

    /// Streamed and whole replies carry the same `calls` calls on both endpoints; `want`, if given, is their arguments.
    fn expectParity(c: Case, calls: usize, want: ?[]const u8) !void {
        var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        for ([_]bool{ false, true }) |messages| {
            const full = try c.whole(a, messages);
            if (want) |w| try expectEqualStrings(w, full);
            const seen = try c.streamed(a, messages);
            try expect(seen.done and !seen.failed);
            try std.testing.expectEqual(calls, seen.calls);
            try expectEqualStrings(if (messages) "tool_use" else "tool_calls", seen.finish);
            try expectEqualStrings(full, seen.args.items);
        }
    }
};

test "stream tool serving: streamed parameters are typed by the offered schemas exactly as the whole reply types them" {
    try (Case{ .parameters = typed_schema }).expectParity(2, typed_args);
}

test "stream tool serving: parameters without a schema of their own stay strings, streamed and whole" {
    try (Case{ .parameters = "{\"type\":\"object\"}" }).expectParity(2, untyped_args);
    try (Case{ .parameters = "{\"type\":\"object\",\"properties\":{}}" }).expectParity(2, untyped_args);
}

test "stream tool serving: combinators, nullable type lists, blank values and the normalize opt-in match the whole reply" {
    const parameters =
        \\{"type":"object","properties":{"one":{"oneOf":[{"type":"integer"},{"type":"string"}]},
        \\"opt":{"type":["integer","null"]},"none":{"type":["integer","null"]},"blank":{"type":"integer"},
        \\"empty":{"type":"array"},"q":{"type":"string"},"n":{"type":"integer"}}}
    ;
    const raw = "<tool_call>\n<function=lookup>\n<parameter=one>\n7\n</parameter>\n<parameter=opt>\n5\n</parameter>\n" ++
        "<parameter=none>\nnull\n</parameter>\n<parameter=blank>\n  \t \n</parameter>\n<parameter=empty>\n</parameter>\n" ++
        "<parameter=q>\n42\n</parameter>\n<parameter=n>\n\"3\"\n</parameter>\n</function>\n</tool_call>";
    try (Case{ .parameters = parameters, .raw = raw }).expectParity(1, null);
    try (Case{ .parameters = parameters, .raw = raw, .extra = ",\"x-tensorfold-normalize-arguments\":true" }).expectParity(1, null);
    try (Case{ .parameters = typed_schema, .extra = ",\"x-tensorfold-normalize-arguments\":true" }).expectParity(2, null);
}

test "stream tool serving: a call to a tool that was not offered is never typed" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = "<tool_call>\n<function=other>\n<parameter=count>\n3\n</parameter>\n</function>\n</tool_call>";
    for ([_]bool{ false, true }) |messages| {
        const typed = try (Case{ .parameters = typed_schema, .raw = raw }).streamed(a, messages);
        const untyped = try (Case{ .parameters = "{\"type\":\"object\"}", .raw = raw }).streamed(a, messages);
        try expectEqualStrings(untyped.canonical.items, typed.canonical.items);
        try std.testing.expectEqual(@as(usize, 0), typed.calls);
    }
}

/// Strict JSON (RFC 8259) of joined arguments: `std.json` refuses a lone surrogate escape, which the RFC permits.
fn expectStrict(a: A, args: []const u8) !void {
    try expect(try std.json.validate(a, try std.mem.replaceOwned(u8, a, args, "\\ud800", "\\u0041")));
}

test "stream tool serving: overflowing numbers and lone surrogates still give strict JSON in valid UTF-8 deltas" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const parameters =
        \\{"type":"object","properties":{"ratio":{"type":"number"},"py":{"type":"array"},
        \\"tags":{"type":"array","items":{"type":"string"}},"opts":{"type":"object"},"deep":{"type":"object"}}}
    ;
    const raw =
        \\<tool_call>
        \\<function=lookup>
        \\<parameter=ratio>
        \\1e400
        \\</parameter>
        \\<parameter=py>
        \\[1e400]
        \\</parameter>
        \\<parameter=tags>
        \\["\ud800"]
        \\</parameter>
        \\<parameter=opts>
        \\{"pair": "\ud83d\ude00", "text": "é€😀"}
        \\</parameter>
        \\<parameter=deep>
        \\{"n": {"m": [-1e400]}}
        \\</parameter>
        \\</function>
        \\</tool_call>
    ;
    const want =
        \\{"ratio":"1e400","py":"[1e400]","tags":["\ud800"],"opts":{"pair":"😀","text":"é€😀"},"deep":"{\"n\": {\"m\": [-1e400]}}"}
    ;
    for ([_]bool{ false, true }) |messages| {
        const seen = try (Case{ .parameters = parameters, .raw = raw }).streamed(a, messages);
        try expect(seen.done and !seen.failed);
        try std.testing.expectEqual(@as(usize, 1), seen.calls);
        try expectEqualStrings(want, seen.args.items);
        try expectStrict(a, seen.args.items);
    }
}

test "stream tool serving: a long typed value goes out in a few UTF-8 safe pieces" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // `€` sits across the first 1024-byte piece of `["…"]`, so that piece is cut one byte short
    const before: [1021]u8 = @splat('a');
    const after: [7000]u8 = @splat('a');
    const value = try std.mem.concat(a, u8, &.{ "[\"", &before, "€", &after, "\"]" });
    const raw = try std.mem.concat(a, u8, &.{ "<tool_call>\n<function=lookup>\n<parameter=tags>\n", value, "\n</parameter>\n</function>\n</tool_call>" });
    const want = try std.mem.concat(a, u8, &.{ "{\"tags\":", value, "}" });
    for ([_]bool{ false, true }) |messages| {
        const seen = try (Case{ .parameters = typed_schema, .raw = raw }).streamed(a, messages);
        try expect(seen.done and !seen.failed);
        try expectEqualStrings(want, seen.args.items);
        try expect(seen.deltas < 32);
    }
}
