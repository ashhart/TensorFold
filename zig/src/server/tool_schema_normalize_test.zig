//! Strict conversion, legacy preservation and incremental/final tool argument parity.
const std = @import("std");
const json = @import("json");
const normalize = @import("tool_schema_normalize.zig");
const tools_ = @import("tool_parse.zig");
const Streamer = @import("tool_stream.zig").Streamer;
const A = std.mem.Allocator;
const Value = json.Value;
fn parsed(a: A, text: []const u8) !Value {
    return (try json.parse(a, text)).ok;
}
fn canonical(a: A, value: Value) ![]const u8 {
    return json.stringify(a, value, .{ .compact = true });
}
fn scalar(a: A, kind: []const u8, input: []const u8, want: []const u8) !void {
    const schema = try parsed(a, try std.fmt.allocPrint(a, "{{\"type\":\"{s}\"}}", .{kind}));
    const got = try normalize.normalize(a, .{ .string = input }, schema);
    try std.testing.expectEqualStrings(want, try canonical(a, got));
    try std.testing.expectEqualStrings(want, try canonical(a, try normalize.normalize(a, got, schema)));
}

test "schema normalization: exact scalar values, overflow and precision refusal" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "0", "10", "-42", "9223372036854775807", "-9223372036854775808" }) |s| try scalar(a, "integer", s, s);
    try scalar(a, "boolean", "true", "true");
    try scalar(a, "boolean", "false", "false");
    try scalar(a, "null", "null", "null");
    try scalar(a, "number", "0.1", "0.1");
    try scalar(a, "number", "1.00", "1.0");
    try scalar(a, "number", "1e2", "100.0");
    for ([_][]const u8{ "10abc", " 10", "10 ", "01", "+10", "10.0", "-0", "9223372036854775808", "-9223372036854775809", "1e1000", "" }) |s|
        try scalar(a, "integer", s, try canonical(a, .{ .string = s }));
    for ([_][]const u8{ "NaN", "Infinity", "1e309", "1e-400", "9007199254740993.0", "0.100000000000000000000001" }) |s|
        try scalar(a, "number", s, try canonical(a, .{ .string = s }));
    try scalar(a, "boolean", "True", "\"True\"");
    try scalar(a, "string", "10", "\"10\"");
}

test "schema normalization: nested properties, unions, refs and refused schemas" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const schema = try parsed(a,
        \\{"$defs":{"N":{"type":"integer"}},"properties":{"n":{"type":"integer"},"o":{"type":"object","properties":{"yes":{"type":"boolean"}}},"xs":{"type":"array","items":{"type":"integer"}},"union":{"type":["integer","string"]},"snull":{"type":["string","null"]},"skeep":{"type":["string","null"]},"inull":{"type":["integer","null"]},"ref":{"$ref":"#/$defs/N"},"missing":{"$ref":"#/$defs/Missing","type":"integer"},"neg":{"not":{"type":"string"}}}}
    );
    const original = try parsed(a,
        \\{"n":"10","o":"{\"yes\":\"true\",\"unknown\":\"10\"}","xs":"[\"1\",2,\"3\"]","union":"10","snull":"null","skeep":"10","inull":"null","ref":"10","missing":"10","neg":"10","extra":"false"}
    );
    const got = try normalize.normalize(a, original, schema);
    try std.testing.expectEqualStrings("{\"n\":10,\"o\":{\"yes\":true,\"unknown\":\"10\"},\"xs\":[1,2,3],\"union\":10,\"snull\":null,\"skeep\":\"10\",\"inull\":null,\"ref\":10,\"missing\":\"10\",\"neg\":\"10\",\"extra\":\"false\"}", try canonical(a, got));
    try std.testing.expectEqualStrings("10", original.get("n").?.string);
    for ([_][]const u8{ "{\"x\":1,\"x\":2}", "{\"n\":9223372036854775808}", "{\"n\":1e400}", "{\"n\":0.100000000000000000000001}", "{\"n\":1" }) |s|
        try scalar(a, "object", s, try canonical(a, .{ .string = s }));
    const valid = try parsed(a, "{\"n\":12,\"o\":{\"yes\":false},\"xs\":[1,2]}");
    try std.testing.expectEqualStrings(try canonical(a, valid), try canonical(a, try normalize.normalize(a, valid, schema)));
}

test "schema normalization: depth, text and node budgets leave the original argument intact" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const deep = "[[[[[[[[[[[[[[[[[0]]]]]]]]]]]]]]]]]";
    try scalar(a, "array", deep, try canonical(a, .{ .string = deep }));
    const long = try a.alloc(u8, 65537);
    @memset(long, '1');
    try scalar(a, "integer", long, try canonical(a, .{ .string = long }));
    const nodes = try a.alloc(Value, 4097);
    @memset(nodes, .{ .string = "1" });
    const value: Value = .{ .array = nodes };
    try std.testing.expectEqualStrings(try canonical(a, value), try canonical(a, try normalize.normalize(a, value, try parsed(a, "{\"type\":\"array\",\"items\":{\"type\":\"integer\"}}"))));
}

pub fn offered(a: A, on: bool) ![]Value {
    const tools = (try parsed(a,
        \\[{"type":"function","function":{"name":"lookup","x-tensorfold-normalize-arguments":true,"parameters":{"properties":{"n":{"type":"integer"},"yes":{"type":"boolean"},"xs":{"type":"array","items":{"type":"integer"}}}}}}]
    )).array;
    try tools[0].get("function").?.object.put(a, normalize.option, .{ .bool = on });
    return tools;
}
pub const payload = "{\"name\":\"lookup\",\"arguments\":{\"n\":\"10\",\"yes\":\"true\",\"xs\":\"[\\\"1\\\",2]\"}}";
pub const expected = "{\"n\":10,\"yes\":true,\"xs\":[1,2]}";

fn parity(a: A, tools: []const Value, text: []const u8, expected_args: []const u8) !void {
    const final = try tools_.parse(a, text, tools, null);
    const args = final.calls.?[0].get("function").?.get("arguments").?.string;
    try std.testing.expectEqualStrings(expected_args, try canonical(a, try parsed(a, args)));
    for (0..text.len + 1) |cut| {
        var stream = try Streamer.init(a, tools);
        var deltas: std.ArrayList(Value) = .empty;
        try stream.feed(text[0..cut], &deltas);
        try stream.feed(text, &deltas);
        try stream.finish(text, &deltas);
        var sent: std.ArrayList(u8) = .empty;
        for (deltas.items) |d| if (d.get("tool_calls")) |calls| for (calls.array) |call| {
            if (call.get("function")) |f| if (f.get("arguments")) |s| try sent.appendSlice(a, s.string);
        };
        try std.testing.expectEqualStrings(expected_args, try canonical(a, try parsed(a, sent.items)));
    }
}

test "schema normalization: JSON and typed XML streaming agrees at every byte boundary" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try offered(a, true);
    try parity(a, tools, "<tool_call>" ++ payload ++ "</tool_call>", expected);
    try parity(a, tools, "<tool_call><function=lookup><parameter=n>10</parameter><parameter=yes>true</parameter><parameter=xs>[\"1\",2]</parameter></function></tool_call>", expected);
    const legacy = "{\"n\":\"10\",\"yes\":\"true\",\"xs\":\"[\\\"1\\\",2]\"}";
    try parity(a, try offered(a, false), "<tool_call>" ++ payload ++ "</tool_call>", legacy);
    const flat = try offered(a, true);
    flat[0] = flat[0].get("function").?;
    try parity(a, flat, "<tool_call>" ++ payload ++ "</tool_call>", expected);
    const bare = try tools_.parse(a, payload, tools, null);
    try std.testing.expectEqualStrings(expected, try canonical(a, try parsed(a, bare.calls.?[0].get("function").?.get("arguments").?.string)));
    const prose = try tools_.parse(a, "ordinary answer 10 true", tools, null);
    try std.testing.expectEqualStrings("ordinary answer 10 true", prose.content);
}

fn lookup(a: A, parameters: []const u8, on: bool) ![]Value {
    const text = try std.fmt.allocPrint(a, "[{{\"type\":\"function\",\"function\":{{\"name\":\"lookup\",\"x-tensorfold-normalize-arguments\":{s},\"parameters\":{s}}}}}]", .{ if (on) "true" else "false", parameters });
    return (try parsed(a, text)).array;
}

test "schema normalization: refused roots stay untouched while union/ref roots normalize in XML and JSON" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const count = "\"properties\":{\"count\":{\"type\":\"integer\"}}";
    const xml = "<tool_call><function=lookup><parameter=count>10</parameter></function></tool_call>";
    const whole = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"count\":\"10\"}}</tool_call>";
    for ([_][]const u8{
        "{\"not\":{\"type\":\"null\"}," ++ count ++ "}",
        "{\"if\":{\"type\":\"object\"},\"then\":{\"type\":\"object\"}," ++ count ++ "}",
        "{\"$ref\":\"#/$defs/missing\"," ++ count ++ "}",
        "{\"$ref\":\"#/$defs/loop\",\"$defs\":{\"loop\":{\"$ref\":\"#/$defs/loop\"}}," ++ count ++ "}",
        "{\"allOf\":[{\"type\":\"object\"},{\"type\":\"array\"}]," ++ count ++ "}",
        "{\"type\":\"string\"," ++ count ++ "}",
    }) |root| {
        const on = try lookup(a, root, true);
        try parity(a, on, xml, "{\"count\":\"10\"}");
        try parity(a, on, whole, "{\"count\":\"10\"}");
    }
    for ([_][]const u8{
        "{\"type\":\"object\"," ++ count ++ "}",
        "{\"type\":[\"object\",\"null\"]," ++ count ++ "}",
        "{\"anyOf\":[{\"type\":\"object\"}]," ++ count ++ "}",
        "{\"oneOf\":[{\"type\":\"object\"}]," ++ count ++ "}",
        "{\"allOf\":[{\"type\":\"object\"}]," ++ count ++ "}",
        "{\"$ref\":\"#/$defs/args\",\"$defs\":{\"args\":{\"type\":\"object\"}}," ++ count ++ "}",
    }) |root| {
        const on = try lookup(a, root, true);
        try parity(a, on, xml, "{\"count\":10}");
        try parity(a, on, whole, "{\"count\":10}");
    }
    const legacy = try lookup(a, "{\"type\":[\"object\",\"null\"]," ++ count ++ "}", false);
    try parity(a, legacy, xml, "{\"count\":10}");
    try parity(a, legacy, whole, "{\"count\":\"10\"}");
}

test "schema normalization: tuple arrays stay as sent and are never coerced through items" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tuple = "{\"type\":\"array\",\"prefixItems\":[{\"type\":\"string\"}],\"items\":{\"type\":\"integer\"}}";
    const sent = try parsed(a, "[\"10\",\"20\"]");
    const quoted: Value = .{ .string = "[\"10\",\"20\"]" };
    for ([_][]const u8{ tuple, "{\"type\":\"array\",\"items\":[{\"type\":\"string\"}],\"additionalItems\":{\"type\":\"integer\"}}", "{\"type\":\"array\",\"items\":[{\"type\":\"string\"},{\"type\":\"string\"}]}" }) |s| {
        const schema = try parsed(a, s);
        try std.testing.expectEqualStrings("[\"10\",\"20\"]", try canonical(a, try normalize.normalize(a, sent, schema)));
        try std.testing.expectEqualStrings("\"[\\\"10\\\",\\\"20\\\"]\"", try canonical(a, try normalize.normalize(a, quoted, schema)));
    }
    const on = try lookup(a, "{\"type\":\"object\",\"properties\":{\"xs\":" ++ tuple ++ "}}", true);
    const xml = "<tool_call><function=lookup><parameter=xs>[\"10\",\"20\"]</parameter></function></tool_call>";
    try parity(a, on, "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"xs\":[\"10\",\"20\"]}}</tool_call>", "{\"xs\":[\"10\",\"20\"]}");
    try parity(a, on, "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"xs\":\"[\\\"10\\\",\\\"20\\\"]\"}}</tool_call>", "{\"xs\":\"[\\\"10\\\",\\\"20\\\"]\"}");
    try parity(a, on, xml, "{\"xs\":\"[\\\"10\\\",\\\"20\\\"]\"}");
    const plain = try lookup(a, "{\"type\":\"object\",\"properties\":{\"xs\":{\"type\":\"array\",\"items\":{\"type\":\"integer\"}}}}", true);
    try parity(a, plain, xml, "{\"xs\":[10,20]}");
}

test "schema normalization: union, combinator, ref and nullable witnesses match in JSON and XML" {
    const witness = @import("tool_union_witness.zig");
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const suites = [_][]const witness.Case{
        &witness.nullable_cases,
        &witness.cases,
        &witness.quoted_cases,
        &witness.ref_cases,
        &witness.combined_cases,
        &witness.number_cases,
        &witness.keyword_cases,
        &witness.pointer_cases,
        &witness.unconstrained_cases,
    };
    for (suites) |suite| for (suite) |c| {
        const tools = try witness.toolsWithNormalize(a, c.schema, c.defs, true);
        const xml = try witness.reply(a, c.value);
        try parity(a, tools, xml, c.expected);
        const quoted_val = try canonical(a, .{ .string = c.value });
        const whole = try std.fmt.allocPrint(a, "<tool_call>{{\"name\":\"shell\",\"arguments\":{{\"request\":{s}}}}}</tool_call>", .{quoted_val});
        try parity(a, tools, whole, c.expected);
    };
}

test "schema normalization: nested ref/anyOf containers and large nullable strings beside siblings" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const schema = try parsed(a,
        \\{"$defs":{"Addr":{"type":"object","properties":{"zip":{"type":"integer"},"note":{"type":["string","null"]}}}},"type":"object","properties":{"addr":{"anyOf":[{"$ref":"#/$defs/Addr"},{"type":"null"}]},"nums":{"anyOf":[{"type":"array","items":{"type":"integer"}},{"type":"null"}]},"body":{"type":["string","null"]},"count":{"type":"integer"}}}
    );
    const big = try a.alloc(u8, 70000);
    @memset(big, 'x');
    const args = try json.newObject(a);
    try args.put(a, "addr", .{ .string = "{\"zip\":\"90210\",\"note\":\"null\"}" });
    try args.put(a, "nums", .{ .string = "[\"1\",2,\"3\"]" });
    try args.put(a, "body", .{ .string = big });
    try args.put(a, "count", .{ .string = "7" });
    const got = try normalize.normalize(a, .{ .object = args }, schema);
    try std.testing.expectEqualStrings("90210", got.get("addr").?.get("zip").?.int);
    try std.testing.expectEqual(Value.null, got.get("addr").?.get("note").?);
    try std.testing.expectEqualStrings("[1,2,3]", try canonical(a, got.get("nums").?));
    try std.testing.expectEqualStrings(big, got.get("body").?.string);
    try std.testing.expectEqualStrings("7", got.get("count").?.int);
}
