//! Schema guard tests: exact diagnostics for each kind, schema compile refusals, and agreement with the assembler.
const std = @import("std");
const sg = @import("schema_guard.zig");
const json = @import("json_value.zig");
const Assembler = @import("assembler.zig").Assembler;
const t = std.testing;
const gpa = t.allocator;

const weather =
    \\{"type":"object","description":"forecast","properties":{
    \\ "city":{"type":"string","title":"City"},
    \\ "days":{"type":"integer","enum":[1,3,7]},
    \\ "unit":{"type":"string","enum":["c","f"],"default":"c"},
    \\ "tags":{"type":"array","items":{"type":"string"}},
    \\ "opts":{"type":"object","properties":{"deep":{"type":["boolean","null"]}},"additionalProperties":false},
    \\ "meta":{}},
    \\ "required":["city","days"],"additionalProperties":false}
;

fn compiled(text: []const u8) !sg.Schema {
    var issue: sg.Issue = .{};
    return sg.compile(gpa, text, .{}, &issue);
}

fn expectRender(s: *const sg.Schema, args: []const u8, o: sg.CheckOptions, want: []const u8) !void {
    var r = try sg.check(gpa, s, args, o);
    defer r.deinit();
    const got = try r.render(gpa);
    defer gpa.free(got);
    try t.expectEqualStrings(want, got);
    try t.expectEqual(want.len == 0, r.ok());
}

test "valid arguments pass, whatever the number spelling" {
    var s = try compiled(weather);
    defer s.deinit();
    const good = [_][]const u8{
        "{\"city\":\"Paris\",\"days\":3}",
        "{\"city\":\"Paris\",\"days\":3.0,\"unit\":\"c\",\"tags\":[\"a\"],\"opts\":{\"deep\":null}," ++
            "\"meta\":[1,{\"x\":2}]}",
        " {\"days\":7e0,\"city\":\"\\u6771\\u4eac\",\"opts\":{},\"tags\":[]} ",
        "{\"city\":\"\",\"days\":0.1e1,\"opts\":{\"deep\":true}}",
    };
    for (good) |g| try expectRender(&s, g, .{}, "");
}

test "each finding kind with its exact path and text" {
    var s = try compiled(weather);
    defer s.deinit();
    try expectRender(&s,
        \\{"days":"3","unit":"k","tags":["a",2],"opts":{"deep":1,"x/y~z":0},"extra":true}
    , .{},
        \\missing_required at "/city": city
        \\type_mismatch at "/days": expected integer, got string
        \\enum_mismatch at "/unit": not one of 2 allowed values
        \\type_mismatch at "/tags/1": expected string, got integer
        \\type_mismatch at "/opts/deep": expected boolean or null, got integer
        \\unexpected_property at "/opts/x~1y~0z": x/y~z
        \\unexpected_property at "/extra": extra
        \\
    );
    try expectRender(&s, "{\"city\":1,\"days\":2.5}", .{},
        \\type_mismatch at "/city": expected string, got integer
        \\type_mismatch at "/days": expected integer, got number
        \\
    );
    try expectRender(&s, "{\"city\":\"x\",\"days\":2}", .{},
        \\enum_mismatch at "/days": not one of 3 allowed values
        \\
    );
    try expectRender(&s, "[1]", .{},
        \\type_mismatch at "": expected object, got array
        \\
    );
}

test "malformed and too deep arguments give one finding with the byte offset" {
    var s = try compiled(weather);
    defer s.deinit();
    const cases = [_][2][]const u8{
        .{ "{\"city\":", "malformed_json at \"\": UnexpectedEnd at byte 8\n" },
        .{ "", "malformed_json at \"\": UnexpectedEnd at byte 0\n" },
        .{ "1.", "malformed_json at \"\": UnexpectedEnd at byte 2\n" },
        .{ "{\"city\":\"a\",\"days\":1} {}", "malformed_json at \"\": TrailingBytes at byte 22\n" },
        .{ "{\"city\":\"a\",\"city\":\"b\"}", "malformed_json at \"\": DuplicateKey at byte 12\n" },
        .{ "{\"city\":\"\xc0\xaf\"}", "malformed_json at \"\": InvalidUtf8 at byte 9\n" },
        .{ "{\"city\":\"\\ud800\"}", "malformed_json at \"\": LoneSurrogate at byte 15\n" },
        .{ "{\"days\":01}", "malformed_json at \"\": BadNumber at byte 9\n" },
        .{ "{\"days\":nul}", "malformed_json at \"\": BadLiteral at byte 11\n" },
        .{ "{\"a\":[[[]]]}", "depth_exceeded at \"\": nesting deeper than 3 at byte 7\n" },
    };
    for (cases) |c| try expectRender(&s, c[0], .{ .max_depth = 3 }, c[1]);
    const bomb: [100_000]u8 = @splat('[');
    try expectRender(&s, &bomb, .{}, "depth_exceeded at \"\": nesting deeper than 64 at byte 64\n");
}

test "integer means a whole value; number takes integers too" {
    var s = try compiled("{\"properties\":{\"i\":{\"type\":\"integer\"},\"n\":{\"type\":\"number\"}}}");
    defer s.deinit();
    const ints = [_][]const u8{ "0", "-0", "1e400", "12.000", "0.5e1", "-3E+2", "123456789012345678901234567890" };
    for (ints) |x| {
        const args = try std.fmt.allocPrint(gpa, "{{\"i\":{s},\"n\":{s}}}", .{ x, x });
        defer gpa.free(args);
        try expectRender(&s, args, .{}, "");
    }
    const fracs = [_][]const u8{ "0.5", "1e-1", "-12.0001", "1.5E0" };
    for (fracs) |x| {
        const args = try std.fmt.allocPrint(gpa, "{{\"i\":{s},\"n\":{s}}}", .{ x, x });
        defer gpa.free(args);
        try expectRender(&s, args, .{}, "type_mismatch at \"/i\": expected integer, got number\n");
    }
    try expectRender(&s, "{\"n\":\"1\"}", .{}, "type_mismatch at \"/n\": expected number, got string\n");
}

test "enum compares JSON values: numbers by value, objects in any member order" {
    var s = try compiled("{\"enum\":[{\"a\":[1,2],\"b\":null},\"x\",null,false,-0.0]}");
    defer s.deinit();
    const good = [_][]const u8{ "{\"b\":null,\"a\":[1.0,2e0]}", "\"x\"", "null", "false", "0" };
    for (good) |g| try expectRender(&s, g, .{}, "");
    const bad = [_][]const u8{
        "{\"a\":[2,1],\"b\":null}", "{\"a\":[1,2]}", "{\"a\":[1,2],\"b\":null,\"c\":1}", "\"X\"", "true", "1e-400",
    };
    for (bad) |b| try expectRender(&s, b, .{}, "enum_mismatch at \"\": not one of 5 allowed values\n");
}

test "additionalProperties as a schema checks every undeclared member" {
    var s = try compiled("{\"properties\":{\"a\":{}},\"additionalProperties\":{\"type\":\"integer\"}}");
    defer s.deinit();
    const want = "type_mismatch at \"/c\": expected integer, got string\n";
    try expectRender(&s, "{\"a\":\"any\",\"b\":1,\"c\":\"no\"}", .{}, want);
}

test "findings past max_diagnostics are counted, not kept" {
    var s = try compiled("{\"additionalProperties\":false}");
    defer s.deinit();
    var args: std.ArrayList(u8) = .empty;
    defer args.deinit(gpa);
    try args.append(gpa, '{');
    for (0..40) |i| try args.print(gpa, "{s}\"k{d}\":{d}", .{ if (i == 0) "" else ",", i, i });
    try args.append(gpa, '}');
    var r = try sg.check(gpa, &s, args.items, .{ .max_diagnostics = 32 });
    defer r.deinit();
    try t.expectEqual(@as(usize, 32), r.diagnostics.len);
    try t.expectEqual(@as(u32, 8), r.dropped);
    try t.expectEqualStrings("/k31", r.diagnostics[31].path);
    const text = try r.render(gpa);
    defer gpa.free(text);
    try t.expect(std.mem.endsWith(u8, text, "unexpected_property at \"/k31\": k31\n... and 8 more\n"));
}

const Refusal = struct { schema: []const u8, err: sg.CompileError, path: []const u8, word: []const u8 };

const refusals = [_]Refusal{
    .{
        .schema = "{\"properties\":{\"a\":{\"anyOf\":[]}}}",
        .err = error.SchemaUnsupported,
        .path = "/properties/a/anyOf",
        .word = "anyOf",
    },
    .{ .schema = "{\"minimum\":1}", .err = error.SchemaUnsupported, .path = "/minimum", .word = "minimum" },
    .{ .schema = "{\"items\":[{}]}", .err = error.SchemaUnsupported, .path = "/items", .word = "items" },
    .{ .schema = "false", .err = error.SchemaUnsupported, .path = "", .word = "false" },
    .{ .schema = "{\"type\":\"int\"}", .err = error.SchemaInvalid, .path = "/type", .word = "int" },
    .{ .schema = "{\"type\":[]}", .err = error.SchemaInvalid, .path = "/type", .word = "type" },
    .{ .schema = "{\"type\":[\"null\",\"null\"]}", .err = error.SchemaInvalid, .path = "/type", .word = "null" },
    .{ .schema = "{\"type\":3}", .err = error.SchemaInvalid, .path = "/type", .word = "type" },
    .{ .schema = "{\"required\":\"a\"}", .err = error.SchemaInvalid, .path = "/required", .word = "required" },
    .{ .schema = "{\"required\":[\"a\",\"a\"]}", .err = error.SchemaInvalid, .path = "/required", .word = "a" },
    .{ .schema = "{\"required\":[1]}", .err = error.SchemaInvalid, .path = "/required", .word = "required" },
    .{ .schema = "{\"properties\":[]}", .err = error.SchemaInvalid, .path = "/properties", .word = "properties" },
    .{
        .schema = "{\"properties\":{\"a~b\":3}}",
        .err = error.SchemaInvalid,
        .path = "/properties/a~0b",
        .word = "schema",
    },
    .{ .schema = "{\"enum\":[]}", .err = error.SchemaInvalid, .path = "/enum", .word = "enum" },
    .{
        .schema = "{\"additionalProperties\":1}",
        .err = error.SchemaInvalid,
        .path = "/additionalProperties",
        .word = "additionalProperties",
    },
    .{ .schema = "{\"type\":\"object\",}", .err = error.SchemaMalformed, .path = "", .word = "UnexpectedByte" },
    .{
        .schema = "{\"type\":\"string\",\"type\":\"null\"}",
        .err = error.SchemaMalformed,
        .path = "",
        .word = "DuplicateKey",
    },
};

test "schemas the guard cannot check exactly are refused with the keyword and path" {
    for (refusals) |r| {
        var issue: sg.Issue = .{};
        try t.expectError(r.err, sg.compile(gpa, r.schema, .{}, &issue));
        try t.expectEqualStrings(r.path, issue.path());
        try t.expectEqualStrings(r.word, issue.word());
    }
    var issue: sg.Issue = .{};
    var s = try sg.compile(gpa, "{\"minimum\":1,\"type\":\"integer\"}", .{ .unknown_keywords = .ignore }, &issue);
    defer s.deinit();
    try expectRender(&s, "5", .{}, "");
    try expectRender(&s, "true", .{}, "type_mismatch at \"\": expected integer, got boolean\n");
    var any = try compiled("true");
    defer any.deinit();
    try expectRender(&any, "[{\"x\":null}]", .{}, "");
}

test "schema nesting is bounded" {
    var deep: std.ArrayList(u8) = .empty;
    defer deep.deinit(gpa);
    for (0..40) |_| try deep.appendSlice(gpa, "{\"items\":");
    try deep.appendSlice(gpa, "{}");
    for (0..40) |_| try deep.append(gpa, '}');
    var issue: sg.Issue = .{};
    try t.expectError(error.SchemaTooDeep, sg.compile(gpa, deep.items, .{}, &issue));
    try t.expectEqual(@as(usize, 128), issue.path().len);
    try t.expect(std.mem.startsWith(u8, issue.path(), "/items/items/items"));
    try t.expectError(error.SchemaTooDeep, sg.compile(gpa, deep.items, .{ .max_depth = 40 }, &issue));
    var ok = try sg.compile(gpa, deep.items, .{ .max_depth = 41 }, &issue);
    ok.deinit();
}

test "tools: checks by name, refuses a duplicate name and flags an unknown one" {
    var tools = sg.Tools.init(gpa);
    defer tools.deinit();
    var issue: sg.Issue = .{};
    try tools.add("get_weather_forecast", weather, .{}, &issue);
    try tools.add("echo", "{\"type\":\"object\",\"required\":[\"text\"]}", .{}, &issue);
    try t.expectError(error.DuplicateTool, tools.add("echo", "{}", .{}, &issue));
    try t.expectError(error.SchemaInvalid, tools.add("bad", "{\"type\":\"x\"}", .{}, &issue));
    const framing: @import("assembler.zig").Framing = .{
        .tagged = .{ .open = "<tool_call>", .close = "</tool_call>" },
    };
    var a = try Assembler.init(gpa, .{ .framing = framing });
    defer a.deinit();
    const stream = "ok <tool_call>[{\"name\":\"get_weather_forecast\"," ++
        "\"arguments\":{\"city\":\"Oslo\",\"days\":7}}," ++
        "{\"name\":\"echo\",\"arguments\":{\"txt\":1}},{\"name\":\"rm\",\"arguments\":{}}]</tool_call>";
    for (stream) |b| try a.feed(&.{b});
    try a.finish();
    const want = [_][]const u8{ "", "missing_required at \"/text\": text\n", "unknown_tool at \"\": rm\n" };
    for (a.calls.items, want) |c, w| {
        var r = try tools.check(c.name, c.arguments, .{});
        defer r.deinit();
        const got = try r.render(gpa);
        defer gpa.free(got);
        try t.expectEqualStrings(w, got);
    }
}

fn mutate(r: std.Random, buf: []u8) void {
    const alphabet = "{}[],:\"\\ 01-.eEtrufalsn\xc3\xa9\x80\xff/u";
    for (0..r.intRangeAtMost(usize, 1, 3)) |_| {
        buf[r.uintLessThan(usize, buf.len)] = alphabet[r.uintLessThan(usize, alphabet.len)];
    }
}

test "the assembler and the guard's parser accept the same argument texts" {
    const seed = "{\"a\":[1,-2.5e3,true,false,null,{\"b\":\"\\u00e9\\n\xc3\xa9\"}],\"c\":{},\"d\":[[0]]}";
    var prng = std.Random.DefaultPrng.init(41);
    var accepted: usize = 0;
    var duplicates: usize = 0;
    for (0..20_000) |_| {
        var buf = seed.*;
        mutate(prng.random(), &buf);
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        var fail: json.Failure = undefined;
        const parsed = if (json.parse(arena.allocator(), &buf, 4, &fail)) |_| true else |_| false;
        if (!parsed and fail.err == error.DuplicateKey) {
            duplicates += 1;
            continue;
        }
        var a = try Assembler.init(gpa, .{ .max_depth = 4 });
        defer a.deinit();
        const framed = try std.mem.concat(gpa, u8, &.{ "{\"name\":\"f\",\"arguments\":", &buf, "}" });
        defer gpa.free(framed);
        const streamed = if (a.feed(framed)) |_| true else |_| false;
        const body = std.mem.trimEnd(u8, &buf, " ");
        const whole = streamed and a.calls.items.len == 1 and std.mem.eql(u8, a.calls.items[0].arguments, body);
        try t.expectEqual(parsed and buf[0] == '{', whole);
        if (whole) accepted += 1;
    }
    try t.expect(accepted > 500 and accepted < 19_000);
    try t.expect(duplicates > 0 and duplicates < 1_000);
}

fn compileAndCheck(a: std.mem.Allocator) !void {
    var issue: sg.Issue = .{};
    var s = try sg.compile(a, weather, .{}, &issue);
    defer s.deinit();
    var r = try sg.check(a, &s, "{\"days\":\"3\",\"tags\":[\"a\",2],\"extra\":true}", .{});
    defer r.deinit();
    try t.expectEqual(@as(usize, 4), r.diagnostics.len);
    const text = try r.render(a);
    a.free(text);
}

test "every allocation failure in compile, check and render returns OutOfMemory without leaks" {
    try t.checkAllAllocationFailures(gpa, compileAndCheck, .{});
}
