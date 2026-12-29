//! Scaling, literal admission, and GLM whole/streaming round-trip tests for Hy4-flash native tool grammars.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const errors = @import("errors.zig");
const hf_hy4 = @import("hf_hy4.zig");
const mt = @import("model_text.zig");
const Server = @import("server.zig").Server;
const hy4 = @import("tool_grammar_hy4.zig");
const tool_grammar = @import("tool_grammar.zig");
const tool_parse = @import("tool_parse.zig");
const Streamer = @import("tool_stream.zig").Streamer;
const Value = json.Value;
const Allocator = std.mem.Allocator;

const Stub = struct {
    fn engine(s: *Stub) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .name = "hy4" };
    }
    fn submit(_: *anyopaque, _: api.Id, _: *const api.Request, _: api.Sink) api.SubmitError!void {
        unreachable;
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

const Compile = struct {
    fn compiler(c: *Compile) api.grammar.Compiler {
        var out: api.grammar.Compiler = undefined;
        out.h = c;
        out.words = 4;
        out.f.compile = compile;
        out.f.free = free;
        out.f.close = free;
        return out;
    }
    fn compile(ptr: *anyopaque, _: c_int, _: [*]const u8, _: usize, _: [*]u8, _: usize) callconv(.c) ?*anyopaque {
        return ptr;
    }
    fn free(_: *anyopaque) callconv(.c) void {}
};

const Hy4Text = struct {
    fn text(t: *Hy4Text) mt.Text {
        return .{ .ctx = t, .vtable = &.{
            .encode = encode,
            .decode = decode,
            .token_id = tokenId,
            .token_string = tokenString,
            .vocab_size = vocab,
            .eos_ids = eos,
            .render = render,
            .template_source = source,
        } };
    }
    fn encode(_: *anyopaque, a: Allocator, s: []const u8, _: bool) mt.Error![]u32 {
        const ids = try a.alloc(u32, s.len);
        for (s, ids) |ch, *id| id.* = if (ch == '\n') 95 else @as(u32, ch) - 32;
        return ids;
    }
    fn decode(_: *anyopaque, a: Allocator, ids: []const u32) Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        for (ids) |id| if (id < 95) try out.append(a, @intCast(id + 32)) else if (id == 95) try out.append(a, '\n');
        return out.toOwnedSlice(a);
    }
    fn tokenId(_: *anyopaque, piece: []const u8) ?u32 {
        return if (std.mem.endsWith(u8, piece, ":opensource>")) 96 else null;
    }
    fn tokenString(_: *anyopaque, a: Allocator, id: u32) Allocator.Error![]u8 {
        return decode(undefined, a, &.{id});
    }
    fn vocab(_: *anyopaque) u32 {
        return 128;
    }
    fn eos(_: *anyopaque) []const u32 {
        return &.{96};
    }
    fn source(_: *anyopaque) []const u8 {
        return "";
    }
    fn render(_: *anyopaque, a: Allocator, _: Value, _: mt.RenderOptions, _: *[]const u8) mt.Error!mt.Rendered {
        return .{ .text = try a.dupe(u8, "<tool_call>tfprobe_fn<arg_key>tfprobe_k</arg_key><arg_value>v</arg_value></tool_call>") };
    }
};

fn fullyRequiredTool(a: Allocator, count: usize) ![]const Value {
    var buf: std.ArrayList(u8) = .empty;
    try buf.appendSlice(a, "[{\"type\":\"function\",\"function\":{\"name\":\"bulk\",\"strict\":true,\"parameters\":{\"type\":\"object\",\"additionalProperties\":false,\"properties\":{");
    for (0..count) |i| try buf.print(a, "{s}\"p{d}\":{{\"type\":\"integer\"}}", .{ if (i > 0) "," else "", i });
    try buf.appendSlice(a, "},\"required\":[");
    for (0..count) |i| try buf.print(a, "{s}\"p{d}\"", .{ if (i > 0) "," else "", i });
    try buf.appendSlice(a, "]}}}]");
    return (try json.parse(a, buf.items)).ok.array;
}

fn streamedArgs(a: Allocator, tools: []const Value, text: []const u8, by_byte: bool) !struct { name: []const u8, args: []const u8 } {
    var s = try Streamer.init(a, tools);
    var deltas: std.ArrayList(Value) = .empty;
    if (by_byte) {
        for (1..text.len + 1) |n| try s.feed(text[0..n], &deltas);
    } else {
        try s.feed(text, &deltas);
    }
    try s.finish(text, &deltas);
    var name: []const u8 = "";
    var args: std.ArrayList(u8) = .empty;
    var headers: usize = 0;
    for (deltas.items) |delta| for (delta.get("tool_calls").?.array) |one| {
        const f = one.get("function").?;
        if (one.get("id") != null) {
            headers += 1;
            name = f.strField("name").?;
        }
        try args.appendSlice(a, f.strField("arguments").?);
    };
    try std.testing.expectEqual(@as(usize, 1), headers);
    return .{ .name = name, .args = args.items };
}

test "required tools: Hy4-flash required-key lookup scales linearly on large fully-required schemas" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Linear step count: one pass to index `required`, one O(1) lookup per property (2 * N steps).
    for ([_]usize{ 256, 4096 }) |n| {
        const tools = try fullyRequiredTool(a, n);
        hy4.TestHooks.required_steps = 0;
        const built = (try hy4.build(a, tools, false)).?;
        try std.testing.expectEqual(2 * n, hy4.TestHooks.required_steps);
        try std.testing.expect(std.mem.indexOf(u8, built, "\"value\":\"\"") == null);
        try std.testing.expect(std.mem.indexOf(u8, built, hy4.key_open ++ "p0" ++ hy4.key_close) != null);
    }

    // Optional properties keep the empty branch while required properties do not.
    const mixed = (try json.parse(a,
        \\[{"type":"function","function":{"name":"mix","parameters":{"type":"object","properties":{"req":{"type":"integer"},"opt":{"type":"string"}},"required":["req"]}}}]
    )).ok.array;
    hy4.TestHooks.required_steps = 0;
    const mixed_text = (try hy4.build(a, mixed, false)).?;
    try std.testing.expectEqual(@as(usize, 3), hy4.TestHooks.required_steps);
    try std.testing.expect(std.mem.indexOf(u8, mixed_text, "\"value\":\"\"") != null);

    // Oversized fully-required schema is refused by fits() before grammar compilation with linear work.
    var stub: Stub = .{};
    var compile: Compile = .{};
    var compiler = compile.compiler();
    var text: Hy4Text = .{};
    const srv = try Server.init(std.testing.allocator, std.testing.io, stub.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"} }, null);
    defer srv.deinit();
    srv.info.structures = true;
    srv.grammars = &compiler;
    const huge = try fullyRequiredTool(a, 4096);
    var cx: errors.Cx = .{ .a = a };
    hy4.TestHooks.required_steps = 0;
    try std.testing.expectError(error.Refused, tool_grammar.structure(srv, &cx, huge, false, false));
    try std.testing.expectEqual(@as(u16, 400), cx.status());
    try std.testing.expectEqual(@as(usize, 2 * 4096), hy4.TestHooks.required_steps);
    try std.testing.expect(std.mem.indexOf(u8, cx.message, "more than the 512 KiB") != null);
}

test "required tools: Hy4-flash rejects literals altered by GLM parser or marker normalization" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    // Exact control: property "count " with integer type is trimmed to "count" and stringified by GLM readers.
    const padded_key = (try json.parse(a,
        \\[{"type":"function","function":{"name":"tally","strict":true,"parameters":{"type":"object","additionalProperties":false,"properties":{"count ":{"type":"integer"}},"required":["count "]}}}]
    )).ok.array;
    try std.testing.expect((try hy4.build(a, padded_key, false)) == null);
    try std.testing.expect((try hy4.optional(a, padded_key, true, false)) == null);
    try std.testing.expect((try hy4.optional(a, padded_key, false, false)) == null);

    // Confirm server fallback picks canonical JSON rather than ASCII glm_xml, preserving key and integer type.
    var stub: Stub = .{};
    var compile: Compile = .{};
    var compiler = compile.compiler();
    var text: Hy4Text = .{};
    const srv = try Server.init(std.testing.allocator, std.testing.io, stub.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"} }, null);
    defer srv.deinit();
    srv.info.structures = true;
    srv.grammars = &compiler;
    var cx: errors.Cx = .{ .a = a };
    const st_req = try tool_grammar.structure(srv, &cx, padded_key, false, false);
    try std.testing.expect(std.mem.indexOf(u8, st_req.text, hy4.calls_open) == null);
    try std.testing.expect(std.mem.indexOf(u8, st_req.text, "glm_xml") == null);
    try std.testing.expect(std.mem.indexOf(u8, st_req.text, "\"style\":\"json\"") != null);
    const st_opt = (try tool_grammar.optionalStructure(srv, &cx, padded_key, false, false, false)).?;
    try std.testing.expect(std.mem.indexOf(u8, st_opt.text, "glm_xml") == null);
    try std.testing.expect(std.mem.indexOf(u8, st_opt.text, "\"style\":\"json\"") != null);

    // Verify canonical JSON fallback round-trips "count ": 42 identically in whole and streaming readers.
    const fallback_reply = "<tool_call>{\"name\":\"tally\",\"arguments\":{\"count \":42}}</tool_call>";
    const whole_fb = (try tool_parse.parse(a, fallback_reply, padded_key, null)).calls.?;
    try std.testing.expectEqualStrings("{\"count \":42}", whole_fb[0].get("function").?.strField("arguments").?);
    const stream_fb = try streamedArgs(a, padded_key, fallback_reply, true);
    try std.testing.expectEqualStrings("tally", stream_fb.name);
    try std.testing.expectEqualStrings("{\"count \":42}", stream_fb.args);

    // Invalid property names: leading/trailing ASCII or Unicode whitespace, :opensource> markers, GLM tags.
    const bad_prop_keys = [_][]const u8{
        "count ",                " count",          "\tcount",        "count\n",
        "count\u{a0}",           "\u{3000}count",   " ",              "a<think:opensource>",
        "a<arg_key:opensource>", "a</arg_key>b",    "a</ARG_KEY>b",   "a<arg_key>b",
        "a<arg_value>b",         "a</arg_value>b",  "a</tool_call>b", "a</TOOL_CALL>b",
        "a<tool_call>b",         "a<parameter=x>b",
    };
    for (bad_prop_keys) |k| {
        const spec = try std.fmt.allocPrint(a, "[{{\"type\":\"function\",\"function\":{{\"name\":\"f\",\"parameters\":{{\"type\":\"object\",\"properties\":{{{f}:{{\"type\":\"integer\"}}}},\"required\":[{f}]}}}}}}]", .{ std.json.fmt(k, .{}), std.json.fmt(k, .{}) });
        const tools = (try json.parse(a, spec)).ok.array;
        try std.testing.expect((try hy4.build(a, tools, false)) == null);
    }

    // Invalid string enum literals: :opensource> markers or GLM/envelope tags in any case.
    const bad_enums = [_][]const u8{
        "<think:opensource>", "a<tool_calls:opensource>b", "a</arg_value:opensource>b",
        "a</arg_value>b",     "a</ARG_VALUE>b",            "a<arg_key>b",
        "a</arg_key>b",       "a</tool_call>b",            "a</TOOL_CALL>b",
        "a<tool_call>b",      "a<arg_value>b",             "a<parameter=x>b",
    };
    for (bad_enums) |ev| {
        const spec = try std.fmt.allocPrint(a, "[{{\"type\":\"function\",\"function\":{{\"name\":\"f\",\"parameters\":{{\"type\":\"object\",\"properties\":{{\"mode\":{{\"type\":\"string\",\"enum\":[{f}]}}}},\"required\":[\"mode\"]}}}}}}]", .{std.json.fmt(ev, .{})});
        const tools = (try json.parse(a, spec)).ok.array;
        try std.testing.expect((try hy4.build(a, tools, false)) == null);
    }

    // Invalid tool names: Unicode whitespace, angle brackets/newlines/code fences, JSON/Gemma leads, JSON values.
    const bad_names = [_][]const u8{
        "lookup\u{a0}", "bad<name", "bad>name", "a\nb", "call:foo", ":foo", "{foo}",
        "[foo]",        "true",     "false",    "null", "123",      "NaN",  "Infinity",
        "foo`bar",      "foo~bar",
    };
    for (bad_names) |name| {
        const spec = try std.fmt.allocPrint(a, "[{{\"type\":\"function\",\"function\":{{\"name\":{f},\"parameters\":{{\"type\":\"object\",\"properties\":{{}}}}}}}}]", .{std.json.fmt(name, .{})});
        const tools = (try json.parse(a, spec)).ok.array;
        try std.testing.expect((try hy4.build(a, tools, false)) == null);
        try std.testing.expect((try hy4.optional(a, tools, false, false)) == null);
    }

    // Unsafe nested JSON schema literals, isolated $ref, custom tools, and normalize-arguments opt-in.
    const other_fallbacks = [_][]const u8{
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"properties\":{\"xs\":{\"type\":\"array\",\"items\":{\"type\":\"string\",\"enum\":[\"</arg_value>\"]}}}}}}]",
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"properties\":{\"o\":{\"type\":\"object\",\"properties\":{\"<arg_key>\":{\"type\":\"string\"}}}}}}}]",
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\",\"properties\":{\"o\":{\"type\":\"object\",\"$ref\":\"#/$defs/x\"}}}}}]",
        "[{\"type\":\"custom\",\"name\":\"run_code\"}]",
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"x-tensorfold-normalize-arguments\":true,\"parameters\":{\"type\":\"object\",\"properties\":{\"n\":{\"type\":\"integer\"}}}}}]",
    };
    for (other_fallbacks) |spec| {
        const tools = (try json.parse(a, spec)).ok.array;
        try std.testing.expect((try hy4.build(a, tools, false)) == null);
    }
}

test "auto tools: Hy4-flash admitted literals round-trip identically through whole and streaming GLM readers" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const spec =
        \\[{"type":"function","function":{"name":"submit_order","strict":true,"parameters":{"type":"object","additionalProperties":false,"properties":{
        \\"my key":{"type":"integer"},
        \\"a\"b":{"type":"string","enum":[" foo ","\nbar\n","42","true",""]},
        \\"meta":{"type":"object","properties":{"count ":{"type":"integer"}},"required":["count "]},
        \\"flag":{"type":"boolean"},
        \\"":{"type":"string","enum":["a < b & c > d"]}
        \\},"required":["my key","a\"b","meta","flag",""]}}}]
    ;
    const tools = (try json.parse(a, spec)).ok.array;
    try std.testing.expect((try hy4.build(a, tools, false)) != null);
    try std.testing.expect((try hy4.optional(a, tools, false, false)) != null);

    const native_reply =
        hy4.calls_open ++
        hy4.call_open ++ "submit_order" ++
        hy4.key_open ++ "my key" ++ hy4.key_close ++ hy4.val_open ++ "7" ++ hy4.val_close ++
        hy4.key_open ++ "a\"b" ++ hy4.key_close ++ hy4.val_open ++ " foo " ++ hy4.val_close ++
        hy4.key_open ++ "meta" ++ hy4.key_close ++ hy4.val_open ++ "{\"count \":42}" ++ hy4.val_close ++
        hy4.key_open ++ "flag" ++ hy4.key_close ++ hy4.val_open ++ "true" ++ hy4.val_close ++
        hy4.key_open ++ "" ++ hy4.key_close ++ hy4.val_open ++ "a < b & c > d" ++ hy4.val_close ++
        hy4.call_close ++ hy4.calls_close;

    const decoded = try hf_hy4.decode(a, try a.dupe(u8, native_reply));
    const whole = (try tool_parse.parse(a, decoded, tools, null)).calls.?;
    try std.testing.expectEqual(@as(usize, 1), whole.len);
    const want_name = whole[0].get("function").?.strField("name").?;
    const want_args = whole[0].get("function").?.strField("arguments").?;
    try std.testing.expectEqualStrings("submit_order", want_name);
    const expected_json = "{\"my key\":7,\"a\\\"b\":\" foo \",\"meta\":{\"count \":42},\"flag\":true,\"\":\"a < b & c > d\"}";
    try std.testing.expectEqualStrings(expected_json, want_args);

    for ([_]bool{ false, true }) |by_byte| {
        const got = try streamedArgs(a, tools, decoded, by_byte);
        try std.testing.expectEqualStrings(want_name, got.name);
        try std.testing.expectEqualStrings(want_args, got.args);
    }
}

test "required tools: Hy4-flash rejects case-colliding offered tool names with distinct schemas" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const colliding = (try json.parse(a,
        \\[{"type":"function","function":{"name":"Count","strict":true,"parameters":{"type":"object","additionalProperties":false,"properties":{"n":{"type":"integer"}},"required":["n"]}}},{"type":"function","function":{"name":"count","parameters":{"type":"object","additionalProperties":false,"properties":{"n":{"type":"string"}},"required":["n"]}}}]
    )).ok.array;

    // Negative control: under GLM XML with both offered, `count`'s string schema overwrites `Count`'s integer.
    const native_count_call =
        hy4.calls_open ++
        hy4.call_open ++ "Count" ++
        hy4.key_open ++ "n" ++ hy4.key_close ++ hy4.val_open ++ "7" ++ hy4.val_close ++
        hy4.call_close ++ hy4.calls_close;
    const decoded_xml = try hf_hy4.decode(a, try a.dupe(u8, native_count_call));
    const single_whole = (try tool_parse.parse(a, decoded_xml, colliding[0..1], null)).calls.?;
    try std.testing.expectEqualStrings("Count", single_whole[0].get("function").?.strField("name").?);
    try std.testing.expectEqualStrings("{\"n\":7}", single_whole[0].get("function").?.strField("arguments").?);
    const colliding_xml = (try tool_parse.parse(a, decoded_xml, colliding, null)).calls.?;
    try std.testing.expectEqualStrings("{\"n\":\"7\"}", colliding_xml[0].get("function").?.strField("arguments").?);
    const colliding_stream = try streamedArgs(a, colliding, decoded_xml, true);
    try std.testing.expectEqualStrings("{\"n\":\"7\"}", colliding_stream.args);

    // Native Hy4 grammar rejects case-colliding and exact-duplicate offered tool names across all modes.
    try std.testing.expect((try hy4.build(a, colliding, false)) == null);
    try std.testing.expect((try hy4.build(a, colliding, true)) == null);
    try std.testing.expect((try hy4.optional(a, colliding, true, false)) == null);
    try std.testing.expect((try hy4.optional(a, colliding, false, false)) == null);
    try std.testing.expect((try hy4.optional(a, colliding, false, true)) == null);

    const dup = (try json.parse(a,
        \\[{"type":"function","function":{"name":"count","parameters":{"type":"object","properties":{"n":{"type":"integer"}}}}},{"type":"function","function":{"name":"count","parameters":{"type":"object","properties":{"n":{"type":"string"}}}}}]
    )).ok.array;
    try std.testing.expect((try hy4.build(a, dup, false)) == null);
    try std.testing.expect((try hy4.build(a, colliding[0..1], false)) != null);
    try std.testing.expect((try hy4.optional(a, colliding[0..1], false, false)) != null);

    // Server fallback picks canonical JSON rather than ASCII glm_xml and omits native draftHint.
    var stub: Stub = .{};
    var compile: Compile = .{};
    var compiler = compile.compiler();
    var text: Hy4Text = .{};
    const srv = try Server.init(std.testing.allocator, std.testing.io, stub.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"} }, null);
    defer srv.deinit();
    srv.info.structures = true;
    srv.grammars = &compiler;
    var cx: errors.Cx = .{ .a = a };
    const st_req = try tool_grammar.structure(srv, &cx, colliding, false, false);
    try std.testing.expect(std.mem.indexOf(u8, st_req.text, hy4.calls_open) == null);
    try std.testing.expect(std.mem.indexOf(u8, st_req.text, "glm_xml") == null);
    try std.testing.expect(std.mem.indexOf(u8, st_req.text, "\"style\":\"json\"") != null);
    const st_opt = (try tool_grammar.optionalStructure(srv, &cx, colliding, false, false, false)).?;
    try std.testing.expect(std.mem.indexOf(u8, st_opt.text, "glm_xml") == null);
    try std.testing.expect(std.mem.indexOf(u8, st_opt.text, "\"style\":\"json\"") != null);
    try std.testing.expect((try tool_grammar.draftHint(srv, &cx, colliding, &compiler)) == null);

    // Canonical JSON fallback preserves integer `7` in both whole and byte-streamed parsers.
    const fb_reply = "<tool_call>{\"name\":\"Count\",\"arguments\":{\"n\":7}}</tool_call>";
    const fb_whole = (try tool_parse.parse(a, fb_reply, colliding, null)).calls.?;
    try std.testing.expectEqualStrings("{\"n\":7}", fb_whole[0].get("function").?.strField("arguments").?);
    const fb_stream = try streamedArgs(a, colliding, fb_reply, true);
    try std.testing.expectEqualStrings("{\"n\":7}", fb_stream.args);
}
