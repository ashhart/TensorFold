//! tool_choice auto with strict tools: text or calls, strict arguments in their schema, the rest free JSON objects.
const std = @import("std");
const json = @import("json");
const grammar = @import("tool_grammar.zig");
const api = @import("engine_api");
const lanes = @import("lanes");
const errors = @import("errors.zig");
const spec_grammar = @import("grammar.zig");
const parse = @import("tool_parse.zig");
const recipient_harness = @import("recipient_reply_test.zig");
const req_harness = @import("tool_required_test.zig");
const inkling_chat = @import("inkling2_chat_test.zig");
const inkling = @import("tool_grammar_inkling.zig");
const atem = @import("tool_grammar_atem.zig");
const Server = @import("server.zig").Server;
const Value = json.Value;

/// Strict lookup(q, n) beside non-strict now(tz), also walked through a real libtfgrammar.
pub const offered =
    \\[{"type":"function","function":{"name":"lookup","strict":true,"parameters":{"type":"object","properties":{"q":{"type":"string"},"n":{"type":"integer"}},"required":["q","n"],"additionalProperties":false}}},{"type":"function","function":{"name":"now","parameters":{"type":"object","properties":{"tz":{"type":"string"}},"required":["tz"]}}}]
;

fn value(a: std.mem.Allocator, text: []const u8) !Value {
    return (try json.parse(a, text)).ok;
}

/// The json_schema node of one call sequence: the element whose type is json_schema.
fn schemaOf(call: Value) Value {
    for (call.get("elements").?.array) |part| if (part.typeIs("json_schema")) return part.get("json_schema").?;
    unreachable;
}

test "auto tools: a strict tool asks for a grammar, non-strict tools only with the knob, and an explicit false is not strict" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try value(a, offered)).array;
    try std.testing.expect(grammar.autoWanted(tools, false));
    try std.testing.expect(!grammar.autoWanted(tools[1..], false));
    try std.testing.expect(grammar.autoWanted(tools[1..], true));
    try std.testing.expect(!grammar.autoWanted(&.{}, true));
    const off = try value(a, "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"strict\":false}},{\"name\":\"g\",\"strict\":\"true\"}]");
    try std.testing.expect(!grammar.autoWanted(off.array, false));
    try std.testing.expect(grammar.autoWanted((try value(a, "[{\"name\":\"g\",\"strict\":true}]")).array, false));
}

test "auto tools: DeepSeek's optional call block holds the strict tool to its schema and leaves the other free" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try value(a, offered)).array;
    for ([_]bool{ false, true }) |parallel| {
        const root = try value(a, try grammar.optional(a, .deepseek, tools, false, parallel));
        try std.testing.expectEqualStrings("structural_tag", root.strField("type").?);
        const format = root.get("format").?;
        try std.testing.expectEqualStrings("triggered_tags", format.strField("type").?);
        try std.testing.expectEqualStrings("<｜DSML｜function_calls>", format.get("triggers").?.array[0].string);
        try std.testing.expectEqual(!parallel, format.get("stop_after_first").?.bool);
        try std.testing.expect(format.get("at_least_one") == null);
        const tag = format.get("tags").?.array[0];
        try std.testing.expectEqualStrings("<｜DSML｜function_calls>", tag.strField("begin").?);
        try std.testing.expectEqualStrings("</｜DSML｜function_calls>", tag.strField("end").?);
        const parts = tag.get("content").?.get("elements").?.array;
        try std.testing.expectEqual(@as(usize, if (parallel) 4 else 3), parts.len);
        const choices = parts[1].get("elements").?.array;
        try std.testing.expectEqual(@as(usize, 2), choices.len);
        try std.testing.expectEqualStrings("<｜DSML｜invoke name=\"lookup\">", choices[0].get("elements").?.array[0].strField("value").?);
        const strict = schemaOf(choices[0]);
        try std.testing.expectEqualStrings("q", strict.get("required").?.array[0].string);
        try std.testing.expect(!strict.get("additionalProperties").?.bool);
        const free = schemaOf(choices[1]);
        try std.testing.expectEqualStrings("object", free.strField("type").?);
        try std.testing.expect(free.get("properties") == null and free.get("required") == null);
        try std.testing.expect(free.get("additionalProperties").?.bool);
    }
    const held = try value(a, try grammar.optional(a, .deepseek, tools, true, true));
    const choices = held.get("format").?.get("tags").?.array[0].get("content").?.get("elements").?.array[1].get("elements").?.array;
    try std.testing.expectEqualStrings("tz", schemaOf(choices[1]).get("required").?.array[0].string);
}

test "auto tools: the other styles open one call tag at their shared opener and keep each tool's name after it" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try value(a, offered)).array;
    const Case = struct { style: grammar.Style, begin: []const u8, end: []const u8, first: ?[]const u8 };
    for ([_]Case{
        .{ .style = .xml, .begin = "<tool_call>", .end = "</tool_call>", .first = null },
        .{ .style = .json, .begin = "<tool_call>", .end = "</tool_call>", .first = null },
        .{ .style = .gemma, .begin = "<|tool_call>", .end = "<tool_call|>", .first = "call:lookup" },
        .{ .style = .glm, .begin = "<tool_call>", .end = "</tool_call>", .first = "lookup" },
    }) |c| {
        const text = try grammar.optional(a, c.style, tools, false, true);
        const format = (try value(a, text)).get("format").?;
        try std.testing.expectEqualStrings("triggered_tags", format.strField("type").?);
        try std.testing.expectEqualStrings(c.begin, format.get("triggers").?.array[0].string);
        const tag = format.get("tags").?.array[0];
        try std.testing.expectEqualStrings(c.begin, tag.strField("begin").?);
        try std.testing.expectEqualStrings(c.end, tag.strField("end").?);
        const bodies = tag.get("content").?.get("elements").?.array;
        try std.testing.expectEqual(@as(usize, 2), bodies.len);
        if (c.first) |first| try std.testing.expectEqualStrings(first, bodies[0].get("elements").?.array[0].strField("value").?);
        const strict = schemaOf(bodies[0]);
        if (c.style == .json) {
            try std.testing.expectEqualStrings("lookup", strict.get("properties").?.get("name").?.strField("const").?);
            try std.testing.expectEqualStrings("q", strict.get("properties").?.get("arguments").?.get("required").?.array[0].string);
            try std.testing.expect(schemaOf(bodies[1]).get("properties").?.get("arguments").?.get("required") == null);
        } else {
            try std.testing.expectEqualStrings("q", strict.get("required").?.array[0].string);
            try std.testing.expect(schemaOf(bodies[1]).get("required") == null);
        }
        try std.testing.expect(std.mem.indexOf(u8, text, "\"value\":\"" ++ "<tool_call>") == null);
    }
    const xml = try grammar.optional(a, .xml, tools[0..1], false, false);
    try std.testing.expect(std.mem.indexOf(u8, xml, "\"value\":\"<function=lookup>\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, xml, "\"stop_after_first\":true") != null);
}

test "auto tools: required grammars are unchanged and a reply with text before DSML calls still parses" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try value(a, offered)).array;
    const required = try value(a, try grammar.build(a, .deepseek, tools, false));
    try std.testing.expectEqualStrings("sequence", required.get("format").?.strField("type").?);
    const choices = required.get("format").?.get("elements").?.array[3].get("elements").?.array;
    try std.testing.expectEqualStrings("tz", schemaOf(choices[1]).get("required").?.array[0].string);
    const reply = "Let me check.\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"lookup\">\n<｜DSML｜ parameter name=\"q\" string=\"true\">hi</｜DSML｜ parameter>\n<｜DSML｜ parameter name=\"n\" string=\"false\">2</｜DSML｜ parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>";
    const result = try parse.parse(a, reply, tools, null);
    try std.testing.expect(std.mem.indexOf(u8, result.content, "Let me check.") != null);
    try std.testing.expectEqual(@as(usize, 1), result.calls.?.len);
    try std.testing.expectEqualStrings("lookup", result.calls.?[0].get("function").?.strField("name").?);
}

test "auto tools + response_format: buildWithFormat composes union structural tag across styles, parallel policy, and spec kinds" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try value(a, offered)).array;
    const large_schema = "{\"type\":\"object\",\"properties\":{\"id\":{\"maximum\":18446744073709551615}},\"required\":[\"id\"]}";
    const specs = [_]spec_grammar.Spec{
        .{ .kind = .json },
        .{ .kind = .json_schema, .text = large_schema },
        .{ .kind = .regex, .text = "[0-9]+", .field = "guided_regex" },
        .{ .kind = .choice, .text = "[\"yes\",\"no\"]", .field = "guided_choice" },
        .{ .kind = .grammar, .text = "root ::= \"ok\"\n", .field = "guided_grammar" },
        .{ .kind = .structural_tag, .text = "{\"type\":\"structural_tag\",\"format\":{\"type\":\"const_string\",\"value\":\"done\"}}" },
    };
    for ([_]grammar.Style{ .xml, .deepseek, .json, .glm, .minimax, .gemma, .mistral }) |st| {
        for (specs) |sp| {
            const text = try grammar.buildWithFormat(a, st, tools, false, true, sp);
            const root = try value(a, text);
            try std.testing.expectEqualStrings("structural_tag", root.strField("type").?);
            const fmt = root.get("format").?;
            try std.testing.expectEqualStrings("or", fmt.strField("type").?);
            const elems = fmt.get("elements").?.array;
            try std.testing.expectEqual(@as(usize, 2), elems.len);
            if (st == .mistral) {
                try std.testing.expectEqualStrings("or", elems[0].strField("type").?);
            } else {
                try std.testing.expectEqualStrings("sequence", elems[0].strField("type").?);
            }
            if (sp.kind == .json_schema) {
                // Schema bytes preserved verbatim without float precision loss.
                try std.testing.expect(std.mem.indexOf(u8, text, "18446744073709551615") != null);
            }
            if (sp.kind == .structural_tag) {
                try std.testing.expectEqualStrings("const_string", elems[1].strField("type").?);
            }
        }
    }
    // Single-call policy omits star repetition; strict tool keeps schema, non-strict stays open unless all=true.
    const single_xml = try grammar.buildWithFormat(a, .xml, tools, false, false, .{ .kind = .json });
    try std.testing.expect(std.mem.indexOf(u8, single_xml, "\"type\":\"star\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, single_xml, "\"required\":[\"q\",\"n\"]") != null);
    try std.testing.expect(std.mem.indexOf(u8, single_xml, "\"required\":[\"tz\"]") == null);
    const held_xml = try grammar.buildWithFormat(a, .xml, tools, true, true, .{ .kind = .json });
    try std.testing.expect(std.mem.indexOf(u8, held_xml, "\"type\":\"star\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, held_xml, "\"required\":[\"tz\"]") != null);
}

test "auto tools + response_format: checkFeatures composes union grammar for strict and non-strict tools and refuses unsupported models cleanly" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const g = arena.allocator();
    const fake = lanes.grammar_fake;
    const old = fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var compiler = fake.compiler();
    var stub: req_harness.Stub = .{};
    const strict_tools = (try value(g, offered)).array;
    const loose_tools = strict_tools[1..];
    const req_bodies = [_]struct { body: []const u8, field: []const u8, want_answer: []const u8 }{
        .{ .body = "{\"response_format\":{\"type\":\"json_object\"}}", .field = "response_format", .want_answer = "{\"type\":\"object\"}" },
        .{ .body = "{\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"ans\",\"schema\":{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"}},\"required\":[\"ok\"]}}}}", .field = "response_format", .want_answer = "\"required\": [\"ok\"]" },
        .{ .body = "{\"guided_regex\":\"[a-z]+\"}", .field = "guided_regex", .want_answer = "\"pattern\":\"[a-z]+\"" },
    };

    var text: req_harness.Text = .{ .form = .xml };
    const srv = try Server.init(std.testing.allocator, std.testing.io, stub.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"} }, null);
    defer srv.deinit();
    srv.info.structures = true;
    srv.grammars = &compiler;
    srv.close_id = 42;

    for ([_][]const Value{ strict_tools, loose_tools }) |offered_set| {
        for (req_bodies) |rb| {
            var cx: errors.Cx = .{ .a = g };
            var req: api.Request = .{ .prompt = &.{1}, .max_tokens = 64 };
            const before = fake.compiles;
            try srv.checkFeatures(&cx, try value(g, rb.body), true, true, &.{1}, offered_set, &req);
            defer srv.release(false, req);
            const st = req.structure orelse return error.TestExpectedStructure;
            try std.testing.expectEqual(@as(usize, before + 1), fake.compiles);
            try std.testing.expectEqualStrings("structural_tag", @tagName(st.kind));
            try std.testing.expectEqualStrings(rb.field, st.field);
            try std.testing.expectEqual(@as(?u32, 42), st.after);
            const parsed = try value(g, st.text);
            const fmt = parsed.get("format").?;
            try std.testing.expectEqualStrings("or", fmt.strField("type").?);
            try std.testing.expect(std.mem.indexOf(u8, st.text, "qwen_xml") != null);
            try std.testing.expect(std.mem.indexOf(u8, st.text, rb.want_answer) != null);
        }
    }
    // tool_call_single keeps single-call tool branch (no star repetition).
    {
        var cx: errors.Cx = .{ .a = g };
        var req: api.Request = .{ .prompt = &.{1}, .max_tokens = 64 };
        try srv.checkFeatures(&cx, try value(g, "{\"tool_call_single\":true,\"response_format\":{\"type\":\"json_object\"}}"), true, false, &.{1}, strict_tools, &req);
        defer srv.release(false, req);
        try std.testing.expect(std.mem.indexOf(u8, req.structure.?.text, "\"type\":\"star\"") == null);
    }
    // response_format type=text keeps normal optional triggered_tags grammar.
    {
        var cx: errors.Cx = .{ .a = g };
        var req: api.Request = .{ .prompt = &.{1}, .max_tokens = 64 };
        try srv.checkFeatures(&cx, try value(g, "{\"response_format\":{\"type\":\"text\"}}"), true, false, &.{1}, strict_tools, &req);
        defer srv.release(false, req);
        try std.testing.expectEqualStrings("triggered_tags", (try value(g, req.structure.?.text)).get("format").?.strField("type").?);
    }
    // LFM2 cannot safely compose auto tools + response_format: explicit HTTP 400.
    {
        text.form = .lfm2;
        var cx: errors.Cx = .{ .a = g };
        var req: api.Request = .{ .prompt = &.{1}, .max_tokens = 64 };
        try std.testing.expectError(error.Refused, srv.checkFeatures(&cx, try value(g, "{\"response_format\":{\"type\":\"json_object\"}}"), true, false, &.{1}, strict_tools, &req));
        try std.testing.expectEqual(@as(u16, 400), cx.status());
        try std.testing.expect(std.mem.indexOf(u8, cx.message, "cannot be combined with tools") != null);
    }
    // Muse ATEM recipient models compose ATEM calls beside user-header response_format with holds=.messages.
    {
        var rtext: recipient_harness.Text = .{ .prompt = atem_probe };
        const rsrv = try Server.init(std.testing.allocator, std.testing.io, stub.engine(), rtext.text(), .{ .served_name = "m", .model_ids = &.{"m"} }, null);
        defer rsrv.deinit();
        rsrv.recipients = true;
        rsrv.info.structures = true;
        rsrv.grammars = &compiler;
        const header_ids = try rtext.text().encode(g, "<|start|>assistant", false);
        var cx_hdr: errors.Cx = .{ .a = g };
        var req_hdr: api.Request = .{ .prompt = header_ids, .max_tokens = 64 };
        try rsrv.checkFeatures(&cx_hdr, try value(g, "{\"response_format\":{\"type\":\"json_object\"}}"), true, false, header_ids, strict_tools, &req_hdr);
        defer rsrv.release(false, req_hdr);
        const st = req_hdr.structure orelse return error.TestExpectedStructure;
        try std.testing.expectEqualStrings("structural_tag", @tagName(st.kind));
        try std.testing.expectEqual(@as(@FieldType(api.Structure, "holds"), .messages), st.holds);
        try std.testing.expect(std.mem.indexOf(u8, st.text, " to=lookup<|message|><atem:function_calls>") != null);
        try std.testing.expect(std.mem.indexOf(u8, st.text, " to=user<|message|>") != null);
    }
    try std.testing.expectEqual(fake.compiles, fake.frees);
}

test "auto tools + response_format: Inkling 2 native composes union grammar, respects parallel and strict policy, and keeps plain ends" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const g = arena.allocator();
    const call_raw = inkling.open ++ "lookup" ++ inkling.invoke ++ "{\"name\":\"lookup\",\"args\":{\"q\":\"Paris\"}}" ++ inkling.end;
    const call_ids = try std.mem.concat(g, u32, &.{ try inkling_chat.encodeReply(g, call_raw), &.{2} });
    const json_ids = try std.mem.concat(g, u32, &.{ try inkling_chat.encodeReply(g, "{\"ok\":true}"), &.{2} });
    const extra_par = inkling_chat.lookup ++ ",\"response_format\":{\"type\":\"json_object\"}";
    const extra_one = extra_par ++ ",\"parallel_tool_calls\":false";
    for ([_]struct { extra: []const u8, star: bool }{
        .{ .extra = extra_par, .star = true },
        .{ .extra = extra_one, .star = false },
    }) |c| {
        const got_call = try inkling_chat.ask(g, "release", call_ids, c.extra, false, 1);
        try std.testing.expectEqualStrings("lookup", got_call.names);
        try std.testing.expectEqualStrings("{\"q\":\"Paris\"}", got_call.arguments);
        try std.testing.expectEqualStrings("tool_calls", got_call.finish);
        try std.testing.expectEqual(@as(usize, 1), got_call.grammars);
        try std.testing.expectEqual(@as(usize, 0), got_call.tool_grammars);
        try std.testing.expect(std.mem.indexOf(u8, got_call.grammar, inkling.open ++ "lookup" ++ inkling.invoke) != null);
        try std.testing.expect(std.mem.indexOf(u8, got_call.grammar, "{\"type\":\"object\"}") != null);
        try std.testing.expectEqual(c.star, std.mem.indexOf(u8, got_call.grammar, "\"type\":\"star\"") != null);
        const got_json = try inkling_chat.ask(g, "release", json_ids, c.extra, false, 1);
        try std.testing.expectEqualStrings("{\"ok\":true}", got_json.content);
        try std.testing.expectEqualStrings("stop", got_json.finish);
        try std.testing.expectEqual(@as(usize, 1), got_json.grammars);
        try std.testing.expectEqual(@as(usize, 0), got_json.tool_grammars);
    }
}

/// Strict zero-argument clock beside loose open-object now(tz): the set ATEM once dropped whole.
const atem_mixed =
    \\[{"type":"function","function":{"name":"clock","strict":true,"parameters":{"type":"object","properties":{},"additionalProperties":false}}},{"type":"function","function":{"name":"now","parameters":{"type":"object","properties":{"tz":{"type":"string"}},"required":["tz"],"additionalProperties":true}}}]
;
const atem_probe = " to=tfprobe_fn<|message|><atem:function_calls><atem:invoke name=\"tfprobe_fn\"><atem:parameter name=\"tfprobe_k\">v</atem:parameter></atem:invoke></atem:function_calls>";
const st_body = "{\"response_format\":{\"type\":\"structural_tag\",\"structures\":[{\"begin\":\"<w>\",\"schema\":{\"type\":\"object\"},\"end\":\"</w>\"}],\"triggers\":[\"<w>\"]}}";

test "auto tools + response_format: ATEM call blocks hold strict tools to their schema and leave loose ones free" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try value(a, atem_mixed)).array;
    const text = try json.stringify(a, (try atem.callsFormat(a, tools, false, false)).?, .{ .compact = true });
    try std.testing.expect(std.mem.indexOf(u8, text, " to=clock<|message|><atem:function_calls>") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, " to=now<|message|><atem:function_calls>") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "<atem:parameter name=\\\"tz\\\">") == null);
    try std.testing.expect(std.mem.indexOf(u8, text, "\"excludes\":[\"<atem:invoke\"") != null and std.mem.indexOf(u8, text, "\"type\":\"star\"") == null);
    // held, the open object is beyond ATEM
    try std.testing.expect((try atem.callsFormat(a, tools, true, false)) == null);
    const strict_now = (try value(a, "[{\"name\":\"now\",\"strict\":true,\"parameters\":{\"type\":\"object\",\"properties\":{\"tz\":{\"type\":\"string\"}},\"required\":[\"tz\"]}}]")).array;
    try std.testing.expect(std.mem.indexOf(u8, try json.stringify(a, (try atem.callsFormat(a, strict_now, false, false)).?, .{ .compact = true }), "<atem:parameter name=\\\"tz\\\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, try json.stringify(a, (try atem.callsFormat(a, tools, false, true)).?, .{ .compact = true }), "\"type\":\"star\"") != null);
}

test "auto tools + response_format: Muse ATEM unions keep every tool, both call policies and structural tags, else refuse" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const g = arena.allocator();
    const fake = lanes.grammar_fake;
    const old = fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var compiler = fake.compiler();
    var stub: req_harness.Stub = .{};
    var rtext: recipient_harness.Text = .{ .prompt = atem_probe };
    const rsrv = try Server.init(std.testing.allocator, std.testing.io, stub.engine(), rtext.text(), .{ .served_name = "m", .model_ids = &.{"m"} }, null);
    defer rsrv.deinit();
    rsrv.recipients = true;
    rsrv.info.structures = true;
    rsrv.grammars = &compiler;
    const header_ids = try rtext.text().encode(g, "<|start|>assistant", false);
    const tools = (try value(g, atem_mixed)).array;
    const json_body = "{\"response_format\":{\"type\":\"json_object\"}}";
    for ([_][]const u8{ json_body, st_body }) |body| for ([_]bool{ false, true }) |single| {
        var cx: errors.Cx = .{ .a = g };
        var req: api.Request = .{ .prompt = header_ids, .max_tokens = 64 };
        const sent = if (single) try std.mem.concat(g, u8, &.{ "{\"tool_call_single\":true,", body[1..] }) else body;
        try rsrv.checkFeatures(&cx, try value(g, sent), true, false, header_ids, tools, &req);
        defer rsrv.release(false, req);
        const st = req.structure orelse return error.TestExpectedStructure;
        try std.testing.expectEqual(@as(@FieldType(api.Structure, "holds"), .messages), st.holds);
        try std.testing.expectEqualStrings("or", (try value(g, st.text)).get("format").?.get("elements").?.array[0].strField("type").?);
        for ([_][]const u8{ " to=clock<|message|><atem:function_calls>", " to=now<|message|><atem:function_calls>", " to=user<|message|>" }) |want|
            try std.testing.expect(std.mem.indexOf(u8, st.text, want) != null);
        try std.testing.expect(std.mem.indexOf(u8, st.text, "<atem:parameter name=\\\"tz\\\">") == null);
        try std.testing.expectEqual(!single, std.mem.indexOf(u8, st.text, "\"type\":\"star\"") != null);
        if (body.ptr == st_body.ptr) try std.testing.expect(std.mem.indexOf(u8, st.text, "\"begin\":\"<w>\"") != null);
    };
    // An answer already open cannot call: the format alone holds the rest, as without tools.
    {
        const open_ids = try rtext.text().encode(g, "<|start|>assistant to=user<|message|>", false);
        var cx: errors.Cx = .{ .a = g };
        var req: api.Request = .{ .prompt = open_ids, .max_tokens = 64 };
        try rsrv.checkFeatures(&cx, try value(g, json_body), true, false, open_ids, tools, &req);
        defer rsrv.release(false, req);
        try std.testing.expect(std.mem.indexOf(u8, req.structure.?.text, "atem:function_calls") == null);
    }
    // Fail closed, never an answer-only grammar: a strict schema beyond ATEM, or grammar_budget.
    const beyond = "[{\"name\":\"pick\",\"strict\":true,\"parameters\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"string\",\"minLength\":2}},\"required\":[\"x\"]}}]";
    const Refusal = struct { tools: []const u8, body: []const u8, says: []const u8 };
    for ([_]Refusal{
        .{ .tools = beyond, .body = json_body, .says = "schema keywords its ATEM grammar cannot hold" },
        .{ .tools = beyond, .body = st_body, .says = "schema keywords its ATEM grammar cannot hold" },
        .{ .tools = atem_mixed, .body = "{\"grammar_budget\":true,\"response_format\":{\"type\":\"json_object\"}}", .says = "grammar_budget holds the answer alone" },
    }) |r| {
        var cx: errors.Cx = .{ .a = g };
        var req: api.Request = .{ .prompt = header_ids, .max_tokens = 64 };
        try std.testing.expectError(error.Refused, rsrv.checkFeatures(&cx, try value(g, r.body), true, false, header_ids, (try value(g, r.tools)).array, &req));
        try std.testing.expectEqual(@as(u16, 400), cx.status());
        try std.testing.expect(std.mem.indexOf(u8, cx.message, r.says) != null);
    }
    // A recipient template without ATEM calls keeps its route, the format alone (recipient_grammar_test).
    {
        rtext.prompt = "prompt<|start|>assistant";
        var cx: errors.Cx = .{ .a = g };
        var req: api.Request = .{ .prompt = header_ids, .max_tokens = 64 };
        try rsrv.checkFeatures(&cx, try value(g, json_body), true, false, header_ids, tools, &req);
        defer rsrv.release(false, req);
        try std.testing.expect(std.mem.indexOf(u8, req.structure.?.text, "atem:function_calls") == null);
    }
    try std.testing.expectEqual(fake.compiles, fake.frees);
}

test "auto tools + response_format: a loose MiniMax invoke stops at its own close, so single-call mode admits one call" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = (try value(a, offered)).array;
    for ([_]bool{ false, true }) |parallel| {
        const text = try grammar.buildWithFormat(a, .minimax, tools, false, parallel, .{ .kind = .json });
        try std.testing.expect(std.mem.indexOf(u8, text, "[\\\\s\\\\S]*") == null);
        try std.testing.expect(std.mem.indexOf(u8, text, "\"begin\":\"]<]minimax[>[<invoke name=\\\"now\\\">\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, text, "\"excludes\":[\"]<]minimax[>[<invoke\"") != null);
        try std.testing.expectEqual(parallel, std.mem.indexOf(u8, text, "\"type\":\"star\"") != null);
        const calls = (try value(a, text)).get("format").?.get("elements").?.array[0].get("elements").?.array;
        try std.testing.expectEqual(@as(usize, if (parallel) 6 else 5), calls.len);
        const loose = calls[2].get("elements").?.array[1].get("elements").?.array;
        try std.testing.expectEqual(@as(usize, 1), loose.len);
        try std.testing.expectEqualStrings("tag", loose[0].strField("type").?);
        try std.testing.expectEqualStrings("]<]minimax[>[</invoke>\n", loose[0].strField("end").?);
    }
    const opt = try grammar.optional(a, .minimax, tools, false, false);
    try std.testing.expect(std.mem.indexOf(u8, opt, "[\\\\s\\\\S]*") == null and std.mem.indexOf(u8, opt, "\"stop_after_first\":true") != null);
}
