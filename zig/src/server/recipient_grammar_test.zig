//! Structured output on a recipient model: the grammar its engine gets, and the reply read whole and streamed.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const json = @import("json");
const errors = @import("errors.zig");
const grammar = @import("grammar.zig");
const harness = @import("recipient_reply_test.zig");
const openai = @import("openai.zig");
const recipient_grammar = @import("recipient_grammar.zig");
const recipient_reply = @import("recipient_reply.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;
const Text = harness.Text;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;

const tag = "{\"type\":\"structural_tag\",\"format\":";
const thought = "{\"type\":\"tag\",\"begin\":\" to=self<|message|>\",\"content\":{\"type\":\"any_text\"," ++
    "\"excludes\":[\"<|start|>\",\"<|eot|>\"]},\"end\":\"<|eom|>\"},{\"type\":\"const_string\",\"value\":\"<|start|>assistant\"}";
const optional = "{\"type\":\"optional\",\"content\":{\"type\":\"sequence\",\"elements\":[" ++ thought ++ "]}},";
const opened = "{\"type\":\"tag\",\"begin\":\"\",\"content\":{\"type\":\"any_text\",\"excludes\":[\"<|start|>\",\"<|eot|>\"]}," ++
    "\"end\":\"<|eom|>\"},{\"type\":\"const_string\",\"value\":\"<|start|>assistant\"},";
const header = "{\"type\":\"or\",\"elements\":[{\"type\":\"const_string\",\"value\":\" to=user<|message|>\"}," ++
    "{\"type\":\"const_string\",\"value\":\"<|message|>\"}]},";
const any_object = "{\"type\":\"json_schema\",\"json_schema\":{\"type\":\"object\"},\"max_whitespace_cnt\":32}";

fn whole(comptime before: []const u8, comptime body: []const u8) []const u8 {
    return tag ++ "{\"type\":\"sequence\",\"elements\":[" ++ before ++ header ++ body ++ "]}}";
}

test "recipient grammar: a prompt leaves a header, the rest of a thought, or an open message's text" {
    const cases = [_]struct { []const u8, recipient_reply.Place }{
        .{ "assistant", .header },
        .{ "assistant to=self<|message|>", .thought },
        .{ "assistant to=self<|message|>So far", .thought },
        .{ "assistant to=user<|message|>", .text },
        .{ "assistant<|message|>{\"a\":", .text },
        .{ "assistant to=get_weather<|message|>", .text },
        .{ "assistant to=self", .text },
        .{ "user", .text },
        .{ "", .text },
    };
    for (cases) |c| try expectEqual(c[1], recipient_reply.placeAfter(c[0]));
}

test "recipient grammar: every kind after a thought and the answer's header, a schema's bytes as they were" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const schema = "{\"type\": \"object\", \"properties\": {\"n\": {\"maximum\": 18446744073709551615}, \"é\": {}}}";
    const cases = [_]struct { grammar.Spec, []const u8 }{
        .{ .{ .kind = .json }, whole(optional, any_object) },
        .{ .{ .kind = .json_schema, .text = schema }, whole(optional, "{\"type\":\"json_schema\",\"json_schema\":" ++ schema ++ ",\"max_whitespace_cnt\":32}") },
        .{ .{ .kind = .regex, .text = "\"\\d+\"" }, whole(optional, "{\"type\":\"regex\",\"pattern\":\"\\\"\\\\d+\\\"\"}") },
        .{ .{ .kind = .grammar, .text = "root ::= \"a\"\n" }, whole(optional, "{\"type\":\"grammar\",\"grammar\":\"root ::= \\\"a\\\"\\n\"}") },
        .{ .{ .kind = .choice, .text = "[\"a/b\", \"q\\\"é\"]" }, whole(optional, "{\"type\":\"or\",\"elements\":[" ++
            "{\"type\":\"const_string\",\"value\":\"a/b\"},{\"type\":\"const_string\",\"value\":\"q\\\"é\"}]}") },
    };
    for (cases) |c| try expectEqualStrings(c[1], (try recipient_grammar.wrapped(a, c[0], .header, true)).?);
    // no thought with thinking off; one the prompt opened is finished first; an open answer takes `s` alone
    const spec: grammar.Spec = .{ .kind = .json };
    try expectEqualStrings(whole("", any_object), (try recipient_grammar.wrapped(a, spec, .header, false)).?);
    for ([_]bool{ true, false }) |thinking| {
        try expectEqualStrings(whole(opened, any_object), (try recipient_grammar.wrapped(a, spec, .thought, thinking)).?);
        try expectEqual(@as(?[]const u8, null), try recipient_grammar.wrapped(a, spec, .text, thinking));
    }
}

/// An engine that answers `reply`, `stride` tokens at a time, and keeps its request's structure and budget.
const Stub = struct {
    a: Allocator,
    reply: []const u32,
    stride: usize,
    structure: ?api.Structure = null,
    think_budget: u32 = 0,

    fn engine(s: *Stub) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 4096, .structures = true };
    }
    fn submit(ctx: *anyopaque, id: api.Id, request: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const s: *Stub = @ptrCast(@alignCast(ctx));
        s.structure = request.structure;
        s.think_budget = request.think_budget;
        if (s.structure) |*st| st.text = s.a.dupe(u8, st.text) catch return error.Busy;
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        var at: usize = 0;
        while (at < s.reply.len) : (at = @min(at + s.stride, s.reply.len)) {
            sink.event(sink.ctx, id, &.{ .tokens = s.reply[at..@min(at + s.stride, s.reply.len)] });
        }
        const ended = s.reply[s.reply.len - 1] == 303;
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = if (ended) .stop else .length } });
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

const Sent = struct { shown: harness.Shown, structure: ?api.Structure, think_budget: u32 };

/// `body` answered with `reply` by a server whose grammar library is the stand-in; every compile is freed.
fn send(a: Allocator, settings: Text, chat: bool, reply: []const u8, stride: usize, body: []const u8) !Sent {
    const fake = lanes.grammar_fake;
    const old = fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var compiler = fake.compiler();
    var text = settings;
    var stub: Stub = .{ .a = a, .reply = try text.tokens(a, reply), .stride = stride };
    const srv = try Server.init(std.testing.allocator, std.testing.io, stub.engine(), text.text(), .{
        .served_name = "test-model",
        .model_ids = &.{"test-model"},
        .enable_thinking = true,
        .use_drafts = false,
    }, null);
    defer srv.deinit();
    srv.grammars = &compiler;
    srv.close_id = 305; // a tokenizer that has `</think>` too, which no message to a recipient ends with
    var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
    var shown: harness.Shown = .{};
    errdefer shown.deinit();
    openai.run(srv, a, shown.out(), .{ .conn = &conn }, chat, (try json.parse(a, body)).ok);
    try expectEqual(fake.compiles, fake.frees);
    return .{ .shown = shown, .structure = stub.structure, .think_budget = stub.think_budget };
}

const ask = "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":1024";
const object = ",\"response_format\":{\"type\":\"json_object\"}";
const no_thinking = ",\"chat_template_kwargs\":{\"enable_thinking\":false}";
const weather = ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\"," ++
    "\"properties\":{\"city\":{\"type\":\"string\"}}}}}]";
const to_user: Text = .{ .prompt = "prompt<|start|>assistant to=user<|message|>" };
const to_self: Text = .{ .prompt = "prompt<|start|>assistant to=self<|message|>" };

test "recipient grammar: each structured field reaches the engine inside the reply's messages, by its own name" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { sent: []const u8, field: []const u8, body: []const u8 }{
        .{ .sent = object, .field = "response_format", .body = any_object },
        .{ .sent = ",\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"n\",\"schema\":{\"type\":\"object\"}}}", .field = "response_format", .body = "{\"type\":\"json_schema\",\"json_schema\":{\"type\": \"object\"},\"max_whitespace_cnt\":32}" },
        .{ .sent = ",\"guided_json\":{\"type\":\"object\"}", .field = "guided_json", .body = "{\"type\":\"json_schema\",\"json_schema\":{\"type\": \"object\"},\"max_whitespace_cnt\":32}" },
        .{ .sent = ",\"guided_regex\":\"a+\"", .field = "guided_regex", .body = "{\"type\":\"regex\",\"pattern\":\"a+\"}" },
        .{ .sent = ",\"guided_choice\":[\"yes\"]", .field = "guided_choice", .body = "{\"type\":\"or\",\"elements\":[{\"type\":\"const_string\",\"value\":\"yes\"}]}" },
        .{ .sent = ",\"guided_grammar\":\"root ::= \\\"a\\\"\"", .field = "guided_grammar", .body = "{\"type\":\"grammar\",\"grammar\":\"root ::= \\\"a\\\"\"}" },
        .{ .sent = ",\"structured_outputs\":{\"json_object\":true}", .field = "structured_outputs", .body = any_object },
    };
    for (cases) |c| for ([_]bool{ true, false }) |thinking| {
        var got = try send(a, .{}, true, " to=user<|message|>{}<|eot|>", 4096, try std.mem.concat(a, u8, &.{ ask, c.sent, if (thinking) "}" else no_thinking ++ "}" }));
        defer got.shown.deinit();
        try expectEqual(@as(u16, 200), got.shown.status);
        const st = got.structure.?;
        try expectEqual(grammar.Kind.structural_tag, st.kind);
        try expectEqualStrings(c.field, st.field);
        try expectEqual(@as(?u32, null), st.after);
        try std.testing.expect(st.holds == .messages and !st.budget);
        const before = if (thinking) optional else "";
        try expectEqualStrings(try std.mem.concat(a, u8, &.{ tag, "{\"type\":\"sequence\",\"elements\":[", before, header, c.body, "]}}" }), st.text);
        try expectEqualStrings("{}", got.shown.content.items);
    };
}

test "recipient grammar: a raw prompt, an open answer, a budget and other families keep the request's own grammar" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = "{\"model\":\"test-model\",\"prompt\":\"prompt<|start|>assistant\",\"max_tokens\":64" ++ object ++ "}";
    const cases = [_]struct { text: Text, chat: bool = true, body: []const u8, holds: @FieldType(api.Structure, "holds"), budget: bool = false }{
        .{ .text = .{}, .chat = false, .body = raw, .holds = .reply },
        .{ .text = to_user, .body = ask ++ object ++ "}", .holds = .answer },
        .{ .text = .{}, .body = ask ++ object ++ ",\"grammar_budget\":true}", .holds = .answer, .budget = true },
        .{ .text = to_self, .body = ask ++ object ++ ",\"grammar_budget\":true}", .holds = .answer, .budget = true },
        .{ .text = .{ .harmony = true }, .body = ask ++ object ++ no_thinking ++ "}", .holds = .reply },
    };
    for (cases) |c| {
        var got = try send(a, c.text, c.chat, "{\"a\":\"<|eom|>\"}", 4096, c.body);
        defer got.shown.deinit();
        try expectEqual(@as(u16, 200), got.shown.status);
        const st = got.structure.?;
        try expectEqual(grammar.Kind.json, st.kind);
        try expectEqualStrings("", st.text);
        try expectEqual(c.holds, st.holds);
        try expectEqual(c.budget, st.budget);
        if (st.holds != .answer) continue;
        try expectEqualStrings("{\"a\":\"<|eom|>\"}", got.shown.content.items);
        try expectEqualStrings("", got.shown.reasoning.items);
    }
    // where `<|eom|>` ends the reply no answer can follow a thought: the header and the value, or the value alone
    const short = [_]struct { Text, []const u8, []const u8 }{
        .{ .{ .eom_ends = true }, whole("", any_object), " to=user<|message|>{}<|eot|>" },
        .{ .{ .eom_ends = true, .prompt = to_self.prompt }, "", "{}" },
    };
    for (short) |c| {
        var got = try send(a, c[0], true, c[2], 4096, ask ++ object ++ "}");
        defer got.shown.deinit();
        try expectEqualStrings(c[1], got.structure.?.text);
        try expectEqualStrings("{}", got.shown.content.items);
    }
    // a required call's grammar is the tool's: the model ends its messages, and a thought is offered if it can end
    const rendered = "<|start|>assistant to=tfprobe_fn<|message|><atem:function_calls>\n<atem:invoke name=\"tfprobe_fn\">\n" ++
        "<atem:parameter name=\"tfprobe_k\">v</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|><|start|>assistant";
    for ([_]bool{ false, true }) |ends| {
        var call = try send(a, .{ .prompt = rendered, .eom_ends = ends }, true, " to=user<|message|>Hi.<|eot|>", 4096, ask ++ weather ++ ",\"tool_choice\":\"required\"}");
        defer call.shown.deinit();
        const st = call.structure.?;
        try expectEqual(@as(@FieldType(api.Structure, "holds"), .reply), st.holds);
        try std.testing.expect(std.mem.indexOf(u8, st.text, " to=get_weather<|message|>") != null);
        try expectEqual(ends, std.mem.indexOf(u8, st.text, " to=self<|message|>") == null);
    }
}

test "recipient grammar: a thinking budget forces no `</think>` into a reply written as messages" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const tokenizers = [_]struct { []const []const u8, u32 }{
        .{ &(harness.muse_markers ++ [_][]const u8{"</think>"}), 0 },
        // no `<|eom|>`, so no messages to recipients: its thought does end with one
        .{ &.{ "<|start|>", "<|message|>", "<|end|>", "<|eot|>", "</think>" }, 5 },
    };
    for (tokenizers) |t| {
        var got = try send(arena.allocator(), .{ .named = t[0] }, true, " to=user<|message|>{}<|eot|>", 4096, ask ++ object ++ ",\"thinking_budget\":5}");
        defer got.shown.deinit();
        try expectEqual(@as(u16, 200), got.shown.status);
        try expectEqual(t[1], got.think_budget);
    }
}

test "recipient grammar: whole and streamed, the value is the content byte for byte and the thought is the reasoning" {
    const markup = "{\"m\": \"<|eom|> <|eot> <|start|>assistant to=self<|message|> <|\", \"n\": [1, 2]}";
    const call = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n</atem:invoke>\n</atem:function_calls>";
    const choose = ",\"guided_choice\":[\"<atem:function_calls>\\n<atem:invoke name=\\\"get_weather\\\">\\n</atem:invoke>\\n</atem:function_calls>\"]";
    const hm = " to=self<|message|>Hm <b> <|e.<|eom|><|start|>assistant";
    const Case = struct { text: Text = .{}, reply: []const u8, sent: []const u8 = object, content: []const u8, reasoning: []const u8 = "", max: usize = 1024, cut: bool = false };
    const cases = [_]Case{
        .{ .reply = hm ++ " to=user<|message|>" ++ markup ++ "<|eot|>", .content = markup, .reasoning = "Hm <b> <|e." },
        .{ .reply = hm ++ "<|message|>" ++ markup ++ "<|eot|>", .content = markup, .reasoning = "Hm <b> <|e." },
        .{ .reply = " to=user<|message|>" ++ markup ++ "<|eot|>", .sent = object ++ no_thinking, .content = markup },
        .{ .reply = " to=user<|message|>" ++ call ++ "<|eot|>", .sent = choose ++ weather, .content = call },
        .{ .text = to_self, .reply = "Hm.<|eom|><|start|>assistant to=user<|message|>" ++ markup ++ "<|eot|>", .content = markup, .reasoning = "Hm." },
        .{ .text = to_user, .reply = markup ++ "<|eot|>", .content = markup },
        // max_tokens inside the thought, inside the answer's header, and after a marker in the value
        .{ .reply = " to=self<|message|>Hm and more<|eom|>", .max = 12, .content = "", .reasoning = "Hm", .cut = true },
        .{ .reply = " to=self<|message|>Hm<|eom|><|start|>assistant to=user<|message|>{}<|eot|>", .max = 28, .content = "", .reasoning = "Hm", .cut = true },
        .{ .reply = " to=user<|message|>{\"m\": \"a<|eom|>b\"}<|eot|>", .max = 18, .content = "{\"m\": \"a<|eom|>", .cut = true },
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for (cases) |c| for ([_]usize{ 0, 1, 7, 4096 }) |stride| { // 0: not streamed
        const stream = if (stride > 0) ",\"stream\":true}" else "}";
        const start = ask[0 .. ask.len - "1024".len];
        const body = try std.fmt.allocPrint(a, "{s}{d}{s}{s}", .{ start, c.max, c.sent, stream });
        var got = try send(a, c.text, true, c.reply, if (stride > 0) stride else 4096, body);
        defer got.shown.deinit();
        try expectEqualStrings(c.content, got.shown.content.items);
        try expectEqualStrings(c.reasoning, got.shown.reasoning.items);
        try expectEqual(@as(usize, 0), got.shown.calls);
        try expectEqual(c.cut, got.shown.length);
    };
}

test "recipient grammar: a streamed value only grows, and a read that goes on equals a fresh one at every length" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const value = "{\"m\": \"<|eom|>\n\n<|start|>x<|message|>\"} ";
    const replies = [_]struct { lead: []const u8, holds: @FieldType(api.Structure, "holds"), text: []const u8, thought: []const u8 }{
        .{ .lead = "assistant", .holds = .messages, .text = " to=self<|message|>So. <|eom|><|start|>assistant to=user<|message|>" ++ value, .thought = "So." },
        .{ .lead = "assistant to=self<|message|>", .holds = .messages, .text = "So. <|eom|><|start|>assistant<|message|>" ++ value, .thought = "So." },
        .{ .lead = "assistant", .holds = .answer, .text = value, .thought = "" },
    };
    for (replies) |r| {
        var going: recipient_reply.Reading = .{ .lead = r.lead, .holds = r.holds };
        var last: []const u8 = "";
        for (1..r.text.len + 1) |n| {
            var fresh: recipient_reply.Reading = .{ .lead = r.lead, .holds = r.holds };
            const want = try fresh.split(a, r.text[0..n], .streaming);
            const got = try going.split(a, r.text[0..n], .streaming);
            try expectEqualStrings(want.answer, got.answer);
            try expectEqualStrings(want.reasoning, got.reasoning);
            try std.testing.expectEqualDeep(fresh.st.parts.items, going.st.parts.items);
            for (going.st.parts.items) |p| { // each message shown is these bytes of the reply
                const shown = if (p.thought) got.reasoning else got.answer;
                try expectEqualStrings(r.text[p.start..p.end], shown[p.at..][0 .. p.end - p.start]);
            }
            try std.testing.expect(std.mem.startsWith(u8, got.answer, last));
            last = try a.dupe(u8, got.answer);
        }
        const done = try going.split(a, r.text, .ended);
        try expectEqualStrings(std.mem.trim(u8, value, " "), done.answer);
        try expectEqualStrings(r.thought, done.reasoning);
    }
}

test "recipient grammar: a structural_tag reply keeps its thought, its text and its call, whole and streamed" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const regions = ",\"response_format\":{\"type\":\"structural_tag\",\"structures\":[{\"begin\":\"<a>\",\"schema\":{\"type\":\"object\"},\"end\":\"</a>\"}]}";
    const reply = " to=self<|message|>Hm.<|eom|><|start|>assistant to=user<|message|>Let me check.<|eom|><|start|>assistant to=get_weather" ++
        "<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Oslo</atem:parameter>\n" ++
        "</atem:invoke>\n</atem:function_calls><|eot|>";
    for ([_]usize{ 0, 1, 7, 4096 }) |stride| { // 0: not streamed
        const body = try std.mem.concat(a, u8, &.{ ask, regions, weather, if (stride > 0) ",\"stream\":true}" else "}" });
        var got = try send(a, .{}, true, reply, if (stride > 0) stride else 4096, body);
        defer got.shown.deinit();
        const st = got.structure.?;
        try std.testing.expect(st.kind == .structural_tag and st.holds == .reply and st.after == null);
        try std.testing.expect(std.mem.startsWith(u8, st.text, tag ++ "{\"type\":\"triggered_tags\""));
        try expectEqualStrings("Hm.", got.shown.reasoning.items);
        try expectEqualStrings("Let me check.", got.shown.content.items);
        try expectEqual(@as(usize, 1), got.shown.calls);
        const args = (try json.parse(a, got.shown.arguments.items)).ok;
        try expectEqualStrings("Oslo", args.strField("city").?);
    }
}
