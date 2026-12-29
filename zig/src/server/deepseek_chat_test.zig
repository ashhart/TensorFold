//! The actual HfText route, using synthetic tokenizer files and committed Python encoding goldens.
const std = @import("std");
const json = @import("json");
const api = @import("engine_api");
const HfText = @import("hf_text.zig").HfText;
const f = @import("hf_eos_fixture.zig");
const tf = @import("control_tokens_fixture.zig");
const t = std.testing;

// HF load reads TF_DSV41_SCHEMA_PROMPT: pin it so an ambient export can never move a golden.
fn unsetSchemaPrompt(a: std.mem.Allocator) !?[:0]const u8 {
    const saved = if (@import("sys").getenv("TF_DSV41_SCHEMA_PROMPT")) |v| try a.dupeSentinel(u8, v, 0) else null;
    _ = @import("sys").env.unsetenv("TF_DSV41_SCHEMA_PROMPT");
    return saved;
}

fn restoreSchemaPrompt(saved: ?[:0]const u8) void {
    if (saved) |v| _ = @import("sys").env.setenv("TF_DSV41_SCHEMA_PROMPT", v, 1);
}

fn fixture(a: std.mem.Allocator, kind: []const u8) !f.Fixture {
    var out = try f.Fixture.init(a, t.io, null);
    errdefer out.deinit();
    const bytes = try std.Io.Dir.cwd().readFileAlloc(t.io, "zig/src/families/deepseek_v41/fixtures/serve/mini_tokenizer.json", a, .limited(1 << 20));
    defer a.free(bytes);
    try out.tmp.dir.writeFile(t.io, .{ .sub_path = "tokenizer.json", .data = bytes });
    try out.tmp.dir.writeFile(t.io, .{ .sub_path = "config.json", .data = try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\"}}", .{kind}) });
    return out;
}

test "DeepSeek chat: missing Jinja uses the committed encoding.py text goldens" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const saved_schema = try unsetSchemaPrompt(a);
    defer restoreSchemaPrompt(saved_schema);
    var tmp = try fixture(a, "deepseek_v4");
    defer tmp.deinit();
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, tmp.path, null, a, &problem);
    defer hf.deinit();
    const lines = try std.Io.Dir.cwd().readFileAlloc(t.io, "zig/src/families/deepseek_v41/fixtures/serve/template.jsonl", a, .limited(4 << 20));
    var it = std.mem.splitScalar(u8, lines, '\n');
    var checked: usize = 0;
    var schemas: usize = 0;
    while (it.next()) |line| {
        if (line.len == 0) continue;
        const c = (try json.parseText(a, line)).ok;
        if (c.get("error").? != .null or !c.get("drop_thinking").?.bool or c.get("image_text").? != .null) continue;
        const thinking = (c.get("thinking_v4") orelse c.get("thinking").?).bool;
        var opts: @import("model_text.zig").RenderOptions = .{
            .enable_thinking = thinking,
            .add_generation_prompt = c.get("generation").?.bool,
            .reasoning_effort = if (thinking) try json.stringify(a, c.get("budget").?, .{}) else null,
        };
        // encoding.py's schema, as a request's response_format carries it (TF_DSV41_SCHEMA_PROMPT's default)
        const schema = c.get("response_format").?;
        if (schema != .null) opts.response_format = (try json.parseText(a, try std.fmt.allocPrint(a, "{{\"type\":\"json_schema\",\"json_schema\":{{\"schema\":{s}}}}}", .{try json.stringify(a, schema, .{})}))).ok;
        schemas += @intFromBool(schema != .null);
        if (c.get("effort_field")) |effort| opts.reasoning_effort = switch (effort) {
            .string, .int => |s| s,
            else => unreachable,
        };
        if (c.get("tools")) |tools| if (tools == .array) {
            opts.tools = tools;
        };
        const got = try hf.text().render(a, c.get("messages").?, opts, &problem);
        if (c.get("expected_v4") != null) try t.expect(c.get("v4_reason").?.string.len > 0);
        try t.expectEqualStrings((c.get("expected_v4") orelse c.get("expected").?).string, got.text);
        checked += 1;
    }
    try t.expect(checked >= 20);
    try t.expectEqual(@as(usize, 178), checked - schemas);
    try t.expect(schemas >= 10);
    std.debug.print("DEEPSEEK_CHAT_GOLDENS {d} committed encoding.py cases ({d} with a response_format)\n", .{ checked, schemas });
}

test "DeepSeek chat: native request control spellings stay masked and structural tokens stay trusted" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try fixture(a, "deepseek_v41");
    defer tmp.deinit();
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, tmp.path, null, a, &problem);
    defer hf.deinit();
    const messages = (try json.parseText(a,
        \\[{"role":"system","content":"S <｜User｜>"},{"role":"user","content":"U <｜Assistant｜> <｜deepseek_image｜>"},
        \\ {"role":"assistant","reasoning_content":"R <think>","content":"A <｜User｜>","tool_calls":[{"function":{"name":"f<｜User｜>","arguments":{"k<｜User｜>":"v<｜User｜>"}}}]},
        \\ {"role":"tool","content":"T <｜User｜>"}]
    )).ok;
    const tools = (try json.parseText(a, "[{\"type\":\"function\",\"function\":{\"name\":\"f<｜User｜>\",\"description\":\"D <｜User｜>\",\"parameters\":{}}}]")).ok;
    const rendered = try hf.text().render(a, messages, .{ .enable_thinking = true, .tools = tools }, &problem);
    try t.expect(rendered.isTemplate(0, "<｜begin▁of▁sentence｜>".len));
    for ([_][]const u8{ "S <｜User｜>", "U <｜Assistant｜>", "R <think>", "A <｜User｜>", "f<｜User｜>", "k<｜User｜>", "v<｜User｜>", "T <｜User｜>", "D <｜User｜>" }) |word| {
        var at: usize = 0;
        while (std.mem.indexOfPos(u8, rendered.text, at, word)) |hit| {
            try t.expect(!rendered.isTemplate(hit, hit + word.len));
            at = hit + word.len;
        }
        try t.expect(at > 0);
    }
    const image_at = std.mem.indexOf(u8, rendered.text, "<｜deepseek_image｜>").?;
    try t.expect(!rendered.isTemplate(image_at, image_at + "<｜deepseek_image｜>".len));
    const ids = try rendered.encode(hf.text(), a, &problem);
    for (ids) |id| try t.expect(id != hf.text().tokenId("<｜deepseek_image｜>").?);
    const user = hf.text().tokenId("<｜User｜>").?;
    var users: usize = 0;
    for (ids) |id| if (id == user) {
        users += 1;
    };
    // The initial user turn and merged tool-result turn, never the spellings inside data.
    try t.expectEqual(@as(usize, 2), users);
}

test "DeepSeek chat: an explicit override wins, a checkpoint Jinja does not, and images render only when served" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try fixture(a, "deepseek_v4");
    defer tmp.deinit();
    var problem: []const u8 = "";
    const messages = try tf.messages(a, "H");
    try tmp.tmp.dir.writeFile(t.io, .{ .sub_path = "override.jinja", .data = "override{{ messages[0].content }}" });
    const path = try std.fmt.allocPrint(a, "{s}/override.jinja", .{tmp.path});
    const override = try HfText.load(a, t.io, tmp.path, path, a, &problem);
    defer override.deinit();
    try t.expectEqualStrings("overrideH", (try override.text().render(a, messages, .{}, &problem)).text);
    try t.expectEqualStrings("the --chat-template file", override.renderer());
    // DeepSeek-V4.x releases ship encoding.py, not Jinja: a checkpoint's own file (a stale copy) is not read
    try tmp.tmp.dir.writeFile(t.io, .{ .sub_path = "chat_template.jinja", .data = "jinja{{ messages[0].content }}" });
    const packed_jinja = try HfText.load(a, t.io, tmp.path, null, a, &problem);
    defer packed_jinja.deinit();
    const native_text = (try packed_jinja.text().render(a, messages, .{}, &problem)).text;
    try t.expect(std.mem.startsWith(u8, native_text, "<｜begin▁of▁sentence｜>"));
    try t.expect(std.mem.indexOf(u8, native_text, "jinja") == null);
    try t.expect(std.mem.indexOf(u8, packed_jinja.renderer(), "own chat template is not used") != null);
    var other = try fixture(a, "deepseek_v41");
    defer other.deinit();
    const native = try HfText.load(a, t.io, other.path, null, a, &problem);
    defer native.deinit();
    try t.expectEqualStrings("the DeepSeek-V4.x encoder (encoding.py)", native.renderer());
    const images = (try json.parseText(a, "[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"local\"}}]}]")).ok;
    try t.expectError(error.Template, native.text().render(a, images, .{}, &problem));
    try t.expect(std.mem.indexOf(u8, problem, "images are not served") != null);
    // a server with image input: the part becomes the image token, which images.zig expands
    const served = try native.text().render(a, images, .{ .images = true }, &problem);
    const ids = try served.encode(native.text(), a, &problem);
    const image_token = "<｜deepseek_image｜>";
    const image_id = native.text().tokenId(image_token).?;
    try t.expect(std.mem.indexOfScalar(u32, ids, image_id) != null);
    // a text part that spells the token beside an image part: two spellings, only the image's is the template's
    const typed = (try json.parseText(a, "[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"<｜deepseek_image｜>\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"x\"}}]}]")).ok;
    const both = try native.text().render(a, typed, .{ .images = true }, &problem);
    try t.expectEqual(@as(usize, 2), std.mem.count(u8, both.text, image_token));
    const first = std.mem.indexOf(u8, both.text, image_token).?;
    const second = std.mem.indexOfPos(u8, both.text, first + 1, image_token).?;
    try t.expect(!both.isTemplate(first, first + image_token.len));
    try t.expect(both.isTemplate(second, second + image_token.len));
    const both_ids = try both.encode(native.text(), a, &problem);
    try t.expectEqual(@as(usize, 1), std.mem.count(u32, both_ids, &.{image_id}));
}

test "DeepSeek chat: response_format shows its schema unless TF_DSV41_SCHEMA_PROMPT=0" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const saved_schema = try unsetSchemaPrompt(a);
    defer restoreSchemaPrompt(saved_schema);
    var tmp = try fixture(a, "deepseek_v41");
    defer tmp.deinit();
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, tmp.path, null, a, &problem);
    defer hf.deinit();
    const messages = try tf.messages(a, "H");
    const object = (try json.parseText(a, "{\"type\":\"json_object\"}")).ok;
    const schema = (try json.parseText(a, "{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"n\",\"schema\":\"{\\\"type\\\":\\\"integer\\\"}\"}}")).ok;
    const plain = (try json.parseText(a, "{\"type\":\"text\"}")).ok;
    const shown = (try hf.text().render(a, messages, .{ .response_format = object }, &problem)).text;
    try t.expect(std.mem.indexOf(u8, shown, "## Response Format") != null);
    try t.expect(std.mem.indexOf(u8, shown, "\"object\"") != null);
    const string_schema = (try hf.text().render(a, messages, .{ .response_format = schema }, &problem)).text;
    try t.expect(std.mem.indexOf(u8, string_schema, "\"integer\"") != null);
    const none = (try hf.text().render(a, messages, .{}, &problem)).text;
    try t.expectEqualStrings(none, (try hf.text().render(a, messages, .{ .response_format = plain }, &problem)).text);
    hf.schema_prompt = false;
    try t.expectEqualStrings(none, (try hf.text().render(a, messages, .{ .response_format = object }, &problem)).text);
    try t.expect((try @import("hf_text.zig").schemaPrompt(null)) and (try @import("hf_text.zig").schemaPrompt("1")));
    try t.expect(!(try @import("hf_text.zig").schemaPrompt(" 0 ")));
}

const Script = struct {
    submitted: bool = false,
    seen: []const u32 = &.{},
    fn engine(s: *@This()) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 32768 };
    }
    fn submit(ctx: *anyopaque, id: api.Id, request: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const self: *@This() = @ptrCast(@alignCast(ctx));
        self.submitted = true;
        self.seen = request.prompt;
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .length } });
    }

    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};
const Reply = struct {
    code: u16 = 0,
    fn out(r: *@This()) @import("openai.zig").Out {
        return .{ .ctx = r, .vt = &.{ .open = open, .event = event, .reply = reply } };
    }
    fn open(_: *anyopaque, _: usize) error{Closed}!void {}
    fn event(_: *anyopaque, _: ?json.Value) error{Closed}!void {}
    fn reply(ctx: *anyopaque, code: u16, _: json.Value) void {
        const r: *@This() = @ptrCast(@alignCast(ctx));
        r.code = code;
    }
};

test "DeepSeek chat: a checkpoint without any renderer returns HTTP400 before engine submission" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try fixture(a, "other_family");
    defer tmp.deinit();
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, tmp.path, null, a, &problem);
    defer hf.deinit();
    var script: Script = .{};
    const srv = try @import("server.zig").Server.init(a, t.io, script.engine(), hf.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
    defer srv.deinit();
    var reply: Reply = .{};
    var conn = try @import("http_conn.zig").Conn.init(a, -1, "fixture");
    defer conn.deinit();
    const body = try json.newObject(a);
    try body.put(a, "model", .{ .string = "m" });
    try body.put(a, "max_tokens", try json.intValue(a, 1));
    try body.put(a, "messages", try tf.messages(a, "H"));
    @import("openai.zig").run(srv, a, reply.out(), .{ .conn = &conn }, true, .{ .object = body });
    try t.expectEqual(@as(u16, 400), reply.code);
    try t.expect(!script.submitted);
}

test "DeepSeek chat: the no-Jinja OpenAI route submits the native masked prompt with thinking metadata" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try fixture(a, "deepseek_v4");
    defer tmp.deinit();
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, tmp.path, null, a, &problem);
    defer hf.deinit();
    var script: Script = .{};
    const srv = try @import("server.zig").Server.init(a, t.io, script.engine(), hf.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
    defer srv.deinit();
    try t.expect(srv.thinking_switch);
    try t.expectEqualStrings("system", srv.late_system);
    try t.expect(srv.effort_levels.len >= 5);
    var reply: Reply = .{};
    var conn = try @import("http_conn.zig").Conn.init(a, -1, "fixture");
    defer conn.deinit();
    const msgs = try tf.messages(a, "H <｜User｜>");
    const body = try json.newObject(a);
    try body.put(a, "model", .{ .string = "m" });
    try body.put(a, "max_tokens", try json.intValue(a, 1));
    try body.put(a, "messages", msgs);
    try body.put(a, "reasoning_effort", .{ .string = "low" });
    @import("openai.zig").run(srv, a, reply.out(), .{ .conn = &conn }, true, .{ .object = body });
    try t.expectEqual(@as(u16, 200), reply.code);
    try t.expect(script.submitted);
    const expected = try hf.text().renderIds(a, msgs, .{ .enable_thinking = true, .reasoning_effort = "low" }, &problem);
    try t.expectEqualSlices(u32, expected, script.seen);
}

test "DeepSeek chat: explicit thinking off is the encoder's own switch, published and never refused" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try fixture(a, "deepseek_v41");
    defer tmp.deinit();
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, tmp.path, null, a, &problem);
    defer hf.deinit();
    var script: Script = .{};
    const srv = try @import("server.zig").Server.init(a, t.io, script.engine(), hf.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .use_drafts = false }, null);
    defer srv.deinit();
    try t.expect(srv.thinking_switch and srv.info.capability(.thinking_applicable) and srv.info.capability(.thinking_switch));
    const msgs = try tf.messages(a, "H");
    const off = try hf.text().renderIds(a, msgs, .{ .enable_thinking = false }, &problem);
    try t.expectEqualSlices(u32, &.{ hf.text().tokenId("<｜Assistant｜>").?, hf.text().tokenId("</think>").? }, off[off.len - 2 ..]);
    var reply: Reply = .{};
    var conn = try @import("http_conn.zig").Conn.init(a, -1, "fixture");
    defer conn.deinit();
    const body = (try json.parseText(a, "{\"model\":\"m\",\"max_tokens\":1,\"chat_template_kwargs\":{\"enable_thinking\":false}}")).ok;
    try body.object.put(a, "messages", msgs);
    @import("openai.zig").run(srv, a, reply.out(), .{ .conn = &conn }, true, body);
    try t.expectEqual(@as(u16, 200), reply.code);
    try t.expectEqualSlices(u32, off, script.seen);
}

test "DeepSeek chat: tool-only Jinja metadata does not replace the native encoder" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try fixture(a, "deepseek_v41");
    defer tmp.deinit();
    try tmp.tmp.dir.writeFile(t.io, .{ .sub_path = "tokenizer_config.json", .data =
        \\{"chat_template":{"tool_use":"No user query found {{ messages[0].content }}"}}
    });
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, tmp.path, null, a, &problem);
    defer hf.deinit();
    try t.expect(std.mem.indexOf(u8, hf.text().templateSource(), "No user query found") == null);
    try t.expect(std.mem.indexOf(u8, hf.renderer(), "own chat template is not used") != null);
    try t.expect(std.mem.indexOf(u8, hf.text().templateSource(), "thinking_mode") != null);
    const messages = try tf.messages(a, "H");
    try t.expect(std.mem.startsWith(u8, (try hf.text().render(a, messages, .{ .tools = .{ .array = &.{} } }, &problem)).text, "<｜begin▁of▁sentence｜>"));
    try t.expect(std.mem.startsWith(u8, (try hf.text().render(a, messages, .{}, &problem)).text, "<｜begin▁of▁sentence｜>"));
    var script: Script = .{};
    const srv = try @import("server.zig").Server.init(a, t.io, script.engine(), hf.text(), .{ .served_name = "m", .model_ids = &.{"m"} }, null);
    defer srv.deinit();
    try t.expect(!srv.needs_user_after_tool);
    try t.expect(srv.thinking_switch);
}

fn compatible(kind: []const u8, responses: bool, developer: bool) !void {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try fixture(a, kind);
    defer tmp.deinit();
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, tmp.path, null, a, &problem);
    defer hf.deinit();
    var script: Script = .{};
    const srv = try @import("server.zig").Server.init(a, t.io, script.engine(), hf.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
    defer srv.deinit();
    const raw = (try json.parseText(a, if (responses)
        \\{"model":"m","max_output_tokens":1,"input":[{"role":"user","content":"H"}],"tools":[{"type":"function","name":"f","parameters":{},"strict":true}]}
    else
        \\{"model":"m","max_tokens":1,"messages":[{"role":"user","content":"H"}],"tools":[{"type":"function","function":{"name":"f","parameters":{},"strict":true}}]}
    )).ok;
    if (developer) {
        const messages = (try json.parseText(a, "[{\"role\":\"developer\",\"content\":\"D\"},{\"role\":\"user\",\"content\":\"H\"}]")).ok;
        try raw.object.put(a, if (responses) "input" else "messages", messages);
        _ = raw.object.orderedRemove("tools");
    }
    const History = struct {
        pub fn conversation(_: @This(), cx: *@import("errors.zig").Cx, _: json.Value) @import("errors.zig").Refused![]json.Value {
            return cx.refuse("no previous response in this fixture");
        }
    };
    var cx: @import("errors.zig").Cx = .{ .a = a };
    const body = if (responses) (try @import("responses_translate.zig").translate(&cx, raw, History{})).chat else raw;
    var reply: Reply = .{};
    var conn = try @import("http_conn.zig").Conn.init(a, -1, "fixture");
    defer conn.deinit();
    @import("openai.zig").run(srv, a, reply.out(), .{ .conn = &conn }, true, body);
    try t.expectEqual(@as(u16, 200), reply.code);
    try t.expect(script.submitted);
    const control = try json.deepCopy(a, body);
    if (developer) try control.get("messages").?.array[0].object.put(a, "role", .{ .string = "system" }) else {
        const tool = control.get("tools").?.array[0].get("function").?;
        try t.expect(tool.get("strict").?.bool);
        try tool.object.put(a, "strict", .{ .bool = false });
    }
    const input = try @import("openai.zig").chatInput(srv, &cx, control);
    const expected = try @import("prompt.zig").renderIds(srv, &cx, input.messages, input.tools, false, null, true);
    try t.expectEqualSlices(u32, expected, script.seen);
}

test "DeepSeek chat: developer remains system on Chat and Responses for V4 and V4.1" {
    for ([_][]const u8{ "deepseek_v4", "deepseek_v41" }) |kind| for ([_]bool{ false, true }) |responses| try compatible(kind, responses, true);
}

test "DeepSeek chat: strict tools remain accepted on Chat and Responses for V4 and V4.1" {
    for ([_][]const u8{ "deepseek_v4", "deepseek_v41" }) |kind| for ([_]bool{ false, true }) |responses| try compatible(kind, responses, false);
}

test "DeepSeek chat: typed and served image markers keep separate token provenance" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try fixture(a, "deepseek_v41");
    defer tmp.deinit();
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, tmp.path, null, a, &problem);
    defer hf.deinit();
    const messages = (try json.parseText(a,
        \\[{"role":"user","content":[{"type":"text","text":"typed <｜deepseek_image｜>"},{"type":"image_url","image_url":{"url":"local"}},{"type":"text","text":"literal <​｜deepseek_image｜>"}]}]
    )).ok;
    const out = try hf.text().render(a, messages, .{ .images = true }, &problem);
    try t.expect(std.mem.indexOf(u8, out.text, "typed <｜deepseek_image｜>\n\n<｜deepseek_image｜>\n\nliteral <\u{200b}｜deepseek_image｜>") != null);
    var images: usize = 0;
    for (try out.encode(hf.text(), a, &problem)) |id| images += @intFromBool(id == hf.text().tokenId("<｜deepseek_image｜>").?);
    try t.expectEqual(@as(usize, 1), images);
}

test "DeepSeek chat: schema and legacy tool grammar retain precedence and refuse malformed values" {
    const env = @import("sys").env;
    const grammar = @import("tool_grammar.zig");
    const schema = @import("hf_text.zig").schemaPrompt;
    defer {
        _ = env.unsetenv("TENSORFOLD_TOOL_GRAMMAR");
        _ = env.unsetenv("TF_DSV41_TOOL_GRAMMAR");
    }
    _ = env.unsetenv("TENSORFOLD_TOOL_GRAMMAR");
    _ = env.unsetenv("TF_DSV41_TOOL_GRAMMAR");
    try t.expect(!try grammar.autoAllEnv());
    try t.expect(try schema(null));
    for ([_][:0]const u8{ "0", "1", " 1 ", "", " " }) |raw| {
        _ = env.setenv("TF_DSV41_TOOL_GRAMMAR", raw, 1);
        try t.expectEqual(std.mem.eql(u8, std.mem.trim(u8, raw, " "), "1"), try grammar.autoAllEnv());
        try @import("serve.zig").validateEnvironment();
        try t.expect(try schema(raw) or std.mem.eql(u8, raw, "0"));
    }
    for ([_][:0]const u8{ "true", "bad" }) |raw| {
        _ = env.setenv("TF_DSV41_TOOL_GRAMMAR", raw, 1);
        try t.expectError(error.InvalidEnvironment, grammar.autoAllEnv());
        try t.expectError(error.InvalidEnvironment, @import("serve.zig").validateEnvironment());
        if (!std.mem.eql(u8, raw, "true")) try t.expectError(error.InvalidEnvironment, schema(raw));
    }
    for ([_][]const u8{ "true", "on", "yes", "false", "off", "no", "TRUE", "Off" }) |raw| try t.expectError(error.InvalidEnvironment, schema(raw));
    _ = env.setenv("TENSORFOLD_TOOL_GRAMMAR", "0", 1);
    try t.expect(!try grammar.autoAllEnv());
    try @import("serve.zig").validateEnvironment();
    _ = env.setenv("TENSORFOLD_TOOL_GRAMMAR", "1", 1);
    try t.expect(try grammar.autoAllEnv());
}

test {
    _ = @import("deepseek_admission_test.zig");
    _ = @import("deepseek_encoding_test.zig");
}

test "DeepSeek chat: tool_choice none can keep the offered prompt ids with no calls enabled" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = try fixture(a, "deepseek_v41");
    defer tmp.deinit();
    var problem: []const u8 = "";
    const hf = try HfText.load(a, t.io, tmp.path, null, a, &problem);
    defer hf.deinit();
    var script: Script = .{};
    const srv = try @import("server.zig").Server.init(a, t.io, script.engine(), hf.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
    defer srv.deinit();
    const body = (try json.parseText(a,
        \\{"model":"m","max_tokens":1,"messages":[{"role":"user","content":"H"}],"tools":[{"type":"function","function":{"name":"f","parameters":{}}}]}
    )).ok;
    var cx: @import("errors.zig").Cx = .{ .a = a };
    const offered = try @import("tokens.zig").messageIds(srv, &cx, body);
    try body.object.put(a, "tool_choice", .{ .string = "none" });
    const hidden = try @import("tokens.zig").messageIds(srv, &cx, body);
    try t.expect(!std.mem.eql(u32, offered, hidden));
    srv.config.deepseek_keep_tool_prefix = true;
    try t.expectEqualSlices(u32, offered, try @import("tokens.zig").messageIds(srv, &cx, body));
    const input = try @import("openai.zig").chatInput(srv, &cx, body);
    try t.expect(input.tools.len == 0 and input.renderedTools().len == 1);
    var reply: Reply = .{};
    var conn = try @import("http_conn.zig").Conn.init(a, -1, "fixture");
    defer conn.deinit();
    @import("openai.zig").run(srv, a, reply.out(), .{ .conn = &conn }, true, body);
    try t.expectEqual(@as(u16, 200), reply.code);
    try t.expectEqualSlices(u32, offered, script.seen);
}
