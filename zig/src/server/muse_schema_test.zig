//! Muse Glimmer's template gets a json response_format as sent; other families and formats never see one.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const json = @import("json");
const HfText = @import("hf_text.zig").HfText;
const muse_schema = @import("muse_schema.zig");
const openai = @import("openai.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;
const expectEqualStrings = std.testing.expectEqualStrings;

// A synthetic template written for this test (not a release asset): it prints what it is given.
const template =
    \\{%- if response_format is defined -%}<|start|>system<|message|>{{ response_format.type }}
    \\{%- if response_format.json_schema is defined %} {{ response_format.json_schema.name }} {{ response_format.json_schema.schema | tojson }}
    \\{%- endif -%}<|eot|>{%- endif -%}
    \\{%- for m in messages -%}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{%- endfor -%}
    \\{%- if add_generation_prompt -%}<|start|>assistant<|message|>{%- endif -%}
;
const schema =
    \\{"type":"object","properties":{"zeta":{"type":"integer","maximum":18446744073709551615},
    \\"alpha":{"type":"string","description":"caf\u00e9 \u2713 \"q\""}},"required":["zeta","alpha"],"additionalProperties":false}
;
const rendered_schema = "{\"type\": \"object\", \"properties\": {\"zeta\": {\"type\": \"integer\", \"maximum\": 18446744073709551615}, " ++
    "\"alpha\": {\"type\": \"string\", \"description\": \"café ✓ \\\"q\\\"\"}}, \"required\": [\"zeta\", \"alpha\"], \"additionalProperties\": false}";
const turn = "<|start|>user<|message|>u<|eot|><|start|>assistant<|message|>";

/// A checkpoint directory whose tokenizer has one token per printable ASCII byte and three special tokens.
fn checkpoint(a: Allocator, io: std.Io, tmp: *std.testing.TmpDir, model_type: []const u8) ![]const u8 {
    var vocab: std.ArrayList(u8) = .empty;
    for (0x20..0x7f) |c| {
        const one = [_]u8{@intCast(c)};
        const key: []const u8 = switch (one[0]) {
            '"' => "\\\"",
            '\\' => "\\\\",
            else => &one,
        };
        try vocab.print(a, "\"{s}\":{d},", .{ key, c });
    }
    const tokenizer = try std.fmt.allocPrint(a, "{{\"model\":{{\"type\":\"BPE\",\"vocab\":{{{s}\"<|start|>\":300,\"<|message|>\":301," ++
        "\"<|eot|>\":302}},\"merges\":[]}},\"decoder\":{{\"type\":\"Fuse\"}},\"added_tokens\":[{{\"id\":300,\"content\":\"<|start|>\"," ++
        "\"special\":true}},{{\"id\":301,\"content\":\"<|message|>\",\"special\":true}},{{\"id\":302,\"content\":\"<|eot|>\",\"special\":true}}]}}", .{vocab.items});
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data = tokenizer });
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer_config.json", .data = "{\"eos_token\":\"<|eot|>\"}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "chat_template.jinja", .data = template });
    const config = try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\",\"eos_token_id\":302,\"vocab_size\":512}}", .{model_type});
    try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = config });
    return tmp.dir.realPathFileAlloc(io, ".", a);
}

fn format(a: Allocator, body: []const u8) !json.Value {
    return (try json.parse(a, body)).ok;
}

test "Muse Glimmer's template is given a json response_format exactly; absent or other formats, nothing changes" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const messages = try format(a, "[{\"role\":\"user\",\"content\":\"u\"}]");
    const json_schema = try format(a, "{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"answer\",\"strict\":true,\"schema\":" ++ schema ++ "}}");
    const json_object = try format(a, "{\"type\":\"json_object\"}");
    const ignored = [_]json.Value{ try format(a, "{\"type\":\"text\"}"), try format(a, "{\"type\":\"structural_tag\",\"structures\":[]}"), try format(a, "\"json_object\"") };
    const families = [_][]const u8{ "muse_glimmer", "muse_glimmer_text", "qwen3", "muse_spark" };
    for (families, [_]bool{ true, true, false, false }) |kind, muse| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var problem: []const u8 = "";
        const t = try HfText.load(gpa, io, try checkpoint(a, io, &tmp, kind), null, a, &problem);
        defer t.deinit();
        try std.testing.expectEqual(muse, t.muse_schema);
        try expectEqualStrings(turn, (try t.text().render(a, messages, .{}, &problem)).text);
        for (ignored) |rf| try expectEqualStrings(turn, (try t.text().render(a, messages, .{ .response_format = rf }, &problem)).text);
        const with_schema = (try t.text().render(a, messages, .{ .response_format = json_schema }, &problem)).text;
        const with_object = (try t.text().render(a, messages, .{ .response_format = json_object }, &problem)).text;
        try expectEqualStrings(if (muse) "<|start|>system<|message|>json_schema answer " ++ rendered_schema ++ "<|eot|>" ++ turn else turn, with_schema);
        try expectEqualStrings(if (muse) "<|start|>system<|message|>json_object<|eot|>" ++ turn else turn, with_object);
    }
}

test "muse_schema: only json_object and json_schema objects are forwarded, and only when on" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const kept = [_][]const u8{ "{\"type\":\"json_object\"}", "{\"type\":\"json_schema\",\"json_schema\":{\"schema\":{}}}" };
    for (kept) |body| {
        const rf = try format(a, body);
        try std.testing.expect(muse_schema.forwarded(rf) != null);
        var context: std.json.ObjectMap = .empty;
        try muse_schema.put(a, &context, false, rf);
        try std.testing.expectEqual(@as(usize, 0), context.count());
        try muse_schema.put(a, &context, true, rf);
        try std.testing.expectEqualStrings(rf.strField("type").?, context.get("response_format").?.object.get("type").?.string);
    }
    try std.testing.expectEqual(@as(?json.Value, null), muse_schema.forwarded(null));
    for ([_][]const u8{ "{\"type\":\"text\"}", "{\"type\":\"regex\"}", "{}", "{\"type\":1}", "\"json_object\"", "null", "[]" }) |body|
        try std.testing.expectEqual(@as(?json.Value, null), muse_schema.forwarded(try format(a, body)));
    for ([_][]const u8{ "muse_glimmer", "muse_glimmer_text" }) |kind| try std.testing.expect(muse_schema.named(kind));
    for ([_][]const u8{ "muse_spark", "muse_glimmer_vision", "Muse_Glimmer", "", "qwen3" }) |kind| try std.testing.expect(!muse_schema.named(kind));
}

const Script = struct {
    a: Allocator,
    prompt: []const u32 = &.{},
    structured: bool = false,

    fn engine(s: *Script) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 4096 };
    }
    fn submit(ctx: *anyopaque, id: api.Id, request: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const s: *Script = @ptrCast(@alignCast(ctx));
        s.prompt = s.a.dupe(u32, request.prompt) catch return error.Busy;
        s.structured = request.structure != null;
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        sink.event(sink.ctx, id, &.{ .tokens = &.{ '{', '}', 302 } });
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop } });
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
    status: ?u16 = null,
    whole: ?json.Value = null,

    fn out(r: *Reply) openai.Out {
        return .{ .ctx = r, .vt = &.{ .open = open, .event = event, .reply = reply } };
    }
    fn open(_: *anyopaque, _: usize) error{Closed}!void {}
    fn event(_: *anyopaque, _: ?json.Value) error{Closed}!void {}
    fn reply(ctx: *anyopaque, status_code: u16, value: json.Value) void {
        const r: *Reply = @ptrCast(@alignCast(ctx));
        r.status = status_code;
        r.whole = value;
    }
};

test "Muse Glimmer chat: the request's response_format schema reaches the prompt ids while its grammar holds the reply" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var problem: []const u8 = "";
    const text = try HfText.load(gpa, io, try checkpoint(a, io, &tmp, "muse_glimmer"), null, a, &problem);
    defer text.deinit();
    const fake = lanes.grammar_fake;
    const old = fake.install();
    defer _ = lanes.grammar.swapLibrary(old);
    var compiler = fake.compiler();
    var script = Script{ .a = a };
    const srv = try Server.init(gpa, io, script.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false }, null);
    defer srv.deinit();
    srv.info.structures = true;
    srv.grammars = &compiler;
    const messages = try format(a, "[{\"role\":\"user\",\"content\":\"u\"}]");
    const ascii_schema = "{\"type\":\"object\",\"properties\":{\"n\":{\"type\":\"integer\"}},\"required\":[\"n\"]}";
    const rf = "{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"answer\",\"schema\":" ++ ascii_schema ++ "}}";
    const cases = [_]struct { field: []const u8, system: []const u8, structured: bool }{
        .{ .field = "", .system = "", .structured = false },
        .{ .field = ",\"response_format\":" ++ rf, .system = "<|start|>system<|message|>json_schema answer {\"type\": \"object\", " ++
            "\"properties\": {\"n\": {\"type\": \"integer\"}}, \"required\": [\"n\"]}<|eot|>", .structured = true },
        .{ .field = ",\"response_format\":{\"type\":\"json_object\"}", .system = "<|start|>system<|message|>json_object<|eot|>", .structured = true },
        .{ .field = ",\"response_format\":{\"type\":\"text\"}", .system = "", .structured = false },
    };
    for (cases) |c| {
        const body = try format(a, try std.mem.concat(a, u8, &.{ "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"u\"}],\"max_tokens\":8", c.field, "}" }));
        var conn = Conn{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
        var response = Reply{};
        script.prompt = &.{};
        openai.run(srv, a, response.out(), .{ .conn = &conn }, true, body);
        try std.testing.expectEqual(@as(?u16, 200), response.status);
        try std.testing.expectEqual(c.structured, script.structured);
        const rf_value = if (c.field.len == 0) null else (try format(a, c.field[",\"response_format\":".len..]));
        const want = try text.text().render(a, messages, .{ .response_format = rf_value }, &problem);
        try expectEqualStrings(try std.mem.concat(a, u8, &.{ c.system, turn }), want.text);
        try std.testing.expectEqualSlices(u32, try want.encode(text.text(), a, &problem), script.prompt);
        const content = response.whole.?.get("choices").?.array[0].get("message").?.strField("content").?;
        try expectEqualStrings("{}", content);
    }
}
