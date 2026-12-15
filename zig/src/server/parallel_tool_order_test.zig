//! Flash Next renders tool results by position: on every backend a parallel call's results reach it in call order.
const std = @import("std");
const api = @import("engine_api");
const server = @import("root.zig");
const json = server.json;
const model_text = @import("model_text.zig");
const openai = @import("openai.zig");
const responses = @import("responses.zig");
const pre = @import("stream_preflight_test.zig");
const Conn = @import("http_conn.zig").Conn;
const HfText = @import("hf_text.zig").HfText;
const A = std.mem.Allocator;
const t = std.testing;

/// Bytes as tokens; a prompt is each user turn's text and each tool result as an anonymous <tool_response> block.
const Text = struct {
    positional: bool,

    fn text(x: *Text) model_text.Text {
        return .{ .positional_without_tools = x.positional, .positional_with_tools = x.positional, .ctx = x, .vtable = &.{ .encode = pre.TestText.encode, .decode = decode, .token_id = tokenId, .token_string = tokenString, .vocab_size = vocabSize, .eos_ids = eosIds, .render = render, .template_source = templateSource } };
    }
    fn decode(_: *anyopaque, a: A, ids: []const u32) A.Error![]u8 {
        const out = try a.alloc(u8, ids.len);
        for (ids, out) |id, *b| b.* = @intCast(id);
        return out;
    }
    fn tokenId(_: *anyopaque, _: []const u8) ?u32 {
        return null;
    }
    fn tokenString(_: *anyopaque, a: A, id: u32) A.Error![]u8 {
        return std.fmt.allocPrint(a, "{d}", .{id});
    }
    fn vocabSize(_: *anyopaque) u32 {
        return 256;
    }
    fn eosIds(_: *anyopaque) []const u32 {
        return &.{};
    }
    fn render(_: *anyopaque, a: A, messages: json.Value, _: model_text.RenderOptions, _: *[]const u8) model_text.Error!model_text.Rendered {
        var out: std.ArrayList(u8) = .empty;
        for (messages.array) |m| {
            const role = m.strField("role") orelse "";
            const content = m.strField("content") orelse "";
            if (std.mem.eql(u8, role, "tool")) try out.print(a, "<tool_response>{s}</tool_response>", .{content});
            if (std.mem.eql(u8, role, "user")) try out.print(a, "<user>{s}</user>", .{content});
        }
        return .{ .text = out.items };
    }
    fn templateSource(_: *anyopaque) []const u8 {
        return "";
    }
};

/// The loader's real text over byte tokens: its classification and its template's own render make the prompt.
const Loaded = struct {
    inner: model_text.Text,

    fn text(x: *Loaded) model_text.Text {
        return .{ .positional_without_tools = x.inner.positional_without_tools, .positional_with_tools = x.inner.positional_with_tools, .ctx = x, .vtable = &.{ .encode = pre.TestText.encode, .decode = Text.decode, .token_id = Text.tokenId, .token_string = Text.tokenString, .vocab_size = Text.vocabSize, .eos_ids = Text.eosIds, .render = render, .template_source = Text.templateSource } };
    }
    fn render(ctx: *anyopaque, a: A, messages: json.Value, options: model_text.RenderOptions, problem: *[]const u8) model_text.Error!model_text.Rendered {
        const x: *Loaded = @ptrCast(@alignCast(ctx));
        // byte tokens need no provenance: the template's own text is the prompt
        return .{ .text = (try x.inner.render(a, messages, options, problem)).text };
    }
};

fn bytesOf(comptime s: []const u8) [s.len]u32 {
    var out: [s.len]u32 = undefined;
    for (s, &out) |b, *id| id.* = b;
    return out;
}

const two_calls = bytesOf("<tool_call>\n{\"name\": \"lookup_status\", \"arguments\": {\"item_id\": \"A\"}}\n</tool_call>\n" ++
    "<tool_call>\n{\"name\": \"lookup_status\", \"arguments\": {\"item_id\": \"B\"}}\n</tool_call>");
const one_call = bytesOf("<tool_call>\n{\"name\": \"lookup_status\", \"arguments\": {\"item_id\": \"A\"}}\n</tool_call>");

/// The call engine under the lane host's default name, as CUDA, HIP and XPU serve: each prompt it got is kept.
const Recorder = struct {
    inner: pre.CallEngine = .{},
    gpa: A,
    prompts: std.ArrayList([]const u8) = .empty,

    fn engine(r: *Recorder) api.Engine {
        return .{ .ctx = r, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 4096 };
    }
    fn submit(ctx: *anyopaque, id: api.Id, q: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const r: *Recorder = @ptrCast(@alignCast(ctx));
        const bytes = r.gpa.alloc(u8, q.prompt.len) catch return error.InvalidRequest;
        for (q.prompt, bytes) |p, *b| b.* = @intCast(p);
        r.prompts.append(r.gpa, bytes) catch return error.InvalidRequest;
        const e = r.inner.engine();
        return e.vtable.submit(e.ctx, id, q, sink);
    }
    fn cancel(_: *anyopaque, _: api.Id) void {}
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

const Route = enum { chat, responses };

const Wire = struct {
    a: A,
    bytes: std.ArrayList(u8) = .empty,
    fn write(p: *anyopaque, bytes: []const u8) error{Closed}!void {
        const w: *@This() = @ptrCast(@alignCast(p));
        w.bytes.appendSlice(w.a, bytes) catch return error.Closed;
    }
};

/// One server over the recorder and `text`, which says whether its template renders results by position.
const Fixture = struct {
    backend: Recorder,
    srv: *server.Server = undefined,

    fn init(f: *Fixture, a: A, text: model_text.Text, calls: []const u32) !void {
        f.* = .{ .backend = .{ .gpa = a, .inner = .{ .tokens = calls } } };
        f.srv = try server.Server.init(t.allocator, t.io, f.backend.engine(), text, .{ .served_name = "test-model", .model_ids = &.{"test-model"}, .enable_thinking = false, .use_drafts = false }, null);
        try t.expectEqualStrings("lanes", f.srv.info.name);
    }

    /// `body` through the route's own POST handler: the reply's JSON body.
    fn post(f: *Fixture, a: A, route: Route, body: []const u8) !json.Value {
        var wire: Wire = .{ .a = a };
        var headers = [_]@import("http_conn.zig").Header{.{ .name = "Content-Length", .value = try std.fmt.allocPrint(a, "{d}", .{body.len}) }};
        var c: Conn = .{ .fd = -1, .peer = "", .buf = try a.dupe(u8, body), .end = body.len, .gpa = a, .version = "HTTP/1.1", .method = "POST", .path = "", .headers = &headers, .write_hooks = .{ .ctx = &wire, .write = Wire.write } };
        if (route == .chat) openai.post(f.srv, &c, a, true) else responses.post(f.srv, &c, a);
        try t.expect(std.mem.startsWith(u8, wire.bytes.items, "HTTP/1.1 200 "));
        const head_end = std.mem.indexOf(u8, wire.bytes.items, "\r\n\r\n") orelse return error.NoBody;
        return (try json.parse(a, wire.bytes.items[head_end + 4 ..])).ok;
    }
};

/// Both render modes' flag when they agree; null for a template that reads results differently with tools offered.
fn bothModes(x: model_text.Text) ?bool {
    return if (x.positional_without_tools == x.positional_with_tools) x.positional_without_tools else null;
}

/// Whether the second turn offers tools; the first always does, so the engine's calls are parsed.
var second_tools = true;

const tools_chat = ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"lookup_status\",\"parameters\":{\"type\":\"object\"}}}]";
const tools_responses = ",\"tools\":[{\"type\":\"function\",\"name\":\"lookup_status\",\"parameters\":{\"type\":\"object\"}}]";
const active = "REGISTERED - ACTIVE"; // item A's status
const dead = "ABANDONED - DEAD"; // item B's status

/// The ids the server gave the first turn's calls, in call order.
fn callIds(a: A, route: Route, reply: json.Value) ![]const []const u8 {
    var ids: std.ArrayList([]const u8) = .empty;
    if (route == .chat) {
        const calls = reply.get("choices").?.array[0].get("message").?.get("tool_calls").?;
        for (calls.array) |c| try ids.append(a, c.strField("id").?);
    } else for (reply.get("output").?.array) |item| {
        if (std.mem.eql(u8, item.strField("type") orelse "", "function_call")) try ids.append(a, item.strField("call_id").?);
    }
    for (ids.items) |id| try t.expect(std.mem.startsWith(u8, id, "call_") and id.len == "call_".len + 24);
    return ids.items;
}

/// The second turn: the first turn's calls under their server ids, then the results for `order` (indexes into calls).
fn secondTurn(a: A, route: Route, ids: []const []const u8, order: []const usize) ![]const u8 {
    const items = [_][]const u8{ "A", "B" };
    const outputs = [_][]const u8{ active, dead };
    var b: std.ArrayList(u8) = .empty;
    try b.appendSlice(a, if (route == .chat) "{\"model\":\"test-model\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":\"status?\"}," ++
        "{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[" else "{\"model\":\"test-model\",\"max_output_tokens\":64,\"store\":false,\"input\":[" ++
        "{\"role\":\"user\",\"content\":\"status?\"}");
    for (ids, 0..) |id, i| {
        const args = try std.fmt.allocPrint(a, "{{\\\"item_id\\\":\\\"{s}\\\"}}", .{items[i]});
        if (route == .chat) {
            try b.print(a, "{s}{{\"id\":\"{s}\",\"type\":\"function\",\"function\":{{\"name\":\"lookup_status\",\"arguments\":\"{s}\"}}}}", .{ if (i > 0) "," else "", id, args });
        } else try b.print(a, ",{{\"type\":\"function_call\",\"call_id\":\"{s}\",\"name\":\"lookup_status\",\"arguments\":\"{s}\"}}", .{ id, args });
    }
    if (route == .chat) try b.appendSlice(a, "]}");
    for (order) |i| {
        if (route == .chat) {
            try b.print(a, ",{{\"role\":\"tool\",\"tool_call_id\":\"{s}\",\"content\":\"{s}\"}}", .{ ids[i], outputs[i] });
        } else try b.print(a, ",{{\"type\":\"function_call_output\",\"call_id\":\"{s}\",\"output\":\"{s}\"}}", .{ ids[i], outputs[i] });
    }
    try b.appendSlice(a, if (!second_tools) "]}" else if (route == .chat) "]" ++ tools_chat ++ "}" else "]" ++ tools_responses ++ "}");
    return b.items;
}

/// The tool_response blocks of the second turn's prompt, under a text whose `positional` flag is set by hand.
fn secondPrompt(a: A, route: Route, positional: bool, calls: []const u32, order: []const usize) ![]const u8 {
    var fake: Text = .{ .positional = positional };
    return secondPromptWith(a, route, fake.text(), calls, order);
}

/// The tool_response blocks of the prompt the engine got for the second turn, as one string.
fn secondPromptWith(a: A, route: Route, text: model_text.Text, calls: []const u32, order: []const usize) ![]const u8 {
    var f: Fixture = undefined;
    try f.init(a, text, calls);
    defer f.srv.deinit();
    const first = if (route == .chat)
        "{\"model\":\"test-model\",\"max_tokens\":200,\"messages\":[{\"role\":\"user\",\"content\":\"status?\"}]" ++ tools_chat ++ "}"
    else
        "{\"model\":\"test-model\",\"max_output_tokens\":200,\"store\":false,\"input\":\"status?\"" ++ tools_responses ++ "}";
    const ids = try callIds(a, route, try f.post(a, route, first));
    try t.expectEqual(if (calls.len == two_calls.len) @as(usize, 2) else 1, ids.len);
    _ = try f.post(a, route, try secondTurn(a, route, ids, order));
    try t.expectEqual(@as(usize, 2), f.backend.prompts.items.len);
    const prompt = f.backend.prompts.items[1];
    const start = std.mem.indexOf(u8, prompt, "<tool_response>") orelse return error.NoToolResponse;
    return prompt[start..];
}

const a_block = "<tool_response>" ++ active ++ "</tool_response>";
const b_block = "<tool_response>" ++ dead ++ "</tool_response>";

test "parallel tool order: Flash Next under the lanes host gets A's status first however the results arrive" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]Route{ .chat, .responses }) |route| {
        try t.expectEqualStrings(a_block ++ b_block, try secondPrompt(a, route, true, &two_calls, &.{ 1, 0 }));
        try t.expectEqualStrings(a_block ++ b_block, try secondPrompt(a, route, true, &two_calls, &.{ 0, 1 }));
    }
}

test "parallel tool order: a text that is not positional keeps arrival order, and one call renders as sent" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]Route{ .chat, .responses }) |route| {
        try t.expectEqualStrings(b_block ++ a_block, try secondPrompt(a, route, false, &two_calls, &.{ 1, 0 }));
        try t.expectEqualStrings(a_block ++ b_block, try secondPrompt(a, route, false, &two_calls, &.{ 0, 1 }));
        for ([_]bool{ true, false }) |positional|
            try t.expectEqualStrings(a_block, try secondPrompt(a, route, positional, &one_call, &.{0}));
    }
}

test "parallel tool order: Flash Next's model_type marks its own template and an anonymous override, not a named one" {
    const gpa = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data =
        \\{"model":{"type":"BPE","vocab":{"H":0},"merges":[]},"added_tokens":[]}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "chat_template.jinja", .data = "own{{ messages[0].content }}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "override.jinja", .data = "override{{ messages[0].content }}" });
    try tmp.dir.writeFile(io, .{ .sub_path = "named.jinja", .data = named_template });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const path = try std.fmt.allocPrint(a, "{s}/override.jinja", .{dir});
    const named = try std.fmt.allocPrint(a, "{s}/named.jinja", .{dir});
    var problem: []const u8 = "";
    const cases = [_]struct { kind: []const u8, flash_next: bool }{
        .{ .kind = "qwen4_exp", .flash_next = true },
        .{ .kind = "qwen4_moe", .flash_next = true }, // checkpoint_config renames it qwen4_exp, as the engines do
        .{ .kind = "qwen4_exp_text", .flash_next = false },
        .{ .kind = "qwen4", .flash_next = false },
        .{ .kind = "qwen3_5", .flash_next = false },
        .{ .kind = "llama", .flash_next = false },
    };
    for (cases) |c| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\"}}", .{c.kind}) });
        for ([_]?[]const u8{ null, path }) |template| {
            const hf = try HfText.load(gpa, io, dir, template, a, &problem);
            defer hf.deinit();
            try t.expectEqual(@as(?bool, c.flash_next), bothModes(hf.text()));
        }
        const by_id = try HfText.load(gpa, io, dir, named, a, &problem);
        defer by_id.deinit();
        try t.expectEqual(@as(?bool, false), bothModes(by_id.text()));
    }
    try tmp.dir.deleteFile(io, "config.json");
    const bare = try HfText.load(gpa, io, dir, null, a, &problem);
    defer bare.deinit();
    try t.expectEqual(@as(?bool, false), bothModes(bare.text()));
}

/// A --chat-template file that names each result by its call: the loader must keep the client's order for it.
const named_template = "{% for m in messages %}{% if m.role == 'user' %}<user>{{ m.content }}</user>{% elif m.role == 'tool' %}" ++
    "<tool_response>{{ m.tool_call_id }}={{ m.content }}</tool_response>{% endif %}{% endfor %}";
const anonymous_template = "{% for m in messages %}{% if m.role == 'user' %}<user>{{ m.content }}</user>{% elif m.role == 'tool' %}" ++
    "<tool_response>{{ m.content }}</tool_response>{% endif %}{% endfor %}";

/// Whether A's status precedes B's in the second turn's prompt, with config.json from `dir` and `override` as template.
fn loadedAFirst(gpa: A, a: A, dir: []const u8, override: []const u8, route: Route, order: []const usize, ids: bool) !bool {
    var problem: []const u8 = "";
    const hf = try HfText.load(gpa, t.io, dir, override, a, &problem);
    defer hf.deinit();
    var loaded: Loaded = .{ .inner = hf.text() };
    const prompt = try secondPromptWith(a, route, loaded.text(), &two_calls, order);
    try t.expectEqual(ids, std.mem.indexOf(u8, prompt, "<tool_response>call_") != null);
    const at_a = std.mem.indexOf(u8, prompt, active) orelse return error.NoResult;
    const at_b = std.mem.indexOf(u8, prompt, dead) orelse return error.NoResult;
    return at_a < at_b;
}

test "parallel tool order: a --chat-template that renders call IDs keeps arrival order through the loader and both routes" {
    const gpa = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data =
        \\{"model":{"type":"BPE","vocab":{"H":0},"merges":[]},"added_tokens":[]}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "named.jinja", .data = named_template });
    try tmp.dir.writeFile(io, .{ .sub_path = "anonymous.jinja", .data = anonymous_template });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const named = try std.fmt.allocPrint(a, "{s}/named.jinja", .{dir});
    const anonymous = try std.fmt.allocPrint(a, "{s}/anonymous.jinja", .{dir});
    for ([_][]const u8{ "qwen4_moe", "qwen4_exp", "llama" }) |kind| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\"}}", .{kind}) });
        const flash_next = !std.mem.eql(u8, kind, "llama");
        for ([_]Route{ .chat, .responses }) |route| {
            try t.expect(!try loadedAFirst(gpa, a, dir, named, route, &.{ 1, 0 }, true));
            try t.expect(try loadedAFirst(gpa, a, dir, named, route, &.{ 0, 1 }, true));
            try t.expectEqual(flash_next, try loadedAFirst(gpa, a, dir, anonymous, route, &.{ 1, 0 }, false));
            try t.expect(try loadedAFirst(gpa, a, dir, anonymous, route, &.{ 0, 1 }, false));
        }
    }
}

/// Anonymous templates whose text still names tool_call_id: in a comment, as plain text, or set and never rendered.
const commented_template = "{# tool_call_id #}" ++ anonymous_template;
const mentioned_template = "<note>results carry no tool_call_id</note>" ++ anonymous_template;
const unused_template = "{% for m in messages %}{% if m.role == 'user' %}<user>{{ m.content }}</user>{% elif m.role == 'tool' %}" ++
    "{% set id = m.tool_call_id %}<tool_response>{{ m.content }}</tool_response>{% endif %}{% endfor %}";
/// Names each result by its call's function, found through tool_call_id without rendering the ID itself.
const looked_up_template = "{% for m in messages %}{% if m.role == 'tool' %}<tool_response>{% for p in messages %}{% if p.tool_calls %}" ++
    "{% for c in p.tool_calls %}{% if c.id == m.tool_call_id %}{{ c.function.name }}:{% endif %}{% endfor %}{% endif %}{% endfor %}" ++
    "{{ m.content }}</tool_response>{% endif %}{% endfor %}";

test "parallel tool order: an override is classified by what it renders, not by the text tool_call_id in its source" {
    const gpa = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data =
        \\{"model":{"type":"BPE","vocab":{"H":0},"merges":[]},"added_tokens":[]}
    });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const cases = [_]struct { name: []const u8, source: []const u8, positional: bool }{
        .{ .name = "commented.jinja", .source = commented_template, .positional = true },
        .{ .name = "mentioned.jinja", .source = mentioned_template, .positional = true },
        .{ .name = "unused.jinja", .source = unused_template, .positional = true },
        .{ .name = "anonymous.jinja", .source = anonymous_template, .positional = true },
        .{ .name = "named.jinja", .source = named_template, .positional = false },
        .{ .name = "looked_up.jinja", .source = looked_up_template, .positional = false },
    };
    var problem: []const u8 = "";
    for ([_][]const u8{ "qwen4_moe", "qwen4_exp", "llama" }) |kind| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\"}}", .{kind}) });
        const flash_next = !std.mem.eql(u8, kind, "llama");
        for (cases) |c| {
            try tmp.dir.writeFile(io, .{ .sub_path = c.name, .data = c.source });
            const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ dir, c.name });
            const hf = try HfText.load(gpa, io, dir, path, a, &problem);
            defer hf.deinit();
            try t.expectEqual(@as(?bool, flash_next and c.positional), bothModes(hf.text()));
            if (!c.positional) continue;
            // reversed results reach the positional template in call order; in-order results and a lone call stay put
            for ([_]Route{ .chat, .responses }) |route| {
                try t.expectEqual(flash_next, try loadedAFirst(gpa, a, dir, path, route, &.{ 1, 0 }, false));
                try t.expect(try loadedAFirst(gpa, a, dir, path, route, &.{ 0, 1 }, false));
                var loaded: Loaded = .{ .inner = hf.text() };
                const lone = try secondPromptWith(a, route, loaded.text(), &one_call, &.{0});
                try t.expect(std.mem.indexOf(u8, lone, active) != null and std.mem.indexOf(u8, lone, dead) == null);
            }
        }
    }
}

/// Renders each result's call ID only when the request offers no tools: anonymous, by position, when it offers some.
const untooled_ids_template = "{% for m in messages %}{% if m.role == 'user' %}<user>{{ m.content }}</user>{% elif m.role == 'tool' %}" ++
    "<tool_response>{% if not tools %}{{ m.tool_call_id }}={% endif %}{{ m.content }}</tool_response>{% endif %}{% endfor %}";
/// The reverse: call IDs only when the request offers tools.
const tooled_ids_template = "{% for m in messages %}{% if m.role == 'user' %}<user>{{ m.content }}</user>{% elif m.role == 'tool' %}" ++
    "<tool_response>{% if tools %}{{ m.tool_call_id }}={% endif %}{{ m.content }}</tool_response>{% endif %}{% endfor %}";

test "parallel tool order: an override is judged in the mode each request renders, with tools offered and without" {
    const gpa = t.allocator;
    const io = t.io;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "tokenizer.json", .data =
        \\{"model":{"type":"BPE","vocab":{"H":0},"merges":[]},"added_tokens":[]}
    });
    try tmp.dir.writeFile(io, .{ .sub_path = "untooled.jinja", .data = untooled_ids_template });
    try tmp.dir.writeFile(io, .{ .sub_path = "tooled.jinja", .data = tooled_ids_template });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const untooled = try std.fmt.allocPrint(a, "{s}/untooled.jinja", .{dir});
    const tooled = try std.fmt.allocPrint(a, "{s}/tooled.jinja", .{dir});
    defer second_tools = true;
    var problem: []const u8 = "";
    for ([_][]const u8{ "qwen4_moe", "qwen4_exp", "llama" }) |kind| {
        try tmp.dir.writeFile(io, .{ .sub_path = "config.json", .data = try std.fmt.allocPrint(a, "{{\"model_type\":\"{s}\"}}", .{kind}) });
        const flash_next = !std.mem.eql(u8, kind, "llama");
        const u = try HfText.load(gpa, io, dir, untooled, a, &problem);
        defer u.deinit();
        try t.expect(!u.text().positional_without_tools);
        try t.expectEqual(flash_next, u.text().positional_with_tools);
        const w = try HfText.load(gpa, io, dir, tooled, a, &problem);
        defer w.deinit();
        try t.expectEqual(flash_next, w.text().positional_without_tools);
        try t.expect(!w.text().positional_with_tools);
        for ([_]Route{ .chat, .responses }) |route| {
            // a real follow-up offering lookup_status: the first override renders anonymously, so call order decides
            second_tools = true;
            try t.expectEqual(flash_next, try loadedAFirst(gpa, a, dir, untooled, route, &.{ 1, 0 }, false));
            try t.expect(try loadedAFirst(gpa, a, dir, untooled, route, &.{ 0, 1 }, false));
            var loaded: Loaded = .{ .inner = u.text() };
            const lone = try secondPromptWith(a, route, loaded.text(), &one_call, &.{0});
            try t.expect(std.mem.indexOf(u8, lone, active) != null and std.mem.indexOf(u8, lone, dead) == null);
            try t.expect(!try loadedAFirst(gpa, a, dir, tooled, route, &.{ 1, 0 }, true));
            try t.expect(try loadedAFirst(gpa, a, dir, tooled, route, &.{ 0, 1 }, true));
            second_tools = false;
            try t.expect(!try loadedAFirst(gpa, a, dir, untooled, route, &.{ 1, 0 }, true));
            try t.expect(try loadedAFirst(gpa, a, dir, untooled, route, &.{ 0, 1 }, true));
            try t.expectEqual(flash_next, try loadedAFirst(gpa, a, dir, tooled, route, &.{ 1, 0 }, false));
            try t.expect(try loadedAFirst(gpa, a, dir, tooled, route, &.{ 0, 1 }, false));
        }
    }
}
