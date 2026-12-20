//! POST /v1/chat/completions/render via key gate and dispatcher: the chat route's prompt ids and refusals, no run.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const model_text = @import("model_text.zig");
const routes = @import("routes.zig");
const server = @import("server.zig");
const http = @import("http_conn.zig");
const http_body = @import("http_body.zig");
const auth = @import("auth.zig");
const auth_gate = @import("auth_gate.zig");
const scope = @import("auth_scope.zig");
const Allocator = std.mem.Allocator;
const t = std.testing;

/// Bytes as tokens; a render is messages, tools, choice, thinking switch and effort, so each shows in the ids.
const JsonText = struct {
    fn text() model_text.Text {
        return .{ .ctx = undefined, .vtable = &.{ .encode = encode, .decode = decode, .token_id = tokenId, .token_string = tokenString, .vocab_size = vocabSize, .eos_ids = eosIds, .render = render, .template_source = templateSource } };
    }
    fn encode(_: *anyopaque, a: Allocator, input: []const u8, _: bool) model_text.Error![]u32 {
        const ids = try a.alloc(u32, input.len);
        for (input, ids) |byte, *id| id.* = byte;
        return ids;
    }
    fn decode(_: *anyopaque, a: Allocator, ids: []const u32) Allocator.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        for (ids) |id| if (id < 256) try out.append(a, @intCast(id));
        return out.toOwnedSlice(a);
    }
    fn tokenId(_: *anyopaque, _: []const u8) ?u32 {
        return null;
    }
    fn tokenString(_: *anyopaque, a: Allocator, id: u32) Allocator.Error![]u8 {
        return std.fmt.allocPrint(a, "{d}", .{id});
    }
    fn vocabSize(_: *anyopaque) u32 {
        return 256;
    }
    fn eosIds(_: *anyopaque) []const u32 {
        return &.{};
    }
    fn render(_: *anyopaque, a: Allocator, messages: json.Value, opts: model_text.RenderOptions, _: *[]const u8) model_text.Error!model_text.Rendered {
        const said = try json.stringify(a, messages, .{});
        const tools = if (opts.tools) |v| try json.stringify(a, v, .{}) else "";
        const choice = if (opts.tool_choice) |v| try json.stringify(a, v, .{}) else "";
        const think: []const u8 = if (opts.enable_thinking) "<think>" else "";
        return .{ .text = try std.mem.concat(a, u8, &.{ said, tools, choice, think, opts.reasoning_effort orelse "" }) };
    }
    fn templateSource(_: *anyopaque) []const u8 {
        return "{% if enable_thinking %}{% if reasoning_effort in ['low', 'high'] %}{% endif %}{% endif %}";
    }
};

/// The last submitted prompt's ids and how many requests reached the engine; every reply is one token.
const Engine = struct {
    window: u32 = 4096,
    mutex: std.Io.Mutex = .init,
    prompt: [4096]u32 = undefined,
    len: usize = 0,
    count: usize = 0,

    fn engine(e: *Engine) api.Engine {
        return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn cast(ctx: *anyopaque) *Engine {
        return @ptrCast(@alignCast(ctx));
    }
    fn info(ctx: *anyopaque) api.Info {
        return .{ .context_window = cast(ctx).window };
    }
    fn submit(ctx: *anyopaque, id: api.Id, req: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const e = cast(ctx);
        e.mutex.lockUncancelable(t.io);
        @memcpy(e.prompt[0..req.prompt.len], req.prompt);
        e.len = req.prompt.len;
        e.count += 1;
        e.mutex.unlock(t.io);
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        sink.event(sink.ctx, id, &.{ .tokens = &.{'x'} });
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

const plain: server.Config = .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false };

/// The bytes a route writes, in place of a socket.
const Wire = struct {
    a: Allocator,
    bytes: std.ArrayList(u8) = .empty,
    fn write(p: *anyopaque, bytes: []const u8) error{Closed}!void {
        const w: *Wire = @ptrCast(@alignCast(p));
        w.bytes.appendSlice(w.a, bytes) catch return error.Closed;
    }
};

const Answer = struct { status: u16, body: []const u8 };

/// One POST as the connection thread runs it: the key gate when `keys` is set (`key` as bearer), then the route.
fn send(srv: *server.Server, a: Allocator, path: []const u8, body: []const u8, keys: ?*auth.Store, key: ?[]const u8, length: ?usize) !Answer {
    var wire: Wire = .{ .a = a };
    var headers: std.ArrayList(http.Header) = .empty;
    try headers.append(a, .{ .name = "Content-Length", .value = try std.fmt.allocPrint(a, "{d}", .{length orelse body.len}) });
    if (key) |k| try headers.append(a, .{ .name = "Authorization", .value = try std.fmt.allocPrint(a, "Bearer {s}", .{k}) });
    var c: http.Conn = .{ .fd = -1, .peer = "127.0.0.1", .buf = try a.dupe(u8, body), .end = body.len, .gpa = a, .version = "HTTP/1.1", .method = "POST", .path = path, .headers = headers.items, .key_scopes = if (keys == null) scope.full else .{}, .write_hooks = .{ .ctx = &wire, .write = Wire.write } };
    if (keys == null or auth_gate.admit(keys, &c, a)) routes.dispatch(srv, &c, a);
    const out = wire.bytes.items;
    const at = std.mem.indexOf(u8, out, "\r\n\r\n") orelse return error.MissingHttpHead;
    return .{ .status = try std.fmt.parseInt(u16, out["HTTP/1.1 ".len..][0..3], 10), .body = out[at + 4 ..] };
}

fn post(srv: *server.Server, a: Allocator, path: []const u8, body: []const u8) !Answer {
    return send(srv, a, path, body, null, null, null);
}

fn promptIds(a: Allocator, v: json.Value) ![]u32 {
    const list = v.get("prompt_token_ids").?.array;
    const out = try a.alloc(u32, list.len);
    for (list, out) |id, *slot| slot.* = @intCast(id.int64().?);
    return out;
}

const bodies = [_][]const u8{
    \\{"messages":[{"role":"user","content":"Hi"}]}
    ,
    \\{"model":"m","messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Weather in Oslo?"}],"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}],"tool_choice":"auto"}
    ,
    \\{"messages":[{"role":"user","content":"Think first."}],"chat_template_kwargs":{"enable_thinking":true},"reasoning_effort":"high"}
    ,
    \\{"messages":[{"role":"user","content":"Plan."}],"reasoning_effort":"low","stream":true}
    ,
    \\{"messages":[{"role":"user","content":"Call it."}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"tool_choice":"none","parallel_tool_calls":false}
    ,
    \\{"messages":[{"role":"user","content":"Oslo?"},{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"weather","arguments":"{\"city\":\"Oslo\"}"}}]},{"role":"tool","tool_call_id":"c1","content":"sunny"}],"tools":[{"type":"function","function":{"name":"weather","parameters":{"type":"object"}}}]}
    ,
    \\{"messages":[{"role":"user","content":"Na\u00efve \u2603 caf\u00e9"}],"chat_template_kwargs":{"enable_thinking":false}}
};

test "chat render: the ids are exactly the prompt POST /v1/chat/completions submits for the same body, and nothing runs" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var engine: Engine = .{};
    const srv = try server.Server.init(t.allocator, t.io, engine.engine(), JsonText.text(), plain, null);
    defer srv.deinit();
    for (bodies) |body| {
        const before = engine.count;
        const got = try post(srv, a, "/v1/chat/completions/render", body);
        if (got.status != 200) std.debug.print("render {d}: {s}\n", .{ got.status, got.body });
        try t.expectEqual(@as(u16, 200), got.status);
        try t.expectEqual(before, engine.count); // rendered, never submitted
        const v = (try json.parse(a, got.body)).ok;
        try t.expectEqual(@as(usize, 5), v.object.count());
        try t.expectEqualStrings("chat.completion.render", v.strField("object").?);
        try t.expectEqualStrings("m", v.strField("model").?);
        const rendered = try promptIds(a, v);
        try t.expectEqual(@as(i64, @intCast(rendered.len)), v.get("prompt_tokens").?.int64().?);
        try t.expectEqualStrings(try JsonText.decode(undefined, a, rendered), v.strField("prompt").?);
        // the same body on the chat route: its submitted ids and its usage count
        const chat = try post(srv, a, "/v1/chat/completions", body);
        try t.expectEqual(@as(u16, 200), chat.status);
        try t.expectEqual(before + 1, engine.count);
        try t.expectEqualSlices(u32, engine.prompt[0..engine.len], rendered);
        if (std.mem.indexOf(u8, body, "\"stream\":true") == null) {
            const reply = (try json.parse(a, chat.body)).ok;
            try t.expectEqual(v.get("prompt_tokens").?.int64().?, reply.get("usage").?.get("prompt_tokens").?.int64().?);
        }
    }
    // the switches reach the render: thinking and effort change the ids, as they change the chat route's
    const on = (try json.parse(a, (try post(srv, a, "/chat/completions/render", bodies[2])).body)).ok;
    try t.expect(std.mem.endsWith(u8, on.strField("prompt").?, "<think>high"));
    const off = (try json.parse(a, (try post(srv, a, "/v1/chat/completions/render", bodies[6])).body)).ok;
    try t.expect(std.mem.indexOf(u8, off.strField("prompt").?, "<think>") == null);
}

test "chat render: refusals are the chat route's own status and body, and refused bodies never run" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var engine: Engine = .{ .window = 48 };
    const srv = try server.Server.init(t.allocator, t.io, engine.engine(), JsonText.text(), plain, null);
    defer srv.deinit();
    const refused = [_][]const u8{
        "{}",
        "{\"messages\":\"Hi\"}",
        "{\"messages\":[]}",
        "not json",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"reasoning_effort\":\"extreme\"}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"parallel_tool_calls\":\"no\"}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}],\"tool_choice\":\"required\"}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"this prompt is longer than the forty-eight token window\"}]}",
    };
    for (refused) |body| {
        const got = try post(srv, a, "/v1/chat/completions/render", body);
        const chat = try post(srv, a, "/v1/chat/completions", body);
        if (got.status != chat.status or !std.mem.eql(u8, got.body, chat.body)) std.debug.print("{s}\nrender {d}: {s}\nchat {d}: {s}\n", .{ body, got.status, got.body, chat.status, chat.body });
        try t.expect(got.status >= 400 and got.status < 500);
        try t.expectEqual(chat.status, got.status);
        try t.expectEqualStrings(chat.body, got.body);
    }
    try t.expectEqual(@as(usize, 0), engine.count);
    // the chat route's body limit: a declared length past it is refused before the body is read
    const over = try send(srv, a, "/v1/chat/completions/render", "{}", null, null, http_body.limit + 1);
    const chat_over = try send(srv, a, "/v1/chat/completions", "{}", null, null, http_body.limit + 1);
    try t.expectEqual(@as(u16, 400), over.status);
    try t.expectEqual(chat_over.status, over.status);
    try t.expectEqualStrings(chat_over.body, over.body);
    try t.expectEqual(@as(usize, 0), engine.count);
}

test "chat render: the key gate answers 401 without a valid key and 403 to a key without inference, as chat does" {
    const KeyFile = @import("auth_scope_test.zig").KeyFile;
    var file = try KeyFile.init("app[inference]: app-secret\nmonitor[read]: read-secret\n");
    defer file.deinit();
    var problem: []const u8 = "";
    var keys = try auth.Store.init(t.allocator, &.{"cli-secret"}, "", file.path, false, &problem);
    defer keys.deinit();
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var engine: Engine = .{};
    const srv = try server.Server.init(t.allocator, t.io, engine.engine(), JsonText.text(), plain, null);
    defer srv.deinit();
    const body = bodies[0];
    for ([_][]const u8{ "/v1/chat/completions/render", "/chat/completions/render" }) |path| {
        for ([_]struct { key: ?[]const u8, status: u16 }{
            .{ .key = null, .status = 401 },
            .{ .key = "wrong-secret", .status = 401 },
            .{ .key = "read-secret", .status = 403 },
            .{ .key = "app-secret", .status = 200 },
            .{ .key = "cli-secret", .status = 200 },
        }) |case| {
            const got = try send(srv, a, path, body, &keys, case.key, null);
            const chat = try send(srv, a, "/v1/chat/completions", body, &keys, case.key, null);
            try t.expectEqual(case.status, got.status);
            try t.expectEqual(chat.status, got.status);
            if (case.status != 200) try t.expectEqualStrings(chat.body, got.body);
        }
        try t.expect(scope.allows(.{ .inference = true }, "POST", path) and !scope.allows(.{ .read = true }, "POST", path));
        try t.expect(!scope.allows(.{ .inference = true }, "GET", path));
    }
    // only the chat route's own calls reached the engine
    try t.expectEqual(@as(usize, 4), engine.count);
}
