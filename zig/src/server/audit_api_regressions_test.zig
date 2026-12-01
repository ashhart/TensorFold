//! Regression tests for the server API audit findings API-1, API-2, API-4, API-6 and API-8; each fails without its fix.
const std = @import("std");
const testing = std.testing;
const api = @import("engine_api");
const json = @import("json");
const server = @import("root.zig");
const errors = @import("errors.zig");
const model_text = @import("model_text.zig");
const openai = @import("openai.zig");
const prompt = @import("prompt.zig");
const anthropic_translate = @import("anthropic_translate.zig");
const tool_glm_cut = @import("tool_glm_cut.zig");
const tool_json_cut = @import("tool_json_cut.zig");
const tool_stream = @import("tool_stream.zig");
const reply_text = @import("reply_text.zig");
const late = @import("late_system_test.zig");

fn field(v: json.Value, key: []const u8) !json.Value {
    return v.get(key) orelse error.TestMissingField;
}

fn text(v: json.Value, key: []const u8) ![]const u8 {
    const f = try field(v, key);
    return if (f == .string) f.string else error.TestNotAString;
}

fn lookupTools(a: std.mem.Allocator) ![]json.Value {
    const list = switch (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\",\"properties\":{\"q\":{\"type\":\"string\"}}}}}]")) {
        .ok => |v| v,
        .err => return error.TestBadJson,
    };
    return if (list == .array) list.array else error.TestBadJson;
}

test "API-1: tool-shaped JSON prose before a cut call is not a second call" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try lookupTools(a);
    const glm_text = "{\"name\":\"lookup\",\"arguments\":{\"q\":\"prose\"}}\n<tool_call>lookup<arg_key>q</arg_key><arg_value>real";
    const glm_calls = try tool_glm_cut.cutCalls(a, glm_text, tools) orelse return error.TestNoCutCall;
    try testing.expectEqual(@as(usize, 1), glm_calls.len);
    try testing.expectEqualStrings("lookup", try text(try field(glm_calls[0], "function"), "name"));
    const json_text = "{\"name\":\"lookup\",\"arguments\":{\"q\":\"prose\"}}\n<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"real";
    const json_calls = try tool_json_cut.cutCalls(a, json_text, tools) orelse return error.TestNoCutCall;
    try testing.expectEqual(@as(usize, 1), json_calls.len);
    try testing.expectEqualStrings("lookup", try text(try field(json_calls[0], "function"), "name"));
}

test "API-2: a cut reply's prose keeps a closed envelope the tools reject, as a finished reply's prose does" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try lookupTools(a);
    const reply = "Intro <tool_call>{\"name\":\"unknown_tool\",\"arguments\":{}}</tool_call> mid <tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"x";
    const prose = try tool_stream.endProse(a, reply, reply, tools, "length", false);
    try testing.expectEqualStrings("Intro <tool_call>{\"name\":\"unknown_tool\",\"arguments\":{}}</tool_call> mid", prose);
}

test "API-2: with no rejected envelope, a cut reply's prose is byte for byte what it was, leading whitespace kept" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tools = try lookupTools(a);
    const open = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"b";
    const valid = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"a\"}}</tool_call>";
    for ([_][]const u8{
        "\n  Lead " ++ valid ++ "\n tail " ++ open,
        "  only " ++ open,
        "\n\n" ++ valid ++ " " ++ open,
        "plain " ++ valid ++ "  " ++ open,
    }) |reply| {
        try testing.expectEqualStrings(try reply_text.cutProse(a, reply), try tool_stream.endProse(a, reply, reply, tools, "length", false));
    }
}

test "API-4: a failed streamed response sent with store true is kept, status failed, as a background one is" {
    const FailEngine = struct {
        fn engine(e: *@This()) api.Engine {
            return .{ .ctx = e, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
        }
        fn info(_: *anyopaque) api.Info {
            return .{};
        }
        fn submit(_: *anyopaque, id: api.Id, _: *const api.Request, sink: api.Sink) api.SubmitError!void {
            sink.event(sink.ctx, id, &.{ .prefilled = 0 });
            sink.event(sink.ctx, id, &.{ .tokens = &.{'x'} });
            sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .failed, .message = "engine boom" } });
        }
        fn cancel(_: *anyopaque, _: api.Id) void {}
        fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
            out.* = .{};
        }
        fn memory(_: *anyopaque, _: bool) ?api.Memory {
            return null;
        }
    };
    var model: late.DropLate = .{};
    var eng: FailEngine = .{};
    const srv = try server.Server.init(testing.allocator, testing.io, eng.engine(), model.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    defer srv.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const got = try late.exchange(srv, "/v1/responses", "{\"model\":\"m\",\"max_output_tokens\":16,\"input\":\"hi\",\"stream\":true,\"store\":true}");
    defer testing.allocator.free(got.body);
    try testing.expectEqual(@as(u16, 200), got.status);
    var id: ?[]const u8 = null;
    var lines = std.mem.splitScalar(u8, got.body, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: ")) continue;
        const ev = switch (try json.parse(a, try a.dupe(u8, std.mem.trimEnd(u8, line["data: ".len..], "\r")))) {
            .ok => |v| v,
            .err => continue,
        };
        if (ev.get("response")) |r| id = text(r, "id") catch id;
    }
    const stored = try srv.store.get(srv.io, a, id orelse return error.TestNoResponseId, null) orelse return error.FailedResponseNotStored;
    try testing.expectEqualStrings("failed", try text(stored, "status"));
    try testing.expectEqualStrings("engine boom", try text(try field(stored, "error"), "message"));
}

/// Renders as the late tests' text does, plus a mark for each template field it is handed.
const FieldText = struct {
    base: late.DropLate = .{},
    fn model(t: *@This()) model_text.Text {
        return .{ .ctx = t, .vtable = &.{ .encode = encode, .decode = decode, .token_id = tokenId, .token_string = tokenString, .vocab_size = vocabSize, .eos_ids = eosIds, .render = render, .template_source = templateSource } };
    }
    fn encode(ctx: *anyopaque, a: std.mem.Allocator, input: []const u8, special: bool) model_text.Error![]u32 {
        const t: *@This() = @ptrCast(@alignCast(ctx));
        return t.base.text().vtable.encode(&t.base, a, input, special);
    }
    fn decode(ctx: *anyopaque, a: std.mem.Allocator, ids: []const u32) std.mem.Allocator.Error![]u8 {
        const t: *@This() = @ptrCast(@alignCast(ctx));
        return t.base.text().vtable.decode(&t.base, a, ids);
    }
    fn tokenId(_: *anyopaque, _: []const u8) ?u32 {
        return null;
    }
    fn tokenString(ctx: *anyopaque, a: std.mem.Allocator, id: u32) std.mem.Allocator.Error![]u8 {
        const t: *@This() = @ptrCast(@alignCast(ctx));
        return t.base.text().vtable.token_string(&t.base, a, id);
    }
    fn vocabSize(_: *anyopaque) u32 {
        return 256;
    }
    fn eosIds(_: *anyopaque) []const u32 {
        return &.{};
    }
    fn templateSource(_: *anyopaque) []const u8 {
        return "";
    }
    fn render(ctx: *anyopaque, a: std.mem.Allocator, messages: json.Value, opts: model_text.RenderOptions, reason: *[]const u8) model_text.Error!model_text.Rendered {
        const t: *@This() = @ptrCast(@alignCast(ctx));
        const r = try t.base.text().vtable.render(&t.base, a, messages, opts, reason);
        const choice: []const u8 = if (opts.tool_choice != null) "[tool_choice]" else "";
        const format: []const u8 = if (opts.response_format != null) "[response_format]" else "";
        return .{ .text = try std.mem.concat(a, u8, &.{ r.text, choice, format }) };
    }
};

/// The prompt the chat route renders for a Messages body, as /v1/messages hands it on.
fn messagesPromptLen(srv: *server.Server, a: std.mem.Allocator, body: []const u8) !usize {
    var cx: errors.Cx = .{ .a = a };
    const parsed = switch (try json.parse(a, body)) {
        .ok => |v| v,
        .err => return error.TestBadJson,
    };
    const chat = try anthropic_translate.translate(&cx, parsed, false);
    const input = try openai.chatInput(srv, &cx, chat);
    return (try prompt.prepare(srv, &cx, input, false, null)).ids.len;
}

fn countTokens(srv: *server.Server, a: std.mem.Allocator, body: []const u8) !usize {
    const got = try late.exchange(srv, "/v1/messages/count_tokens", body);
    defer testing.allocator.free(got.body);
    try testing.expectEqual(@as(u16, 200), got.status);
    const reply = switch (try json.parse(a, try a.dupe(u8, got.body))) {
        .ok => |v| v,
        .err => return error.TestBadJson,
    };
    const n = try field(reply, "input_tokens");
    return @intCast(n.int64() orelse return error.TestNotANumber);
}

test "API-6: count_tokens renders with /v1/messages' fields: output_config.format counts, tool_choice does not" {
    var model: FieldText = .{};
    var backend: late.Capture = .{};
    defer testing.allocator.free(backend.prompt);
    const srv = try server.Server.init(testing.allocator, testing.io, backend.engine(), model.model(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    defer srv.deinit();
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const head = "{\"model\":\"m\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":\"go\"}],\"tools\":[{\"name\":\"lookup\",\"input_schema\":{\"type\":\"object\"}}]";
    const plain = head ++ "}";
    const fielded = head ++ ",\"tool_choice\":{\"type\":\"auto\"},\"output_config\":{\"format\":{\"type\":\"json_schema\",\"schema\":{\"type\":\"object\"}}}}";
    const plain_len = try messagesPromptLen(srv, a, plain);
    try testing.expectEqual(plain_len, try countTokens(srv, a, plain));
    const fielded_len = try messagesPromptLen(srv, a, fielded);
    try testing.expectEqual(plain_len + "[response_format]".len, fielded_len); // the chat route renders the format only
    try testing.expectEqual(fielded_len, try countTokens(srv, a, fielded));
}

/// Calls `closeOf` after each of `n` tokens without a close token, as a long reasoning stream does.
const Scan = struct {
    n: usize,
    done: std.atomic.Value(bool) = .init(false),
    err: ?anyerror = null,
    fn decode(_: *@This(), a: std.mem.Allocator, toks: []const u32) ![]u8 {
        return a.alloc(u8, toks.len);
    }
    fn run(s: *Scan) void {
        s.scan() catch |e| {
            s.err = e;
        };
        s.done.store(true, .release);
    }
    fn scan(s: *Scan) !void {
        const a = std.heap.page_allocator; // never freed when the scan outlives the test
        var inc: reply_text.Incremental = .{};
        for (0..s.n) |_| {
            try inc.tokens.append(a, 7);
            if (try inc.closeOf(a, decode, s, 999) != .pending) return error.TestUnexpectedClose;
        }
        try inc.tokens.append(a, 999);
        const found = try inc.closeOf(a, decode, s, 999);
        if (found != .token or found.token != s.n) return error.TestWrongClose;
    }
};

test "API-8: a reasoning stream without its close token is searched once, not again on every token" {
    // 300,000 tokens: one search each is instant; searching every token again each time is 45 billion reads
    const s = try std.heap.page_allocator.create(Scan);
    s.* = .{ .n = 300_000 };
    const t = try std.Thread.spawn(.{}, Scan.run, .{s});
    for (0..2000) |_| {
        if (s.done.load(.acquire)) {
            t.join();
            if (s.err) |e| return e;
            return;
        }
        std.Io.sleep(testing.io, .fromMilliseconds(1), .awake) catch {};
    }
    t.detach();
    return error.CloseSearchTooSlow;
}
