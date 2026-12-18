//! A chat or completion stream over the window is refused with HTTP 400 before its head (#7279).
const std = @import("std");
const server = @import("root.zig");
const json = server.json;
const openai = @import("openai.zig");
const pre = @import("stream_preflight_test.zig");
const Conn = @import("http_conn.zig").Conn;
const t = std.testing;
const name = "TF_CONTEXT_LENGTH_HTTP";

/// TF_CONTEXT_LENGTH_HTTP set to `value` (null: unset) until `restore` puts the process's own setting back.
pub const Setting = struct {
    saved: ?[:0]u8,

    pub fn set(value: ?[:0]const u8) !Setting {
        const saved = if (std.c.getenv(name)) |v| try t.allocator.dupeSentinel(u8, std.mem.span(v), 0) else null;
        const done = if (value) |v| @import("sys").env.setenv(name, v, 1) else @import("sys").env.unsetenv(name);
        try t.expectEqual(@as(c_int, 0), done);
        return .{ .saved = saved };
    }

    pub fn restore(s: Setting) void {
        _ = if (s.saved) |v| @import("sys").env.setenv(name, v, 1) else @import("sys").env.unsetenv(name);
        if (s.saved) |v| t.allocator.free(v);
    }
};

/// What the route sent: a stream's head and events, or a whole reply's status and its body as the client reads it.
const Wire = struct {
    a: std.mem.Allocator,
    opened: bool = false,
    events: usize = 0,
    status: ?u16 = null,
    body: []const u8 = "",

    fn out(w: *Wire) openai.Out {
        return .{ .ctx = w, .vt = &.{ .open = open, .event = event, .reply = reply } };
    }

    fn of(ctx: *anyopaque) *Wire {
        return @ptrCast(@alignCast(ctx));
    }

    fn open(ctx: *anyopaque, _: usize) error{Closed}!void {
        of(ctx).opened = true;
    }

    fn event(ctx: *anyopaque, _: ?json.Value) error{Closed}!void {
        of(ctx).events += 1;
    }

    fn reply(ctx: *anyopaque, status: u16, payload: json.Value) void {
        const w = of(ctx);
        w.status = status;
        w.body = json.stringify(w.a, payload, .{ .ascii = false }) catch "";
    }
};

/// `body` on the OpenAI route itself (chat when `chat`, else completions) against the 8-token window: what it sent.
fn post(a: std.mem.Allocator, chat: bool, body: []const u8) !Wire {
    var text: pre.TestText = .{};
    var backend: pre.HiEngine = .{};
    var srv = try server.Server.init(t.allocator, t.io, backend.engine(), text.text(), .{
        .served_name = "test-model",
        .model_ids = &.{"test-model"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    defer srv.deinit();
    var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
    var wire: Wire = .{ .a = a };
    openai.run(srv, a, wire.out(), .{ .conn = &conn }, chat, (try json.parse(a, body)).ok);
    try t.expectEqual(@as(i64, 0), srv.preparing.load(.acquire));
    return wire;
}

const chat_over = "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":true,\"max_tokens\":100}";

/// Refused before the head: the status and body a whole reply gets, with no stream bytes at all.
fn expectRefusedWhole(w: Wire) !void {
    try t.expect(!w.opened);
    try t.expectEqual(@as(usize, 0), w.events);
    try t.expectEqual(@as(?u16, 400), w.status);
}

test "context http: a streamed chat over the window gets OpenAI's 400 body, exactly a whole reply's, and no stream" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const setting = try Setting.set(null);
    defer setting.restore();
    const streamed = try post(a, true, chat_over);
    try expectRefusedWhole(streamed);
    try t.expectEqualStrings("{\"error\": {\"message\": \"This server's maximum context length is 8 tokens, but the rendered prompt " ++
        "has 6 tokens and requests 100 reply tokens, which exceeds the context window. Reduce the prompt to at most 0 prompt " ++
        "tokens or request at most 2 reply tokens, including chat template and thinking tokens.\", \"type\": \"invalid_request_error\", " ++
        "\"param\": \"messages\", \"code\": \"context_length_exceeded\"}}", streamed.body);
    const whole = try post(a, true, "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":100}");
    try t.expectEqual(whole.status, streamed.status);
    try t.expectEqualStrings(whole.body, streamed.body);
}

test "context http: a streamed completion and an n=2 chat stream over the window are refused the same way" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const setting = try Setting.set(null);
    defer setting.restore();
    const completion = try post(a, false, "{\"model\":\"test-model\",\"prompt\":\"x\",\"stream\":true,\"max_tokens\":100}");
    try expectRefusedWhole(completion);
    const err = (try json.parse(a, completion.body)).ok.get("error").?;
    try t.expectEqualStrings("context_length_exceeded", err.strField("code").?);
    try t.expectEqualStrings("prompt", err.strField("param").?);
    try t.expectEqualStrings("invalid_request_error", err.strField("type").?);
    const choices = try post(a, true, "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":true,\"n\":2,\"max_tokens\":100}");
    try expectRefusedWhole(choices);
    try t.expectEqualStrings("context_length_exceeded", (try json.parse(a, choices.body)).ok.get("error").?.strField("code").?);
}

test "context http: TF_CONTEXT_LENGTH_HTTP=0 keeps the chat stream's role chunk and error event" {
    const setting = try Setting.set("0");
    defer setting.restore();
    try pre.expectContextInStream(try pre.send(.chat, chat_over), true);
}

test "context http: TF_CONTEXT_LENGTH_HTTP=1 answers 400 on the translated routes too, which stream it when unset" {
    const messages = "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":true,\"max_tokens\":100}";
    const responses = "{\"model\":\"test-model\",\"input\":\"x\",\"stream\":true,\"max_output_tokens\":100}";
    {
        const setting = try Setting.set("1");
        defer setting.restore();
        try pre.expectContextHttp(try pre.send(.chat, chat_over));
        try pre.expectContextHttp(try pre.send(.messages, messages));
        try pre.expectContextHttp(try pre.send(.responses, responses));
    }
    const setting = try Setting.set(null);
    defer setting.restore();
    try pre.expectContextInStream(try pre.send(.messages, messages), true);
    try pre.expectContextInStream(try pre.send(.responses, responses), true);
}

test "context http: a stream that fits still opens with its head and events" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const setting = try Setting.set(null);
    defer setting.restore();
    const w = try post(arena.allocator(), true, "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"stream\":true,\"max_tokens\":2}");
    try t.expect(w.opened);
    try t.expect(w.events >= 3);
    try t.expectEqual(@as(?u16, null), w.status);
}
