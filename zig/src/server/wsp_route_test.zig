//! wsp on the routes: off asks reach the engine as plain requests do; an asked readout_only probe never reaches it.
const std = @import("std");
const api = @import("engine_api");
const json = @import("json");
const server = @import("root.zig");
const model_text = @import("model_text.zig");
const openai = @import("openai.zig");
const errors = @import("errors.zig");
const Conn = @import("http_conn.zig").Conn;
const gpa = std.testing.allocator;
const io = std.testing.io;
const t = std.testing;

/// Bytes as tokens; every prompt renders as "prompt".
const Text = struct {
    fn text(x: *@This()) model_text.Text {
        return .{ .ctx = x, .vtable = &.{ .encode = encode, .decode = decode, .token_id = tokenId, .token_string = tokenString, .vocab_size = vocabSize, .eos_ids = eosIds, .render = render, .template_source = templateSource, .token_bytes = tokenBytes } };
    }
    fn encode(_: *anyopaque, a: std.mem.Allocator, input: []const u8, _: bool) model_text.Error![]u32 {
        const ids = try a.alloc(u32, input.len);
        for (input, ids) |byte, *id| id.* = byte;
        return ids;
    }
    fn decode(_: *anyopaque, a: std.mem.Allocator, ids: []const u32) std.mem.Allocator.Error![]u8 {
        const out = try a.alloc(u8, ids.len);
        for (ids, out) |id, *b| b.* = @truncate(id);
        return out;
    }
    fn tokenBytes(_: *anyopaque, a: std.mem.Allocator, id: u32) std.mem.Allocator.Error!?[]u8 {
        return try a.dupe(u8, &.{@as(u8, @truncate(id))});
    }
    fn tokenId(_: *anyopaque, _: []const u8) ?u32 {
        return null;
    }
    fn tokenString(_: *anyopaque, a: std.mem.Allocator, id: u32) std.mem.Allocator.Error![]u8 {
        return a.dupe(u8, &.{@as(u8, @truncate(id))});
    }
    fn vocabSize(_: *anyopaque) u32 {
        return 256;
    }
    fn eosIds(_: *anyopaque) []const u32 {
        return &.{};
    }
    fn render(_: *anyopaque, a: std.mem.Allocator, _: json.Value, _: model_text.RenderOptions, _: *[]const u8) model_text.Error!model_text.Rendered {
        return .{ .text = try a.dupe(u8, "prompt") };
    }
    fn templateSource(_: *anyopaque) []const u8 {
        return "";
    }
};

/// What the engine saw of a request: the fields a readout must never change.
const Seen = struct {
    prompt: [16]u32 = @splat(0),
    len: usize = 0,
    max_tokens: u32 = 0,
    sampling: ?api.Sampling = null,
    drafts: bool = false,
    logprobs: ?u8 = null,
    history_len: u32 = 0,
    cache_key_len: usize = 0,
};

/// An engine that records each submitted request and replies with one token.
const Recorder = struct {
    submits: u32 = 0,
    seen: Seen = .{},
    fn engine(r: *@This()) api.Engine {
        return .{ .ctx = r, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 64 };
    }
    fn submit(ctx: *anyopaque, id: api.Id, q: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const r: *Recorder = @ptrCast(@alignCast(ctx));
        r.submits += 1;
        r.seen = .{ .len = q.prompt.len, .max_tokens = q.max_tokens, .sampling = q.sampling, .drafts = q.drafts, .logprobs = q.logprobs, .history_len = q.history_len, .cache_key_len = q.cache_key.len };
        @memcpy(r.seen.prompt[0..@min(16, q.prompt.len)], q.prompt[0..@min(16, q.prompt.len)]);
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        sink.event(sink.ctx, id, &.{ .tokens = &.{'k'} });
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

const Sent = struct {
    status: u16 = 0,
    message: [160]u8 = @splat(0),
    fn out(s: *@This()) openai.Out {
        return .{ .ctx = s, .vt = &.{ .open = open, .event = event, .reply = reply } };
    }
    fn open(_: *anyopaque, _: usize) error{Closed}!void {}
    fn event(_: *anyopaque, _: ?json.Value) error{Closed}!void {}
    fn reply(ctx: *anyopaque, code: u16, body: json.Value) void {
        const s: *Sent = @ptrCast(@alignCast(ctx));
        s.status = code;
        const err = body.get("error") orelse return;
        const m = err.strField("message") orelse return;
        @memcpy(s.message[0..@min(160, m.len)], m[0..@min(160, m.len)]);
    }
};

fn send(r: *Recorder, body: []const u8, chat: bool) !Sent {
    var text: Text = .{};
    var secret = @import("ids.zig").Key.of("wsp route key");
    var srv = try server.Server.init(gpa, io, r.engine(), text.text(), .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = false, .use_drafts = false, .tool_id_key = &secret }, null);
    defer srv.deinit();
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
    var sent: Sent = .{};
    openai.run(srv, a, sent.out(), .{ .conn = &conn }, chat, (try json.parse(a, body)).ok);
    return sent;
}

const chat_body = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":4,\"temperature\":0.7,\"seed\":3";
const completion_body = "{\"model\":\"m\",\"prompt\":\"abc\",\"max_tokens\":4";
const asked = ",\"wsp\":{\"readout_only\":true,\"layer\":2,\"probes\":[{\"weights\":[1,2,3]}]}}";

test "wsp routes: absent, null and readout_only false reach the engine exactly as a request without the field" {
    for ([_]struct { body: []const u8, chat: bool }{ .{ .body = chat_body, .chat = true }, .{ .body = completion_body, .chat = false } }) |route| {
        var r: Recorder = .{};
        const first = try std.mem.concat(gpa, u8, &.{ route.body, "}" });
        defer gpa.free(first);
        const plain = try send(&r, first, route.chat);
        const want = r.seen;
        try t.expectEqual(@as(u16, 200), plain.status);
        for ([_][]const u8{ ",\"wsp\":null}", ",\"wsp\":{\"readout_only\":false}}" }) |tail| {
            const body = try std.mem.concat(gpa, u8, &.{ route.body, tail });
            defer gpa.free(body);
            const off = try send(&r, body, route.chat);
            try t.expectEqual(@as(u16, 200), off.status);
            try t.expectEqualDeep(want, r.seen);
        }
        try t.expectEqual(@as(u32, 3), r.submits);
    }
}

test "wsp routes: an asked readout_only probe is refused by name before the engine sees it, malformed asks too" {
    for ([_]struct { body: []const u8, chat: bool }{ .{ .body = chat_body, .chat = true }, .{ .body = completion_body, .chat = false } }) |route| {
        var r: Recorder = .{};
        const body = try std.mem.concat(gpa, u8, &.{ route.body, asked });
        defer gpa.free(body);
        const refused = try send(&r, body, route.chat);
        try t.expectEqual(@as(u16, 400), refused.status);
        try t.expect(std.mem.startsWith(u8, &refused.message, "wsp readout_only is not supported by backend"));
        const malformed = try std.mem.concat(gpa, u8, &.{ route.body, ",\"wsp\":{\"readout_only\":true,\"steer\":1}}" });
        defer gpa.free(malformed);
        try t.expectEqual(@as(u16, 400), (try send(&r, malformed, route.chat)).status);
        try t.expectEqual(@as(u32, 0), r.submits);
    }
}

test "wsp routes: Messages and Responses pass the field on, so the chat route refuses it there too" {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var cx: errors.Cx = .{ .a = arena.allocator() };
    const ask = "{\"readout_only\":true,\"layer\":0,\"probes\":[{\"weights\":[1]}]}";
    const messages = (try json.parse(cx.a, "{\"model\":\"m\",\"max_tokens\":4,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"wsp\":" ++ ask ++ "}")).ok;
    const translated = try @import("anthropic_translate.zig").translate(&cx, messages, false);
    try t.expect(json.equal(messages.get("wsp").?, translated.get("wsp").?));
    const responses = (try json.parse(cx.a, "{\"model\":\"m\",\"input\":\"x\",\"wsp\":" ++ ask ++ "}")).ok;
    const NoHistory = struct {
        pub fn conversation(_: @This(), c: *errors.Cx, _: json.Value) errors.Refused![]json.Value {
            return c.refuse("no stored responses in this test");
        }
    };
    const turn = try @import("responses_translate.zig").translate(&cx, responses, NoHistory{});
    try t.expect(json.equal(responses.get("wsp").?, turn.chat.get("wsp").?));
}
