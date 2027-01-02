//! Logprobs of replies written as messages to recipients: an entry for each token of the text shown, no marker's.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const json = @import("json");
const harness = @import("recipient_reply_test.zig");
const openai = @import("openai.zig");
const Server = @import("server.zig").Server;
const Conn = @import("http_conn.zig").Conn;
const Allocator = std.mem.Allocator;
const expectEqualStrings = std.testing.expectEqualStrings;

/// Words beside the markers: a token the text shows only part of, and one a stop string ends inside.
const named = harness.muse_markers ++ [_][]const u8{ ".\n", " so", "END" };

fn tokenBytes(ctx: *anyopaque, a: Allocator, id: u32) Allocator.Error!?[]u8 {
    const t: *harness.Text = @ptrCast(@alignCast(ctx));
    return try t.text().decode(a, &.{id});
}

fn decode(ctx: *anyopaque, a: Allocator, ids: []const u32) Allocator.Error![]u8 {
    const t: *harness.Text = @ptrCast(@alignCast(ctx));
    var out: std.ArrayList(u8) = .empty;
    try @import("tokenizer").unicode.appendLossy(&out, a, try t.text().decode(a, ids));
    return out.items;
}

fn append(ctx: *const anyopaque, out: *std.ArrayList(u8), a: Allocator, id: u32) Allocator.Error!bool {
    try out.appendSlice(a, (try tokenBytes(@constCast(ctx), a, id)).?);
    return true;
}

/// An engine that answers `reply`, `stride` tokens at a time; token i's logprob is -i.
const Stub = struct {
    reply: []const u32,
    stride: usize,

    fn engine(s: *Stub) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 4096, .structures = true, .logprobs = true };
    }
    fn submit(ctx: *anyopaque, id: api.Id, _: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const s: *Stub = @ptrCast(@alignCast(ctx));
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        var at: usize = 0;
        while (at < s.reply.len) {
            const end = @min(at + s.stride, s.reply.len);
            var rows: [128]api.LogprobRow = undefined;
            for (s.reply[at..end], rows[0 .. end - at], at..) |t, *row, i| row.* = .{ .token = t, .logprob = -@as(f32, @floatFromInt(i)), .count = 0 };
            sink.event(sink.ctx, id, &.{ .logprobs = rows[0 .. end - at] });
            sink.event(sink.ctx, id, &.{ .tokens = s.reply[at..end] });
            at = end;
        }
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

/// A reply's text and its entries as `token@i`, joined over the chunks of a stream.
const Heard = struct {
    a: Allocator,
    text: std.ArrayList(u8) = .empty,
    spelled: std.ArrayList(u8) = .empty,
    content: std.ArrayList(u8) = .empty,
    reasoning: std.ArrayList(u8) = .empty,
    chunks: usize = 0, // how many carried entries
    ahead: bool = false, // entries came before the text they spell

    fn out(h: *Heard) openai.Out {
        return .{ .ctx = h, .vt = &.{ .open = open, .event = event, .reply = reply } };
    }
    fn open(_: *anyopaque, _: usize) error{Closed}!void {}
    fn event(ctx: *anyopaque, payload: ?json.Value) error{Closed}!void {
        const h: *Heard = @ptrCast(@alignCast(ctx));
        const choices = (payload orelse return).get("choices") orelse return;
        if (choices.array.len > 0) h.take(choices.array[0], "delta") catch return error.Closed;
    }
    fn reply(ctx: *anyopaque, _: u16, payload: json.Value) void {
        const h: *Heard = @ptrCast(@alignCast(ctx));
        h.take((payload.get("choices") orelse return).array[0], "message") catch return;
    }
    fn take(h: *Heard, choice: json.Value, key: []const u8) !void {
        if (choice.get(key)) |m| if (m.strField("content")) |s| try h.text.appendSlice(h.a, s);
        const rows = choice.get("logprobs") orelse return;
        if (rows != .object) return;
        h.chunks += 1;
        for ([_][]const u8{ "content", "reasoning_content" }, [_]*std.ArrayList(u8){ &h.content, &h.reasoning }) |name, to| {
            for ((rows.get(name) orelse continue).array) |e| {
                const token = e.strField("token").?;
                try to.print(h.a, "{s}@{d} ", .{ token, @as(i64, @intFromFloat(-e.get("logprob").?.float64().?)) });
                if (to == &h.content) try h.spelled.appendSlice(h.a, token);
            }
        }
        h.ahead = h.ahead or h.spelled.items.len > h.text.items.len;
    }
};

const ask = "{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":1024,\"logprobs\":true";
const off = ",\"chat_template_kwargs\":{\"enable_thinking\":false}";
const pick = ",\"guided_choice\":[\"good\",\"user\",\"self\"]";
const tool = ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\"}}}]";
const to_user = " to=user<|message|>"; // tokens 0 to 8
const to_self = " to=self<|message|>"; // likewise

test "recipient replies: logprobs name the tokens of the text shown, whole and streamed" {
    const next = "<|eom|><|start|>assistant"; // 11 tokens
    const Case = struct { reply: []const u8, sent: []const u8 = "", prompt: []const u8 = "prompt<|start|>assistant", text: []const u8 = "good", content: []const u8, reasoning: []const u8 = "" };
    const cases = [_]Case{
        // a grammar's value, whatever the header before it spells; after a thought that spells one too
        .{ .reply = to_user ++ "good<|eot|>", .sent = pick ++ off, .content = "g@9 o@10 o@11 d@12 " },
        .{ .reply = to_user ++ "user<|eot|>", .sent = pick ++ off, .text = "user", .content = "u@9 s@10 e@11 r@12 " },
        .{ .reply = to_self ++ "self" ++ next ++ to_user ++ "good<|eot|>", .sent = pick, .content = "g@33 o@34 o@35 d@36 ", .reasoning = "s@9 e@10 l@11 f@12 " },
        .{ .reply = "self" ++ next ++ "<|message|>self<|eot|>", .sent = pick, .prompt = "prompt<|start|>assistant to=self<|message|>", .text = "self", .content = "s@16 e@17 l@18 f@19 ", .reasoning = "s@0 e@1 l@2 f@3 " },
        // a value's own marker is its text; with the grammar the request sent there is no header at all
        .{ .reply = to_user ++ "a<|eom|>b<|eot|>", .sent = ",\"guided_regex\":\".*\"" ++ off, .text = "a<|eom|>b", .content = "a@9 <|eom|>@10 b@11 " },
        .{ .reply = "good<|eot|>", .sent = pick ++ ",\"grammar_budget\":true", .content = "g@0 o@1 o@2 d@3 " },
        // no grammar: each message's tokens, less the whitespace the text drops; the text's own joint has none
        .{ .reply = to_user ++ " so.\n" ++ next ++ to_user ++ "\nHi.\n<|eot|>", .text = "so.\n\nHi.", .content = "so@9 .@10 H@32 i@33 .@34 " },
        .{ .reply = to_self ++ "x" ++ next ++ to_self ++ "y.\n" ++ next ++ to_user ++ "good<|eot|>", .content = "g@52 o@53 o@54 d@55 ", .reasoning = "x@9 y@30 .@31 " },
        .{ .reply = to_self ++ "x" ++ next ++ to_user ++ "good<|eot|>", .sent = off, .content = "g@30 o@31 o@32 d@33 " },
        .{ .reply = "good<|eot|>", .content = "g@0 o@1 o@2 d@3 " },
        // a byte that is no character is U+FFFD in the text, and the next message keeps its entries
        .{ .reply = to_user ++ "a\x81" ++ next ++ to_user ++ "good<|eot|>", .text = "a\u{fffd}\n\ngood", .content = "a@9 \u{fffd}@10 g@31 o@32 o@33 d@34 " },
        // with one in a thought the reply does not show, the text's entries still come once each and in order
        .{ .reply = to_self ++ "x\x81" ++ next ++ to_user ++ "good\x81z" ++ next ++ to_user ++ "hi<|eot|>", .sent = off, .text = "good\u{fffd}z\n\nhi", .content = "g@31 o@32 o@33 d@34 \u{fffd}@35 z@36 h@57 i@58 " },
        // bytes that could begin a marker are held back while they stream, and are text once the reply ends
        .{ .reply = to_user ++ "a <|e<|eot|>", .text = "a <|e", .content = "a@9  @10 <@11 |@12 e@13 " },
        // a stop string: whole tokens before it, and the shown part of the one it begins inside
        .{ .reply = to_user ++ "goENDd<|eot|>", .sent = ",\"stop\":[\"ND\"]", .text = "goE", .content = "g@9 o@10 E@11 " },
    };
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // stride 0: not streamed
    for (cases) |c| for ([_]usize{ 0, 1, 3, 100 }) |stride| for ([_][]const u8{ "", tool }) |tools| {
        const fake = lanes.grammar_fake;
        const old = fake.install();
        defer _ = lanes.grammar.swapLibrary(old);
        var compiler = fake.compiler();
        var text: harness.Text = .{ .named = &named, .prompt = c.prompt };
        var view = text.text();
        var table = view.vtable.*;
        table.token_bytes = tokenBytes;
        table.decode = decode;
        view.raw = .{ .ctx = &text, .append = append };
        view.vtable = &table;
        view.exact_token_bytes = true;
        var stub: Stub = .{ .reply = try text.tokens(a, c.reply), .stride = if (stride == 0) 100 else stride };
        const srv = try Server.init(std.testing.allocator, std.testing.io, stub.engine(), view, .{ .served_name = "m", .model_ids = &.{"m"}, .enable_thinking = true, .use_drafts = false }, null);
        defer srv.deinit();
        srv.grammars = &compiler;
        var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
        var heard: Heard = .{ .a = a };
        const body = try std.mem.concat(a, u8, &.{ ask, c.sent, tools, if (stride > 0) ",\"stream\":true}" else "}" });
        openai.run(srv, a, heard.out(), .{ .conn = &conn }, true, (try json.parse(a, body)).ok);
        try expectEqualStrings(c.text, heard.text.items);
        try expectEqualStrings(c.content, heard.content.items);
        try expectEqualStrings(c.reasoning, heard.reasoning.items);
        try std.testing.expect(!heard.ahead);
        if (stride == 1 and tools.len == 0) try std.testing.expect(heard.chunks > 1); // each with its own text
    };
}
