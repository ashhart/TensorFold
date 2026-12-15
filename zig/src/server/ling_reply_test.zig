//! Ling 3.2's reasoning and `<tool_call>` replies through the chat route, whole and streamed, as OpenAI fields.
const std = @import("std");
const api = @import("engine_api");
const server = @import("root.zig");
const json = server.json;
const openai = @import("openai.zig");
const pre = @import("stream_preflight_test.zig");
const Conn = @import("http_conn.zig").Conn;
const Value = json.Value;
const Allocator = std.mem.Allocator;

/// Bytes as tokens, one a round, as a reasoning engine sends them.
const LingEngine = struct {
    tokens: []const u32,

    const vtable: api.Engine.VTable = .{
        .info = info,
        .submit = submit,
        .cancel = cancel,
        .status = status,
        .memory = memory,
    };

    fn engine(e: *@This()) api.Engine {
        return .{ .ctx = e, .vtable = &vtable };
    }

    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 4096, .reasoning = true };
    }

    fn submit(ctx: *anyopaque, id: api.Id, _: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const e: *LingEngine = @ptrCast(@alignCast(ctx));
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        for (0..e.tokens.len) |i| sink.event(sink.ctx, id, &.{ .tokens = e.tokens[i..][0..1] });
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

/// What a client reads from a whole reply or joins from a stream's deltas.
const Got = struct {
    a: Allocator,
    status: ?u16 = null,
    reasoning: std.ArrayList(u8) = .empty,
    content: std.ArrayList(u8) = .empty,
    names: std.ArrayList(u8) = .empty, // each call's name and a semicolon
    args: std.ArrayList(u8) = .empty, // every call's arguments joined
    ids: usize = 0,
    finish: []const u8 = "",

    fn out(g: *Got) openai.Out {
        return .{ .ctx = g, .vt = &.{ .open = open, .event = event, .reply = reply } };
    }

    fn open(_: *anyopaque, _: usize) error{Closed}!void {}

    fn take(g: *Got, part: Value) void {
        if (part.strField("reasoning_content")) |r| g.reasoning.appendSlice(g.a, r) catch unreachable;
        if (part.strField("content")) |c| g.content.appendSlice(g.a, c) catch unreachable;
        const calls = part.get("tool_calls") orelse return;
        if (calls != .array) return;
        for (calls.array) |call| {
            if (call.get("id") != null) g.ids += 1;
            const f = call.get("function") orelse continue;
            if (f.strField("name")) |n| g.names.print(g.a, "{s};", .{n}) catch unreachable;
            if (f.strField("arguments")) |s| g.args.appendSlice(g.a, s) catch unreachable;
        }
    }

    fn choice(g: *Got, payload: Value, field: []const u8) void {
        const ch = payload.get("choices") orelse return;
        if (ch != .array or ch.array.len == 0) return;
        if (ch.array[0].strField("finish_reason")) |f| g.finish = g.a.dupe(u8, f) catch unreachable;
        if (ch.array[0].get(field)) |part| g.take(part);
    }

    fn event(ctx: *anyopaque, payload: ?Value) error{Closed}!void {
        const g: *Got = @ptrCast(@alignCast(ctx));
        if (payload) |p| g.choice(p, "delta");
    }

    fn reply(ctx: *anyopaque, status_code: u16, payload: Value) void {
        const g: *Got = @ptrCast(@alignCast(ctx));
        g.status = status_code;
        g.choice(payload, "message");
    }
};

const tools = "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"," ++
    "\"parameters\":{\"type\":\"object\"," ++
    "\"properties\":{\"city\":{\"type\":\"string\"},\"days\":{\"type\":\"integer\"}},\"required\":[\"city\"]}}}]";

fn boolText(b: bool) []const u8 {
    return if (b) "true" else "false";
}

/// The reply to one chat request, thinking on or off, with tools offered or not, whole or streamed.
fn send(a: Allocator, reply: []const u8, thinking: bool, offer: bool, stream: bool) !Got {
    var backend: LingEngine = .{ .tokens = try pre.TestText.encode(undefined, a, reply, false) };
    var text: pre.TestText = .{};
    var srv = try server.Server.init(std.testing.allocator, std.testing.io, backend.engine(), text.text(), .{
        .served_name = "ling",
        .model_ids = &.{"ling"},
        .enable_thinking = true,
        .use_drafts = false,
    }, null);
    defer srv.deinit();
    const body = try std.fmt.allocPrint(a, "{{\"model\":\"ling\"," ++
        "\"messages\":[{{\"role\":\"user\",\"content\":\"x\"}}]," ++
        "\"max_tokens\":2000,\"stream\":{s},\"chat_template_kwargs\":{{\"enable_thinking\":{s}}}{s}{s}}}", .{
        boolText(stream), boolText(thinking), if (offer) "," else "", if (offer) tools else "",
    });
    var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
    var got: Got = .{ .a = a };
    openai.run(srv, a, got.out(), .{ .conn = &conn }, true, (try json.parse(a, body)).ok);
    return got;
}

const Want = struct {
    reasoning: []const u8,
    content: []const u8,
    names: []const u8 = "",
    cities: []const []const u8 = &.{},
    days: ?[]const u8 = null, // as the JSON number is written
    finish: []const u8,
};

/// Each call's arguments object, read back from the joined arguments text.
fn argObjects(a: Allocator, joined: []const u8) ![]Value {
    var out: std.ArrayList(Value) = .empty;
    var it = std.mem.splitSequence(u8, joined, "}{");
    var parts: std.ArrayList([]const u8) = .empty;
    while (it.next()) |p| try parts.append(a, p);
    for (parts.items, 0..) |p, i| {
        const lead = if (i > 0) "{" else "";
        const tail = if (i + 1 < parts.items.len) "}" else "";
        try out.append(a, (try json.parse(a, try std.mem.concat(a, u8, &.{ lead, p, tail }))).ok);
    }
    return out.items;
}

fn expectReply(a: Allocator, reply: []const u8, thinking: bool, offer: bool, want: Want) !void {
    for ([_]bool{ false, true }) |stream| {
        const got = try send(a, reply, thinking, offer, stream);
        if (!stream) try std.testing.expectEqual(@as(?u16, 200), got.status);
        try std.testing.expectEqualStrings(want.reasoning, std.mem.trim(u8, got.reasoning.items, " \n"));
        try std.testing.expectEqualStrings(want.content, std.mem.trim(u8, got.content.items, " \n"));
        try std.testing.expectEqualStrings(want.names, got.names.items);
        try std.testing.expectEqualStrings(want.finish, got.finish);
        try std.testing.expectEqual(want.cities.len, got.ids);
        if (want.cities.len == 0) continue;
        const objects = try argObjects(a, got.args.items);
        try std.testing.expectEqual(want.cities.len, objects.len);
        for (want.cities, objects) |city, o| try std.testing.expectEqualStrings(city, o.strField("city").?);
        if (want.days) |d| {
            const v = objects[0].get("days").?;
            try std.testing.expect(v == .int and std.mem.eql(u8, v.int, d));
        }
        // no markup reaches the client's text
        try std.testing.expect(std.mem.indexOf(u8, got.content.items, "<arg_") == null);
        try std.testing.expect(std.mem.indexOf(u8, got.reasoning.items, "</think>") == null);
    }
}

test "Ling chat: thinking, then prose and one call with a typed integer, whole and streamed" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const reply = "The user wants the weather in Paris.\n</think>\n\nI'll check.\n<tool_call>get_weather\n" ++
        "<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n" ++
        "</tool_call>";
    try expectReply(a, reply, true, true, .{
        .reasoning = "The user wants the weather in Paris.",
        .content = "I'll check.",
        .names = "get_weather;",
        .cities = &.{"Paris"},
        .days = "3",
        .finish = "tool_calls",
    });
}

test "Ling chat: two parallel calls after thinking keep their own ids and arguments" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const reply = "Two cities, two calls.\n</think>\n\n<tool_call>get_weather\n<arg_key>city</arg_key>\n" ++
        "<arg_value>Paris</arg_value>\n</tool_call>\n<tool_call>get_weather\n<arg_key>city</arg_key>\n" ++
        "<arg_value>Oslo</arg_value>\n</tool_call>";
    try expectReply(a, reply, true, true, .{
        .reasoning = "Two cities, two calls.",
        .content = "",
        .names = "get_weather;get_weather;",
        .cities = &.{ "Paris", "Oslo" },
        .finish = "tool_calls",
    });
}

test "Ling chat: thinking off gives a call and no reasoning" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const reply = "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Oslo</arg_value>\n</tool_call>";
    try expectReply(a, reply, false, true, .{
        .reasoning = "",
        .content = "",
        .names = "get_weather;",
        .cities = &.{"Oslo"},
        .finish = "tool_calls",
    });
}

test "Ling chat: a plain answer splits its reasoning from the answer" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try expectReply(a, "Two plus two is four.\n</think>\n\n4", true, false, .{
        .reasoning = "Two plus two is four.",
        .content = "4",
        .finish = "stop",
    });
    try expectReply(a, "4", false, false, .{ .reasoning = "", .content = "4", .finish = "stop" });
}
