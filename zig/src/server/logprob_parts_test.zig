//! Logprobs with tools, stops, reasoning and Responses: unchanged text and tokens, each token's plain entry.
const std = @import("std");
const api = @import("engine_api");
const root = @import("root.zig");
const json = root.json;
const fixture = @import("logprobs_test.zig");
const responses = @import("responses.zig");
const translate = @import("responses_translate.zig");
const errors = @import("errors.zig");
const V = json.Value;
const A = std.mem.Allocator;
const ask = "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":56,\"return_token_ids\":true";
const tools_json = "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\"}}}]";
const tool = ",\"tools\":" ++ tools_json;
const rows_on = ",\"logprobs\":true,\"top_logprobs\":2";
const call = "<tool_call>{\"name\":\"f\",\"arguments\":{}}</tool_call>";
const named: @import("server.zig").Config = .{ .served_name = "test-model", .model_ids = &.{"test-model"}, .enable_thinking = false };

test "logprob combinations: kept sets survive stops, reasoning and tool projection in whole and streamed replies" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]struct { text: []const u8, options: []const u8, thinking: bool = false }{
        .{ .text = "HiENDtrailing", .options = ",\"stop\":[\"END\"]" },
        .{ .text = "a" ++ call ++ "b", .options = tool },
        .{ .text = "ab</think>\nHi", .options = ",\"thinking_budget\":5", .thinking = true },
    }) |case| {
        const ids = if (case.thinking) try a.dupe(u32, &.{ 'a', 'b', 300, '\n', 'H', 'i', 301 }) else try tokens(a, case.text);
        const fields = try std.mem.concat(a, u8, &.{ ask, case.options, rows_on, ",\"temperature\":0" });
        const off = try whole(a, ids, case.thinking, try std.mem.concat(a, u8, &.{ fields, "}" }));
        const on = try whole(a, ids, case.thinking, try std.mem.concat(a, u8, &.{ fields, ",\"kept_probs\":true}" }));
        try sameMessage(a, choice(off).get("message").?, choice(on).get("message").?);
        try same(a, off.get("tensorfold").?.get("token_ids").?, on.get("tensorfold").?.get("token_ids").?);
        const rows = choice(on).get("logprobs").?;
        const stream = try joined(a, ids, case.thinking, try std.mem.concat(a, u8, &.{ fields, ",\"kept_probs\":true,\"stream\":true}" }));
        try same(a, rows.get("content").?, stream.content);
        try checkKept(rows.get("content").?);
        if (case.thinking) {
            try same(a, rows.get("reasoning_content").?, stream.reasoning);
            try checkKept(stream.reasoning);
        }
        if (rows.get("tool_calls")) |groups| {
            try same(a, groups, stream.calls.?);
            for (groups.array) |group| try checkKept(group.get("content").?);
        }
    }
}

fn checkKept(rows: V) !void {
    try std.testing.expect(rows.array.len > 0);
    for (rows.array) |row| {
        try std.testing.expectEqual(@as(usize, 2), row.get("top_logprobs").?.array.len);
        const kept = row.get("kept_probs") orelse return error.NoKeptProbs;
        try std.testing.expectEqual(@as(usize, 1), kept.array.len);
        try std.testing.expectEqual(@as(f64, 1), kept.array[0].get("prob").?.float64().?);
    }
}

/// `text` as byte tokens, then the end token.
fn tokens(a: A, text: []const u8) ![]u32 {
    const ids = try a.alloc(u32, text.len + 1);
    for (text, ids[0..text.len]) |b, *id| id.* = b;
    ids[text.len] = 301;
    return ids;
}

fn choice(v: V) V {
    return v.get("choices").?.array[0];
}

fn parse(a: A, body: []const u8) !V {
    return (try json.parse(a, body)).ok;
}

fn same(a: A, x: V, y: V) !void {
    try std.testing.expectEqualStrings(try json.stringify(a, x, .{}), try json.stringify(a, y, .{}));
}

/// The same text and calls; a call's id derives from its request's body, so it is not compared.
fn sameMessage(a: A, x: V, y: V) !void {
    try same(a, x.get("content").?, y.get("content").?);
    const xs = (x.get("tool_calls") orelse return std.testing.expect(y.get("tool_calls") == null)).array;
    const ys = y.get("tool_calls").?.array;
    try std.testing.expectEqual(xs.len, ys.len);
    for (xs, ys) |p, q| try same(a, p.get("function").?, q.get("function").?);
}

/// The bytes a list of entries spells.
fn spell(a: A, rows: V) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    for (rows.array) |row| for (row.get("bytes").?.array) |b| try out.append(a, @intCast(b.int64().?));
    return out.items;
}

/// The whole reply body for `body`, which must answer 200.
fn whole(a: A, ids: []const u32, thinking: bool, body: []const u8) !V {
    var got = try fixture.send(ids, thinking, .chat, body);
    defer got.deinit();
    try std.testing.expectEqual(@as(u16, 200), got.status);
    return parse(a, try a.dupe(u8, got.body));
}

/// A stream's text and its chunks' logprobs joined: each channel's entries in order, and the calls' groups.
const Joined = struct { text: []const u8, content: V, reasoning: V, calls: ?V, carried: usize };

fn joined(a: A, ids: []const u32, thinking: bool, body: []const u8) !Joined {
    var got = try fixture.send(ids, thinking, .chat, body);
    defer got.deinit();
    var text: std.ArrayList(u8) = .empty;
    var prose: std.ArrayList(V) = .empty;
    var thought: std.ArrayList(V) = .empty;
    var calls: ?V = null;
    var carried: usize = 0;
    for (got.events.items) |event| {
        const cs = (try parse(a, try a.dupe(u8, event))).get("choices") orelse continue;
        if (cs.array.len == 0) continue;
        const said = cs.array[0].get("delta").?.get("content");
        if (said) |c| if (c == .string) try text.appendSlice(a, c.string);
        const rows = cs.array[0].get("logprobs") orelse continue;
        try prose.appendSlice(a, rows.get("content").?.array);
        if (said != null and rows.get("content").?.array.len > 0) carried += 1;
        if (rows.get("reasoning_content")) |r| try thought.appendSlice(a, r.array);
        if (rows.get("tool_calls")) |t| calls = t;
    }
    return .{ .text = text.items, .content = .{ .array = prose.items }, .reasoning = .{ .array = thought.items }, .calls = calls, .carried = carried };
}

test "logprob combinations: a stop and a call keep the text and token ids, and each entry is its token's plain entry" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]struct { text: []const u8, options: []const u8, shown: []const u8, at: []const usize }{
        .{ .text = "HiENDtrailing", .options = ",\"stop\":[\"END\"]", .shown = "Hi", .at = &.{ 0, 1 } },
        .{ .text = "a" ++ call ++ "b", .options = tool, .shown = "ab", .at = &.{ 0, call.len + 1 } },
    }) |case| {
        const ids = try tokens(a, case.text);
        const off = try whole(a, ids, false, try std.mem.concat(a, u8, &.{ ask, case.options, "}" }));
        const on = try whole(a, ids, false, try std.mem.concat(a, u8, &.{ ask, case.options, rows_on, "}" }));
        try std.testing.expectEqualStrings(case.shown, choice(on).get("message").?.get("content").?.string);
        try sameMessage(a, choice(off).get("message").?, choice(on).get("message").?);
        try same(a, off.get("tensorfold").?.get("token_ids").?, on.get("tensorfold").?.get("token_ids").?);
        // a request without tools or stops has every token's entry in order
        const plain = choice(try whole(a, ids, false, ask ++ rows_on ++ "}")).get("logprobs").?.get("content").?.array;
        const rows = choice(on).get("logprobs").?;
        try std.testing.expectEqual(case.at.len, rows.get("content").?.array.len);
        for (rows.get("content").?.array, case.at) |row, i| try same(a, plain[i], row);
        if (rows.get("tool_calls")) |groups| {
            const group = groups.array[0].get("content").?;
            try std.testing.expectEqualStrings(call, try spell(a, group));
            for (group.array, 1..) |row, i| try same(a, plain[i], row);
        }
    }
}

test "logprob combinations: bytes the text shows as U+FFFD keep their tokens' entries, and every later token's" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const both = [2][]const u8{ "content", "reasoning_content" };
    // each channel's bytes and its text, the answer first
    for ([_][2][2][]const u8{
        .{ .{ "\x81\x82Hi", "\u{fffd}\u{fffd}Hi" }, .{ "", "" } }, // the prompt ended inside a character
        .{ .{ "a\xf0\x9f\x98b", "a\u{fffd}b" }, .{ "", "" } },
        .{ .{ "a\xef\xbc!", "a\u{fffd}!" }, .{ "", "" } }, // U+FFFD's own first byte
        .{ .{ "a\u{fffd}\xe3\x81", "a\u{fffd}\u{fffd}" }, .{ "", "" } }, // one written, and a character the limit cut
        .{ .{ "", "" }, .{ "a\u{3042}\xe3\x81", "a\u{3042}\u{fffd}" } }, // the limit cut the thought
        .{ .{ "H\xe3\x81i", "H\u{fffd}i" }, .{ "a\xf0\x9fb", "a\u{fffd}b" } },
    }) |case| {
        const thinking = case[1][0].len > 0;
        const mark: []const u8 = if (thinking and case[0][0].len > 0) "|" else ""; // `</think>`, one token
        const ids = (try tokens(a, try std.mem.concat(a, u8, &.{ case[1][0], mark, case[0][0] })))[0 .. case[1][0].len + mark.len + case[0][0].len];
        if (mark.len > 0) ids[case[1][0].len] = 300;
        const body = ask ++ rows_on ++ ",\"ignore_eos\":true";
        const got = choice(try whole(a, ids, thinking, body ++ "}"));
        const stream = try joined(a, ids, thinking, body ++ ",\"stream\":true}");
        for (both, case, [_]usize{ case[1][0].len + mark.len, 0 }, [_]V{ stream.content, stream.reasoning }) |name, want, at, sent| {
            if (want[0].len == 0) continue;
            try std.testing.expectEqualStrings(want[1], got.get("message").?.get(name).?.string);
            const rows = got.get("logprobs").?.get(name).?;
            try std.testing.expectEqualStrings(want[0], try spell(a, rows));
            try std.testing.expectEqual(want[0].len, rows.array.len);
            for (rows.array, at + 1..) |row, i| try std.testing.expectEqual(-@as(f64, @floatFromInt(i)) / 4, row.get("logprob").?.float64().?);
            try same(a, rows, sent);
        }
    }
}

test "logprob combinations: U+FFFD before a call or a stop keeps the text's entries and the call's own" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]struct { raw: []const u8, options: []const u8, shown: []const u8, spelled: []const u8 }{
        .{ .raw = "a\xf0\x9f" ++ call ++ "b\x81c", .options = tool, .shown = "a\u{fffd}b\u{fffd}c", .spelled = "a\xf0\x9fb\x81c" },
        .{ .raw = "H\xe3\x81iENDx", .options = ",\"stop\":[\"END\"]", .shown = "H\u{fffd}i", .spelled = "H\xe3\x81i" },
    }) |case| {
        const ids = try tokens(a, case.raw);
        const body = try std.mem.concat(a, u8, &.{ ask, rows_on, case.options });
        const got = choice(try whole(a, ids, false, try std.mem.concat(a, u8, &.{ body, "}" })));
        try std.testing.expectEqualStrings(case.shown, got.get("message").?.get("content").?.string);
        const rows = got.get("logprobs").?;
        try std.testing.expectEqualStrings(case.spelled, try spell(a, rows.get("content").?));
        const stream = try joined(a, ids, false, try std.mem.concat(a, u8, &.{ body, ",\"stream\":true}" }));
        try same(a, rows.get("content").?, stream.content);
        if (case.options.ptr != tool.ptr) continue;
        const groups = rows.get("tool_calls").?;
        try std.testing.expectEqualStrings(call, try spell(a, groups.array[0].get("content").?));
        try same(a, groups, stream.calls.?);
    }
}

test "logprob combinations: a stop inside a token or across two rounds trims entries with the text, whole and streamed" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const split_token = [_]u32{ 'H', 'i', 300, 'x', 301 };
    for ([_]struct { ids: []const u32, stop: []const u8, shown: []const u8 }{
        .{ .ids = &split_token, .stop = ",\"stop\":[\"think>\"]", .shown = "Hi</" },
        .{ .ids = try tokens(a, "abcdefgh"), .stop = ",\"stop\":[\"de\"]", .shown = "abc" },
    }) |case| {
        const body = try std.mem.concat(a, u8, &.{ ask, case.stop, rows_on });
        const off = try whole(a, case.ids, false, try std.mem.concat(a, u8, &.{ ask, case.stop, "}" }));
        const on = try whole(a, case.ids, false, try std.mem.concat(a, u8, &.{ body, "}" }));
        try std.testing.expectEqualStrings(case.shown, choice(on).get("message").?.get("content").?.string);
        try same(a, choice(off).get("message").?, choice(on).get("message").?);
        const rows = choice(on).get("logprobs").?.get("content").?;
        try std.testing.expectEqualStrings(case.shown, try spell(a, rows));
        const stream = try joined(a, case.ids, false, try std.mem.concat(a, u8, &.{ body, ",\"stream\":true}" }));
        try std.testing.expectEqualStrings(case.shown, stream.text);
        try same(a, rows, stream.content);
        try std.testing.expect(stream.carried >= 1);
    }
    // the token the stop cuts shows its kept bytes, with its own id, logprob and alternatives
    const last = choice(try whole(a, &split_token, false, ask ++ ",\"stop\":[\"think>\"]" ++ rows_on ++ "}")).get("logprobs").?.get("content").?.array[2];
    try std.testing.expectEqualStrings("</", last.get("token").?.string);
    try std.testing.expectEqual(@as(i64, 300), last.get("token_id").?.int64().?);
    try std.testing.expectEqual(@as(f64, -0.75), last.get("logprob").?.float);
    try std.testing.expectEqualStrings("</think>", last.get("top_logprobs").?.array[0].get("token").?.string);
}

test "logprob combinations: a thinking budget keeps reasoning entries apart, and the stream carries the same entries" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const ids = [_]u32{ 'a', 'b', 300, '\n', 'H', 'i', 301 };
    const options = ",\"thinking_budget\":5" ++ rows_on;
    const on = try whole(a, &ids, true, ask ++ options ++ "}");
    const lp = choice(on).get("logprobs").?;
    try std.testing.expectEqualStrings("ab", try spell(a, lp.get("reasoning_content").?));
    try std.testing.expectEqualStrings("Hi", try spell(a, lp.get("content").?));
    try std.testing.expectEqual(@as(f64, -1.25), lp.get("content").?.array[0].get("logprob").?.float);
    const off = try whole(a, &ids, true, ask ++ ",\"thinking_budget\":5}");
    try same(a, choice(off).get("message").?, choice(on).get("message").?);
    try same(a, off.get("tensorfold").?.get("token_ids").?, on.get("tensorfold").?.get("token_ids").?);
    const stream = try joined(a, &ids, true, ask ++ options ++ ",\"stream\":true}");
    try same(a, lp.get("content").?, stream.content);
    try same(a, lp.get("reasoning_content").?, stream.reasoning);
}

test "logprob combinations: answer text that repeats the reasoning takes the answer's own entries" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const rows = choice(try whole(arena.allocator(), &.{ 'H', 'i', 300, 'H', 'i', 301 }, true, ask ++ rows_on ++ "}")).get("logprobs").?;
    try std.testing.expectEqual(@as(f64, -1), rows.get("content").?.array[0].get("logprob").?.float);
    try std.testing.expectEqual(@as(f64, -0.25), rows.get("reasoning_content").?.array[0].get("logprob").?.float);
}

test "logprob combinations: a call past parallel_tool_calls false is dropped, not read as prose" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: fixture.Text = .{};
    var backend: fixture.Script = .{ .reply = &.{} };
    var srv = try root.Server.init(std.testing.allocator, std.testing.io, backend.engine(), text.text(), named, null);
    defer srv.deinit();
    const reply = "a" ++ call ++ "<tool_call>{\"name\":\"f\",\"arguments\":{\"b\":1}}</tool_call>b";
    const ids = (try tokens(a, reply))[0..reply.len];
    const rows = try a.alloc(api.LogprobRow, ids.len);
    for (rows, ids, 0..) |*row, id, i| row.* = .{ .token = id, .logprob = -@as(f32, @floatFromInt(i + 1)) };
    const tools = (try parse(a, tools_json)).array;
    const parsed = try @import("tool_parse.zig").parse(a, reply, tools, 1);
    try std.testing.expectEqualStrings("ab", parsed.content);
    var cx: errors.Cx = .{ .a = a };
    const lp = try @import("logprob_parts.zig").project(srv, &cx, .{ .tokens = ids, .rows = rows, .thinking = false, .stops = .{ .strings = &.{} } }, parsed.content, null, tools, parsed.calls, .entries);
    const prose = lp.get("content").?.array;
    try std.testing.expectEqualStrings("ab", try spell(a, lp.get("content").?));
    try std.testing.expectEqual(-@as(f64, @floatFromInt(reply.len)), prose[1].get("logprob").?.float);
    try std.testing.expectEqualStrings(call, try spell(a, lp.get("tool_calls").?.array[0].get("content").?));
}

test "logprob combinations: stop and call streams end with the whole reply's remaining entries" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][2][]const u8{ .{ "HiENDignored", ",\"stop\":[\"END\"]" }, .{ "Hi " ++ call, tool } }) |case| {
        const ids = try tokens(a, case[0]);
        const body = try std.mem.concat(a, u8, &.{ ask, case[1], rows_on });
        const expected = choice(try whole(a, ids, false, try std.mem.concat(a, u8, &.{ body, "}" }))).get("logprobs").?;
        const stream = try joined(a, ids, false, try std.mem.concat(a, u8, &.{ body, ",\"stream\":true}" }));
        try same(a, expected.get("content").?, stream.content);
        if (expected.get("tool_calls")) |groups| try same(a, groups, stream.calls.?) else try std.testing.expect(stream.calls == null);
    }
}

test "logprob combinations: a prepared structured request keeps its tokens and target rows" {
    var text: fixture.Text = .{};
    var backend: fixture.Script = .{ .reply = &.{ '{', '}', 301 } };
    var srv = try root.Server.init(std.testing.allocator, std.testing.io, backend.engine(), text.text(), named, null);
    defer srv.deinit();
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Gone = struct {
        pub fn check(_: @This()) bool {
            return false;
        }
    };
    var previous: ?@import("chat.zig").Reply = null;
    for ([_]bool{ false, true }) |enabled| {
        var cx: errors.Cx = .{ .a = a };
        const plan = try @import("openai.zig").plan(srv, &cx, true, try parse(a, if (enabled) ask ++ ",\"logprobs\":true}" else ask ++ "}"), null, true);
        var prepared = try @import("chat.zig").prepare(srv, &cx, plan.input, Gone{});
        prepared.request.structure = .{ .kind = .json };
        var reply = try @import("chat.zig").generate(srv, &cx, prepared, null, Gone{});
        try @import("logprobs.zig").project(srv, &cx, &reply, &.{}, null);
        if (previous) |plain| {
            try std.testing.expectEqualStrings(plain.content, reply.content);
            try same(a, plain.runtime.get("token_ids").?, reply.runtime.get("token_ids").?);
            try std.testing.expectEqualStrings("{}", try spell(a, reply.logprobs.?.get("content").?));
            try std.testing.expectEqual(@as(f64, -0.5), reply.logprobs.?.get("content").?.array[1].get("logprob").?.float);
        }
        previous = reply;
    }
}

/// A Responses stream's events, copied as they come.
const Events = struct {
    a: A,
    list: std.ArrayList(V) = .empty,

    fn sink(e: *@This()) @import("responses_sink.zig").Sink {
        return .{ .ctx = e, .vt = &.{ .open = open, .event = event, .keepalive = open } };
    }

    fn open(_: *anyopaque) error{Closed}!void {}

    fn event(ctx: *anyopaque, _: A, _: []const u8, value: *json.Object) error{Closed}!void {
        const e: *@This() = @ptrCast(@alignCast(ctx));
        e.list.append(e.a, json.deepCopy(e.a, .{ .object = value }) catch return error.Closed) catch return error.Closed;
    }
};

/// One Responses turn on the fixture engine: its outcome and, when streamed, its events.
fn turn(a: A, reply: []const u32, thinking: bool, rows: bool, body: []const u8, events: *Events) !responses.Outcome {
    var text: fixture.Text = .{};
    var backend: fixture.Script = .{ .reply = reply, .logprobs = rows };
    var config = named;
    config.enable_thinking = thinking;
    var srv = try root.Server.init(std.testing.allocator, std.testing.io, backend.engine(), text.text(), config, null);
    defer srv.deinit();
    var cx: errors.Cx = .{ .a = a };
    const raw = try parse(a, body);
    const t = try translate.translate(&cx, raw, fixture.NoHistory{});
    var conn: @import("http_conn.zig").Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
    return responses.turn(srv, a, &conn, &cx, raw, t, events.sink(), .{});
}

test "logprob combinations: Responses parts carry the entries, and each delta and done event carries its own" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]bool{ false, true }) |streaming| {
        var events: Events = .{ .a = a };
        const body = if (streaming) "{\"input\":\"x\",\"top_logprobs\":2,\"store\":false,\"stream\":true}" else "{\"input\":\"x\",\"include\":[\"message.output_text.logprobs\"],\"store\":false}";
        const outcome = try turn(a, &.{ 'a', 'b', 300, 'H', 'i', 301 }, true, true, body, &events);
        const final = if (streaming) outcome.streamed.? else outcome.whole;
        const output = final.get("output").?.array;
        const thought = output[0].get("content").?.array[0];
        const part = output[1].get("content").?.array[0];
        try std.testing.expectEqualStrings("Hi", part.get("text").?.string);
        try std.testing.expectEqualStrings("Hi", try spell(a, part.get("logprobs").?));
        try std.testing.expectEqualStrings("ab", try spell(a, thought.get("logprobs").?));
        try std.testing.expectEqual(@as(f64, -1), part.get("logprobs").?.array[0].get("logprob").?.float);
        if (!streaming) continue;
        var deltas: std.ArrayList(V) = .empty;
        var reasoning_done = false;
        for (events.list.items) |event| {
            const kind = event.get("type").?.string;
            if (std.mem.eql(u8, kind, "response.output_text.delta")) try deltas.appendSlice(a, event.get("logprobs").?.array);
            if (std.mem.eql(u8, kind, "response.output_text.done")) try same(a, part.get("logprobs").?, event.get("logprobs").?);
            if (std.mem.eql(u8, kind, "response.output_item.done") and event.get("output_index").?.int64().? == 0) reasoning_done = true;
            // without tools the reasoning item is whole, rows included, before the message item opens
            if (std.mem.eql(u8, kind, "response.output_item.added") and event.get("output_index").?.int64().? == 1) try std.testing.expect(reasoning_done);
        }
        try same(a, part.get("logprobs").?, .{ .array = deltas.items });
    }
}

test "logprob combinations: Responses include alone asks for rows only where the engine has them" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]bool{ false, true }) |streaming| {
        var events: Events = .{ .a = a };
        const body = if (streaming) "{\"input\":\"x\",\"include\":[\"message.output_text.logprobs\"],\"store\":false,\"stream\":true}" else "{\"input\":\"x\",\"include\":[\"message.output_text.logprobs\"],\"store\":false}";
        const listed = try turn(a, &.{ 'H', 'i', 301 }, false, false, body, &events);
        try std.testing.expect(if (streaming) listed == .streamed else listed == .whole);
        const final = if (streaming) listed.streamed.? else listed.whole;
        const part = final.get("output").?.array[0].get("content").?.array[0];
        try std.testing.expectEqualStrings("Hi", part.get("text").?.string);
        try std.testing.expectEqual(@as(usize, 0), part.get("logprobs").?.array.len);
        if (streaming) try std.testing.expect(events.list.items.len > 0) else try std.testing.expectEqual(@as(usize, 0), events.list.items.len);
    }
    for ([_][]const u8{
        "{\"input\":\"x\",\"top_logprobs\":2,\"store\":false}",
        "{\"input\":\"x\",\"top_logprobs\":2,\"include\":[\"message.output_text.logprobs\"],\"store\":false,\"stream\":true}",
    }) |body| {
        var events: Events = .{ .a = a };
        const asked = try turn(a, &.{ 'H', 'i', 301 }, false, false, body, &events);
        try std.testing.expect(asked == .refused);
        try std.testing.expectEqual(@as(u16, 400), asked.refused.status);
        const err = asked.refused.payload.get("error").?;
        try std.testing.expectEqualStrings("invalid_request_error", err.strField("type").?);
        try std.testing.expectEqualStrings("logprobs are not supported by this model or backend", err.strField("message").?);
        try std.testing.expect(err.get("param").? == .null and err.get("code").? == .null);
        try std.testing.expectEqual(@as(usize, 0), events.list.items.len);
    }
}

test "logprob combinations: streamed reasoning entries arrive in the chunks that carry their tokens, not at the end" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // two replies, each laying out its reasoning range at index 0 while it streams, then answering
    for ([_]struct { ids: []const u32, thought: []const u8 }{
        .{ .ids = &.{ 'a', 'b', 'c', 300, '\n', 'H', 'i', 301 }, .thought = "abc" },
        .{ .ids = &.{ 'x', 'y', ' ', 'z', 'w', 300, '\n', 'O', 'k', 301 }, .thought = "xy zw" },
    }) |case| {
        var got = try fixture.send(case.ids, true, .chat, ask ++ ",\"thinking_budget\":9" ++ rows_on ++ ",\"stream\":true}");
        defer got.deinit();
        var said: std.ArrayList(u8) = .empty;
        var spelled: std.ArrayList(u8) = .empty;
        var carrying: usize = 0; // chunks whose reasoning text came with its entries
        var before_answer: usize = 0; // reasoning entries sent before the answer's first text
        var answered = false;
        for (got.events.items) |event| {
            const cs = (try parse(a, try a.dupe(u8, event))).get("choices") orelse continue;
            if (cs.array.len == 0) continue;
            const delta = cs.array[0].get("delta").?;
            if (delta.get("content")) |c| if (c == .string and c.string.len > 0) {
                answered = true;
            };
            const thought = if (delta.get("reasoning_content")) |r| (if (r == .string) r.string else "") else "";
            try said.appendSlice(a, thought);
            const rows = cs.array[0].get("logprobs");
            const entries: []const V = if (rows) |r| (if (r.get("reasoning_content")) |t| t.array else &.{}) else &.{};
            for (entries) |row| for (row.get("bytes").?.array) |b| try spelled.append(a, @intCast(b.int64().?));
            if (thought.len > 0 and entries.len > 0) carrying += 1;
            if (!answered) before_answer += entries.len;
            // after every chunk, the reasoning entries sent spell exactly the reasoning text sent
            try std.testing.expectEqualStrings(said.items, spelled.items);
        }
        try std.testing.expectEqualStrings(case.thought, said.items);
        try std.testing.expect(carrying >= 1);
        try std.testing.expectEqual(case.thought.len, before_answer); // one byte token an entry
    }
}

test "logprob combinations: forced budget tokens with count == 0 emit finite 0.0 while out-of-step and unforced NaN still fail" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var text: fixture.Text = .{};
    var backend: fixture.Script = .{ .reply = &.{} };
    var cfg = named;
    cfg.enable_thinking = true;
    var srv = try root.Server.init(std.testing.allocator, std.testing.io, backend.engine(), text.text(), cfg, null);
    defer srv.deinit();

    // Forced budget/close tokens under logprobs=true without top_logprobs (count == 0).
    const ids = [_]u32{ 'a', 'W', '!', 300, '\n', 'O', 'k' };
    const base_sampled = api.LogprobRow{ .token = 'x', .logprob = -0.5, .count = 0 };
    var top2_sampled = api.LogprobRow{ .token = 'x', .logprob = -0.5, .count = 2 };
    top2_sampled.ids[0] = 'x';
    top2_sampled.logprobs[0] = -0.5;
    top2_sampled.ids[1] = 'y';
    top2_sampled.logprobs[1] = -1.25;
    const rows = [_]api.LogprobRow{
        .{ .token = 'a', .logprob = -0.25, .count = 0 },
        base_sampled.forToken('W'), // forced warning token, count == 0 -> NaN + forced == true
        top2_sampled.forToken('!'), // forced warning token absent from top-2 -> NaN + forced == true
        base_sampled.forToken(300), // forced </think>, count == 0 -> NaN + forced == true
        base_sampled.forToken('\n'),
        .{ .token = 'O', .logprob = -0.75, .count = 0 },
        .{ .token = 'k', .logprob = -0.125, .count = 0 },
    };
    try std.testing.expect(rows[1].forced and std.math.isNan(rows[1].logprob));
    try std.testing.expect(rows[2].forced and std.math.isNan(rows[2].logprob));
    try std.testing.expect(rows[3].forced and std.math.isNan(rows[3].logprob));

    var cx: errors.Cx = .{ .a = a };
    const lp = try @import("logprob_parts.zig").project(
        srv,
        &cx,
        .{ .tokens = &ids, .rows = &rows, .thinking = true, .stops = .{ .strings = &.{} }, .opts = .{ .shown = 0 } },
        "Ok",
        "aW!",
        &.{},
        null,
        .entries,
    );
    const serialized = try json.stringify(a, lp, .{});
    // Must be valid finite JSON with no NaN tokens.
    try std.testing.expect(std.mem.indexOf(u8, serialized, "NaN") == null);
    const reasoning = lp.get("reasoning_content").?.array;
    try std.testing.expectEqual(@as(usize, 3), reasoning.len);
    try std.testing.expectEqual(@as(f64, -0.25), reasoning[0].get("logprob").?.float);
    try std.testing.expectEqual(@as(f64, 0.0), reasoning[1].get("logprob").?.float);
    try std.testing.expectEqual(@as(usize, 0), reasoning[1].get("top_logprobs").?.array.len);
    try std.testing.expectEqual(@as(f64, 0.0), reasoning[2].get("logprob").?.float);
    const prose = lp.get("content").?.array;
    try std.testing.expectEqual(@as(usize, 2), prose.len);
    try std.testing.expectEqual(@as(f64, -0.75), prose[0].get("logprob").?.float);
    try std.testing.expectEqual(@as(f64, -0.125), prose[1].get("logprob").?.float);

    // Direct rowValue with top_logprobs shown: forced missing token still emits 0.0 + top_logprobs.
    const forced_top = try @import("logprobs.zig").rowValue(srv, a, '!', top2_sampled.forToken('!'), &.{}, false, .{ .shown = 2 });
    try std.testing.expectEqual(@as(f64, 0.0), forced_top.get("logprob").?.float);
    try std.testing.expectEqual(@as(usize, 2), forced_top.get("top_logprobs").?.array.len);

    // Genuine out-of-step (r.token != id) MUST still fail loudly.
    const wrong_id = api.LogprobRow{ .token = 'a', .logprob = -0.25, .count = 0 };
    try std.testing.expectError(error.Failed, @import("logprobs.zig").rowValue(srv, a, 'b', wrong_id, &.{}, false, .{ .shown = 0 }));

    // Genuine unforced NaN (r.forced == false) MUST still fail loudly.
    const unforced_nan = api.LogprobRow{ .token = 'a', .logprob = std.math.nan(f32), .count = 0, .forced = false };
    try std.testing.expectError(error.Failed, @import("logprobs.zig").rowValue(srv, a, 'a', unforced_nan, &.{}, false, .{ .shown = 0 }));
}
