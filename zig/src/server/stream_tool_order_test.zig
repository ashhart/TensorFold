//! Incremental tool SSE on both endpoints: the parser alone resolves stops; each end keeps its own reason.
const std = @import("std");
const json = @import("json");
const api = @import("engine_api");
const http = @import("http_conn.zig");
const model_text = @import("model_text.zig");
const cancel_ids = @import("cancel_ids.zig");
const endpoint = @import("stream_tool_endpoint_test.zig");
const Server = @import("server.zig").Server;
const A = std.mem.Allocator;
const expect = std.testing.expect;
const expectEqual = std.testing.expectEqual;
const expectEqualStrings = std.testing.expectEqualStrings;

/// Token 0 is `</think>` for the loop guard's close; each other token is one piece, whole or partial UTF-8.
const Pieces = struct {
    list: []const []const u8,
    exact: bool = true,

    fn text(p: *Pieces) model_text.Text {
        return .{ .exact_token_bytes = p.exact, .ctx = p, .vtable = &.{ .encode = encode, .decode = decode, .token_id = tokenId, .token_string = tokenString, .token_bytes = tokenBytes, .vocab_size = vocabSize, .eos_ids = eosIds, .render = render, .template_source = source } };
    }
    fn of(ctx: *anyopaque) *Pieces {
        return @ptrCast(@alignCast(ctx));
    }
    fn piece(p: *Pieces, id: u32) []const u8 {
        return if (id < p.list.len) p.list[id] else "";
    }
    fn encode(_: *anyopaque, a: A, input: []const u8, _: bool) model_text.Error![]u32 {
        const ids = try a.alloc(u32, input.len);
        @memset(ids, 0);
        return ids;
    }
    fn decode(ctx: *anyopaque, a: A, ids: []const u32) A.Error![]u8 {
        var out: std.ArrayList(u8) = .empty;
        for (ids) |id| try out.appendSlice(a, of(ctx).piece(id));
        if (std.unicode.utf8ValidateSlice(out.items)) return out.items;
        var valid: std.ArrayList(u8) = .empty;
        try @import("tokenizer").unicode.appendLossy(&valid, a, out.items);
        return valid.items;
    }
    fn tokenId(ctx: *anyopaque, p: []const u8) ?u32 {
        for (of(ctx).list, 0..) |x, i| if (std.mem.eql(u8, x, p)) return @intCast(i);
        return null;
    }
    fn tokenString(_: *anyopaque, a: A, id: u32) A.Error![]u8 {
        return std.fmt.allocPrint(a, "{d}", .{id});
    }
    fn tokenBytes(ctx: *anyopaque, a: A, id: u32) A.Error!?[]u8 {
        return try a.dupe(u8, of(ctx).piece(id));
    }
    fn vocabSize(ctx: *anyopaque) u32 {
        return @intCast(of(ctx).list.len);
    }
    fn eosIds(_: *anyopaque) []const u32 {
        return &.{};
    }
    fn render(_: *anyopaque, a: A, _: json.Value, _: model_text.RenderOptions, _: *[]const u8) model_text.Error!model_text.Rendered {
        return .{ .text = try a.dupe(u8, "prompt") };
    }
    fn source(_: *anyopaque) []const u8 {
        return "<tool_call>{\"name\":\"lookup\",\"arguments\":{}}";
    }
};

/// How the engine ends after its last token: by itself, or once the server's deadline or a client cancels.
const End = enum { stop, length, loop, deadline, cancel };

const Script = struct {
    ids: []const u32,
    stride: usize,
    end: End,
    sink: ?api.Sink = null,
    id: api.Id = 0,
    done: bool = false,
    cancels: usize = 0,
    stop_callback: bool = false,
    stop_checks: usize = 0,
    stop_hits: usize = 0,
    committed: usize = 0,

    fn engine(s: *@This()) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 1 << 20, .reasoning = true };
    }
    fn submit(ctx: *anyopaque, id: api.Id, request: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const s: *@This() = @ptrCast(@alignCast(ctx));
        s.sink = sink;
        s.id = id;
        s.stop_callback = request.stop != null;
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        var at: usize = 0;
        var rng: std.Random.DefaultPrng = .init(s.ids.len);
        while (at < s.ids.len) {
            const n = if (s.stride == 0) rng.random().intRangeAtMost(usize, 1, 5) else s.stride;
            var stopped = false;
            while (s.committed < @min(at + n, s.ids.len)) {
                s.committed += 1;
                if (request.stop) |hook| {
                    s.stop_checks += 1;
                    if (hook.check(hook.ctx, s.ids[0..s.committed])) {
                        s.stop_hits += 1;
                        stopped = true;
                        break;
                    }
                }
            }
            sink.event(sink.ctx, id, &.{ .tokens = s.ids[at..s.committed] });
            at = s.committed;
            if (stopped) return s.finish(.stop, null);
        }
        switch (s.end) {
            .stop => s.finish(.stop, null),
            .length => s.finish(.length, null),
            .loop => s.finish(.stop, 3),
            .deadline => {},
            .cancel => {
                var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
                defer arena.deinit();
                const held = cancel_ids.registry.held(std.testing.io, arena.allocator()) catch return error.Busy;
                for (held) |name| _ = cancel_ids.registry.cancel(std.testing.io, name, null);
            },
        }
    }
    fn finish(s: *@This(), reason: api.Reason, period: ?u32) void {
        if (s.done) return;
        s.done = true;
        s.sink.?.event(s.sink.?.ctx, s.id, &.{ .finished = .{ .reason = reason, .stats = .{ .loop_period = period } } });
    }
    fn cancel(ctx: *anyopaque, _: api.Id) void {
        const s: *@This() = @ptrCast(@alignCast(ctx));
        s.cancels += 1;
        s.finish(.cancelled, null);
    }
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

const Case = struct {
    pieces: []const []const u8,
    stride: usize = 1,
    end: End = .stop,
    stops: []const u8 = "",
    thinking: bool = false,
    extra: []const u8 = "",
    exact: bool = true,
    stream: bool = true,
    tools: bool = true,
};

const Got = struct { seen: endpoint.Seen, cancels: usize, bytes: []const u8, stop_callback: bool, stop_checks: usize, stop_hits: usize, committed: usize };

fn post(a: A, messages: bool, c: Case) !Got {
    const list = try std.mem.concat(a, []const u8, &.{ &.{"</think>"}, c.pieces });
    const ids = try a.alloc(u32, c.pieces.len);
    for (ids, 1..) |*id, i| id.* = @intCast(i);
    var pieces: Pieces = .{ .list = list, .exact = c.exact };
    var script: Script = .{ .ids = ids, .stride = c.stride, .end = c.end };
    var key: @import("ids.zig").Key = .of(@import("ids.zig").test_key_text);
    const srv = try Server.init(std.testing.allocator, std.testing.io, script.engine(), pieces.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = c.thinking,
        .use_drafts = false,
        .tool_id_key = &key,
        .loop_guard = true,
        .loop_stop = true,
    }, null);
    defer srv.deinit();
    const tools = if (!c.tools) "[]" else if (messages)
        "[{\"name\":\"lookup\",\"input_schema\":{\"type\":\"object\"}}]"
    else
        "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\"}}}]";
    const stops = if (c.stops.len == 0) "" else try std.fmt.allocPrint(a, ",\"{s}\":{s}", .{ if (messages) "stop_sequences" else "stop", c.stops });
    const extra = if (messages) (if (c.thinking) ",\"thinking\":{\"type\":\"adaptive\"}" else "") else if (c.end == .deadline) ",\"deadline_s\":0.05" else "";
    const body = try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"stream\":{s},\"max_tokens\":4096,\"messages\":[{{\"role\":\"user\",\"content\":\"x\"}}],\"tools\":{s}{s}{s}{s}}}", .{ if (c.stream) "true" else "false", tools, stops, extra, c.extra });
    var headers = [_]http.Header{.{ .name = "Content-Length", .value = try std.fmt.allocPrint(a, "{d}", .{body.len}) }};
    var capture: endpoint.Capture = .{ .a = a };
    var conn: http.Conn = .{
        .fd = -1,
        .peer = "",
        .buf = try a.dupe(u8, body),
        .end = body.len,
        .gpa = std.testing.allocator,
        .version = "HTTP/1.1",
        .method = "POST",
        .path = if (messages) "/v1/messages" else "/v1/chat/completions",
        .headers = &headers,
        .write_hooks = .{ .ctx = &capture, .write = endpoint.Capture.write },
    };
    defer conn.out.deinit(conn.gpa);
    @import("routes.zig").dispatch(srv, &conn, a);
    try expectEqual(@as(i64, 0), srv.preparing.load(.acquire));
    return .{ .seen = try endpoint.inspect(a, messages, capture.bytes.items), .cancels = script.cancels, .bytes = capture.bytes.items, .stop_callback = script.stop_callback, .stop_checks = script.stop_checks, .stop_hits = script.stop_hits, .committed = script.committed };
}

/// One byte a token, for byte-level partition tests.
fn bytes(a: A, text: []const u8) ![]const []const u8 {
    const out = try a.alloc([]const u8, text.len);
    for (out, 0..) |*p, i| p.* = text[i..][0..1];
    return out;
}

const Stop = struct { pieces: []const []const u8, stops: []const u8, text: []const u8, stop: []const u8, tokens: ?i64 = null };

fn parserStops(messages: bool) !void {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]usize{ 1, 2, 3, 0, 5 }) |stride| {
        const got = try post(a, messages, .{ .pieces = try bytes(a, "xabcY"), .stride = stride, .stops = "[\"abc\",\"b\"]" });
        try expectEqualStrings("x", got.seen.text.items);
        try expectEqualStrings("abc", got.seen.stop orelse "");
        try expectEqual(@as(i64, 4), got.seen.tokens.?);
        try expect(got.seen.done and !got.seen.failed and !got.stop_callback);
        try expectEqual(@as(usize, 0), got.stop_checks);
        try expectEqual(@as(usize, 0), got.stop_hits);
    }
}

test "stream tool serving: callback-aware engines leave competing stops to the selected parser on OpenAI" {
    try parserStops(false);
}

test "stream tool serving: callback-aware engines leave competing stops to the selected parser on Messages" {
    try parserStops(true);
}

test "stream tool serving: callback-aware engines retain raw stops for ineligible, whole and default requests" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const pieces = try bytes(a, "xabY");
    const rows = [_]Case{
        .{ .pieces = pieces, .exact = false },
        .{ .pieces = pieces, .stream = false },
        .{ .pieces = pieces, .tools = false },
    };
    for ([_]bool{ false, true }) |messages| for (rows) |row| for ([_]usize{ 1, 2, 3, 0, 4 }) |stride| {
        var c = row;
        c.stride = stride;
        c.stops = "[\"abc\",\"b\"]";
        const got = try post(a, messages, c);
        try expect(got.stop_callback);
        try expectEqual(@as(usize, 3), got.stop_checks);
        try expectEqual(@as(usize, 1), got.stop_hits);
        try expectEqual(@as(usize, 3), got.committed);
        if (c.stream) {
            try expectEqualStrings("xa", got.seen.text.items);
            try expectEqualStrings("b", got.seen.stop orelse "");
            try expectEqual(@as(i64, 3), got.seen.tokens.?);
            try expect(got.seen.done and !got.seen.failed);
        } else {
            const start = std.mem.indexOf(u8, got.bytes, "\r\n\r\n").? + 4;
            const value = (try json.parse(a, got.bytes[start..])).ok;
            const text = if (messages) value.get("content").?.array[0] else value.get("choices").?.array[0].get("message").?;
            try expectEqualStrings("xa", text.strField(if (messages) "text" else "content").?);
            try expectEqualStrings("b", value.strField("stop_sequence").?);
            try expectEqual(@as(i64, 3), value.get("usage").?.get(if (messages) "output_tokens" else "completion_tokens").?.int64().?);
        }
        c.stops = "";
        const plain = try post(a, messages, c);
        try expect(!plain.stop_callback);
        try expectEqual(@as(usize, 0), plain.stop_checks);
        try expectEqual(pieces.len, plain.committed);
    };
}

test "stream tool serving: competing stops resolve by earliest start, then first completion, in emitted bytes on both endpoints" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const rows = [_]Stop{
        .{ .pieces = try bytes(a, "xabcY"), .stops = "[\"abc\",\"b\"]", .text = "x", .stop = "abc", .tokens = 4 },
        .{ .pieces = &.{ "xa", "bc", "Y" }, .stops = "[\"abc\",\"b\"]", .text = "x", .stop = "abc", .tokens = 2 },
        .{ .pieces = try bytes(a, "xabY"), .stops = "[\"abc\",\"b\"]", .text = "xa", .stop = "b", .tokens = 4 },
        .{ .pieces = try bytes(a, "xabcd"), .stops = "[\"abc\",\"ab\"]", .text = "x", .stop = "ab", .tokens = 3 },
        .{ .pieces = &.{ "caf\xc3", "\xa9", "!", "x", "tail" }, .stops = "[\"é!x\",\"!\"]", .text = "caf", .stop = "é!x", .tokens = 4 },
        .{ .pieces = &.{ "caf\xc3", "\xa9", "!", "y", "tail" }, .stops = "[\"é!x\",\"!\"]", .text = "café", .stop = "!", .tokens = 4 },
    };
    for ([_]bool{ false, true }) |messages| for (rows) |row| for ([_]usize{ 1, 2, 3, 0, row.pieces.len }) |stride| {
        const got = (try post(a, messages, .{ .pieces = row.pieces, .stride = stride, .stops = row.stops })).seen;
        try expectEqualStrings(row.text, got.text.items);
        try expectEqualStrings(row.stop, got.stop orelse "");
        try expectEqualStrings(if (messages) "stop_sequence" else "stop", got.finish);
        try expect(got.done and !got.failed);
        if (row.tokens) |n| try expectEqual(n, got.tokens.?);
    };
}

test "stream tool serving: a stop inside a live tool or think opener waits for the opener on both endpoints" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const call = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"a\"}}</tool_call>";
    for ([_]bool{ false, true }) |messages| for ([_]usize{ 1, 3, 0 }) |stride| {
        const whole = (try post(a, messages, .{ .pieces = try bytes(a, call), .stride = stride, .stops = "[\"_call\"]" })).seen;
        try expectEqual(@as(usize, 1), whole.calls);
        try expectEqualStrings("{\"q\":\"a\"}", whole.args.items);
        try expectEqualStrings(if (messages) "tool_use" else "tool_calls", whole.finish);
        try expect(whole.stop == null and whole.done and !whole.failed);
        try expectEqual(@as(i64, call.len), whole.tokens.?);
        const dead = (try post(a, messages, .{ .pieces = try bytes(a, "<tool_calls are fun"), .stride = stride, .stops = "[\"_call\"]" })).seen;
        try expectEqualStrings("<tool", dead.text.items);
        try expectEqualStrings("_call", dead.stop orelse "");
        try expectEqual(@as(usize, 0), dead.calls);
        try expectEqual(@as(i64, "<tool_calls".len), dead.tokens.?);
        const think = (try post(a, messages, .{ .pieces = try bytes(a, "a<think>b</think>c"), .stride = stride, .stops = "[\"k>b\"]" })).seen;
        try expectEqualStrings("ac", think.text.items);
        try expectEqualStrings(if (messages) "end_turn" else "stop", think.finish);
        try expect(think.stop == null and think.done and !think.failed);
        try expectEqual(@as(i64, "a<think>b</think>c".len), think.tokens.?);
        const dead_think = (try post(a, messages, .{ .pieces = try bytes(a, "a<thinkX>b"), .stride = stride, .stops = "[\"kX\"]" })).seen;
        try expectEqualStrings("a<thin", dead_think.text.items);
        try expectEqualStrings("kX", dead_think.stop orelse "");
        try expectEqual(@as(i64, "a<thinkX".len), dead_think.tokens.?);
        try expect(dead_think.done and !dead_think.failed and dead_think.calls == 0);
    };
}

test "stream tool serving: token id frames end at the token that resolved the stop and precede the deltas it settled" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const options = ",\"stream_options\":{\"tensorfold_token_stream_version\":1}";
    for ([_]usize{ 1, 2, 5 }) |stride| {
        const got = try post(a, false, .{ .pieces = try bytes(a, "xabcY"), .stride = stride, .stops = "[\"abc\",\"b\"]", .extra = options });
        try expectEqualStrings("x", got.seen.text.items);
        var sent: std.ArrayList(i64) = .empty;
        var lines = std.mem.splitScalar(u8, got.bytes, '\n');
        while (lines.next()) |line| {
            if (!std.mem.startsWith(u8, line, "data: {")) continue;
            const v = (try json.parse(a, line[6..])).ok;
            if (v.get("token_ids")) |ids| for (ids.array) |id| try sent.append(a, id.int64().?);
            const choices = v.get("choices") orelse continue;
            const d = choices.array[0].get("delta") orelse continue;
            const at = v.get("tensorfold_stream").?.get("token_count").?.int64().?;
            if ((d.strField("content") orelse @as([]const u8, "")).len > 0) try expectEqual(@as(i64, @intCast(@min(stride, 4))), at);
            try expectEqual(@as(i64, @intCast(sent.items.len)), at);
        }
        try std.testing.expectEqualSlices(i64, &.{ 1, 2, 3, 4 }, sent.items);
    }
}

const thinking_cut = "plan";
const header_cut = "plan</think><tool_call>{\"na";
const args_cut = "plan</think><tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"a";

test "stream tool serving: an unfinished thinking, header or call keeps a deadline, cancel, loop stop or length end" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const Row = struct { end: End, openai: []const u8, messages: ?[]const u8 };
    const rows = [_]Row{
        .{ .end = .deadline, .openai = "deadline", .messages = null },
        .{ .end = .cancel, .openai = "cancelled", .messages = "end_turn" },
        .{ .end = .loop, .openai = "content_filter", .messages = "refusal" },
        .{ .end = .length, .openai = "length", .messages = "max_tokens" },
    };
    for ([_][]const u8{ thinking_cut, header_cut, args_cut }) |text| for (rows) |row| for ([_]bool{ false, true }) |messages| {
        const want = if (messages) row.messages orelse continue else row.openai;
        const got = try post(a, messages, .{ .pieces = try bytes(a, text), .stride = 2, .end = row.end, .thinking = true });
        try expectEqualStrings(want, got.seen.finish);
        try expect(got.seen.done and got.seen.stop == null);
        try expectEqualStrings("", got.seen.text.items);
        try expectEqual(@as(usize, @intFromBool(row.end == .deadline or row.end == .cancel)), got.cancels);
        try expectEqualStrings(if (row.end == .loop and !messages) "reasoning_loop" else "", got.seen.code);
    };
    for (rows[0..2]) |row| for ([_]bool{ false, true }) |messages| {
        const want = if (messages) row.messages orelse continue else row.openai;
        const held = try post(a, messages, .{ .pieces = try bytes(a, "xab"), .end = row.end, .stops = "[\"abc\",\"b\"]" });
        try expectEqualStrings(want, held.seen.finish);
        try expectEqualStrings("xa", held.seen.text.items);
        try expect(held.seen.done and held.seen.stop == null and held.cancels == 1);
    };
}

test "stream tool serving: the model's own end cuts a call or header to length, and an unclosed think or stop string keeps stop" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]bool{ false, true }) |messages| {
        const length = if (messages) "max_tokens" else "length";
        for ([_][]const u8{ header_cut, args_cut }) |text| {
            const cut = (try post(a, messages, .{ .pieces = try bytes(a, text), .thinking = true })).seen;
            try expectEqualStrings(length, cut.finish);
            try expect(cut.done and !cut.failed);
        }
        const thought = (try post(a, messages, .{ .pieces = try bytes(a, thinking_cut), .thinking = true })).seen;
        try expectEqualStrings(if (messages) "end_turn" else "stop", thought.finish);
        for ([_][]const u8{ thinking_cut, header_cut, args_cut }) |text| for ([_]End{ .stop, .length }) |end| {
            const at = try std.mem.concat(a, u8, &.{ text, "STOP", "more" });
            const got = (try post(a, messages, .{ .pieces = try bytes(a, at), .end = end, .thinking = true, .stops = "[\"STOP\"]" })).seen;
            try expectEqualStrings(if (messages) "stop_sequence" else "stop", got.finish);
            try expectEqualStrings("STOP", got.stop orelse "");
            try expect(got.done and !got.failed);
        };
        const held = (try post(a, messages, .{ .pieces = try bytes(a, "xab"), .end = .length, .stops = "[\"abc\",\"b\"]" })).seen;
        try expectEqualStrings("xa", held.text.items);
        try expectEqualStrings("b", held.stop orelse "");
        try expectEqualStrings(if (messages) "stop_sequence" else "stop", held.finish);
    }
}
