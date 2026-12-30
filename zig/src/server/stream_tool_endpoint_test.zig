const std = @import("std");
const json = @import("json");
const api = @import("engine_api");
const http = @import("http_conn.zig");
const Server = @import("server.zig").Server;
const scan = @import("stream_scan_text.zig");
const A = std.mem.Allocator;
const V = json.Value;

const Script = struct {
    ids: []const u32,
    stride: usize,
    cancelled: bool = false,
    fn engine(s: *@This()) api.Engine {
        return .{ .ctx = s, .vtable = &.{ .info = info, .submit = submit, .cancel = cancel, .status = status, .memory = memory } };
    }
    fn info(_: *anyopaque) api.Info {
        return .{ .context_window = 2 * 1024 * 1024, .reasoning = true };
    }
    fn submit(ctx: *anyopaque, id: api.Id, _: *const api.Request, sink: api.Sink) api.SubmitError!void {
        const s: *@This() = @ptrCast(@alignCast(ctx));
        sink.event(sink.ctx, id, &.{ .prefilled = 0 });
        var at: usize = 0;
        var rng: std.Random.DefaultPrng = .init(s.stride);
        while (at < s.ids.len) {
            const n = if (s.stride == 0) rng.random().intRangeAtMost(usize, 1, 31) else s.stride;
            sink.event(sink.ctx, id, &.{ .tokens = s.ids[at..@min(at + n, s.ids.len)] });
            at = @min(at + n, s.ids.len);
        }
        sink.event(sink.ctx, id, &.{ .finished = .{ .reason = .stop } });
    }
    fn cancel(ctx: *anyopaque, _: api.Id) void {
        const s: *@This() = @ptrCast(@alignCast(ctx));
        s.cancelled = true;
    }
    fn status(_: *anyopaque, out: *api.Status, _: []u32) void {
        out.* = .{};
    }
    fn memory(_: *anyopaque, _: bool) ?api.Memory {
        return null;
    }
};

pub const Capture = struct {
    a: A,
    bytes: std.ArrayList(u8) = .empty,
    fail_after: usize = std.math.maxInt(usize),
    writes: usize = 0,
    pub fn write(ctx: *anyopaque, bytes: []const u8) error{Closed}!void {
        const c: *@This() = @ptrCast(@alignCast(ctx));
        if (c.writes == c.fail_after) return error.Closed;
        c.writes += 1;
        c.bytes.appendSlice(c.a, bytes) catch return error.Closed;
    }
};

fn source(_: *anyopaque) []const u8 {
    return "<tool_call>{\"name\":\"lookup\",\"arguments\":{}}";
}

const request = "{\"model\":\"m\",\"stream\":true,\"max_tokens\":1500000,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\"}}}]}";
const messages_request = "{\"model\":\"m\",\"stream\":true,\"max_tokens\":1500000,\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":[{\"name\":\"lookup\",\"input_schema\":{\"type\":\"object\"}}]}";

fn run(a: A, messages: bool, raw: []const u8, stride: usize, fail_after: usize) !Capture {
    const original = if (messages) messages_request else request;
    const body = try std.mem.concat(a, u8, &.{ original[0 .. original.len - 1], if (messages) ",\"stop_sequences\":[\"END\"]}" else ",\"stop\":\"END\"}" });
    return send(a, messages, body, raw, stride, fail_after);
}

/// POSTs `body` to Chat Completions or Messages while a scripted engine replies `raw`, one byte per token.
pub fn send(a: A, messages: bool, body: []const u8, raw: []const u8, stride: usize, fail_after: usize) !Capture {
    return sendWith(a, messages, body, raw, stride, fail_after, false);
}

/// `send` on a server started with TF_PASS_UNOFFERED_TOOLS set to `pass_unoffered`.
pub fn sendWith(a: A, messages: bool, body: []const u8, raw: []const u8, stride: usize, fail_after: usize, pass_unoffered: bool) !Capture {
    const ids = try a.alloc(u32, raw.len);
    for (raw, ids) |b, *id| id.* = b;
    var script: Script = .{ .ids = ids, .stride = stride };
    var text: scan.Text = .{};
    var model = text.text();
    model.exact_token_bytes = true;
    var vt = model.vtable.*;
    vt.template_source = source;
    model.vtable = &vt;
    var key: @import("ids.zig").Key = .of(@import("ids.zig").test_key_text);
    const srv = try Server.init(std.testing.allocator, std.testing.io, script.engine(), model, .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
        .tool_id_key = &key,
        .pass_unoffered_tools = pass_unoffered,
    }, null);
    defer srv.deinit();
    var headers = [_]http.Header{.{ .name = "Content-Length", .value = try std.fmt.allocPrint(a, "{d}", .{body.len}) }};
    var capture: Capture = .{ .a = a, .fail_after = fail_after };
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
        .write_hooks = .{ .ctx = &capture, .write = Capture.write },
    };
    defer conn.out.deinit(conn.gpa);
    @import("routes.zig").dispatch(srv, &conn, a);
    try std.testing.expectEqual(@as(i64, 0), srv.preparing.load(.acquire));
    return capture;
}

pub fn normalize(v: *V) void {
    switch (v.*) {
        .object => |o| for (o.keys(), o.values()) |key, *value| {
            if (std.mem.eql(u8, key, "tensorfold") or std.mem.eql(u8, key, "created")) {
                value.* = .null;
            } else normalize(value);
        },
        .array => |list| for (list) |*value| normalize(value),
        .string => |s| {
            if (std.mem.startsWith(u8, s, "chatcmpl-") or std.mem.startsWith(u8, s, "msg_")) v.* = .{ .string = "id" };
        },
        else => {},
    }
}

pub const Seen = struct {
    canonical: std.ArrayList(u8) = .empty,
    args: std.ArrayList(u8) = .empty,
    text: std.ArrayList(u8) = .empty,
    stop: ?[]const u8 = null,
    tokens: ?i64 = null,
    code: []const u8 = "",
    calls: usize = 0,
    /// Non-empty argument deltas, and those of them that are not valid UTF-8.
    deltas: usize = 0,
    bad_utf8: usize = 0,
    starts: usize = 0,
    stops: usize = 0,
    done: bool = false,
    failed: bool = false,
    finish: []const u8 = "",

    fn arg(seen: *Seen, a: A, s: []const u8) !void {
        if (s.len == 0) return;
        seen.deltas += 1;
        if (!std.unicode.utf8ValidateSlice(s)) seen.bad_utf8 += 1;
        try seen.args.appendSlice(a, s);
    }
};

pub fn inspect(a: A, messages: bool, bytes: []const u8) !Seen {
    try std.testing.expect(std.mem.startsWith(u8, bytes, "HTTP/1.1 200"));
    var seen: Seen = .{};
    var active: ?i64 = null;
    var lines = std.mem.splitScalar(u8, bytes, '\n');
    while (lines.next()) |line| {
        if (!std.mem.startsWith(u8, line, "data: ")) continue;
        const data = line[6..];
        if (std.mem.eql(u8, data, "[DONE]")) {
            seen.done = true;
            continue;
        }
        var v = (try json.parse(a, data)).ok;
        if (v.get("error")) |e| {
            seen.failed = true;
            seen.code = e.strField("code") orelse "";
        }
        if (messages) {
            const kind = v.strField("type") orelse "";
            if (std.mem.eql(u8, kind, "content_block_start")) {
                try std.testing.expectEqual(@as(?i64, null), active);
                active = v.get("index").?.int64().?;
                try std.testing.expectEqual(@as(i64, @intCast(seen.starts)), active.?);
                seen.starts += 1;
                if (std.mem.eql(u8, v.get("content_block").?.strField("type").?, "tool_use")) {
                    seen.calls += 1;
                    const block = v.get("content_block").?;
                    try std.testing.expectEqualStrings("lookup", block.strField("name").?);
                    try std.testing.expect(block.get("input").? == .object);
                    try std.testing.expectEqual(@as(usize, 0), block.get("input").?.object.count());
                    try std.testing.expect((v.get("content_block").?.strField("id") orelse @as([]const u8, "")).len > 0);
                }
            } else if (std.mem.eql(u8, kind, "content_block_stop")) {
                try std.testing.expectEqual(active.?, v.get("index").?.int64().?);
                active = null;
                seen.stops += 1;
            } else if (std.mem.eql(u8, kind, "content_block_delta")) {
                try std.testing.expectEqual(active.?, v.get("index").?.int64().?);
                const d = v.get("delta").?;
                if (d.strField("partial_json")) |s| try seen.arg(a, s);
                try seen.text.appendSlice(a, d.strField("text") orelse "");
            } else if (std.mem.eql(u8, kind, "message_delta")) {
                seen.finish = v.get("delta").?.strField("stop_reason").?;
                seen.stop = v.get("delta").?.strField("stop_sequence");
                seen.tokens = v.get("usage").?.get("output_tokens").?.int64();
            } else if (std.mem.eql(u8, kind, "message_stop")) seen.done = true;
        } else if (v.get("choices")) |choices| for (choices.array) |c| {
            if (c.strField("finish_reason")) |f| {
                seen.finish = f;
                seen.stop = v.strField("stop_sequence");
                seen.tokens = v.get("usage").?.get("completion_tokens").?.int64();
            }
            const d = c.get("delta") orelse continue;
            try seen.text.appendSlice(a, d.strField("content") orelse "");
            if (d.get("tool_calls")) |calls| for (calls.array) |call| {
                const index = call.get("index").?.int64().?;
                if (call.has("id")) {
                    try std.testing.expectEqual(@as(i64, @intCast(seen.calls)), index);
                    try std.testing.expectEqualStrings("function", call.strField("type").?);
                    try std.testing.expectEqualStrings("lookup", call.get("function").?.strField("name").?);
                    try std.testing.expectEqualStrings("", call.get("function").?.strField("arguments").?);
                    seen.calls += 1;
                } else try std.testing.expect(index >= 0 and index < seen.calls);
                if (call.get("function").?.strField("arguments")) |s| try seen.arg(a, s);
            };
        };
        normalize(&v);
        try seen.canonical.appendSlice(a, try json.stringify(a, v, .{}));
        try seen.canonical.append(a, '\n');
    }
    if (messages) try std.testing.expectEqual(@as(?i64, null), active);
    return seen;
}

const corpus = "Hi<think>é😀</think><tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"€\\\"\"}}</tool_call>" ++
    "<function_calls><invoke name=\"lookup\"><parameter name=\"q\">Paris</parameter></invoke></function_calls>!";

test "stream tool serving: raw frame sequence and complete arguments agree across token partitions on both endpoints" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]bool{ false, true }) |messages| {
        const whole = try inspect(a, messages, (try run(a, messages, corpus, corpus.len, std.math.maxInt(usize))).bytes.items);
        try std.testing.expectEqual(@as(usize, 2), whole.calls);
        try std.testing.expectEqualStrings("{\"q\":\"€\\\"\"}{\"q\":\"Paris\"}", whole.args.items);
        try std.testing.expectEqualStrings(if (messages) "tool_use" else "tool_calls", whole.finish);
        try std.testing.expect(whole.done and !whole.failed);
        if (messages) {
            try std.testing.expectEqual(whole.starts, whole.stops);
            try std.testing.expect(std.mem.indexOf(u8, whole.canonical.items, "signature_delta") != null);
        } else try std.testing.expect(std.mem.indexOf(u8, whole.canonical.items, "reasoning_content") != null);
        for ([_]usize{ 1, 2, 7, 0 }) |stride| {
            const other = try inspect(a, messages, (try run(a, messages, corpus, stride, std.math.maxInt(usize))).bytes.items);
            try std.testing.expectEqualStrings(whole.canonical.items, other.canonical.items);
        }
    }
}

test "stream tool serving: cut calls terminate as length and malformed calls send an error through both endpoints" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const prefix = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"";
    for ([_]bool{ false, true }) |messages| {
        const cut = try inspect(a, messages, (try run(a, messages, prefix ++ "x", 1, std.math.maxInt(usize))).bytes.items);
        try std.testing.expectEqualStrings(if (messages) "max_tokens" else "length", cut.finish);
        try std.testing.expect(cut.done);
        for ([_][]const u8{ prefix ++ "x\ny\"}}</tool_call>", prefix ++ "\xff\"}}</tool_call>", "<tool_call>{\"name\":\"lookup\",\"arguments\":7}</tool_call>" }) |bad| {
            const seen = try inspect(a, messages, (try run(a, messages, bad, 1, std.math.maxInt(usize))).bytes.items);
            try std.testing.expect(seen.failed);
            try std.testing.expectEqualStrings("", seen.finish);
        }
    }
}

test "stream tool serving: disconnects at every HTTP write unwind the request" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]bool{ false, true }) |messages| {
        const full = try run(a, messages, corpus, corpus.len, std.math.maxInt(usize));
        for (0..full.writes) |i| _ = try run(a, messages, corpus, 7, i);
    }
}

test "stream tool serving: stop sequences omit matched bytes and map termination on both endpoints" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_]bool{ false, true }) |messages| {
        const wire = try run(a, messages, "hiENDignored", 1, std.math.maxInt(usize));
        const seen = try inspect(a, messages, wire.bytes.items);
        try std.testing.expectEqualStrings(if (messages) "stop_sequence" else "stop", seen.finish);
        try std.testing.expect(std.mem.indexOf(u8, wire.bytes.items, "ignored") == null);
        try std.testing.expect(seen.done and !seen.failed);
    }
}

test "stream tool serving: refused non-object arguments do not flush tool_call_start before failing" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bad = "<tool_call>{\"name\":\"lookup\",\"arguments\":123}</tool_call>";
    for ([_]bool{ false, true }) |messages| {
        for ([_]usize{ 1, bad.len }) |stride| {
            const seen = try inspect(a, messages, (try run(a, messages, bad, stride, std.math.maxInt(usize))).bytes.items);
            try std.testing.expect(seen.failed);
            try std.testing.expectEqualStrings("", seen.finish);
            try std.testing.expectEqual(@as(usize, 0), seen.calls);
            if (messages) try std.testing.expectEqual(@as(usize, 0), seen.starts);
        }
    }
}

test "stream tool serving: incremental tool writes update wrote_ns" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = "Hi";
    const ids = try a.alloc(u32, raw.len);
    for (raw, ids) |b, *id| id.* = b;
    var script: Script = .{ .ids = ids, .stride = raw.len };
    var text: scan.Text = .{};
    var model = text.text();
    model.exact_token_bytes = true;
    var vt = model.vtable.*;
    vt.template_source = source;
    model.vtable = &vt;
    const srv = try Server.init(std.testing.allocator, std.testing.io, script.engine(), model, .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    defer srv.deinit();
    var m: @import("mailbox.zig").Mailbox = .{ .io = std.testing.io, .gpa = std.testing.allocator };
    defer m.deinit();
    try m.tokens.appendSlice(std.testing.allocator, ids);
    try m.chunks.append(std.testing.allocator, ids.len);
    m.unread.store(@intCast(ids.len), .monotonic);
    m.finished = true;
    const tools = (try json.parse(a, "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\"}}]")).ok.array;
    const SinkCtx = struct {
        events: usize = 0,
        fn call(_: *anyopaque, _: V) error{Closed}!void {}
        fn onEvent(ctx: *anyopaque, _: @import("core").stream_tool.StreamEvent) error{Closed}!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.events += 1;
        }
    };
    var sctx: SinkCtx = .{};
    var g: @import("chat_generation.zig").Generation = .{
        .srv = srv,
        .a = a,
        .box = &m,
        .id = 1,
        .reply_id = "r1",
        .sink = .{ .ctx = &sctx, .call = SinkCtx.call, .stream_event = SinkCtx.onEvent },
        .thinking = false,
        .stops = .{ .strings = &.{} },
        .ignore_eos = true,
        .ends = &.{},
        .max_tokens = 16,
        .single = false,
        .token_ids = false,
        .tools = tools,
    };
    g.incremental = try @import("stream_tool_bridge.zig").Stream.init(&g);
    defer if (g.incremental) |*s| s.deinit();
    const Gone = struct {
        pub fn check(_: @This()) bool {
            return false;
        }
    };
    try g.loop(Gone{});
    try std.testing.expect(sctx.events > 0);
    try std.testing.expect(g.wrote_ns != null);
}

/// The first tool call's name in a whole (non-streamed) reply from either endpoint.
fn wholeName(a: A, messages: bool, bytes: []const u8) ![]const u8 {
    try std.testing.expect(std.mem.startsWith(u8, bytes, "HTTP/1.1 200"));
    const v = (try json.parse(a, bytes[std.mem.indexOf(u8, bytes, "\r\n\r\n").? + 4 ..])).ok;
    if (!messages) return v.get("choices").?.array[0].get("message").?.get("tool_calls").?.array[0].get("function").?.strField("name").?;
    for (v.get("content").?.array) |block| if (std.mem.eql(u8, block.strField("type") orelse "", "tool_use")) return block.strField("name").?;
    return error.TestUnexpectedResult;
}

test "stream tool serving: with TF_PASS_UNOFFERED_TOOLS=1 a case variant of an offered tool streams as the offered name" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = "<tool_call>{\"name\":\"Lookup\",\"arguments\":{}}</tool_call>";
    for ([_]bool{ false, true }) |messages| {
        const body = if (messages) messages_request else request;
        const whole = try std.mem.replaceOwned(u8, a, body, "\"stream\":true", "\"stream\":false");
        const cap = try sendWith(a, messages, whole, raw, raw.len, std.math.maxInt(usize), true);
        try std.testing.expectEqualStrings("lookup", try wholeName(a, messages, cap.bytes.items));
        for ([_]usize{ 1, 7, raw.len }) |stride| {
            // inspect requires every streamed call to name the offered `lookup`, never the written `Lookup`
            const seen = try inspect(a, messages, (try sendWith(a, messages, body, raw, stride, std.math.maxInt(usize), true)).bytes.items);
            try std.testing.expectEqual(@as(usize, 1), seen.calls);
            try std.testing.expectEqualStrings(if (messages) "tool_use" else "tool_calls", seen.finish);
            try std.testing.expect(seen.done and !seen.failed);
        }
    }
}

test "stream tool serving: a false-suffix MCP name is no call to the offered hashed tool it ends like" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const raw = "<tool_call>{\"name\":\"mcp__shell_dry_run\",\"arguments\":{}}</tool_call>";
    const body = try std.mem.replaceOwned(u8, a, request, "\"name\":\"lookup\"", "\"name\":\"mcp__shell_abcdef12__run\"");
    for ([_]usize{ 1, raw.len }) |stride| {
        const cap = try send(a, false, body, raw, stride, std.math.maxInt(usize));
        try std.testing.expect(std.mem.indexOf(u8, cap.bytes.items, "mcp__shell_abcdef12__run") == null);
        const seen = try inspect(a, false, cap.bytes.items);
        try std.testing.expectEqual(@as(usize, 0), seen.calls);
        try std.testing.expect(seen.failed);
    }
}
