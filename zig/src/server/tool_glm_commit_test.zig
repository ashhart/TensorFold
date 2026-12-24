//! Complete GLM envelopes use the same calls, content and kept diagnostics over JSON and SSE.
const std = @import("std");
const server = @import("root.zig");
const json = server.json;
const openai = @import("openai.zig");
const pre = @import("stream_preflight_test.zig");
const Streamer = @import("tool_stream.zig").Streamer;
const parse = @import("tool_parse.zig").parse;
const Conn = @import("http_conn.zig").Conn;
const Value = json.Value;
const Allocator = std.mem.Allocator;
const t = std.testing;

const Call = struct { name: []const u8 = "", args: std.ArrayList(u8) = .empty, header: bool = false };
const Got = struct {
    a: Allocator,
    content: std.ArrayList(u8) = .empty,
    calls: std.ArrayList(Call) = .empty,
    kept: ?Value = null,
    malformed: u64 = 0,
    unoffered: u64 = 0,
    finish: []const u8 = "",
    status: ?u16 = null,
    opened: bool = false,
    interrupt_args: bool = false,
    closed: bool = false,

    fn keep(g: *Got, payload: Value, streaming: bool) !void {
        if (payload.get("tensorfold")) |tf| if (tf.get("kept_tool_calls")) |kept| {
            g.kept = kept;
        };
        const choices = payload.get("choices") orelse return;
        if (choices != .array or choices.array.len == 0) return;
        const choice = choices.array[0];
        if (choice.strField("finish_reason")) |reason| g.finish = reason;
        const part = choice.get(if (streaming) "delta" else "message") orelse return;
        if (part.strField("content")) |text| try g.content.appendSlice(g.a, text);
        const calls = part.get("tool_calls") orelse return;
        for (calls.array, 0..) |call, i| {
            const at: usize = if (streaming) @intCast(call.get("index").?.int64().?) else i;
            while (g.calls.items.len <= at) try g.calls.append(g.a, .{});
            const f = call.get("function").?;
            const fragment: []const u8 = f.strField("arguments") orelse "";
            if (g.interrupt_args and call.get("id") == null and fragment.len > 0) {
                g.closed = true;
                return error.Closed;
            }
            if (call.get("id") != null) g.calls.items[at].header = true;
            if (f.strField("name")) |name| g.calls.items[at].name = name;
            if (f.strField("arguments")) |args| try g.calls.items[at].args.appendSlice(g.a, args);
        }
    }

    fn out(g: *Got) openai.Out {
        return .{ .ctx = g, .vt = &.{ .open = open, .event = event, .reply = reply } };
    }
    fn open(ctx: *anyopaque, _: usize) error{Closed}!void {
        const g: *Got = @ptrCast(@alignCast(ctx));
        g.opened = true;
    }
    fn event(ctx: *anyopaque, payload: ?Value) error{Closed}!void {
        const g: *Got = @ptrCast(@alignCast(ctx));
        if (g.closed) return error.Closed;
        if (payload) |p| g.keep(p, true) catch return error.Closed;
    }
    fn reply(ctx: *anyopaque, status: u16, payload: Value) void {
        const g: *Got = @ptrCast(@alignCast(ctx));
        g.status = status;
        g.keep(payload, false) catch @panic("fixture allocation");
    }
};

fn tools(a: Allocator, name: []const u8) ![]const Value {
    const quoted = try json.quote(a, name, .{});
    return (try json.parse(a, try std.fmt.allocPrint(a, "[{{\"type\":\"function\",\"function\":{{\"name\":{s},\"parameters\":{{\"properties\":{{\"q\":{{\"type\":\"string\"}}}}}}}}}}]", .{quoted}))).ok.array;
}

fn envelope(a: Allocator, name: []const u8) ![]const u8 {
    return std.mem.concat(a, u8, &.{ "<tool_call>", name, "<arg_key>q</arg_key><arg_value>x</arg_value></tool_call>" });
}

fn send(a: Allocator, text: []const u8, name: []const u8, streaming: bool, stride: usize, interrupt: bool) !Got {
    return sendAt(a, text, name, streaming, stride, interrupt, null);
}

fn sendAt(a: Allocator, text: []const u8, name: []const u8, streaming: bool, stride: usize, interrupt: bool, cap: ?usize) !Got {
    var tokenizer: pre.TestText = .{};
    var engine: pre.CallEngine = .{ .tokens = try pre.TestText.encode(undefined, a, text, false), .stride = stride, .batched = stride == 0 };
    var srv = try server.Server.init(t.allocator, t.io, engine.engine(), tokenizer.text(), .{
        .served_name = "test-model",
        .model_ids = &.{"test-model"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    defer srv.deinit();
    const body = try json.newObject(a);
    try body.put(a, "model", .{ .string = "test-model" });
    try body.put(a, "messages", (try json.parse(a, "[{\"role\":\"user\",\"content\":\"x\"}]")).ok);
    try body.put(a, "tools", .{ .array = @constCast(try tools(a, name)) });
    try body.put(a, "stream", .{ .bool = streaming });
    try body.put(a, "max_tokens", try json.intValue(a, cap orelse (text.len + 8)));
    var got: Got = .{ .a = a, .interrupt_args = interrupt };
    var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
    openai.run(srv, a, got.out(), .{ .conn = &conn }, true, .{ .object = body });
    got.malformed = srv.metrics.kept_malformed;
    got.unoffered = srv.metrics.kept_unoffered;
    try t.expectEqual(@as(i64, 0), srv.preparing.load(.acquire));
    return got;
}

fn same(a: Allocator, text: []const u8, name: []const u8, stride: usize) !void {
    return sameAt(a, text, name, stride, null);
}

fn sameAt(a: Allocator, text: []const u8, name: []const u8, stride: usize, cap: ?usize) !void {
    const whole = try sendAt(a, text, name, false, stride, false, cap);
    const streamed = try sendAt(a, text, name, true, stride, false, cap);
    try t.expectEqual(@as(?u16, 200), whole.status);
    try t.expect(streamed.opened and !streamed.closed);
    try t.expectEqualStrings(whole.content.items, streamed.content.items);
    try t.expectEqualStrings(whole.finish, streamed.finish);
    // a whole chat reply withholds the cut (last) call whose arguments do not parse; the stream sent it
    const n = whole.calls.items.len;
    const withheld = std.mem.eql(u8, whole.finish, "length") and streamed.calls.items.len == n + 1 and
        !try std.json.validate(a, streamed.calls.items[n].args.items);
    if (n + @intFromBool(withheld) != streamed.calls.items.len)
        std.debug.print("GLM call-count mismatch: stride={d} cap={?d} chars={d}\n", .{ stride, cap, text.len });
    try t.expectEqual(n + @intFromBool(withheld), streamed.calls.items.len);
    for (whole.calls.items, streamed.calls.items[0..n]) |expected, actual| {
        try t.expect(actual.header);
        try t.expectEqualStrings(expected.name, actual.name);
        try t.expectEqualStrings(expected.args.items, actual.args.items);
    }
    try t.expectEqual(whole.malformed, streamed.malformed);
    try t.expectEqual(whole.unoffered, streamed.unoffered);
    try t.expectEqual(whole.kept == null, streamed.kept == null);
    if (whole.kept) |kept| try t.expectEqualStrings(try json.stringify(a, kept, .{}), try json.stringify(a, streamed.kept.?, .{}));
}

test "GLM commit: an overrun after eleven calls is kept without a twelfth header" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const good = try envelope(a, "lookup");
    var prefix: std.ArrayList(u8) = .empty;
    for (0..11) |_| try prefix.appendSlice(a, good);
    const bad = "<tool_call>lookup<arg_key>q</arg_key><arg_value>x<arg_key>n</arg_key><arg_value>3</arg_value></tool_call>";
    const text = try std.mem.concat(a, u8, &.{ prefix.items, bad });
    const parsed = try parse(a, text, try tools(a, "lookup"), null);
    try t.expectEqual(@as(usize, 11), parsed.calls.?.len);
    try t.expectEqual(@as(usize, 1), parsed.kept_malformed);
    for ([_]usize{ 0, 1, 7 }) |stride| try same(a, text, "lookup", stride);
}

test "GLM commit: no header leaves a prefix that a later overrun rejects" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const prefix = "<tool_call>lookup<arg_key>q</arg_key><arg_value>prefix";
    var s = try Streamer.init(a, try tools(a, "lookup"));
    var deltas: std.ArrayList(Value) = .empty;
    try s.feed(prefix, &deltas);
    try t.expectEqual(@as(usize, 0), deltas.items.len);
    const bad = try std.mem.concat(a, u8, &.{ prefix, "<arg_key>n</arg_key><arg_value>3</arg_value></tool_call>" });
    try s.feed(bad, &deltas);
    try t.expectEqual(@as(usize, 0), deltas.items.len);
    try same(a, bad, "lookup", 1);
}

test "GLM commit: a long offered header never splits or becomes kept text" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const name = try a.alloc(u8, 300);
    @memset(name, 'x');
    const text = try envelope(a, name);
    try t.expectEqual(@as(usize, 1), (try parse(a, text, try tools(a, name), null)).calls.?.len);
    for ([_]usize{ 0, 1, 257 }) |stride| try same(a, text, name, stride);
}

test "GLM commit: interrupted arguments are transport loss, not a malformed complete envelope" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const text = try envelope(a, "lookup");
    try same(a, text, "lookup", 1);
    const got = try send(a, text, "lookup", true, 1, true);
    try t.expect(got.closed);
    try t.expectEqual(@as(usize, 1), got.calls.items.len);
    try t.expectEqual(@as(usize, 0), got.content.items.len);
    try t.expectEqual(@as(u64, 0), got.malformed);
    try t.expectEqual(@as(u64, 0), got.unoffered);
    try t.expect(got.kept == null);
}

test "GLM commit: twelve complete offered calls agree and keep no envelope" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const one = try envelope(a, "lookup");
    var text: std.ArrayList(u8) = .empty;
    for (0..12) |_| try text.appendSlice(a, one);
    for ([_]usize{ 0, 1, 17 }) |stride| try same(a, text.items, "lookup", stride);
}

test "GLM commit: mixed kept calls retain counters and contiguous accepted indices" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const good = try envelope(a, "lookup");
    const unknown = try envelope(a, "other");
    const bad = "<tool_call>lookup<arg_key>q</arg_key><arg_value>x<arg_key>n</arg_key><arg_value>3</arg_value></tool_call>";
    const text = try std.mem.concat(a, u8, &.{ good, unknown, bad, good });
    for ([_]bool{ false, true }) |streaming| {
        const got = try send(a, text, "lookup", streaming, 1, false);
        try t.expectEqual(@as(u64, 1), got.unoffered);
        try t.expectEqual(@as(u64, 1), got.malformed);
        try t.expectEqual(@as(i64, 1), got.kept.?.get("unoffered").?.int64().?);
        try t.expectEqual(@as(i64, 1), got.kept.?.get("malformed").?.int64().?);
    }
    for ([_]usize{ 0, 1, 13 }) |stride| try same(a, text, "lookup", stride);
}

test "GLM commit: a padded header after a good call is accepted across the old scan bound" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const padding = try a.alloc(u8, 300);
    @memset(padding, ' ');
    const text = try std.mem.concat(a, u8, &.{ try envelope(a, "lookup"), "<tool_call>lookup", padding, "<arg_key>q</arg_key><arg_value>x</arg_value></tool_call>" });
    try t.expectEqual(@as(usize, 2), (try parse(a, text, try tools(a, "lookup"), null)).calls.?.len);
    for ([_]usize{ 0, 1, 257 }) |stride| try same(a, text, "lookup", stride);
}

test "GLM commit: an ordinary stop inside a value keeps its text without a header" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const text = "<tool_call>lookup<arg_key>q</arg_key><arg_value>unfinished";
    const whole = try send(a, text, "lookup", false, 1, false);
    try t.expectEqual(@as(usize, 0), whole.calls.items.len);
    try t.expectEqual(@as(u64, 0), whole.malformed);
    try same(a, text, "lookup", 1);
}

const repeated = "<tool_call>lookup<arg_key>q</arg_key><arg_value>a</arg_value><arg_key>q</arg_key><arg_value>b</arg_value></tool_call>";

test "GLM commit: repeated keys use exactly the final argument bytes, including after another call" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const good = try envelope(a, "lookup");
    for ([_][]const u8{ repeated, try std.mem.concat(a, u8, &.{ good, repeated, good }) }) |text| {
        for ([_]usize{ 0, 1, 7 }) |stride| try same(a, text, "lookup", stride);
    }
}

test "GLM commit: a deferred repeated key preserves the unchanged GLM and JSON token-cap replies" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ repeated, try envelope(a, "lookup") }) |prefix| for ([_][]const u8{
        "<tool_call>lookup<arg_key>q</arg_key><arg_value>partial",
        "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"partial",
    }) |tail| {
        const text = try std.mem.concat(a, u8, &.{ prefix, tail, " more tokens" });
        for ([_]usize{ 0, 1, 13 }) |stride| try sameAt(a, text, "lookup", stride, prefix.len + tail.len);
    };
}

test "GLM commit: a closer or opener inside a GLM or XML value is its text over JSON and SSE (#11480)" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const code = "def check_loss(text, start=\"<tool_call>\", end=\"</tool_call>\"):\n    return start in text and end in text\n";
    const args = "{\"content\":" ++ "\"def check_loss(text, start=\\\"<tool_call>\\\", end=\\\"</tool_call>\\\"):\\n    return start in text and end in text\\n\"" ++
        ",\"path\":\"src/loss.py\"}";
    const glm = "<tool_call>write<arg_key>content</arg_key><arg_value>" ++ code ++ "</arg_value><arg_key>path</arg_key><arg_value>src/loss.py</arg_value></tool_call>";
    const xml = "<tool_call>\n<function=write>\n<parameter=content>\n" ++ code ++ "\n</parameter>\n<parameter=path>\nsrc/loss.py\n</parameter>\n</function>\n</tool_call>";
    const open = "<tool_call>write<arg_key>path</arg_key><arg_value>a</tool_call>\n";
    for ([_][3][]const u8{ .{ glm, args, "" }, .{ xml, args, "" }, .{ open ++ glm, args, open[0 .. open.len - 1] } }) |c| {
        for ([_]bool{ false, true }) |streaming| {
            const got = try send(a, c[0], "write", streaming, 1, false);
            try t.expectEqualStrings("tool_calls", got.finish);
            try t.expectEqualStrings(c[2], got.content.items);
            try t.expectEqual(@as(usize, 1), got.calls.items.len);
            try t.expectEqualStrings("write", got.calls.items[0].name);
            try t.expectEqualStrings(c[1], got.calls.items[0].args.items);
        }
        for ([_]usize{ 0, 1, 7 }) |stride| try same(a, c[0], "write", stride);
    }
}

test "GLM commit: a value that never closes ends at its stray closer, and the next call streams whole (#11480)" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const xml_open = "<tool_call>\n<function=lookup>\n<parameter=q>\na</tool_call>\n";
    const glm_open = "<tool_call>lookup<arg_key>q</arg_key><arg_value>a</tool_call>\n";
    const next = [_][]const u8{
        "<tool_call>\n<function=lookup>\n<parameter=q>\nb\n</parameter>\n</function>\n</tool_call>",
        "<tool_call>lookup<arg_key>q</arg_key><arg_value>b</arg_value></tool_call>",
        "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"b\"}}</tool_call>",
    };
    for (next) |call| for ([_]usize{ 0, 1, 3, 7 }) |stride| {
        try same(a, try std.mem.concat(a, u8, &.{ glm_open, call }), "lookup", stride);
        const text = try std.mem.concat(a, u8, &.{ xml_open, call });
        const whole = try send(a, text, "lookup", false, stride, false);
        const sse = try send(a, text, "lookup", true, stride, false);
        try t.expectEqualStrings("tool_calls", whole.finish);
        try t.expectEqualStrings(whole.finish, sse.finish);
        try t.expectEqualStrings(xml_open[0 .. xml_open.len - 1], whole.content.items);
        try t.expectEqualStrings(whole.content.items, sse.content.items);
        try t.expectEqual(whole.malformed, sse.malformed);
        try t.expectEqual(whole.unoffered, sse.unoffered);
        try t.expectEqual(whole.kept == null, sse.kept == null);
        try t.expectEqual(@as(usize, 1), whole.calls.items.len);
        try t.expectEqualStrings("{\"q\":\"b\"}", whole.calls.items[0].args.items);
        // an XML header goes out as written: the call its stray closer ended comes first, closed there
        try t.expectEqual(@as(usize, 2), sse.calls.items.len);
        for (sse.calls.items) |c| try t.expect(c.header and std.mem.eql(u8, c.name, "lookup"));
        try t.expectEqualStrings("{\"q\":\"a\"}", sse.calls.items[0].args.items);
        try t.expectEqualStrings(whole.calls.items[0].args.items, sse.calls.items[1].args.items);
    };
}
