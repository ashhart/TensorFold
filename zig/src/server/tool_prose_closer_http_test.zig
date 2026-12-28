//! Chat JSON and SSE replies agree on calls after prose naming an opener, and on string arguments holding closers.
const std = @import("std");
const server = @import("root.zig");
const json = server.json;
const openai = @import("openai.zig");
const pre = @import("stream_preflight_test.zig");
const rr = @import("recipient_reply_test.zig");
const Conn = @import("http_conn.zig").Conn;
const Value = json.Value;
const Allocator = std.mem.Allocator;
const t = std.testing;

const D = "\u{ff5c}DSML\u{ff5c}";
const mm = "]<]minimax[>[";
pub const lookup = "[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\",\"properties\":{\"q\":{\"type\":\"string\"}}}}}]";

/// A reply's content and calls, from its chat JSON or the SSE deltas joined.
pub const Got = struct {
    a: Allocator,
    content: std.ArrayList(u8) = .empty,
    names: std.ArrayList([]const u8) = .empty,
    args: std.ArrayList(std.ArrayList(u8)) = .empty,

    fn keep(g: *Got, payload: Value, streaming: bool) !void {
        const choices = payload.get("choices") orelse return;
        if (choices != .array or choices.array.len == 0) return;
        const part = choices.array[0].get(if (streaming) "delta" else "message") orelse return;
        if (part.strField("content")) |x| try g.content.appendSlice(g.a, x);
        const calls = part.get("tool_calls") orelse return;
        if (calls != .array) return;
        for (calls.array, 0..) |call, i| {
            const at: usize = if (streaming) @intCast(call.get("index").?.int64().?) else i;
            while (g.names.items.len <= at) {
                try g.names.append(g.a, "");
                try g.args.append(g.a, .empty);
            }
            const f = call.get("function").?;
            if (f.strField("name")) |n| g.names.items[at] = n;
            if (f.strField("arguments")) |x| try g.args.items[at].appendSlice(g.a, x);
        }
    }

    fn out(g: *Got) openai.Out {
        return .{ .ctx = g, .vt = &.{ .open = open, .event = event, .reply = reply } };
    }

    fn open(_: *anyopaque, _: usize) error{Closed}!void {}

    fn event(ctx: *anyopaque, payload: ?Value) error{Closed}!void {
        const g: *Got = @ptrCast(@alignCast(ctx));
        if (payload) |p| g.keep(p, true) catch return error.Closed;
    }

    fn reply(ctx: *anyopaque, _: u16, payload: Value) void {
        const g: *Got = @ptrCast(@alignCast(ctx));
        g.keep(payload, false) catch @panic("fixture");
    }

    /// The calls as ``name{arguments};`` each.
    pub fn digest(g: *Got) ![]const u8 {
        var o: std.ArrayList(u8) = .empty;
        for (g.names.items, g.args.items) |n, x| try o.print(g.a, "{s}{s};", .{ n, x.items });
        return o.items;
    }
};

/// A reply, the calls it makes and how it is sent; `max_tokens` cuts it (null: room for all of it).
pub const Case = struct { text: []const u8, want: []const u8 = "lookup{\"q\":\"x\"};", ernie: bool = false, marker: []const u8 = "", content: bool = true, max_tokens: ?usize = null };

var marker_name: []const u8 = "";

fn markerId(_: *anyopaque, p: []const u8) ?u32 {
    return if (marker_name.len > 0 and std.mem.eql(u8, p, marker_name)) 300 else null;
}

/// How a reply is sent: whole, or streamed in one round, a char a round, or `bytes` bytes a round.
pub const Round = union(enum) { whole, batched, char, bytes: usize };

/// One reply through the chat route, sent as `round` says.
pub fn send(a: Allocator, c: Case, round: Round) !Got {
    var tokenizer: pre.TestText = .{};
    const tokens = try pre.TestText.encode(undefined, a, c.text, false);
    const stride: usize = if (round == .bytes) round.bytes else 0;
    var engine: pre.CallEngine = .{ .tokens = tokens, .stride = stride, .batched = round == .whole or round == .batched };
    var mt = tokenizer.text();
    mt.native_ernie = c.ernie;
    var vt = mt.vtable.*;
    vt.token_id = markerId;
    mt.vtable = &vt;
    marker_name = c.marker;
    defer marker_name = "";
    var srv = try server.Server.init(t.allocator, t.io, engine.engine(), mt, .{ .served_name = "test-model", .model_ids = &.{"test-model"}, .enable_thinking = false, .use_drafts = false }, null);
    defer srv.deinit();
    const body = try json.newObject(a);
    try body.put(a, "model", .{ .string = "test-model" });
    try body.put(a, "messages", (try json.parse(a, "[{\"role\":\"user\",\"content\":\"x\"}]")).ok);
    try body.put(a, "tools", (try json.parse(a, lookup)).ok);
    try body.put(a, "stream", .{ .bool = round != .whole });
    try body.put(a, "max_tokens", try json.intValue(a, c.max_tokens orelse c.text.len + 8));
    var got: Got = .{ .a = a };
    var conn: Conn = .{ .fd = -1, .peer = "", .buf = &.{}, .gpa = a };
    openai.run(srv, a, got.out(), .{ .conn = &conn }, true, .{ .object = body });
    return got;
}

/// The whole reply's calls are `c.want`, and every stride streams those calls and the same content.
fn expectAgrees(c: Case) !void {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var whole = try send(a, c, .whole);
    try t.expectEqualStrings(c.want, try whole.digest());
    const ascii = for (c.text) |ch| {
        if (ch >= 0x80) break false;
    } else true;
    for ([_]Round{ .batched, .char, .{ .bytes = 1 }, .{ .bytes = 7 } }) |round| {
        if (!ascii and round == .bytes) continue; // byte rounds would split the test tokenizer's characters
        var s = try send(a, c, round);
        try t.expectEqualStrings(c.want, try s.digest());
        if (c.content) try t.expectEqualStrings(whole.content.items, s.content.items);
    }
}

const dsml_spellings = [_][3][]const u8{ .{ "tool_calls", "invoke", "parameter" }, .{ " calls", " invoke", " parameter" }, .{ "function_calls", "invoke", " parameter" } };

fn dsmlBlock(comptime sp: [3][]const u8, comptime value: []const u8) []const u8 {
    const head = "<" ++ D ++ sp[0] ++ ">\n<" ++ D ++ sp[1] ++ " name=\"lookup\">\n<" ++ D ++ sp[2] ++ " name=\"q\" string=\"true\">";
    return head ++ value ++ "</" ++ D ++ sp[2] ++ ">\n</" ++ D ++ sp[1] ++ ">\n</" ++ D ++ sp[0] ++ ">";
}

test "tool visibility HTTP: prose naming a DSML opener keeps the block after it, whole and streamed" {
    inline for (dsml_spellings) |sp| {
        const opener = "<" ++ D ++ sp[0] ++ ">";
        try expectAgrees(.{ .text = "I will emit " ++ opener ++ " now:\n" ++ comptime dsmlBlock(sp, "x") });
        try expectAgrees(.{ .text = "Format: " ++ opener ++ "\n\n" ++ comptime dsmlBlock(sp, "x") });
        try expectAgrees(.{ .text = "Use " ++ opener ++ " or " ++ opener ++ " here.\n" ++ comptime dsmlBlock(sp, "x") });
        try expectAgrees(.{ .text = "I will emit <tool_call> now:\n" ++ comptime dsmlBlock(sp, "x") });
    }
}

test "tool visibility HTTP: prose naming a DSML opener keeps another family's call after it" {
    const named = "I will emit <" ++ D ++ "tool_calls> now:\n";
    try expectAgrees(.{ .text = named ++ "<tool_call>\n{\"name\": \"lookup\", \"arguments\": {\"q\": \"x\"}}\n</tool_call>" });
    try expectAgrees(.{ .text = named ++ "<tool_call>\n<function=lookup>\n<parameter=q>\nx\n</parameter>\n</function>\n</tool_call>" });
    try expectAgrees(.{ .text = named ++ "<tool_call>lookup<arg_key>q</arg_key><arg_value>x</arg_value></tool_call>" });
    try expectAgrees(.{ .text = named ++ "<|tool_call>call:lookup{q:<|\"|>x<|\"|>}<tool_call|>" });
    try expectAgrees(.{ .text = named ++ "<|tool_call_start|>[lookup(q=\"x\")]<|tool_call_end|>" });
    try expectAgrees(.{ .text = named ++ "[TOOL_CALLS]lookup[ARGS]{\"q\":\"x\"}", .marker = "[/THINK]" });
}

test "tool visibility HTTP: prose naming a call opener before a block hides the block in streamed content too" {
    const gemma = "<|tool_call>call:lookup{q:<|\"|>x<|\"|>}<tool_call|>";
    const lfm2 = "<|tool_call_start|>[lookup(q=\"x\")]<|tool_call_end|>";
    const minimax = mm ++ "<tool_call>" ++ mm ++ "<invoke name=\"lookup\">" ++ mm ++ "<q>x" ++ mm ++ "</q>" ++ mm ++ "</invoke>" ++ mm ++ "</tool_call>";
    inline for ([_][]const u8{ "<tool_call>", "<|tool_call>" }) |opener| {
        try expectAgrees(.{ .text = "I will emit " ++ opener ++ " now:\n" ++ gemma });
        try expectAgrees(.{ .text = "I will emit " ++ opener ++ " now:\n" ++ lfm2 });
        try expectAgrees(.{ .text = "I will emit " ++ opener ++ " now:\n" ++ minimax, .marker = "</mm:think>" });
    }
    try expectAgrees(.{ .text = "Use " ++ mm ++ "<tool_call> here.\n" ++ minimax, .marker = "</mm:think>" });
    try expectAgrees(.{ .text = "I will emit <|tool_call_start|> now:\n" ++ lfm2 });
}

test "tool visibility HTTP: prose naming ERNIE's opener keeps the block after it" {
    const block = "<tool_call>\n<invoke name=\"lookup\"><parameter name=\"q\">x</parameter></invoke>\n</tool_call>";
    try expectAgrees(.{ .ernie = true, .text = "I will emit <tool_call> now:\n" ++ block });
    try expectAgrees(.{ .ernie = true, .text = "Format: <tool_call>\n\n" ++ block });
    try expectAgrees(.{ .ernie = true, .text = "Use <tool_call> or <tool_call> here.\n" ++ block });
    try expectAgrees(.{ .ernie = true, .text = "I will emit <" ++ D ++ "tool_calls> now:\n" ++ block });
}

test "tool visibility HTTP: a string argument holding its envelope's closer streams the call the whole reply parses" {
    inline for (dsml_spellings) |sp| {
        inline for ([_][]const u8{ "</" ++ D ++ sp[1] ++ ">", "</" ++ D ++ sp[0] ++ ">" }) |closer| {
            try expectAgrees(.{ .text = "Sure.\n" ++ comptime dsmlBlock(sp, "a" ++ closer ++ "b"), .want = "lookup{\"q\":\"a" ++ closer ++ "b\"};" });
        }
    }
    const value = "<tool_call>\n<invoke name=\"lookup\"><parameter name=\"q\">a";
    const tail = "b</parameter></invoke>\n</tool_call>";
    try expectAgrees(.{ .ernie = true, .text = "Sure.\n" ++ value ++ "</tool_call>" ++ tail, .want = "lookup{\"q\":\"a</tool_call>b\"};" });
    try expectAgrees(.{ .ernie = true, .text = "Sure.\n" ++ value ++ mm ++ "</tool_call>" ++ tail, .want = "lookup{\"q\":\"a" ++ mm ++ "</tool_call>b\"};" });
    const gemma = "Sure.\n<|tool_call>call:lookup{q:<|\"|>a<tool_call|>b<|\"|>}<tool_call|>";
    try expectAgrees(.{ .text = gemma, .want = "lookup{\"q\":\"a<tool_call|>b\"};" });
    const lfm2 = "Sure.\n<|tool_call_start|>[lookup(q=\"a<|tool_call_end|>b\")]<|tool_call_end|>";
    try expectAgrees(.{ .text = lfm2, .want = "lookup{\"q\":\"a<|tool_call_end|>b\"};" });
    const ns = "Sure.\n<tools:tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"a</tools:tool_call>b\"}}</tools:tool_call>";
    try expectAgrees(.{ .text = ns, .want = "lookup{\"q\":\"a</tools:tool_call>b\"};", .content = false });
}

test "tool visibility HTTP: Gemma and namespaced closers in strings after a streamed call" {
    const first = "<tool_call>\n{\"name\": \"lookup\", \"arguments\": {\"q\": \"x\"}}\n</tool_call>\n";
    const gemma = first ++ "<|tool_call>call:lookup{q:<|\"|>a<tool_call|>b<|\"|>}<tool_call|>";
    try expectAgrees(.{ .text = gemma, .want = "lookup{\"q\":\"x\"};lookup{\"q\":\"a<tool_call|>b\"};" });
    const ns = first ++ "<tools:tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"a</tools:tool_call>b\"}}</tools:tool_call>";
    try expectAgrees(.{ .text = ns, .want = "lookup{\"q\":\"x\"};lookup{\"q\":\"a</tools:tool_call>b\"};" });
}

test "tool visibility HTTP: an opener prose names after a streamed call does not hold back a later call" {
    const first = "<tool_call>\n{\"name\": \"lookup\", \"arguments\": {\"q\": \"x\"}}\n</tool_call>\n";
    const json_call = "<tool_call>\n{\"name\": \"lookup\", \"arguments\": {\"q\": \"y\"}}\n</tool_call>";
    const gemma = "<|tool_call>call:lookup{q:<|\"|>y<|\"|>}<tool_call|>";
    const want = "lookup{\"q\":\"x\"};lookup{\"q\":\"y\"};";
    try expectAgrees(.{ .text = first ++ "Say <|tool_call> now.\n" ++ json_call, .want = want });
    try expectAgrees(.{ .text = first ++ "Say <tool_call> now.\n" ++ gemma, .want = want });
}

const ask = "{\"model\":\"test-model\",\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"max_tokens\":1024";
const weather = ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},\"days\":{\"type\":\"integer\"}}}}}]";

/// A recipient reply's call is `want` whole and in every stride, with the same content.
fn expectRecipient(reply: []const u8, want: []const u8) !void {
    var whole = try rr.send(.{}, reply, 4096, ask ++ weather ++ "}");
    defer whole.deinit();
    try t.expectEqual(@as(usize, 1), whole.calls);
    try t.expectEqualStrings(want, whole.arguments.items);
    for ([_]usize{ 4096, 1, 7 }) |stride| {
        var s = try rr.send(.{}, reply, stride, ask ++ weather ++ ",\"stream\":true}");
        defer s.deinit();
        try t.expectEqual(@as(usize, 1), s.calls);
        try t.expectEqualStrings(want, s.arguments.items);
        try t.expectEqualStrings(whole.content.items, s.content.items);
    }
}

test "tool visibility HTTP: a recipient call's string argument may hold the block, invoke or parameter closer" {
    const self = " to=self<|message|>Think.<|eom|><|start|>assistant";
    const head = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">a";
    const tail = "b</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    inline for ([_][]const u8{ "</atem:function_calls>", "</atem:invoke>", "</parameter>" }) |closer| {
        const want = "{\"city\":\"a" ++ closer ++ "b\",\"days\":3}";
        try expectRecipient(self ++ " to=get_weather<|message|>" ++ head ++ closer ++ tail ++ "<|eot|>", want);
        try expectRecipient(self ++ " to=user<|message|>Checking.\n\n" ++ head ++ closer ++ tail ++ "<|eot|>", want);
    }
}
