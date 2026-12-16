//! Text-only Qwen4 on the native Metal engine, bound to mlx_tf's completion and streaming responses.
const std = @import("std");
const SpecStats = @import("speculate.zig").SpecStats;

pub const model_id = "TensorFold/Qwen4-35B-A3B-TFQ-Ultra-4.50bpw";
pub const Prompt = union(enum) {
    completion: []const u8,
    chat: struct { messages: std.json.Value, thinking: bool },
};

/// The reply's token ids, also streamed through the request's callback when it streams.
pub const Sink = struct {
    a: std.mem.Allocator,
    out: *std.ArrayList(u32),
    emit: ?*const fn (?*anyopaque, u32) void,
    ctx: ?*anyopaque,
    /// Asked after each kept id; true ends the reply there, as a matched stop sequence does.
    stop: ?*const fn (?*anyopaque, u32) anyerror!bool = null,
    stop_ctx: ?*anyopaque = null,

    pub fn token(s: *Sink, id: u32) !bool {
        try s.out.append(s.a, id);
        if (s.emit) |f| f(s.ctx, id);
        const f = s.stop orelse return true;
        return !try f(s.stop_ctx, id);
    }
};

pub const Backend = struct {
    ctx: *anyopaque,
    device: []const u8,
    context: u32,
    available: *const fn (*anyopaque) bool,
    encode: *const fn (*anyopaque, std.mem.Allocator, Prompt) anyerror![]u32,
    generate: *const fn (*anyopaque, []const u32, usize, *Sink) anyerror!SpecStats,
};

pub const Refusal = struct { status: u16 = 400, message: []const u8 };

fn numeric(obj: std.json.ObjectMap, field: []const u8, want: f64) bool {
    const v = obj.get(field) orelse return true;
    return switch (v) {
        .integer => @as(f64, @floatFromInt(v.integer)) == want,
        .float => v.float == want,
        .null => true,
        else => false,
    };
}

fn plainContent(content: std.json.Value) bool {
    if (content == .string) return true;
    if (content != .array) return false;
    for (content.array.items) |part| {
        if (part != .object) return false;
        const value = part.object.get("text") orelse return false;
        const kind = part.object.get("type") orelse return false;
        if (kind != .string or !std.mem.eql(u8, kind.string, "text") or value != .string) return false;
    }
    return true;
}

/// One greedy text reply per request: anything the native greedy path would not reproduce is refused by name.
pub fn check(obj: std.json.ObjectMap, model_name: []const u8, is_chat: bool) ?Refusal {
    if (obj.get("model")) |requested| {
        if (requested != .string or !std.mem.eql(u8, requested.string, model_name))
            return .{ .status = 404, .message = "requested model is not loaded" };
    }
    if (!numeric(obj, "temperature", 0) or !numeric(obj, "n", 1) or !numeric(obj, "top_p", 1) or
        !numeric(obj, "top_k", 0) or !numeric(obj, "min_p", 0) or !numeric(obj, "repetition_penalty", 1) or
        !numeric(obj, "frequency_penalty", 0) or !numeric(obj, "presence_penalty", 0))
        return .{ .message = "Qwen4 on mlx_tf supports one greedy completion per request" };
    for ([_][]const u8{ "images", "tools", "functions", "logit_bias", "audio", "modalities", "logprobs", "response_format" }) |key| {
        const v = obj.get(key) orelse continue;
        if (v == .null or (v == .array and v.array.items.len == 0) or (std.mem.eql(u8, key, "logprobs") and v == .bool and !v.bool)) continue;
        return .{ .message = "Qwen4 on mlx_tf supports text requests with no tools or structured output" };
    }
    if (!is_chat) {
        const text = obj.get("prompt") orelse return .{ .message = "missing prompt" };
        return if (text == .string) null else .{ .message = "prompt must be a string" };
    }
    const messages = obj.get("messages") orelse return .{ .message = "missing messages" };
    if (messages != .array or messages.array.items.len == 0) return .{ .message = "messages must be a nonempty array" };
    for (messages.array.items) |message| {
        if (message != .object) return .{ .message = "each message must be an object" };
        const role = message.object.get("role") orelse return .{ .message = "message missing role" };
        if (role != .string) return .{ .message = "message role must be a string" };
        for ([_][]const u8{ "system", "developer", "user", "assistant" }) |allowed| {
            if (std.mem.eql(u8, role.string, allowed)) break;
        } else return .{ .message = "unsupported Qwen4 chat role" };
        const content = message.object.get("content") orelse return .{ .message = "message missing content" };
        const calls = message.object.get("tool_calls");
        if (!plainContent(content) or (calls != null and calls.? != .null))
            return .{ .message = "Qwen4 on mlx_tf accepts text-only messages" };
    }
    return null;
}

/// The prompt the request names, after `check` accepted it.
pub fn prompt(obj: std.json.ObjectMap, is_chat: bool, thinking: bool) Prompt {
    if (is_chat) return .{ .chat = .{ .messages = obj.get("messages").?, .thinking = thinking } };
    return .{ .completion = obj.get("prompt").?.string };
}

const t = std.testing;

fn checked(raw: []const u8, is_chat: bool) !?Refusal {
    const parsed = try std.json.parseFromSlice(std.json.Value, t.allocator, raw, .{});
    defer parsed.deinit();
    return check(parsed.value.object, model_id, is_chat);
}

test "mlx_tf Qwen4 HTTP: the served ID, greedy settings and text chat are accepted" {
    try t.expect(try checked(
        \\{"model":"TensorFold/Qwen4-35B-A3B-TFQ-Ultra-4.50bpw","temperature":0,"stream":true,"n":1,"logprobs":false,
        \\"messages":[{"role":"developer","content":"Be brief"},{"role":"user","content":[{"type":"text","text":"Name one primary color in English."}]}]}
    , true) == null);
    try t.expect(try checked("{\"prompt\":\"The capital of France is\",\"max_tokens\":8,\"stop\":[\".\"]}", false) == null);
    try t.expectEqual(@as(u16, 404), (try checked("{\"model\":\"another\",\"prompt\":\"x\"}", false)).?.status);
}

test "mlx_tf Qwen4 HTTP: sampling, media, tools, other roles and malformed prompts are refused" {
    for ([_][]const u8{
        "{\"temperature\":0.7,\"prompt\":\"x\"}",
        "{\"top_k\":40,\"prompt\":\"x\"}",
        "{\"repetition_penalty\":1.1,\"prompt\":\"x\"}",
        "{\"n\":2,\"prompt\":\"x\"}",
        "{\"tools\":[{}],\"prompt\":\"x\"}",
        "{\"prompt\":[1,2]}",
        "{}",
    }) |raw| try t.expectEqual(@as(u16, 400), (try checked(raw, false)).?.status);
    for ([_][]const u8{
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":\"x\"}]}]}",
        "{\"messages\":[{\"role\":\"tool\",\"content\":\"x\"}]}",
        "{\"messages\":[{\"role\":\"assistant\",\"content\":\"x\",\"tool_calls\":[]}]}",
        "{\"messages\":[]}",
    }) |raw| try t.expectEqual(@as(u16, 400), (try checked(raw, true)).?.status);
}

test "mlx_tf Qwen4 HTTP: the sink keeps every id and streams each one" {
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(t.allocator);
    var seen: std.ArrayList(u32) = .empty;
    defer seen.deinit(t.allocator);
    const Seen = struct {
        fn emit(raw: ?*anyopaque, id: u32) void {
            const list: *std.ArrayList(u32) = @ptrCast(@alignCast(raw.?));
            list.append(t.allocator, id) catch unreachable;
        }
    };
    var sink: Sink = .{ .a = t.allocator, .out = &out, .emit = Seen.emit, .ctx = &seen };
    for ([_]u32{ 7, 0, 248044 }) |id| try t.expect(try sink.token(id));
    try t.expectEqualSlices(u32, &.{ 7, 0, 248044 }, out.items);
    try t.expectEqualSlices(u32, out.items, seen.items);
}

test "mlx_tf Qwen4 HTTP: a null sampling field means its default, as an absent one does" {
    try t.expect(try checked(
        \\{"temperature":null,"n":null,"top_p":null,"top_k":null,"min_p":null,"repetition_penalty":null,"frequency_penalty":null,"presence_penalty":null,"prompt":"x"}
    , false) == null);
    try t.expectEqual(@as(u16, 400), (try checked("{\"temperature\":null,\"top_p\":0.9,\"prompt\":\"x\"}", false)).?.status);
}
