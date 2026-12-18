//! Text-only Qwen4 binding to the existing Vulkan completion and streaming response path.
const std = @import("std");
const model = @import("model.zig");

pub const model_id = "TensorFold/Qwen4-35B-A3B-TFQ-Ultra-4.50bpw";
pub const max_request_bytes = 1 << 20;
pub const Prompt = union(enum) {
    completion: []const u8,
    chat: struct { messages: std.json.Value, thinking: bool },
};

pub const Backend = struct {
    ctx: *anyopaque,
    device: []const u8,
    context: u32,
    uma: bool,
    available: *const fn (*anyopaque) bool,
    encode: *const fn (*anyopaque, std.mem.Allocator, Prompt) anyerror![]u32,
    generate: *const fn (*anyopaque, []const u32, u32, model.TokenCallback, ?*anyopaque) anyerror!model.GenStats,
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

fn supplied(obj: std.json.ObjectMap, field: []const u8) bool {
    const v = obj.get(field) orelse return false;
    return v != .null and (v != .array or v.array.items.len != 0);
}

pub fn check(obj: std.json.ObjectMap, model_name: []const u8, is_chat: bool) ?Refusal {
    if (obj.get("model")) |requested| {
        if (requested != .string or !std.mem.eql(u8, requested.string, model_name))
            return .{ .status = 404, .message = "requested model is not loaded" };
    }
    if (!numeric(obj, "temperature", 0) or !numeric(obj, "n", 1) or !numeric(obj, "top_p", 1) or
        !numeric(obj, "top_k", 0) or !numeric(obj, "min_p", 0) or !numeric(obj, "repetition_penalty", 1) or
        !numeric(obj, "frequency_penalty", 0) or !numeric(obj, "presence_penalty", 0))
        return .{ .message = "Qwen4 Ultra Vulkan supports one greedy completion per request" };
    for ([_][]const u8{ "images", "tools", "functions", "logit_bias", "audio", "modalities", "logprobs", "response_format" }) |key| {
        const v = obj.get(key) orelse continue;
        if (v == .null or (v == .array and v.array.items.len == 0) or
            (std.mem.eql(u8, key, "logprobs") and v == .bool and !v.bool)) continue;
        return .{ .message = "Qwen4 Ultra Vulkan supports text requests with no tools or structured output" };
    }
    if (!is_chat) return null;
    const messages = obj.get("messages") orelse return .{ .message = "missing messages" };
    if (messages != .array or messages.array.items.len == 0) return .{ .message = "messages must be a nonempty array" };
    for (messages.array.items) |message| {
        if (message != .object) return .{ .message = "each message must be an object" };
        const role = message.object.get("role") orelse return .{ .message = "message missing role" };
        if (role != .string) return .{ .message = "message role must be a string" };
        const allowed = [_][]const u8{ "system", "developer", "user", "assistant" };
        for (allowed) |name| {
            if (std.mem.eql(u8, role.string, name)) break;
        } else return .{ .message = "unsupported Qwen4 Ultra chat role" };
        const value = message.object.get("content") orelse return .{ .message = "message missing content" };
        if (!plainContent(value) or supplied(message.object, "tool_calls"))
            return .{ .message = "Qwen4 Ultra Vulkan chat accepts text-only messages" };
    }
    return null;
}

test "Qwen4 HTTP accepts the served ID and text-only chat with greedy streaming" {
    const a = std.testing.allocator;
    const parsed = try std.json.parseFromSlice(std.json.Value, a,
        \\{"model":"TensorFold/Qwen4-35B-A3B-TFQ-Ultra-4.50bpw","temperature":0,"stream":true,"n":1,"messages":[{"role":"developer","content":"Be concise"},{"role":"user","content":[{"type":"text","text":"Hello"}]}]}
    , .{});
    defer parsed.deinit();
    try std.testing.expect(check(parsed.value.object, model_id, true) == null);
    try std.testing.expectEqual(@as(u16, 404), check(parsed.value.object, "another-model", true).?.status);
}

test "Qwen4 HTTP rejects non-greedy, media, tool and invalid chat requests" {
    const a = std.testing.allocator;
    for ([_][]const u8{
        "{\"temperature\":0.1,\"prompt\":\"x\"}",
        "{\"n\":2,\"prompt\":\"x\"}",
        "{\"tools\":[{}],\"prompt\":\"x\"}",
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":\"bad\"}]}]}",
        "{\"messages\":[{\"role\":\"tool\",\"content\":\"forbidden\"}]}",
        "{\"messages\":[]}",
    }, 0..) |raw, i| {
        const p = try std.json.parseFromSlice(std.json.Value, a, raw, .{});
        defer p.deinit();
        try std.testing.expectEqual(@as(u16, 400), check(p.value.object, model_id, i >= 3).?.status);
    }
}

test "Qwen4 HTTP takes a null sampling field as its default, as it does an absent one" {
    const a = std.testing.allocator;
    const ok = try std.json.parseFromSlice(std.json.Value, a,
        \\{"temperature":null,"n":null,"top_p":null,"top_k":null,"min_p":null,"repetition_penalty":null,"frequency_penalty":null,"presence_penalty":null,"prompt":"x"}
    , .{});
    defer ok.deinit();
    try std.testing.expect(check(ok.value.object, model_id, false) == null);
    const bad = try std.json.parseFromSlice(std.json.Value, a, "{\"temperature\":null,\"top_p\":0.9,\"prompt\":\"x\"}", .{});
    defer bad.deinit();
    try std.testing.expectEqual(@as(u16, 400), check(bad.value.object, model_id, false).?.status);
}
