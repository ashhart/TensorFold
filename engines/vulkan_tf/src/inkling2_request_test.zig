//! Request rendering checks exercise the production formatter without a model or socket.
const std = @import("std");
const server = @import("server.zig");
fn check(body: []const u8, effort: []const u8) !void {
    const a = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    const rendered = try server.formatInkling2ChatRequest(a, obj, obj.get("messages").?.array.items);
    defer a.free(rendered);
    const expected = try std.fmt.allocPrint(a, "<|message_system|><|content_text|>Thinking effort level: {s}<|end_message|><|message_user|><|content_text|>Hi<|end_message|>", .{effort});
    defer a.free(expected);
    try std.testing.expectEqualStrings(expected, rendered);
}
test "Inkling memory: production formatter uses numeric effort text without padding" {
    try check("{\"reasoning_effort\":0.5,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}", "0.5");
}
test "Inkling memory: production formatter reads effort from template kwargs" {
    try check("{\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"},\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}", "0.2");
}
test "Inkling memory: unchanged default and named effort render identical complete prompts" {
    try check("{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}", "0.9");
    try check("{\"reasoning_effort\":\"medium\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}", "0.7");
}

test "Inkling memory: request reset retains the host server without a Vulkan Context" {
    var engine: server.ServerEngine = .{ .a = std.testing.allocator, .backend = .{ .standard = undefined }, .tok = undefined, .model_name = "host", .stream_started = true };
    engine.beginRequest();
    try std.testing.expect(engine.ctx == null);
    try std.testing.expect(!engine.stream_started);
    var ctx: @import("gpu.zig").Context = undefined;
    ctx.last_memory_failure = .{ .operation = .buffer, .context = 8192, .needed = 4096, .free = null };
    ctx.requested_context = 8192;
    engine.ctx = &ctx;
    engine.stream_started = true;
    engine.beginRequest();
    try std.testing.expect(ctx.last_memory_failure == null);
    try std.testing.expectEqual(@as(u32, 0), ctx.requested_context);
    try std.testing.expect(!engine.stream_started);
}
