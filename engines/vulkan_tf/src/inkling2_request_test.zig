//! The production Inkling 2 request formatter's effort line, without a model or a socket (from #5836).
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

test "Inkling effort: the production formatter writes a numeric effort without padding" {
    try check("{\"reasoning_effort\":0.5,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}", "0.5");
}

test "Inkling effort: the production formatter reads the effort from template kwargs" {
    try check("{\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"},\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}", "0.2");
}

test "Inkling effort: the default and named efforts render the prompts they did" {
    try check("{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}", "0.9");
    try check("{\"reasoning_effort\":\"medium\",\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}", "0.7");
}
