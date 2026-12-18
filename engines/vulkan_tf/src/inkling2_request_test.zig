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
test "Inkling memory: unset production formatter keeps legacy numeric padding and ignores kwargs effort" {
    try check("{\"reasoning_effort\":0.5,\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}", "0.50");
    try check("{\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"},\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"}]}", "0.9");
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

test "Inkling memory: tool arguments with floats too long for a fixed buffer render whole" {
    const a = std.testing.allocator;
    var call = try server.parseInkling2ToolPayload(a, 0, "probe", "{\"name\":\"probe\",\"arguments\":{\"big\":1e300,\"small\":-1e-300,\"x\":0.5,\"n\":-9223372036854775808}}");
    defer call.deinit(a);
    const args = call.args_json;
    try std.testing.expect(std.mem.startsWith(u8, args, "{\"big\":1000000000"));
    try std.testing.expect(std.mem.indexOf(u8, args, "\"small\":-0.000000000") != null);
    try std.testing.expect(std.mem.endsWith(u8, args, ",\"x\":0.5,\"n\":-9223372036854775808}"));
    try std.testing.expect(args.len > 600);
    var reparsed = try std.json.parseFromSlice(std.json.Value, a, args, .{});
    defer reparsed.deinit();
    const big = reparsed.value.object.get("big").?;
    try std.testing.expect(big == .number_string);
    try std.testing.expectEqual(@as(f64, 1e300), try std.fmt.parseFloat(f64, big.number_string));
    try std.testing.expectEqual(@as(f64, -1e-300), reparsed.value.object.get("small").?.float);
}

test "Inkling memory: client tool call arguments with a float too long for a fixed buffer render whole" {
    const a = std.testing.allocator;
    var parsed = try std.json.parseFromSlice(std.json.Value, a, "{\"messages\":[{\"role\":\"user\",\"content\":\"Hi\"},{\"role\":\"assistant\",\"content\":\"\",\"tool_calls\":[{\"function\":{\"name\":\"probe\",\"arguments\":\"{\\\"big\\\":1e300}\"}}]}]}", .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    const rendered = try server.formatInkling2ChatRequest(a, obj, obj.get("messages").?.array.items);
    defer a.free(rendered);
    const zeros: [300]u8 = @splat('0');
    const expected = try std.fmt.allocPrint(a, "\"args\":{{\"big\":1{s}}}", .{&zeros});
    defer a.free(expected);
    try std.testing.expect(std.mem.indexOf(u8, rendered, expected) != null);
}

test "Inkling memory: a tool result without a name takes the tool of the nearest earlier call with its id" {
    const a = std.testing.allocator;
    const body =
        \\{"messages":[{"role":"user","content":"Read a"},
        \\{"role":"assistant","content":"","tool_calls":[{"id":"call_0","type":"function","function":{"name":"read","arguments":"{}"}}]},
        \\{"role":"tool","tool_call_id":"call_0","content":"A"},{"role":"user","content":"Write b"},
        \\{"role":"assistant","content":"","tool_calls":[{"id":"call_0","type":"function","function":{"name":"write","arguments":"{}"}}]},
        \\{"role":"tool","tool_call_id":"call_0","content":"ok"},
        \\{"role":"tool","tool_call_id":"call_9","content":"none"},
        \\{"role":"assistant","content":"","tool_calls":[{"id":"call_9","type":"function","function":{"name":"late","arguments":"{}"}}]}]}
    ;
    var parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    const rendered = try server.formatInkling2ChatRequest(a, obj, obj.get("messages").?.array.items);
    defer a.free(rendered);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|message_tool|>read<|content_text|>A<|end_message|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|message_tool|>write<|content_text|>ok<|end_message|>") != null);
    try std.testing.expect(std.mem.indexOf(u8, rendered, "<|message_tool|><|content_text|>none<|end_message|>") != null);
}
