//! After a tool call the next turn's background prefill stops before that turn's role, as a tool result may open it.
const std = @import("std");
const server = @import("root.zig");
const json = server.json;
const late = @import("late_system_test.zig");

const call = "<tool_call>{\"name\":\"lookup\",\"arguments\":{\"q\":\"a\"}}</tool_call>";
const tools = ",\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"parameters\":{\"type\":\"object\"}}}]}";
const first_turn = "{\"model\":\"m\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":\"go\"}]" ++ tools;

fn asText(a: std.mem.Allocator, ids: []const u32) ![]u8 {
    const text = try a.alloc(u8, ids.len);
    for (ids, text) |id, *byte| byte.* = @intCast(id);
    return text;
}

/// One reply over late_system_test's `[role]content` template, and the background prompt the server warmed after it.
const Turn = struct {
    message: json.Value,
    warm: []const u32,

    fn run(srv: *server.Server, backend: *late.Capture, a: std.mem.Allocator) !Turn {
        const got = try late.exchange(srv, "/v1/chat/completions", first_turn);
        defer std.testing.allocator.free(got.body);
        try std.testing.expectEqual(@as(u16, 200), got.status);
        const body = try a.dupe(u8, got.body);
        const message = (try json.parse(a, body)).ok.get("choices").?.array[0].get("message").?;
        return .{ .message = message, .warm = try a.dupe(u32, backend.background_prompt) };
    }
};

test "warm turns: after a tool call the background prompt ends before the next role, so a tool or user turn extends it" {
    var text: late.DropLate = .{};
    var backend: late.Capture = .{ .reply = call, .warm_turns = true };
    defer std.testing.allocator.free(backend.prompt);
    defer std.testing.allocator.free(backend.background_prompt);
    const srv = try server.Server.init(std.testing.allocator, std.testing.io, backend.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    defer srv.deinit();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const turn = try Turn.run(srv, &backend, a);
    const id = turn.message.get("tool_calls").?.array[0].get("id").?.string;
    const echoed = try json.stringify(a, turn.message, .{ .compact = true });
    const tool_result = try std.fmt.allocPrint(a, "{{\"role\":\"tool\",\"tool_call_id\":\"{s}\",\"content\":\"42\"}}", .{id});
    for ([_][]const u8{ tool_result, "{\"role\":\"user\",\"content\":\"and?\"}" }) |next| {
        const body = try std.fmt.allocPrint(a, "{{\"model\":\"m\",\"max_tokens\":64,\"messages\":[{{\"role\":\"user\",\"content\":\"go\"}},{s},{s}]{s}", .{ echoed, next, tools });
        const got = try late.exchange(srv, "/v1/chat/completions", body);
        defer std.testing.allocator.free(got.body);
        try std.testing.expectEqual(@as(u16, 200), got.status);
        try std.testing.expect(std.mem.startsWith(u32, backend.prompt, turn.warm));
    }
    // `[user]` and `[tool]` part at the role: the warm prompt keeps the bracket that opens every next message
    try std.testing.expect(std.mem.endsWith(u8, try asText(a, turn.warm), "\n["));
}

test "warm turns: a reply without tool calls still warms through the next user turn's role" {
    var text: late.DropLate = .{};
    var backend: late.Capture = .{ .reply = "Done.", .warm_turns = true };
    defer std.testing.allocator.free(backend.prompt);
    defer std.testing.allocator.free(backend.background_prompt);
    const srv = try server.Server.init(std.testing.allocator, std.testing.io, backend.engine(), text.text(), .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    defer srv.deinit();
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const turn = try Turn.run(srv, &backend, a);
    try std.testing.expect(turn.message.field("tool_calls") == null);
    try std.testing.expect(std.mem.endsWith(u8, try asText(a, turn.warm), "[assistant]Done.\n[user]"));
}
