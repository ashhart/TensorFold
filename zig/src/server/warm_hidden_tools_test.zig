//! The next turn's background prefill renders the same tool block as the request, hidden_tools included.
const std = @import("std");
const api = @import("engine_api");
const server = @import("root.zig");
const json = server.json;
const model_text = @import("model_text.zig");
const late = @import("late_system_test.zig");

/// Renders `[tools:a,b]` (the offered tools not in hidden_tools), then each message's role and content.
const Listed = struct {
    fn text(t: *@This()) model_text.Text {
        var base: late.DropLate = .{};
        var vt = base.text().vtable.*;
        vt.render = render;
        const held = std.testing.allocator.create(model_text.Text.VTable) catch unreachable;
        held.* = vt;
        return .{ .ctx = t, .vtable = held };
    }

    fn render(_: *anyopaque, a: std.mem.Allocator, messages: json.Value, options: model_text.RenderOptions, _: *[]const u8) model_text.Error!model_text.Rendered {
        var out: std.ArrayList(u8) = .empty;
        try out.appendSlice(a, "[tools:");
        if (options.tools) |tools| for (tools.array) |tool| {
            const name = late.textOf(tool.get("function") orelse .null, "name");
            if (options.hidden_tools) |hidden| {
                var skip = false;
                for (hidden.array) |h| skip = skip or std.mem.eql(u8, h.string, name);
                if (skip) continue;
            }
            try out.print(a, "{s},", .{name});
        };
        try out.appendSlice(a, "]\n");
        if (messages == .array) for (messages.array) |m| try out.print(a, "[{s}]{s}\n", .{ late.textOf(m, "role"), late.textOf(m, "content") });
        return .{ .text = out.items };
    }
};

fn asText(ids: []const u32) ![]u8 {
    const text = try std.testing.allocator.alloc(u8, ids.len);
    for (ids, text) |id, *byte| byte.* = @intCast(id);
    return text;
}

fn toolBlock(prompt: []const u8) []const u8 {
    return prompt[0 .. std.mem.indexOfScalar(u8, prompt, '\n') orelse prompt.len];
}

test "warm turns: the background prompt leaves hidden_tools out of the tool block as the request does" {
    var listed: Listed = .{};
    const t = listed.text();
    defer std.testing.allocator.destroy(t.vtable);
    var backend: late.Capture = .{ .reply = "Done.", .warm_turns = true };
    defer std.testing.allocator.free(backend.prompt);
    defer std.testing.allocator.free(backend.background_prompt);
    const srv = try server.Server.init(std.testing.allocator, std.testing.io, backend.engine(), t, .{
        .served_name = "m",
        .model_ids = &.{"m"},
        .enable_thinking = false,
        .use_drafts = false,
    }, null);
    defer srv.deinit();
    const body = "{\"model\":\"m\",\"max_tokens\":64,\"messages\":[{\"role\":\"user\",\"content\":\"go\"}]," ++
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"alpha\",\"parameters\":{\"type\":\"object\"}}},{\"type\":\"function\",\"function\":{\"name\":\"beta\",\"parameters\":{\"type\":\"object\"}}}]," ++
        "\"chat_template_kwargs\":{\"hidden_tools\":[\"beta\"]}}";
    const got = try late.exchange(srv, "/v1/chat/completions", body);
    defer std.testing.allocator.free(got.body);
    try std.testing.expectEqual(@as(u16, 200), got.status);
    const foreground = try asText(backend.prompt);
    defer std.testing.allocator.free(foreground);
    const background = try asText(backend.background_prompt);
    defer std.testing.allocator.free(background);
    try std.testing.expectEqualStrings("[tools:alpha,]", toolBlock(foreground));
    try std.testing.expectEqualStrings(toolBlock(foreground), toolBlock(background));
}
