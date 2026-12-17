//! Messages translation preserves opt-in tool controls for the shared chat path.
const std = @import("std");
const json = @import("json");
const errors = @import("errors.zig");
const translate = @import("anthropic_translate.zig").translate;
const openai = @import("openai.zig");
const guard = @import("tool_loop_guard.zig");
const draft = @import("tool_boilerplate_draft.zig");
const t = std.testing;

fn request(a: std.mem.Allocator, controls: []const u8, stream: bool) !json.Value {
    const text = try std.fmt.allocPrint(
        a,
        "{{\"model\":\"m\",\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]," ++
            "\"max_tokens\":16,\"stream\":{s}{s}}}",
        .{ if (stream) "true" else "false", controls },
    );
    return (try json.parse(a, text)).ok;
}

test "anthropic-tool-controls: independent opt-ins, explicit off and omitted fields reach chat unchanged" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_][]const u8{
        "",
        ",\"tool_loop_threshold\":0",
        ",\"tool_loop_threshold\":2",
        ",\"tool_loop_threshold\":128",
        ",\"tool_boilerplate_draft\":false",
        ",\"tool_boilerplate_draft\":true",
        ",\"tool_loop_threshold\":0,\"tool_boilerplate_draft\":false",
        ",\"tool_loop_threshold\":3,\"tool_boilerplate_draft\":true",
    };
    for (cases) |controls| for ([_]bool{ false, true }) |stream| for ([_]bool{ false, true }) |count| {
        var cx: errors.Cx = .{ .a = a };
        const raw = try request(a, controls, stream);
        const chat = try translate(&cx, raw, count);
        const fields: json.Value = .{ .object = try openai.copiedFields(&cx, chat) };
        for ([_][]const u8{ "tool_loop_threshold", "tool_boilerplate_draft" }) |name| {
            if (raw.get(name)) |expected| {
                try t.expect(json.equal(expected, chat.get(name) orelse return error.MissingControl));
                try t.expect(json.equal(expected, fields.get(name) orelse return error.MissingControl));
            } else {
                try t.expect(!chat.has(name));
                try t.expect(!fields.has(name));
            }
        }
        try guard.validate(&cx, fields);
        const threshold = if (raw.get("tool_loop_threshold")) |v| v.int64().? else 0;
        try t.expectEqual(@as(u32, @intCast(threshold)), guard.threshold(fields));
        try t.expectEqual(json.truthyField(raw, "tool_boilerplate_draft"), try draft.enabled(&cx, fields));
        try t.expectEqual(stream, chat.get("stream").?.bool);
    };
}

test "anthropic-tool-controls: malformed controls survive translation and reach shared validation" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    for ([_][]const u8{ "1", "129", "-1", "true", "2.5", "\"3\"", "null" }) |value| {
        var cx: errors.Cx = .{ .a = a };
        const controls = try std.fmt.allocPrint(a, ",\"tool_loop_threshold\":{s}", .{value});
        const chat = try translate(&cx, try request(a, controls, true), false);
        const fields: json.Value = .{ .object = try openai.copiedFields(&cx, chat) };
        try t.expectError(error.Refused, guard.validate(&cx, fields));
        try t.expect(std.mem.indexOf(u8, cx.message, "tool_loop_threshold") != null);
    }
    for ([_][]const u8{ "1", "\"true\"", "null" }) |value| {
        var cx: errors.Cx = .{ .a = a };
        const controls = try std.fmt.allocPrint(a, ",\"tool_boilerplate_draft\":{s}", .{value});
        const chat = try translate(&cx, try request(a, controls, true), false);
        const fields: json.Value = .{ .object = try openai.copiedFields(&cx, chat) };
        try t.expectError(error.Refused, draft.enabled(&cx, fields));
        try t.expect(std.mem.indexOf(u8, cx.message, "tool_boilerplate_draft") != null);
    }
}
