//! Inkling 2's thinking effort as its chat template writes it: the request's level, or 0.9 when it names none.
const std = @import("std");

/// The level `v` names: none/off 0, minimal 0.1, low 0.2, medium 0.7, high 0.9, xhigh/max 0.99, a number clamped to
/// [0, 0.99] in its shortest form (0.5, not 0.50), a positive integer 0.99; null for anything else.
fn level(v: std.json.Value, buf: []u8) ?[]const u8 {
    switch (v) {
        .string => |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            if (std.ascii.eqlIgnoreCase(s, "none") or std.ascii.eqlIgnoreCase(s, "off")) return "0";
            if (std.ascii.eqlIgnoreCase(s, "minimal")) return "0.1";
            if (std.ascii.eqlIgnoreCase(s, "low")) return "0.2";
            if (std.ascii.eqlIgnoreCase(s, "medium")) return "0.7";
            if (std.ascii.eqlIgnoreCase(s, "high")) return "0.9";
            if (std.ascii.eqlIgnoreCase(s, "xhigh") or std.ascii.eqlIgnoreCase(s, "max")) return "0.99";
            return null;
        },
        .float => |f| {
            const c = std.math.clamp(f, 0.0, 0.99);
            if (c <= 0.0) return "0";
            return std.fmt.bufPrint(buf, "{d}", .{c}) catch "0.9";
        },
        .integer => |i| return if (i <= 0) "0" else "0.99",
        else => return null,
    }
}

/// The request's effort: reasoning_effort, then chat_template_kwargs.reasoning_effort, then enable_thinking (top level,
/// then in chat_template_kwargs) as 0.9 or 0; 0.9 when none of them says.
pub fn resolve(obj: std.json.ObjectMap, buf: []u8) []const u8 {
    const kwargs: ?std.json.ObjectMap = if (obj.get("chat_template_kwargs")) |k| (if (k == .object) k.object else null) else null;
    if (obj.get("reasoning_effort")) |v| if (level(v, buf)) |l| return l;
    if (kwargs) |k| if (k.get("reasoning_effort")) |v| if (level(v, buf)) |l| return l;
    if (obj.get("enable_thinking")) |ev| if (ev == .bool) return if (ev.bool) "0.9" else "0";
    if (kwargs) |k| if (k.get("enable_thinking")) |ev| if (ev == .bool) return if (ev.bool) "0.9" else "0";
    return "0.9";
}

fn rendered(a: std.mem.Allocator, body: []const u8) ![]u8 {
    const parsed = try std.json.parseFromSlice(std.json.Value, a, body, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    return @import("server.zig").formatInkling2ChatRequest(a, obj, obj.get("messages").?.array.items);
}

fn expectLine(body: []const u8, line: []const u8) !void {
    const text = try rendered(std.testing.allocator, body);
    defer std.testing.allocator.free(text);
    try std.testing.expect(std.mem.indexOf(u8, text, line) != null);
}

const user = "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]";

test "a numeric effort renders as the template writes it, 0.5 and not 0.50" {
    try expectLine("{" ++ user ++ ",\"reasoning_effort\":0.5}", "Thinking effort level: 0.5<|end_message|>");
    try expectLine("{" ++ user ++ ",\"reasoning_effort\":0.25}", "Thinking effort level: 0.25<|end_message|>");
    try expectLine("{" ++ user ++ ",\"reasoning_effort\":1.5}", "Thinking effort level: 0.99<|end_message|>");
}

test "chat_template_kwargs.reasoning_effort is read after the top-level field and before enable_thinking" {
    try expectLine("{" ++ user ++ ",\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"}}", "Thinking effort level: 0.2<|end_message|>");
    try expectLine("{" ++ user ++ ",\"reasoning_effort\":\"high\",\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"}}", "Thinking effort level: 0.9<|end_message|>");
    try expectLine("{" ++ user ++ ",\"chat_template_kwargs\":{\"reasoning_effort\":\"none\",\"enable_thinking\":true}}", "Thinking effort level: 0<|end_message|>");
}

test "the named levels, enable_thinking and the default render as before" {
    var buf: [32]u8 = undefined;
    for ([_][2][]const u8{ .{ "none", "0" }, .{ "off", "0" }, .{ "minimal", "0.1" }, .{ "low", "0.2" }, .{ "medium", "0.7" }, .{ "high", "0.9" }, .{ "xhigh", "0.99" }, .{ "max", "0.99" } }) |c|
        try std.testing.expectEqualStrings(c[1], level(.{ .string = c[0] }, &buf).?);
    try expectLine("{" ++ user ++ "}", "Thinking effort level: 0.9<|end_message|>");
    try expectLine("{" ++ user ++ ",\"enable_thinking\":false}", "Thinking effort level: 0<|end_message|>");
    try expectLine("{" ++ user ++ ",\"reasoning_effort\":3}", "Thinking effort level: 0.99<|end_message|>");
}
