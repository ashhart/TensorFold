//! Inkling effort hints; main formatting by default, template form under VULKAN_TF_INK2_EFFORT_TEMPLATE=1.
const std = @import("std");
const os = @import("os.zig");
pub const Buffer = [384]u8;

/// VULKAN_TF_INK2_EFFORT_TEMPLATE is exactly `1`: shortest numbers and chat_template_kwargs.reasoning_effort; else off.
pub fn templateForm() bool {
    const raw = os.getEnv("VULKAN_TF_INK2_EFFORT_TEMPLATE") orelse return false;
    return std.mem.eql(u8, std.mem.trim(u8, raw, " \t\r\n"), "1");
}

fn value(rv: std.json.Value, buf: *Buffer, template: bool) ?[]const u8 {
    switch (rv) {
        .string => |raw| {
            const s = std.mem.trim(u8, raw, " \t\r\n");
            const levels = .{ .{ "none", "0" }, .{ "off", "0" }, .{ "minimal", "0.1" }, .{ "low", "0.2" }, .{ "medium", "0.7" }, .{ "high", "0.9" }, .{ "xhigh", "0.99" }, .{ "max", "0.99" } };
            inline for (levels) |level| if (std.ascii.eqlIgnoreCase(s, level[0])) return level[1];
        },
        .float => |f| {
            if (!std.math.isFinite(f)) return null;
            const c = std.math.clamp(f, 0.0, 0.99);
            if (c <= 0.0) return "0";
            return (if (template) std.fmt.bufPrint(buf, "{d}", .{c}) else std.fmt.bufPrint(buf, "{d:.2}", .{c})) catch unreachable;
        },
        .integer => |i| return if (i <= 0) "0" else "0.99",
        else => {},
    }
    return null;
}

pub fn resolveForm(obj: std.json.ObjectMap, buf: *Buffer, template: bool) []const u8 {
    if (obj.get("reasoning_effort")) |rv| if (value(rv, buf, template)) |effort| return effort;
    const kwargs = if (obj.get("chat_template_kwargs")) |v| (if (v == .object) v.object else null) else null;
    if (template) if (kwargs) |kw| if (kw.get("reasoning_effort")) |rv| if (value(rv, buf, template)) |effort| return effort;
    if (obj.get("enable_thinking")) |ev| if (ev == .bool) return if (ev.bool) "0.9" else "0";
    if (kwargs) |kw| if (kw.get("enable_thinking")) |ev| if (ev == .bool) return if (ev.bool) "0.9" else "0";
    return "0.9";
}

pub fn resolve(obj: std.json.ObjectMap, buf: *Buffer) []const u8 {
    return resolveForm(obj, buf, templateForm());
}

test "Inkling memory: effort defaults to legacy rendering and enables shortest numeric/kwargs under template form" {
    try std.testing.expect(!templateForm());
    const Case = struct { body: []const u8, template: bool, want: []const u8 };
    for ([_]Case{
        .{ .body = "{}", .template = false, .want = "0.9" },
        .{ .body = "{\"reasoning_effort\":0.5}", .template = false, .want = "0.50" },
        .{ .body = "{\"reasoning_effort\":0.25}", .template = false, .want = "0.25" },
        .{ .body = "{\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"}}", .template = false, .want = "0.9" },
        .{ .body = "{\"reasoning_effort\":0.5}", .template = true, .want = "0.5" },
        .{ .body = "{\"reasoning_effort\":0.1234}", .template = true, .want = "0.1234" },
        .{ .body = "{\"reasoning_effort\":0.0}", .template = true, .want = "0" },
        .{ .body = "{\"reasoning_effort\":2}", .template = true, .want = "0.99" },
        .{ .body = "{\"reasoning_effort\":-1.0}", .template = true, .want = "0" },
        .{ .body = "{\"reasoning_effort\":\" LOW \"}", .template = true, .want = "0.2" },
        .{ .body = "{\"chat_template_kwargs\":{\"reasoning_effort\":0.5}}", .template = true, .want = "0.5" },
        .{ .body = "{\"reasoning_effort\":\"high\",\"chat_template_kwargs\":{\"reasoning_effort\":\"none\"}}", .template = true, .want = "0.9" },
        .{ .body = "{\"enable_thinking\":true,\"chat_template_kwargs\":{\"reasoning_effort\":\"none\"}}", .template = true, .want = "0" },
        .{ .body = "{\"enable_thinking\":false}", .template = false, .want = "0" },
        .{ .body = "{\"chat_template_kwargs\":{\"enable_thinking\":false}}", .template = false, .want = "0" },
        .{ .body = "{\"chat_template_kwargs\":false}", .template = true, .want = "0.9" },
    }) |case| {
        var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, case.body, .{});
        defer parsed.deinit();
        var buf: Buffer = undefined;
        try std.testing.expectEqualStrings(case.want, resolveForm(parsed.value.object, &buf, case.template));
    }
}
