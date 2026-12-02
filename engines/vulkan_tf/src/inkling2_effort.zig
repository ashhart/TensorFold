//! Inkling effort hints; omitted effort and named levels retain their existing text.
const std = @import("std");
pub const Buffer = [384]u8;

fn value(rv: std.json.Value, buf: *Buffer) ?[]const u8 {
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
            return std.fmt.bufPrint(buf, "{d}", .{c}) catch unreachable;
        },
        .integer => |i| return if (i <= 0) "0" else "0.99",
        else => {},
    }
    return null;
}

pub fn resolve(obj: std.json.ObjectMap, buf: *Buffer) []const u8 {
    if (obj.get("reasoning_effort")) |rv| if (value(rv, buf)) |effort| return effort;
    const kwargs = if (obj.get("chat_template_kwargs")) |v| (if (v == .object) v.object else null) else null;
    if (kwargs) |kw| if (kw.get("reasoning_effort")) |rv| if (value(rv, buf)) |effort| return effort;
    if (obj.get("enable_thinking")) |ev| if (ev == .bool) return if (ev.bool) "0.9" else "0";
    if (kwargs) |kw| if (kw.get("enable_thinking")) |ev| if (ev == .bool) return if (ev.bool) "0.9" else "0";
    return "0.9";
}

test "Inkling memory: numeric effort is not rounded to two decimal places and kwargs precedence is explicit" {
    const Case = struct { body: []const u8, want: []const u8 };
    for ([_]Case{
        .{ .body = "{}", .want = "0.9" },
        .{ .body = "{\"reasoning_effort\":0.5}", .want = "0.5" },
        .{ .body = "{\"reasoning_effort\":0.1234}", .want = "0.1234" },
        .{ .body = "{\"reasoning_effort\":0.0}", .want = "0" },
        .{ .body = "{\"reasoning_effort\":2}", .want = "0.99" },
        .{ .body = "{\"reasoning_effort\":-1.0}", .want = "0" },
        .{ .body = "{\"reasoning_effort\":\" LOW \"}", .want = "0.2" },
        .{ .body = "{\"chat_template_kwargs\":{\"reasoning_effort\":0.5}}", .want = "0.5" },
        .{ .body = "{\"reasoning_effort\":\"high\",\"chat_template_kwargs\":{\"reasoning_effort\":\"none\"}}", .want = "0.9" },
        .{ .body = "{\"enable_thinking\":true,\"chat_template_kwargs\":{\"reasoning_effort\":\"none\"}}", .want = "0" },
        .{ .body = "{\"enable_thinking\":false}", .want = "0" },
        .{ .body = "{\"chat_template_kwargs\":{\"enable_thinking\":false}}", .want = "0" },
        .{ .body = "{\"chat_template_kwargs\":false}", .want = "0.9" },
    }) |case| {
        var parsed = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, case.body, .{});
        defer parsed.deinit();
        var buf: Buffer = undefined;
        try std.testing.expectEqualStrings(case.want, resolve(parsed.value.object, &buf));
    }
}
