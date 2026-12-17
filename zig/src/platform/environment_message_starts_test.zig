//! Message-start counts use strict bounded parsing before any model or snapshot allocation.
const std = @import("std");
const e = @import("environment.zig");
const t = std.testing;
const a = t.allocator;
const all: e.Flags = .{ .flashnext = true };
const Env = struct {
    name: []const u8,
    raw: ?[]const u8,
    pub fn get(v: @This(), name: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, v.name, name)) v.raw else null;
    }
};

test "environment: message-start counts fit u8 and reject malformed or overflowing input before startup" {
    for ([_][:0]const u8{ "TF_PROMPT_MESSAGE_STARTS_HEAD", "TF_FLASHNEXT_MESSAGE_STARTS" }) |name| {
        const default: u8 = if (std.mem.eql(u8, name, "TF_FLASHNEXT_MESSAGE_STARTS")) 4 else 0;
        for ([_]?[]const u8{ null, "", " \t\r\n" }) |raw|
            try t.expectEqual(default, try e.value(u8, name, raw, default));
        for ([_]u8{ 0, 1, 2, 4, 255 }) |n| {
            var buf: [8]u8 = undefined;
            const raw = try std.fmt.bufPrint(&buf, "{d}", .{n});
            try t.expectEqual(n, try e.value(u8, name, raw, default));
            try t.expect(try e.refusal(a, Env{ .name = name, .raw = raw }, all) == null);
        }
        for ([_][]const u8{ "-1", "256", "4294967296", "18446744073709551616", "true", "1.5", "2x", " 2", "2 ", "1\nwrong" }) |raw| {
            try t.expectError(error.InvalidEnvironment, e.value(u8, name, raw, default));
            const why = (try e.refusal(a, Env{ .name = name, .raw = raw }, all)).?;
            defer a.free(why);
            try t.expect(std.mem.startsWith(u8, why, name));
            try t.expect(std.mem.endsWith(u8, why, e.rule(name).forms));
        }
    }
}
