//! Strict startup validation before model or device work.
const std = @import("std");
const e = @import("environment.zig");
const One = struct {
    name: []const u8,
    raw: ?[]const u8,
    pub fn get(s: @This(), key: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, s.name, key)) s.raw else null;
    }
};
test "environment: registered candidate setting rejects blank and malformed startup input" {
    const a = std.testing.allocator;
    for ([_][:0]const u8{ "TF_FLASHNEXT_HIP_EXL3", "TF_HIP_ASYNC_PLE", "TF_HIP_DRAFT_WMMA" }) |name| {
        try std.testing.expectEqual(@as(?u64, null), try e.parse(name, null));
        try std.testing.expect(!try e.value(bool, name, null, false));
        try std.testing.expect(!try e.value(bool, name, "0", true));
        try std.testing.expect(try e.value(bool, name, "1", false));
        for ([_]?[]const u8{ null, "0", "1" }) |raw| {
            try e.checkScope(.hip, One{ .name = name, .raw = raw });
            try std.testing.expect((try e.refusal(a, One{ .name = name, .raw = raw }, .{ .hip = true })) == null);
        }
        for ([_][]const u8{ "", " ", "\t", " \t\r\n", "-1", "true", "on", "yes", " 1", "1 ", "2", "01" }) |raw| {
            const fx: One = .{ .name = name, .raw = raw };
            try std.testing.expectError(error.InvalidEnvironment, e.parse(name, raw));
            try std.testing.expectError(error.InvalidEnvironment, e.checkScope(.hip, fx));
            const why = (try e.refusal(a, fx, .{ .hip = true })).?;
            defer a.free(why);
            try std.testing.expect(std.mem.startsWith(u8, why, name));
            try std.testing.expect(std.mem.endsWith(u8, why, e.rule(name).forms));
        }
    }
}
