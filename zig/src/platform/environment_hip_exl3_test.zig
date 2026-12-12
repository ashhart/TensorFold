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
    for ([_][]const u8{ "TF_FLASHNEXT_HIP_EXL3", "TF_HIP_DRAFT_WMMA" }) |name| {
        for ([_]?[]const u8{ null, "0", "1" }) |raw| try std.testing.expect((try e.refusal(a, One{ .name = name, .raw = raw }, .{ .hip = true })) == null);
        for ([_][]const u8{ "", " ", "\t", "-1", "true", " 1", "1 ", "2", "01" }) |raw| {
            try std.testing.expectError(error.InvalidEnvironment, e.parse(name, raw));
            const why = (try e.refusal(a, One{ .name = name, .raw = raw }, .{ .hip = true })).?;
            defer a.free(why);
            try std.testing.expect(std.mem.indexOf(u8, why, name) != null);
        }
    }
}
