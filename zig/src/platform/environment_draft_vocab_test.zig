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
    {
        const name = "TF_DFLASH2_PRUNED_VOCAB";
        for ([_]?[]const u8{ null, "0", "1", "65536", "98304", "131072" }) |raw| try std.testing.expect((try e.refusal(a, One{ .name = name, .raw = raw }, .{ .metal = true })) == null);
        for ([_][]const u8{ "", " ", "\t", "-1", "true", " 1", "1 ", "4294967296", "1.0" }) |raw| {
            try std.testing.expectError(error.InvalidEnvironment, e.parse(name, raw));
            const why = (try e.refusal(a, One{ .name = name, .raw = raw }, .{ .metal = true })).?;
            defer a.free(why);
            try std.testing.expect(std.mem.indexOf(u8, why, name) != null);
        }
    }
    {
        const name = "TF_METAL_BATCHED_DFLASH2_VERIFY";
        for ([_]?[]const u8{ null, "0", "1" }) |raw| {
            try std.testing.expect((try e.refusal(a, One{ .name = name, .raw = raw }, .{ .metal = true })) == null);
            try std.testing.expect((try e.refusal(a, One{ .name = name, .raw = raw }, .{ .cuda = true })) == null);
        }
        for ([_][]const u8{ "", " ", "\t", "2", "-1", "true", "false", " 1", "1 ", "yes" }) |raw| {
            try std.testing.expectError(error.InvalidEnvironment, e.parse(name, raw));
            const why = (try e.refusal(a, One{ .name = name, .raw = raw }, .{ .metal = true })).?;
            defer a.free(why);
            try std.testing.expect(std.mem.indexOf(u8, why, name) != null);
        }
    }
}
