//! Strict startup admission for shared EXL3 row tiles.
const std = @import("std");
const e = @import("environment.zig");
const Fixture = struct {
    raw: ?[]const u8,
    pub fn get(f: @This(), name: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, name, "TF_EXL3_METAL_SMALL_M")) f.raw else null;
    }
};
test "environment: small-M EXL3 is exact0/1 and refuses blank before model work" {
    const name = "TF_EXL3_METAL_SMALL_M";
    try std.testing.expectEqual(@as(?u64, null), try e.parse(name, null));
    for ([_][]const u8{ "0", "1" }) |raw| try e.checkScope(.metal, Fixture{ .raw = raw });
    for ([_][]const u8{ "", " ", "\t", "2", "true", " 1", "1 " }) |raw| {
        try std.testing.expectError(error.InvalidEnvironment, e.parse(name, raw));
        try std.testing.expectError(error.InvalidEnvironment, e.checkScope(.metal, Fixture{ .raw = raw }));
    }
}

test "environment: small-M real startup refusal names the flag before Metal work" {
    const a = std.testing.allocator;
    for ([_]?[]const u8{ null, "0", "1" }) |raw|
        try std.testing.expect((try e.refusal(a, Fixture{ .raw = raw }, .{ .metal = true })) == null);
    for ([_][]const u8{ "", " ", "true", "2", " 1" }) |raw| {
        const why = (try e.refusal(a, Fixture{ .raw = raw }, .{ .metal = true })).?;
        defer a.free(why);
        try std.testing.expect(std.mem.indexOf(u8, why, "TF_EXL3_METAL_SMALL_M") != null);
        try std.testing.expect((try e.refusal(a, Fixture{ .raw = raw }, .{ .cuda = true })) == null);
    }
}
