const std = @import("std");
const e = @import("environment.zig");
const One = struct {
    raw: ?[]const u8,
    pub fn get(s: @This(), name: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, name, "TF_QWEN4_CUDA_EXL3_OVERLAP")) s.raw else null;
    }
};
test "environment: EXL3 overlap defaults on, honors 0/1, and strictly refuses blank" {
    const name = "TF_QWEN4_CUDA_EXL3_OVERLAP";
    for ([_]?[]const u8{ null, "0", "1" }) |raw| {
        const want = raw == null or !std.mem.eql(u8, raw.?, "0");
        try std.testing.expectEqual(want, try e.value(bool, name, raw, true));
        try std.testing.expect((try e.refusal(std.testing.allocator, One{ .raw = raw }, .{ .cuda = true })) == null);
    }
    for ([_][]const u8{ "", " ", "\t", "\n", "true", "yes", "2", " 1", "1 " }) |raw| {
        try std.testing.expectError(error.InvalidEnvironment, e.value(bool, name, raw, true));
        const why = (try e.refusal(std.testing.allocator, One{ .raw = raw }, .{ .cuda = true })).?;
        defer std.testing.allocator.free(why);
        try std.testing.expect(std.mem.indexOf(u8, why, name) != null);
    }
}
