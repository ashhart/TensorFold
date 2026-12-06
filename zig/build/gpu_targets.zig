//! The GPU compile gate's complete target matrix; production release policy stays unchanged.
const std = @import("std");

/// CUDA's requested compile targets plus current main's sm_110 release target.
pub const cuda_sms = "80,86,89,110,120,121";

/// Apple's GPU-generation inputs to runtime source assembly.
pub const Apple = struct {
    name: []const u8,
    generation: u32,
    tensor_units: bool,
};

pub const apple = [_]Apple{
    .{ .name = "M1", .generation = 13, .tensor_units = false },
    .{ .name = "M2", .generation = 14, .tensor_units = false },
    .{ .name = "M3", .generation = 15, .tensor_units = false },
    .{ .name = "M4", .generation = 16, .tensor_units = false },
    .{ .name = "M5", .generation = 17, .tensor_units = true },
};

test "GPU compile targets: requested CUDA cells, current release cell, and M1 through M5" {
    const expected = [_][]const u8{ "80", "86", "89", "110", "120", "121" };
    var sms = std.mem.tokenizeScalar(u8, cuda_sms, ',');
    for (expected) |sm| try std.testing.expectEqualStrings(sm, sms.next().?);
    try std.testing.expectEqual(@as(?[]const u8, null), sms.next());
    try std.testing.expectEqual(@as(usize, 5), apple.len);
    for (apple, 13..) |target, generation| {
        try std.testing.expectEqual(@as(u32, @intCast(generation)), target.generation);
        try std.testing.expectEqual(generation == 17, target.tensor_units);
    }
}
