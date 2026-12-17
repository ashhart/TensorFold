//! Unpinned env validation and error-propagation tests for Nemotron SALM opt-in switches.
const std = @import("std");
const e = @import("sys").environment;
const modelopt = @import("cuda_modelopt.zig");
const salm = @import("cuda_salm.zig");

const Env = struct {
    name: []const u8,
    raw: []const u8,
    pub fn get(s: @This(), k: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, k, s.name)) s.raw else null;
    }
};

test "nemotron salm env: valid, blank, invalid, and scope isolation for the three opt-in flags" {
    const a = std.testing.allocator;
    const names = [_][]const u8{
        "TF_NEMOTRON_HEAD_FP8",
        "TF_NEMOTRON_SALM_DRAFT_COVERAGE",
        "TF_NEMOTRON_SALM_MTP_4BIT",
    };
    const nemotron_only: e.Flags = .{ .nemotron = true };
    const metal_only: e.Flags = .{ .metal = true };
    for (names) |name| {
        try std.testing.expectEqual(@as(?u64, 0), try e.parse(name, "0"));
        try std.testing.expectEqual(@as(?u64, 1), try e.parse(name, "1"));
        try std.testing.expectEqual(@as(?u64, null), try e.parse(name, ""));
        for ([_][]const u8{ "true", "false", "2", "-1", " 1", "1 " }) |bad| {
            try std.testing.expectError(error.InvalidEnvironment, e.parse(name, bad));
            const why = try e.refusal(a, Env{ .name = name, .raw = bad }, nemotron_only);
            try std.testing.expect(why != null);
            defer a.free(why.?);
            try std.testing.expect(std.mem.indexOf(u8, why.?, name) != null);
            const other = try e.refusal(a, Env{ .name = name, .raw = bad }, metal_only);
            try std.testing.expect(other == null);
        }
    }
    try std.testing.expect(@typeInfo(@typeInfo(@TypeOf(modelopt.headFp8Enabled)).@"fn".return_type.?) == .error_union);
    try std.testing.expect(@typeInfo(@typeInfo(@TypeOf(salm.mtp4BitEnabled)).@"fn".return_type.?) == .error_union);
}
