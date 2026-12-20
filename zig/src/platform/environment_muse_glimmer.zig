//! Muse Glimmer 1.5 environment rules, valid cases, and strict parser tests.
const std = @import("std");
const e = @import("environment.zig");

pub const rules = [_]e.Rule{
    .{
        .name = "TF_MUSE_GLIMMER_INT8_PREFILL",
        .scope = .metal,
        .kind = .flag,
        .blank_default = false,
        .forms = "0 or 1 (default 0; 1 enables opt-in approximate Metal 4 NAX INT8 EXL3 prefill for >=256 rows)",
    },
};

pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_MUSE_GLIMMER_INT8_PREFILL", .raw = "0", .n = 0 },
        .{ .name = "TF_MUSE_GLIMMER_INT8_PREFILL", .raw = "1", .n = 1 },
    };
}

const One = struct {
    raw: ?[]const u8,
    pub fn get(s: @This(), name: []const u8) ?[]const u8 {
        return if (std.mem.eql(u8, name, "TF_MUSE_GLIMMER_INT8_PREFILL")) s.raw else null;
    }
};

test "environment: TF_MUSE_GLIMMER_INT8_PREFILL defaults off and refuses blank or malformed text" {
    const name = "TF_MUSE_GLIMMER_INT8_PREFILL";
    for ([_]?[]const u8{ null, "0", "1" }) |raw| {
        const want = raw != null and std.mem.eql(u8, raw.?, "1");
        try std.testing.expectEqual(want, try e.value(bool, name, raw, false));
        try std.testing.expect((try e.refusal(std.testing.allocator, One{ .raw = raw }, .{ .metal = true })) == null);
        try std.testing.expect((try e.refusal(std.testing.allocator, One{ .raw = raw }, .{ .metal = false })) == null);
    }
    for ([_][]const u8{ "", " ", "\t", "\n", "true", "yes", "2", " 1", "1 " }) |raw| {
        try std.testing.expectError(error.InvalidEnvironment, e.value(bool, name, raw, false));
        try std.testing.expect((try e.refusal(std.testing.allocator, One{ .raw = raw }, .{ .metal = false })) == null);
        const why = (try e.refusal(std.testing.allocator, One{ .raw = raw }, .{ .metal = true })).?;
        defer std.testing.allocator.free(why);
        try std.testing.expect(std.mem.indexOf(u8, why, name) != null);
    }
}
