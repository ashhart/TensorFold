const e = @import("environment.zig");
const t = @import("std").testing;

pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_QWEN4_GDN_FRAME_ROTATION", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_GDN_FRAME_ROTATION", .raw = "1", .n = 1 },
        .{ .name = "TF_QWEN4_GDN_FRAME_ROTATION_METRICS", .raw = "0", .n = 0 },
        .{ .name = "TF_QWEN4_GDN_FRAME_ROTATION_METRICS", .raw = "1", .n = 1 },
    };
}

test "environment: Qwen4 GDN frame rotation accepts explicit off and on values" {
    try t.expectEqual(@as(?u64, 0), try e.parse("TF_QWEN4_GDN_FRAME_ROTATION", "0"));
    try t.expectEqual(@as(?u64, 1), try e.parse("TF_QWEN4_GDN_FRAME_ROTATION", "1"));
    try t.expectEqual(@as(?u64, 0), try e.parse("TF_QWEN4_GDN_FRAME_ROTATION_METRICS", "0"));
    try t.expectEqual(@as(?u64, 1), try e.parse("TF_QWEN4_GDN_FRAME_ROTATION_METRICS", "1"));
}

test "environment: Qwen4 GDN frame rotation rejects unsupported values" {
    for ([_][2][]const u8{
        .{ "TF_QWEN4_GDN_FRAME_ROTATION", "true" },
        .{ "TF_QWEN4_GDN_FRAME_ROTATION", "2" },
        .{ "TF_QWEN4_GDN_FRAME_ROTATION", "-1" },
        .{ "TF_QWEN4_GDN_FRAME_ROTATION_METRICS", "true" },
        .{ "TF_QWEN4_GDN_FRAME_ROTATION_METRICS", "2" },
        .{ "TF_QWEN4_GDN_FRAME_ROTATION_METRICS", "" },
    }) |c| try t.expectError(error.InvalidEnvironment, e.parse(c[0], c[1]));
}
