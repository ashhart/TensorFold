const std = @import("std");
const cfg = @import("config.zig");
const rotation = @import("frame_rotation.zig");

test "Qwen4 CUDA frame rotation: setting is default-off and accepts only explicit 0 or 1" {
    var problem: cfg.Problem = .{};
    try std.testing.expect(!try rotation.resolve(.environment, null, &problem));
    try std.testing.expect(!try rotation.resolve(.disabled, "1", &problem));
    try std.testing.expect(try rotation.resolve(.enabled, null, &problem));
    try std.testing.expect(!try rotation.parse(null, &problem));
    try std.testing.expect(!try rotation.parse("0", &problem));
    try std.testing.expect(try rotation.parse("1", &problem));
    try std.testing.expectError(error.UnsupportedQwen4, rotation.parse("", &problem));
    try std.testing.expectError(error.UnsupportedQwen4, rotation.parse("true", &problem));
    try std.testing.expectError(error.UnsupportedQwen4, rotation.parse("2", &problem));
    try std.testing.expectError(error.UnsupportedQwen4, rotation.parse("-1", &problem));
    try std.testing.expectEqualStrings("TF_QWEN4_GDN_FRAME_ROTATION must be 0 or 1", problem.name());
}

test "Qwen4 CUDA frame rotation: unsupported shared layouts and schedules refuse by name" {
    var problem: cfg.Problem = .{};
    try rotation.rejectPagedKv(false, "16", &problem);
    try rotation.rejectPagedKv(true, "0", &problem);
    try rotation.rejectPagedKv(true, "000", &problem);
    try rotation.rejectLoopSchedule(false, 4, &problem);
    try rotation.rejectHcCascade(false, true, &problem);
    try std.testing.expectError(error.UnsupportedQwen4, rotation.rejectPagedKv(true, "4", &problem));
    try std.testing.expectEqualStrings("TF_QWEN4_GDN_FRAME_ROTATION is not integrated with TF_QWEN4_KV_PAGES", problem.name());
    try std.testing.expectError(error.UnsupportedQwen4, rotation.rejectPagedKv(true, "1", &problem));
    try std.testing.expectError(error.UnsupportedQwen4, rotation.rejectPagedKv(true, "256", &problem));
    try std.testing.expectError(error.UnsupportedQwen4, rotation.rejectPagedKv(true, "boolean", &problem));
    try std.testing.expectError(error.UnsupportedQwen4, rotation.rejectLoopSchedule(true, 2, &problem));
    try std.testing.expectEqualStrings("TF_QWEN4_GDN_FRAME_ROTATION is unsupported with loop4hc schedules", problem.name());
    try std.testing.expectError(error.UnsupportedQwen4, rotation.rejectHcCascade(true, true, &problem));
    try std.testing.expectEqualStrings("TF_QWEN4_GDN_FRAME_ROTATION is unsupported with HC Cascade", problem.name());
}
