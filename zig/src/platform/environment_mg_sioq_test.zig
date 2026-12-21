//! Host regression checks for TF_MG_SIOQ_FUSE environment validation.
const std = @import("std");
const env = @import("environment.zig");

test "TF_MG_SIOQ_FUSE accepts default and 0/1 flags and refuses invalid text" {
    const r = env.rule("TF_MG_SIOQ_FUSE");
    try std.testing.expectEqual(env.Scope.metal, r.scope);
    try std.testing.expectEqual(env.Kind.flag, r.kind);
    try std.testing.expectEqual(@as(?u64, null), try env.parse("TF_MG_SIOQ_FUSE", null));
    try std.testing.expectEqual(@as(?u64, null), try env.parse("TF_MG_SIOQ_FUSE", ""));
    try std.testing.expectEqual(@as(?u64, 1), try env.parse("TF_MG_SIOQ_FUSE", "1"));
    try std.testing.expectEqual(@as(?u64, 0), try env.parse("TF_MG_SIOQ_FUSE", "0"));
    try std.testing.expectError(error.InvalidEnvironment, env.parse("TF_MG_SIOQ_FUSE", "false"));
    try std.testing.expectError(error.InvalidEnvironment, env.parse("TF_MG_SIOQ_FUSE", "2"));
    try std.testing.expectError(error.InvalidEnvironment, env.parse("TF_MG_SIOQ_FUSE", "maybe"));
    const msg = try env.describe(std.testing.allocator, "TF_MG_SIOQ_FUSE", "maybe");
    defer std.testing.allocator.free(msg);
    try std.testing.expect(std.mem.indexOf(u8, msg, "TF_MG_SIOQ_FUSE") != null);
}
