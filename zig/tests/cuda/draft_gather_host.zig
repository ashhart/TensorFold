//! Actual CUDA source bodies under a host launch instrument, with changed-byte controls.
const std = @import("std");
extern fn tf_gather_host_contract() c_int;
test "draft gather: scalar and vector paths preserve every output byte" {
    try std.testing.expectEqual(@as(c_int, 120), tf_gather_host_contract());
}

test "draft gather: switch defaults off and rejects malformed settings" {
    const env = @import("sys").environment;
    try std.testing.expect(!try env.value(bool, "TF_X_DRAFT_GATHER", null, false));
    try std.testing.expect(try env.value(bool, "TF_X_DRAFT_GATHER", "1", false));
    try std.testing.expectError(error.InvalidEnvironment, env.value(bool, "TF_X_DRAFT_GATHER", "2", false));
}
