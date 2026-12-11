//! Native source partials under CPU collectives; GPU compiler qualification remains separate.
const std = @import("std");
extern fn tf_attn_host_contract() c_int;
test "staged drafter attention: baseline partial bytes at ring, chunk and window seams" {
    try std.testing.expectEqual(@as(c_int, 30), tf_attn_host_contract());
}
test "staged drafter attention: switch is strict and defaults off" {
    const env = @import("sys").environment;
    try std.testing.expect(!try env.value(bool, "TF_X_DRAFT_ATTN_KV", null, false));
    try std.testing.expect(try env.value(bool, "TF_X_DRAFT_ATTN_KV", "1", false));
    try std.testing.expectError(error.InvalidEnvironment, env.value(bool, "TF_X_DRAFT_ATTN_KV", "2", false));
}
