//! Native CUDA refuses the dormant planner before checkpoint or pipeline admission.
const std = @import("std");
const admission = @import("sys").cuda_moe_admission;
pub const switch_name = admission.switch_name;
pub const unsupported_message = admission.unsupported_message;
pub const refusal = admission.refusal;

test "CUDA batch-invariant MoE native: every family refuses before checkpoint and MOSS admission" {
    const t = std.testing;
    const env = @import("sys").env;
    try t.expectEqual(@as(c_int, 0), env.setenv(switch_name, "1", 1));
    defer _ = env.unsetenv(switch_name);
    const native = @import("cuda.zig");
    for (native.families) |family| {
        var problem: []const u8 = "";
        try t.expect(try native.open(t.allocator, t.allocator, t.io, .{
            .dir = "missing-dormant-moe-checkpoint",
            .model_type = family.model_type,
        }, &problem) == null);
        try t.expectEqualStrings(unsupported_message, problem);
    }
    for ([_][]const u8{ "qwen4_moe", "qwen4_exp", "moss_image", "unregistered" }) |model| {
        var problem: []const u8 = "";
        try t.expect(try native.open(t.allocator, t.allocator, t.io, .{
            .dir = "missing-dormant-moe-checkpoint",
            .model_type = model,
        }, &problem) == null);
        try t.expectEqualStrings(unsupported_message, problem);
    }
    try t.expect(refusal(false) == null);
}
