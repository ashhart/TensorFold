//! The lossy Qwen4 Metal switches are off when unset, so the default path keeps the maintained kernels' bits.
const std = @import("std");
const sys = @import("sys");
const t = std.testing;
const q8 = @import("placed_q8.zig");

test "Qwen4 Metal lossy switches: unset means no 8- or 4-bit resident codes, no 2-bit experts, no expert cache" {
    const set = [_]?[]const u8{
        sys.environment.rawText("TF_QWEN4_RESIDENT_Q8"),
        sys.environment.rawText("TF_QWEN4_RESIDENT_Q4"),
        sys.environment.rawText("TF_QWEN4_EXPERT_Q2"),
        sys.environment.rawText("TF_QWEN4_EXPERT_CACHE_MB"),
    };
    for (set) |raw| if (raw != null) return error.SkipZigTest; // a caller's own setting: nothing to check
    try t.expect(!q8.residentQ8());
    try t.expectEqual(@as(u8, 8), q8.residentBits("model.layers.0.linear_attn.in_proj_qkvz.weight"));
    try t.expect(!@import("expert_env.zig").q2());
    try t.expectEqual(@as(?u64, null), try @import("expert_cache.zig").budget());
}
