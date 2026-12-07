//! Valid parse cases for Vulkan bf16 add opt-in rule.
pub fn cases(comptime Case: type) [2]Case {
    return .{
        .{ .name = "TF_VULKAN_BF16_ADD_FIX", .raw = "0", .n = 0 },
        .{ .name = "TF_VULKAN_BF16_ADD_FIX", .raw = "1", .n = 1 },
    };
}
