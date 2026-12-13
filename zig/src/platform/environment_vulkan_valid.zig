//! Valid parse cases for Vulkan bf16 add opt-in rule.
pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        const all = [_]Case{
            .{ .name = "TF_VULKAN_BF16_ADD_FIX", .raw = "0", .n = 0 },
            .{ .name = "TF_VULKAN_BF16_ADD_FIX", .raw = "1", .n = 1 },
            .{ .name = "TF_VULKAN_FINITE_LOGITS_SG", .raw = "0", .n = 0 },
            .{ .name = "TF_VULKAN_FINITE_LOGITS_SG", .raw = "1", .n = 1 },
        };
    };
}
