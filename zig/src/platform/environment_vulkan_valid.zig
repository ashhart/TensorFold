//! Valid parse cases for the Vulkan bf16 add and Qwen4 PLE gate opt-in rules.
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
            .{ .name = "TF_VULKAN_PLE_SHUFFLE", .raw = "0", .n = 0 },
            .{ .name = "TF_VULKAN_PLE_SHUFFLE", .raw = "1", .n = 1 },
            .{ .name = "TF_VULKAN_ARGREDUCE_SG", .raw = "0", .n = 0 },
            .{ .name = "TF_VULKAN_ARGREDUCE_SG", .raw = "1", .n = 1 },
            .{ .name = "TF_VULKAN_TFQ6_PREPARE_SG", .raw = "0", .n = 0 },
            .{ .name = "TF_VULKAN_TFQ6_PREPARE_SG", .raw = "1", .n = 1 },
        };
    };
}
