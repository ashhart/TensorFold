//! Vulkan TF_VULKAN_* registry rows, split from environment.zig's stock table to keep it under the 600-line cap.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_VULKAN_PLE_SHUFFLE", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0 keeps main's Qwen4 Vulkan PLE gate tree; 1 selects the subgroup butterfly where the device admits it)" },
    .{ .name = "TF_VULKAN_ARGREDUCE_SG", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0 keeps the 8-barrier argreduce shared-memory trees; 1 lets a device with compute-stage subgroup basic and arithmetic ops run the 1-barrier subgroup fold)" },
    .{ .name = "TF_VULKAN_TFQ6_PREPARE_SG", .scope = .common, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0 keeps the 7-barrier tfq6_a8_prepare shared max tree; 1 lets a device with compute-stage subgroup basic and arithmetic ops run the subgroup max fold when supplied)" },
};
