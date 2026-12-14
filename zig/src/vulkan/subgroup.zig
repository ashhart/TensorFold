//! Subgroup-width admission for kernels whose xor butterflies need lanes 0..31 in one subgroup.

const std = @import("std");
const c = @import("vk");
const Features = @import("device.zig").Features;
const dispatch = @import("dispatch.zig");

/// `local`'s lanes 0..31 run in one subgroup: pinned 32, or the device cannot run narrower.
pub fn lanes32(
    features: Features,
    v11: c.VkPhysicalDeviceVulkan11Properties,
    v13: c.VkPhysicalDeviceVulkan13Properties,
    local: [3]u32,
) bool {
    if (dispatch.requiredSubgroupSize(features, v13, local) != null) return true;
    if (!features.subgroup_size_control or v13.minSubgroupSize == 0) return v11.subgroupSize >= 32;
    return v13.minSubgroupSize >= 32;
}

test "lanes32 admits a pinned or fixed-width 32-lane subgroup only" {
    const features: Features = .{ .subgroup_size_control = true, .compute_full_subgroups = true };
    var v11 = std.mem.zeroes(c.VkPhysicalDeviceVulkan11Properties);
    var v13 = std.mem.zeroes(c.VkPhysicalDeviceVulkan13Properties);
    v13.requiredSubgroupSizeStages = c.VK_SHADER_STAGE_COMPUTE_BIT;
    v13.minSubgroupSize = 8;
    v13.maxSubgroupSize = 64;
    v13.maxComputeWorkgroupSubgroups = 32;
    v11.subgroupSize = 16;
    // A variable-width device the pipeline can pin to 32 admits even when the driver default is narrower.
    try std.testing.expect(lanes32(features, v11, v13, .{ 32, 1, 1 }));
    try std.testing.expect(lanes32(features, v11, v13, .{ 256, 1, 1 }));
    // The PLE gate's 512 pins only while 16 subgroups fit a workgroup; with 15 this device runs it SIMD16.
    try std.testing.expect(lanes32(features, v11, v13, .{ 512, 1, 1 }));
    v13.maxComputeWorkgroupSubgroups = 15;
    try std.testing.expect(!lanes32(features, v11, v13, .{ 512, 1, 1 }));
    try std.testing.expect(lanes32(features, v11, v13, .{ 256, 1, 1 }));
    v13.maxComputeWorkgroupSubgroups = 32;
    // When pinning is unavailable the same device would schedule SIMD16/8.
    try std.testing.expect(!lanes32(.{ .subgroup_size_control = true }, v11, v13, .{ 32, 1, 1 }));
    v13.requiredSubgroupSizeStages = 0;
    try std.testing.expect(!lanes32(features, v11, v13, .{ 32, 1, 1 }));
    // ... unless the device cannot go below 32 lanes at all.
    v13.minSubgroupSize = 32;
    try std.testing.expect(lanes32(features, v11, v13, .{ 32, 1, 1 }));
    // A device without subgroup size control runs at its fixed default.
    v13.minSubgroupSize = 0;
    v11.subgroupSize = 32;
    try std.testing.expect(lanes32(.{}, v11, v13, .{ 32, 1, 1 }));
    v11.subgroupSize = 16;
    try std.testing.expect(!lanes32(.{}, v11, v13, .{ 32, 1, 1 }));
}

test "qwen4 HC mix shuffles inside each 32-lane subgroup span" {
    const src = @import("vulkan_comp_sources").qwen4_hc;
    const start = std.mem.indexOf(u8, src, "#elif defined(Q4_HC_MIX)").?;
    const end = std.mem.indexOf(u8, src[start..], "#elif defined(Q4_HC_ACTIVATION)").? + start;
    const mix = src[start..end];
    try std.testing.expect(std.mem.indexOf(u8, mix, "const uint group_base = gl_SubgroupInvocationID & ~31u;") != null);
    try std.testing.expect(std.mem.indexOf(u8, mix, "subgroupShuffle(widened, group_base + lane)") != null);
}
