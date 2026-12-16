//! gdn_split -DSUBGROUP_FOLD policy: capability check, TF_VULKAN_GDN_SPLIT_SG opt-in and the bundle gate.

const std = @import("std");
const c = @import("vk");
const subgroup = @import("subgroup.zig");
const Features = @import("device.zig").Features;
const environment = @import("sys").environment;

/// gdn_split -DSUBGROUP_FOLD needs compute-stage shuffle ops and the whole 32-lane workgroup in one subgroup.
pub fn splitFolds(features: Features, v11: c.VkPhysicalDeviceVulkan11Properties, v13: c.VkPhysicalDeviceVulkan13Properties) bool {
    if (v11.subgroupSupportedStages & c.VK_SHADER_STAGE_COMPUTE_BIT == 0) return false;
    if (v11.subgroupSupportedOperations & c.VK_SUBGROUP_FEATURE_SHUFFLE_BIT == 0) return false;
    return subgroup.lanes32(features, v11, v13, .{ 32, 1, 1 });
}

/// Unset or 0 keeps the two-phase tree; TF_VULKAN_GDN_SPLIT_SG=1 admits the shuffle fold image.
pub fn splitOptIn(raw: ?[]const u8) error{InvalidEnvironment}!bool {
    return environment.value(bool, "TF_VULKAN_GDN_SPLIT_SG", raw, false);
}

/// The process's opt-in, read once per shader bundle; malformed text is refused by name.
pub fn splitOptInProcess() bool {
    return splitOptIn(environment.rawText("TF_VULKAN_GDN_SPLIT_SG")) catch @panic("TF_VULKAN_GDN_SPLIT_SG must be 0 or 1");
}

/// Only the opt-in publishes a subgroup image; init retains capability and null-image fallback.
pub fn bundleSplit(sg: ?[]align(4) const u8, opt_in: bool) ?[]align(4) const u8 {
    return if (opt_in) sg else null;
}

const testing = std.testing;

test "splitFolds needs compute-stage shuffle ops and a single-subgroup workgroup" {
    var v11 = std.mem.zeroes(c.VkPhysicalDeviceVulkan11Properties);
    v11.subgroupSupportedStages = c.VK_SHADER_STAGE_COMPUTE_BIT;
    v11.subgroupSupportedOperations = c.VK_SUBGROUP_FEATURE_BASIC_BIT | c.VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    v11.subgroupSize = 32;
    var v13 = std.mem.zeroes(c.VkPhysicalDeviceVulkan13Properties);
    try testing.expect(splitFolds(.{}, v11, v13));
    v11.subgroupSupportedStages = c.VK_SHADER_STAGE_FRAGMENT_BIT;
    try testing.expect(!splitFolds(.{}, v11, v13));
    v11.subgroupSupportedStages = c.VK_SHADER_STAGE_COMPUTE_BIT;
    v11.subgroupSupportedOperations = c.VK_SUBGROUP_FEATURE_BASIC_BIT;
    try testing.expect(!splitFolds(.{}, v11, v13));
    v11.subgroupSupportedOperations = c.VK_SUBGROUP_FEATURE_BASIC_BIT | c.VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    v11.subgroupSize = 16;
    v13.maxSubgroupSize = 16;
    try testing.expect(!splitFolds(.{}, v11, v13));
}

test "TF_VULKAN_GDN_SPLIT_SG: unset and 0 withhold the image, 1 publishes it, malformed text is refused" {
    try testing.expect(!try splitOptIn(null));
    try testing.expect(!try splitOptIn("0"));
    try testing.expect(try splitOptIn("1"));
    for ([_][]const u8{ "", " ", "2", "true", "on", "yes", "01", " 1", "1\n", "-1", "typo" }) |raw|
        try testing.expectError(error.InvalidEnvironment, splitOptIn(raw));
}

test "a bundle without the opt-in never exposes the subgroup fold image" {
    const subgroup_image align(4) = [_]u8{ 2, 0, 0, 0 };
    for ([_]?[]const u8{ null, "0" }) |raw|
        try testing.expect(bundleSplit(&subgroup_image, try splitOptIn(raw)) == null);
    try testing.expect(bundleSplit(&subgroup_image, try splitOptIn("1")).?.ptr == &subgroup_image);
    try testing.expect(bundleSplit(null, try splitOptIn("1")) == null);
}
