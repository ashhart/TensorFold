//! gdn_split -DSUBGROUP_FOLD policy: capability check, TF_VULKAN_GDN_SPLIT_SG opt-in and the bundle gate.

const std = @import("std");
const c = @import("vk");
const Features = @import("device.zig").Features;
const environment = @import("sys").environment;

/// gdn_split -DSUBGROUP_FOLD needs compute-stage shuffle ops and its 32-lane workgroup run as one 32-lane subgroup.
pub fn splitFolds(features: Features, v11: c.VkPhysicalDeviceVulkan11Properties, v13: c.VkPhysicalDeviceVulkan13Properties) bool {
    return foldsExact32(.{
        .compute = v11.subgroupSupportedStages & c.VK_SHADER_STAGE_COMPUTE_BIT != 0,
        .shuffle = v11.subgroupSupportedOperations & c.VK_SUBGROUP_FEATURE_SHUFFLE_BIT != 0,
        .pinned = @import("dispatch.zig").requiredSubgroupSize(features, v13, .{ 32, 1, 1 }),
        .default = v11.subgroupSize,
        .min = v13.minSubgroupSize,
        .max = v13.maxSubgroupSize,
    });
}

/// The subgroup facts `splitFolds` reads, as numbers; min and max are 0 where the device reports no range.
pub const Widths = struct { compute: bool, shuffle: bool, pinned: ?u32, default: u32, min: u32, max: u32 };

/// Exactly 32 lanes: the pipeline pins 32, or 32 is the device's only width; wider, narrower and varying widths fail.
pub fn foldsExact32(w: Widths) bool {
    if (!w.compute or !w.shuffle) return false;
    if (w.pinned) |lanes| return lanes == 32;
    if (w.min != 0 or w.max != 0) return w.min == 32 and w.max == 32 and w.default == 32;
    return w.default == 32;
}

/// The split image init builds: the fold only when admitted and published, else the original tree.
pub fn splitImage(admitted: bool, sg: ?[]align(4) const u8, tree: []align(4) const u8) []align(4) const u8 {
    return if (admitted) sg orelse tree else tree;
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
    v11.subgroupSize = 64;
    v13.minSubgroupSize = 64;
    v13.maxSubgroupSize = 64;
    try testing.expect(!splitFolds(.{}, v11, v13));
    v11.subgroupSize = 32;
    v13.minSubgroupSize = 16;
    try testing.expect(!splitFolds(.{}, v11, v13));
    v13.minSubgroupSize = 32;
    v13.maxSubgroupSize = 32;
    try testing.expect(splitFolds(.{}, v11, v13));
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
