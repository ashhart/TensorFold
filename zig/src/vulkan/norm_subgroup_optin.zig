//! TF_VULKAN_NORM_SUBGROUP: whether the six production norm pipelines may pick
//! the two-level subgroup fold; pure, so host-tested without a driver.
const std = @import("std");
const environment = @import("sys").environment;

/// Unset or 0 keeps every norm on the ordered tree fold, 1 admits the subgroup
/// fold wherever `subgroup.shuffle32` admits the device; blank or any other
/// text is refused by name.
pub fn enabled(raw: ?[]const u8) error{InvalidEnvironment}!bool {
    return environment.value(bool, "TF_VULKAN_NORM_SUBGROUP", raw, false);
}

/// The process's setting, read once by each norm pipeline set's init.
pub fn fromProcess() error{InvalidEnvironment}!bool {
    return enabled(environment.rawText("TF_VULKAN_NORM_SUBGROUP"));
}

const testing = std.testing;

test "TF_VULKAN_NORM_SUBGROUP: unset and 0 keep the tree, 1 admits the subgroup check, malformed text is refused" {
    try testing.expect(!try enabled(null));
    try testing.expect(!try enabled("0"));
    try testing.expect(try enabled("1"));
    for ([_][]const u8{ "", " ", "2", "true", "on", "yes", "01", " 1", "1\n", "-1", "typo" }) |raw|
        try testing.expectError(error.InvalidEnvironment, enabled(raw));
}

test "TF_VULKAN_NORM_SUBGROUP: a refusal names the setting, the value and the accepted forms" {
    const why = try environment.describe(testing.allocator, "TF_VULKAN_NORM_SUBGROUP", "2");
    defer testing.allocator.free(why);
    try testing.expect(std.mem.indexOf(u8, why, "TF_VULKAN_NORM_SUBGROUP=\"2\"") != null);
    try testing.expect(std.mem.indexOf(u8, why, environment.rule("TF_VULKAN_NORM_SUBGROUP").forms) != null);
}
