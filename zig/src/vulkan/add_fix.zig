//! TF_VULKAN_BF16_ADD_FIX: which binary_vec image the bf16 residual add runs; pure, so host-tested without a driver.
const std = @import("std");
const environment = @import("sys").environment;

/// The four bf16 add images: main's add and the corrected add, each plain and with DenormPreserve.
pub const Images = struct {
    main: []align(4) const u8,
    main_preserve: []align(4) const u8,
    fix: []align(4) const u8,
    fix_preserve: []align(4) const u8,
};

/// Unset or 0 keeps main's bf16 add, 1 selects the corrected one; blank or any other text is refused by name.
pub fn enabled(raw: ?[]const u8) error{InvalidEnvironment}!bool {
    return environment.value(bool, "TF_VULKAN_BF16_ADD_FIX", raw, false);
}

/// The process's setting, read once by the add loader.
pub fn fromProcess() error{InvalidEnvironment}!bool {
    return enabled(environment.rawText("TF_VULKAN_BF16_ADD_FIX"));
}

/// The corrected arithmetic only when `fix`; DenormPreserve wherever the device declares it, as on main.
pub fn image(images: Images, fix: bool, preserve: bool) []align(4) const u8 {
    if (fix) return if (preserve) images.fix_preserve else images.fix;
    return if (preserve) images.main_preserve else images.main;
}

const testing = std.testing;

test "TF_VULKAN_BF16_ADD_FIX: unset and 0 keep main's add, 1 opts in, malformed text is refused" {
    try testing.expect(!try enabled(null));
    try testing.expect(!try enabled("0"));
    try testing.expect(try enabled("1"));
    for ([_][]const u8{ "", " ", "2", "true", "on", "yes", "01", " 1", "1\n", "-1", "typo" }) |raw|
        try testing.expectError(error.InvalidEnvironment, enabled(raw));
}

test "TF_VULKAN_BF16_ADD_FIX: a refusal names the setting, the value and the accepted forms" {
    const why = try environment.describe(testing.allocator, "TF_VULKAN_BF16_ADD_FIX", "2");
    defer testing.allocator.free(why);
    try testing.expect(std.mem.indexOf(u8, why, "TF_VULKAN_BF16_ADD_FIX=\"2\"") != null);
    try testing.expect(std.mem.indexOf(u8, why, environment.rule("TF_VULKAN_BF16_ADD_FIX").forms) != null);
}

test "the add loader takes main's images unless the flag is 1, and DenormPreserve follows the device either way" {
    const words = [4][1]u32{ .{1}, .{2}, .{3}, .{4} };
    const set: Images = .{
        .main = std.mem.sliceAsBytes(&words[0]),
        .main_preserve = std.mem.sliceAsBytes(&words[1]),
        .fix = std.mem.sliceAsBytes(&words[2]),
        .fix_preserve = std.mem.sliceAsBytes(&words[3]),
    };
    // Absent and 0 select exactly the images main selected, by identity.
    for ([_]?[]const u8{ null, "0" }) |raw| {
        const fix = try enabled(raw);
        try testing.expectEqual(set.main.ptr, image(set, fix, false).ptr);
        try testing.expectEqual(set.main_preserve.ptr, image(set, fix, true).ptr);
    }
    const on = try enabled("1");
    try testing.expectEqual(set.fix.ptr, image(set, on, false).ptr);
    try testing.expectEqual(set.fix_preserve.ptr, image(set, on, true).ptr);
}
