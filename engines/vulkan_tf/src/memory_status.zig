//! Device memory the driver reports free (VK_EXT_memory_budget): the loads' and growths' checks compare against it.
const std = @import("std");
const vk = @import("vk.zig");

/// Free bytes across the device-local heaps: each heap's budget (at most its size) less its usage, saturating.
pub fn freeDeviceBytes(props: *const vk.VkPhysicalDeviceMemoryProperties, budget: []const u64, usage: []const u64) u64 {
    var free: u64 = 0;
    for (0..props.memoryHeapCount) |i| {
        if (props.memoryHeaps[i].flags & vk.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT == 0) continue;
        free +|= @min(props.memoryHeaps[i].size, budget[i]) -| usage[i];
    }
    return free;
}

test "device budget counts local heaps once, excludes host heaps and saturates overuse" {
    var props = vk.VkPhysicalDeviceMemoryProperties{};
    props.memoryHeapCount = 3;
    props.memoryHeaps[0] = .{ .size = 1000, .flags = vk.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT };
    props.memoryHeaps[1] = .{ .size = 9000, .flags = 0 };
    props.memoryHeaps[2] = .{ .size = 500, .flags = vk.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT };
    try std.testing.expectEqual(@as(u64, 300), freeDeviceBytes(&props, &.{ 800, 9000, 900 }, &.{ 500, 0, 600 }));
}
