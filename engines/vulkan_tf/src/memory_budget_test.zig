//! A fake physical-device query tests the actual Context preflight without a device.
const std = @import("std");
const gpu = @import("gpu.zig");
const vk = @import("vk.zig");
var queries: usize = 0;
var correct_chain: bool = false;
fn query(_: vk.VkPhysicalDevice, props: *vk.VkPhysicalDeviceMemoryProperties2) callconv(vk.VKAPI_CALL) void {
    queries += 1;
    const budget: *vk.VkPhysicalDeviceMemoryBudgetPropertiesEXT = @ptrCast(@alignCast(props.pNext.?));
    correct_chain = props.sType == 1000059006 and budget.sType == 1000237000;
    props.memoryProperties.memoryHeapCount = 1;
    props.memoryProperties.memoryHeaps[0] = .{ .size = 16000, .flags = vk.VK_MEMORY_HEAP_DEVICE_LOCAL_BIT };
    budget.heapBudget[0] = 14500;
    budget.heapUsage[0] = 13000;
}
fn failCreate(_: vk.VkDevice, _: *const vk.VkBufferCreateInfo, _: ?*const anyopaque, _: *vk.VkBuffer) callconv(vk.VKAPI_CALL) vk.VkResult {
    return vk.VK_ERROR_OUT_OF_DEVICE_MEMORY;
}
test "Inkling memory: actual load preflight queries free driver budget before any allocation" {
    var ctx: gpu.Context = undefined;
    ctx.phys = @ptrFromInt(1);
    ctx.caps = .{ .has_memory_budget = true, .device_local_bytes = 16000 };
    ctx.inst = undefined;
    ctx.inst.getPhysicalDeviceMemoryProperties2 = query;
    ctx.last_memory_failure = null;
    queries = 0;
    try std.testing.expectError(error.OutOfDeviceMemory, ctx.requireDeviceMemory(.load, 8192, 1501));
    try std.testing.expectEqual(@as(usize, 1), queries);
    try std.testing.expect(correct_chain);
    try std.testing.expectEqual(@as(u64, 1500), ctx.last_memory_failure.?.free.?);
    try std.testing.expectEqual(@as(u64, 1501), ctx.last_memory_failure.?.needed);
    try std.testing.expectEqual(@as(u32, 8192), ctx.last_memory_failure.?.context);
    ctx.last_memory_failure = null;
    try ctx.requireDeviceMemory(.load, 8192, 1500);
    try std.testing.expect(ctx.last_memory_failure == null);
    ctx.caps.has_memory_budget = false;
    try std.testing.expect(ctx.freeDeviceBytes() == null);
    try std.testing.expectEqual(@as(usize, 2), queries);
}
test "Inkling memory: actual Vulkan buffer OOM carries requested bytes and context" {
    var ctx: gpu.Context = undefined;
    ctx.device = @ptrFromInt(1);
    ctx.caps = .{};
    ctx.dev = undefined;
    ctx.dev.createBuffer = failCreate;
    ctx.requested_context = 37908;
    ctx.last_memory_failure = null;
    try std.testing.expectError(error.OutOfDeviceMemory, ctx.allocDeviceBuffer(4097));
    try std.testing.expectEqual(@as(u64, 4112), ctx.last_memory_failure.?.needed);
    try std.testing.expectEqual(@as(u32, 37908), ctx.last_memory_failure.?.context);
}
