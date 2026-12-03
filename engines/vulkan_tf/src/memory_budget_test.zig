//! The driver's free-bytes query through the real Context and dispatch table, with a fake physical-device query.
const std = @import("std");
const gpu = @import("gpu.zig");
const vk = @import("vk.zig");
const vram = @import("vram.zig");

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

test "the load check reads the driver's free bytes through VK_EXT_memory_budget, and none without it" {
    var ctx: gpu.Context = undefined;
    ctx.phys = @ptrFromInt(1);
    ctx.caps = .{ .has_memory_budget = true, .device_local_bytes = 16000 };
    ctx.inst = undefined;
    ctx.inst.getPhysicalDeviceMemoryProperties2 = query;
    queries = 0;
    const free = ctx.freeDeviceBytes();
    try std.testing.expectEqual(@as(?u64, 1500), free);
    try std.testing.expectEqual(@as(usize, 1), queries);
    try std.testing.expect(correct_chain);
    // the refusal uses the smaller of the driver's free bytes and the heap less the reserve
    try std.testing.expect(vram.check(1501, 16000, 0, free) != null);
    try std.testing.expect(vram.check(1500, 16000, 0, free) == null);
    ctx.caps.has_memory_budget = false;
    try std.testing.expect(ctx.freeDeviceBytes() == null);
    try std.testing.expectEqual(@as(usize, 1), queries); // no extension: no query
    try std.testing.expect(vram.check(1501, 16000, 0, null) == null); // and the heap less the reserve still rules
}

fn failCreate(_: vk.VkDevice, _: *const vk.VkBufferCreateInfo, _: ?*const anyopaque, _: *vk.VkBuffer) callconv(vk.VKAPI_CALL) vk.VkResult {
    return vk.VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

test "a device buffer the driver refuses as out of memory is recorded with its bytes and the request's context" {
    var ctx: gpu.Context = undefined;
    ctx.device = @ptrFromInt(1);
    ctx.caps = .{};
    ctx.dev = undefined;
    ctx.dev.createBuffer = failCreate;
    ctx.requested_context = 37908;
    ctx.last_memory_failure = null;
    try std.testing.expectError(error.AllocFailed, ctx.allocDeviceBuffer(4097)); // callers see the same error
    try std.testing.expectEqual(@as(u64, 4112), ctx.last_memory_failure.?.needed); // aligned to 16
    try std.testing.expectEqual(@as(u32, 37908), ctx.last_memory_failure.?.context);
    try std.testing.expect(ctx.last_memory_failure.?.free == null); // no VK_EXT_memory_budget
}
