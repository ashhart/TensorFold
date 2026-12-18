//! Recording Vulkan failures with resource events observed while a submission remains outstanding.
const std = @import("std");
const gpu = @import("gpu.zig");
const vk = @import("vk.zig");
pub const Mock = struct {
    pub var begin_fails = false;
    pub var reset_fails = false;
    pub var submit_fails = false;
    pub var submit_uncertain = false;
    pub var wait_fails = false;
    pub var outstanding = false;
    pub var early_release = false;
    pub var destroys: usize = 0;
    pub var frees: usize = 0;
    pub var unmaps: usize = 0;
    pub var fills: usize = 0;
    pub var submits: usize = 0;
    pub var creates: usize = 0;
    pub var destroyed: u64 = 0; // bit handle / 10, for handles from `create`
    pub var destroyed_early: u64 = 0;
    var last_size: usize = 0;
    var storage: []u8 = &.{};
    pub fn init(a: std.mem.Allocator, bytes: []u8) gpu.Context {
        begin_fails = false;
        reset_fails = false;
        submit_fails = false;
        submit_uncertain = false;
        wait_fails = false;
        outstanding = false;
        early_release = false;
        destroys = 0;
        frees = 0;
        unmaps = 0;
        fills = 0;
        submits = 0;
        creates = 0;
        destroyed = 0;
        destroyed_early = 0;
        storage = bytes;
        var ctx: gpu.Context = .{ .a = a, .loader = undefined, .instance = @ptrFromInt(1), .inst = undefined, .phys = @ptrFromInt(2), .device = @ptrFromInt(3), .dev = undefined, .compute_queue = @ptrFromInt(4) };
        for (&ctx.cmd_buffers, 0..) |*cb, i| cb.* = @ptrFromInt(100 + i);
        ctx.has_sync2 = true;
        ctx.mem_props.memoryTypeCount = 2;
        ctx.mem_props.memoryTypes[0].propertyFlags = vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        ctx.mem_props.memoryTypes[1].propertyFlags = vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        ctx.caps.device_local_bytes = 1 << 30;
        ctx.caps.max_alloc_bytes = 1 << 30;
        ctx.dev.resetCommandPool = resetPool;
        ctx.dev.beginCommandBuffer = beginCb;
        ctx.dev.endCommandBuffer = endCb;
        ctx.dev.cmdPipelineBarrier2 = barrier;
        ctx.dev.cmdCopyBuffer = copy;
        ctx.dev.cmdFillBuffer = fill;
        ctx.dev.queueSubmit2 = submit;
        ctx.dev.waitSemaphores = wait;
        ctx.dev.deviceWaitIdle = idle;
        ctx.dev.destroyBuffer = destroy;
        ctx.dev.unmapMemory = unmap;
        ctx.dev.freeMemory = free;
        ctx.dev.createBuffer = create;
        ctx.dev.getBufferMemoryRequirements = requirements;
        ctx.dev.allocateMemory = allocate;
        ctx.dev.bindBufferMemory = bind;
        ctx.dev.mapMemory = map;
        ctx.dev.getBufferDeviceAddress = address;
        return ctx;
    }
    pub fn cleanup(ctx: *gpu.Context) !void {
        wait_fails = false;
        try ctx.waitIdle();
        if (comptime @hasField(gpu.Context, "dma_buffers")) ctx.dma_buffers.deinit(ctx.a);
    }
    fn resetPool(_: vk.VkDevice, _: vk.VkCommandPool, _: vk.VkFlags) callconv(vk.VKAPI_CALL) vk.VkResult {
        return if (reset_fails) vk.VK_ERROR_DEVICE_LOST else vk.VK_SUCCESS;
    }
    fn beginCb(_: vk.VkCommandBuffer, _: *const vk.VkCommandBufferBeginInfo) callconv(vk.VKAPI_CALL) vk.VkResult {
        return if (begin_fails) vk.VK_ERROR_DEVICE_LOST else vk.VK_SUCCESS;
    }
    fn endCb(_: vk.VkCommandBuffer) callconv(vk.VKAPI_CALL) vk.VkResult {
        return vk.VK_SUCCESS;
    }
    fn barrier(_: vk.VkCommandBuffer, _: *const vk.VkDependencyInfo) callconv(vk.VKAPI_CALL) void {}
    fn copy(_: vk.VkCommandBuffer, _: vk.VkBuffer, _: vk.VkBuffer, _: u32, _: [*]const vk.VkBufferCopy) callconv(vk.VKAPI_CALL) void {}
    fn fill(_: vk.VkCommandBuffer, _: vk.VkBuffer, _: u64, _: u64, _: u32) callconv(vk.VKAPI_CALL) void {
        fills += 1;
    }
    fn submit(_: vk.VkQueue, _: u32, _: [*]const vk.VkSubmitInfo2, _: vk.VkFence) callconv(vk.VKAPI_CALL) vk.VkResult {
        if (submit_fails) {
            outstanding = submit_uncertain;
            return vk.VK_ERROR_DEVICE_LOST;
        }
        submits += 1;
        outstanding = true;
        return vk.VK_SUCCESS;
    }
    fn wait(_: vk.VkDevice, _: *const vk.VkSemaphoreWaitInfo, _: u64) callconv(vk.VKAPI_CALL) vk.VkResult {
        if (wait_fails) return vk.VK_TIMEOUT;
        outstanding = false;
        return vk.VK_SUCCESS;
    }
    fn idle(_: vk.VkDevice) callconv(vk.VKAPI_CALL) vk.VkResult {
        if (wait_fails) return vk.VK_TIMEOUT;
        outstanding = false;
        return vk.VK_SUCCESS;
    }
    fn destroy(_: vk.VkDevice, buffer: vk.VkBuffer, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {
        early_release = early_release or outstanding;
        destroys += 1;
        const bit: u64 = if (buffer / 10 < 64) @as(u64, 1) << @intCast(buffer / 10) else 0;
        destroyed |= bit;
        if (outstanding) destroyed_early |= bit;
    }
    fn unmap(_: vk.VkDevice, _: vk.VkDeviceMemory) callconv(vk.VKAPI_CALL) void {
        early_release = early_release or outstanding;
        unmaps += 1;
    }
    fn free(_: vk.VkDevice, _: vk.VkDeviceMemory, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {
        early_release = early_release or outstanding;
        frees += 1;
    }
    fn create(_: vk.VkDevice, info: *const vk.VkBufferCreateInfo, _: ?*const anyopaque, out: *vk.VkBuffer) callconv(vk.VKAPI_CALL) vk.VkResult {
        creates += 1;
        last_size = @intCast(info.size);
        out.* = @intCast(10 * creates);
        return vk.VK_SUCCESS;
    }
    fn requirements(_: vk.VkDevice, _: vk.VkBuffer, out: *vk.VkMemoryRequirements) callconv(vk.VKAPI_CALL) void {
        out.* = .{ .size = last_size, .alignment = 4096, .memoryTypeBits = 3 };
    }
    fn allocate(_: vk.VkDevice, info: *const vk.VkMemoryAllocateInfo, _: ?*const anyopaque, out: *vk.VkDeviceMemory) callconv(vk.VKAPI_CALL) vk.VkResult {
        out.* = 100 + info.memoryTypeIndex;
        return vk.VK_SUCCESS;
    }
    fn bind(_: vk.VkDevice, _: vk.VkBuffer, _: vk.VkDeviceMemory, _: u64) callconv(vk.VKAPI_CALL) vk.VkResult {
        return vk.VK_SUCCESS;
    }
    fn map(_: vk.VkDevice, _: vk.VkDeviceMemory, _: u64, _: u64, _: vk.VkFlags, out: *?*anyopaque) callconv(vk.VKAPI_CALL) vk.VkResult {
        out.* = storage.ptr;
        return vk.VK_SUCCESS;
    }
    fn address(_: vk.VkDevice, _: *const vk.VkBufferDeviceAddressInfo) callconv(vk.VKAPI_CALL) vk.VkDeviceAddress {
        return 4096;
    }
};
