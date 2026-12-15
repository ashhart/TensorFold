//! Host regressions for device_memory.allocBufferWithMemMask overflow, accounting, bounds, and cleanup order.
const std = @import("std");
const gpu = @import("gpu.zig");
const vk = @import("vk.zig");
const device_memory = @import("device_memory.zig");

const Op = enum { destroy_buf, unmap_mem, free_mem };

const MockState = struct {
    fail_map: bool = false,
    fail_bda: bool = false,
    req_size: u64 = 4096,
    mapped_backing: [64]u8 = @splat(0),
    ops: [8]Op = undefined,
    ops_len: usize = 0,

    fn push(self: *MockState, op: Op) void {
        if (self.ops_len < self.ops.len) {
            self.ops[self.ops_len] = op;
            self.ops_len += 1;
        }
    }
};

var mock: MockState = .{};

fn createBuffer(_: vk.VkDevice, _: *const vk.VkBufferCreateInfo, _: ?*const anyopaque, out: *vk.VkBuffer) callconv(vk.VKAPI_CALL) vk.VkResult {
    out.* = 101;
    return vk.VK_SUCCESS;
}

fn destroyBuffer(_: vk.VkDevice, _: vk.VkBuffer, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {
    mock.push(.destroy_buf);
}

fn getReqs(_: vk.VkDevice, _: vk.VkBuffer, out: *vk.VkMemoryRequirements) callconv(vk.VKAPI_CALL) void {
    out.* = .{ .size = mock.req_size, .alignment = 16, .memoryTypeBits = 0xFFFF_FFFF };
}

fn allocMemory(_: vk.VkDevice, _: *const vk.VkMemoryAllocateInfo, _: ?*const anyopaque, out: *vk.VkDeviceMemory) callconv(vk.VKAPI_CALL) vk.VkResult {
    out.* = 202;
    return vk.VK_SUCCESS;
}

fn freeMemory(_: vk.VkDevice, _: vk.VkDeviceMemory, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {
    mock.push(.free_mem);
}

fn bindMemory(_: vk.VkDevice, _: vk.VkBuffer, _: vk.VkDeviceMemory, _: vk.VkDeviceSize) callconv(vk.VKAPI_CALL) vk.VkResult {
    return vk.VK_SUCCESS;
}

fn mapMemory(_: vk.VkDevice, _: vk.VkDeviceMemory, _: vk.VkDeviceSize, _: vk.VkDeviceSize, _: u32, out: *?*anyopaque) callconv(vk.VKAPI_CALL) vk.VkResult {
    if (mock.fail_map) return vk.VK_ERROR_OUT_OF_HOST_MEMORY;
    out.* = @ptrCast(&mock.mapped_backing);
    return vk.VK_SUCCESS;
}

fn unmapMemory(_: vk.VkDevice, _: vk.VkDeviceMemory) callconv(vk.VKAPI_CALL) void {
    mock.push(.unmap_mem);
}

fn getBda(_: vk.VkDevice, _: *const vk.VkBufferDeviceAddressInfo) callconv(vk.VKAPI_CALL) vk.VkDeviceAddress {
    return if (mock.fail_bda) 0 else 0x1000_0000;
}

fn makeCtx() gpu.Context {
    mock = .{};
    var ctx: gpu.Context = undefined;
    ctx.a = std.testing.allocator;
    ctx.caps = .{};
    ctx.device_bytes_allocated = 0;
    ctx.last_memory_failure = null;
    ctx.requested_context = 0;
    ctx.mem_props = .{ .memoryTypeCount = 1 };
    ctx.mem_props.memoryTypes[0] = .{
        .propertyFlags = vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        .heapIndex = 0,
    };
    ctx.dev.createBuffer = createBuffer;
    ctx.dev.destroyBuffer = destroyBuffer;
    ctx.dev.getBufferMemoryRequirements = getReqs;
    ctx.dev.allocateMemory = allocMemory;
    ctx.dev.freeMemory = freeMemory;
    ctx.dev.bindBufferMemory = bindMemory;
    ctx.dev.mapMemory = mapMemory;
    ctx.dev.unmapMemory = unmapMemory;
    ctx.dev.getBufferDeviceAddress = getBda;
    return ctx;
}

fn pickZero(_: *const gpu.Context, _: u32, _: u32, _: u32, _: u32) ?u32 {
    return 0;
}

fn pickOob(_: *const gpu.Context, _: u32, _: u32, _: u32, _: u32) ?u32 {
    return 99;
}

test "device_memory: byte_len near maxInt(usize) refuses AllocFailed without overflow" {
    var ctx = makeCtx();
    try std.testing.expectError(
        error.AllocFailed,
        device_memory.allocBufferWithMemMask(&ctx, std.math.maxInt(usize) - 3, 0, 0, 0, 0xFFFF_FFFF, 0, pickZero),
    );
    try std.testing.expectEqual(@as(u64, 0), ctx.device_bytes_allocated);
    try std.testing.expectEqual(@as(usize, 0), mock.ops_len);
}

test "device_memory: mapMemory and BDA failures keep device_bytes_allocated exact and destroy buffer before freeing memory" {
    var ctx = makeCtx();
    mock.fail_map = true;
    try std.testing.expectError(
        error.MapFailed,
        device_memory.allocBufferWithMemMask(&ctx, 64, 0, 0, 0, 0xFFFF_FFFF, 0, pickZero),
    );
    try std.testing.expectEqual(@as(u64, 0), ctx.device_bytes_allocated);
    try std.testing.expectEqualSlices(Op, &.{ .destroy_buf, .free_mem }, mock.ops[0..mock.ops_len]);

    ctx = makeCtx();
    mock.fail_bda = true;
    try std.testing.expectError(
        error.AllocFailed,
        device_memory.allocBufferWithMemMask(&ctx, 64, 0, 0, 0, 0xFFFF_FFFF, 0, pickZero),
    );
    try std.testing.expectEqual(@as(u64, 0), ctx.device_bytes_allocated);
    try std.testing.expectEqualSlices(Op, &.{ .destroy_buf, .unmap_mem, .free_mem }, mock.ops[0..mock.ops_len]);
}

test "device_memory: out-of-range memory type index refuses AllocFailed and valid allocation accounts exact bytes" {
    var ctx = makeCtx();
    try std.testing.expectError(
        error.AllocFailed,
        device_memory.allocBufferWithMemMask(&ctx, 64, 0, 0, 0, 0xFFFF_FFFF, 0, pickOob),
    );
    try std.testing.expectEqual(@as(u64, 0), ctx.device_bytes_allocated);
    try std.testing.expectEqualSlices(Op, &.{.destroy_buf}, mock.ops[0..mock.ops_len]);

    ctx = makeCtx();
    const buf = try device_memory.allocBufferWithMemMask(&ctx, 64, 0, 0, 0, 0xFFFF_FFFF, 0, pickZero);
    try std.testing.expectEqual(@as(u64, 4096), ctx.device_bytes_allocated);
    try std.testing.expectEqual(@as(usize, 64), buf.len);
    try std.testing.expectEqual(@as(u64, 0x1000_0000), buf.gpu_addr);
    try std.testing.expectEqual(@as(usize, 0), mock.ops_len);
}
