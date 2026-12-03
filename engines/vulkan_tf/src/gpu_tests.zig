//! gpu implementation.
const std = @import("std");
const vk = @import("vk.zig");
const module_owner = @import("gpu.zig");
const Buffer = module_owner.Buffer;
const Context = module_owner.Context;
const DeviceCaps = module_owner.DeviceCaps;
const Encoder = module_owner.Encoder;
const PushSlots = module_owner.PushSlots;
test "device caps atomic float32 add defaults false" {
    const caps = DeviceCaps{};
    try std.testing.expect(!caps.has_atomic_float32_add);
}

test "indirect compute dispatch api and buffer usage flags" {
    try std.testing.expectEqual(@as(vk.VkBufferUsageFlags, 0x100), vk.VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT);
    try std.testing.expectEqual(@as(vk.VkPipelineStageFlags, 0x2), vk.VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT);
    try std.testing.expectEqual(@as(vk.VkAccessFlags, 0x1), vk.VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
    try std.testing.expect(@hasField(vk.DeviceDispatch, "cmdDispatchIndirect"));
    try std.testing.expect(@hasDecl(Encoder, "indirectBarrier"));
    try std.testing.expect(@hasDecl(Encoder, "dispatchIndirect"));
    const expected_usage: vk.VkBufferUsageFlags =
        vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
        vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
        vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT |
        vk.VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
        vk.VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    try std.testing.expectEqual(expected_usage, Context.default_buffer_usage);
}

test "encoder indirect barrier and dispatchIndirect behavior" {
    const Mock = struct {
        var push_count: u32 = 0;
        var last_push_layout: vk.VkPipelineLayout = 0;
        var last_push_stage: vk.VkShaderStageFlags = 0;
        var last_push_size: u32 = 0;
        var last_push_slot0: u64 = 0;
        var dispatch_count: u32 = 0;
        var last_buf: vk.VkBuffer = 0;
        var last_off: vk.VkDeviceSize = 0;
        var push_before_dispatch: bool = false;
        var b1_count: u32 = 0;
        var b1_src_stage: vk.VkPipelineStageFlags = 0;
        var b1_dst_stage: vk.VkPipelineStageFlags = 0;
        var b1_src_access: vk.VkAccessFlags = 0;
        var b1_dst_access: vk.VkAccessFlags = 0;
        var b2_count: u32 = 0;
        var b2_src_stage: vk.VkPipelineStageFlags2 = 0;
        var b2_dst_stage: vk.VkPipelineStageFlags2 = 0;
        var b2_src_access: vk.VkAccessFlags2 = 0;
        var b2_dst_access: vk.VkAccessFlags2 = 0;
        fn reset() void {
            push_count = 0;
            last_push_layout = 0;
            last_push_stage = 0;
            last_push_size = 0;
            last_push_slot0 = 0;
            dispatch_count = 0;
            last_buf = 0;
            last_off = 0;
            push_before_dispatch = false;
            b1_count = 0;
            b1_src_stage = 0;
            b1_dst_stage = 0;
            b1_src_access = 0;
            b1_dst_access = 0;
            b2_count = 0;
            b2_src_stage = 0;
            b2_dst_stage = 0;
            b2_src_access = 0;
            b2_dst_access = 0;
        }
        fn pushConstants(_: vk.VkCommandBuffer, layout: vk.VkPipelineLayout, stage: vk.VkShaderStageFlags, _: u32, size: u32, data: *const anyopaque) callconv(vk.VKAPI_CALL) void {
            push_count += 1;
            last_push_layout = layout;
            last_push_stage = stage;
            last_push_size = size;
            const slots: *const PushSlots = @ptrCast(@alignCast(data));
            last_push_slot0 = slots.addrs[0];
        }
        fn dispatchIndirect(_: vk.VkCommandBuffer, buf: vk.VkBuffer, off: vk.VkDeviceSize) callconv(vk.VKAPI_CALL) void {
            if (dispatch_count == 0) push_before_dispatch = (push_count == 1);
            dispatch_count += 1;
            last_buf = buf;
            last_off = off;
        }
        fn barrier1(
            _: vk.VkCommandBuffer,
            src_stage: vk.VkPipelineStageFlags,
            dst_stage: vk.VkPipelineStageFlags,
            _: vk.VkDependencyFlags,
            mb_count: u32,
            mbs: ?[*]const vk.VkMemoryBarrier,
            _: u32,
            _: ?*const anyopaque,
            _: u32,
            _: ?*const anyopaque,
        ) callconv(vk.VKAPI_CALL) void {
            b1_count += 1;
            b1_src_stage = src_stage;
            b1_dst_stage = dst_stage;
            if (mb_count > 0 and mbs != null) {
                b1_src_access = mbs.?[0].srcAccessMask;
                b1_dst_access = mbs.?[0].dstAccessMask;
            }
        }
        fn barrier2(_: vk.VkCommandBuffer, dep: *const vk.VkDependencyInfo) callconv(vk.VKAPI_CALL) void {
            b2_count += 1;
            if (dep.memoryBarrierCount > 0 and dep.pMemoryBarriers != null) {
                const mb = dep.pMemoryBarriers.?[0];
                b2_src_stage = mb.srcStageMask;
                b2_dst_stage = mb.dstStageMask;
                b2_src_access = mb.srcAccessMask;
                b2_dst_access = mb.dstAccessMask;
            }
        }
    };
    Mock.reset();
    var ctx: Context = undefined;
    ctx.has_sync2 = false;
    ctx.pipeline_layout = 0x77;
    ctx.stats = .{};
    ctx.dev.cmdPushConstants = &Mock.pushConstants;
    ctx.dev.cmdDispatchIndirect = &Mock.dispatchIndirect;
    ctx.dev.cmdPipelineBarrier = &Mock.barrier1;
    ctx.dev.cmdPipelineBarrier2 = &Mock.barrier2;
    var dummy_cmd: u8 = 0;
    var enc = Encoder{
        .ctx = &ctx,
        .cmd = @ptrCast(&dummy_cmd),
    };
    // Sync1 indirectBarrier runs even when dirty is false and clears dirty.
    enc.indirectBarrier();
    try std.testing.expectEqual(@as(u32, 1), Mock.b1_count);
    try std.testing.expectEqual(@as(u32, 0), Mock.b2_count);
    try std.testing.expectEqual(vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, Mock.b1_src_stage);
    try std.testing.expectEqual(vk.VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, Mock.b1_dst_stage);
    try std.testing.expectEqual(vk.VK_ACCESS_SHADER_WRITE_BIT, Mock.b1_src_access);
    try std.testing.expectEqual(vk.VK_ACCESS_INDIRECT_COMMAND_READ_BIT | vk.VK_ACCESS_SHADER_READ_BIT | vk.VK_ACCESS_SHADER_WRITE_BIT, Mock.b1_dst_access);
    try std.testing.expectEqual(@as(u32, 1), ctx.stats.barriers);
    try std.testing.expect(!enc.dirty);
    // dispatchIndirect flushes dirty push constants and marks encoder dirty.
    enc.setU64(0x12345678, 0);
    const ind_buf = Buffer{ .handle = 0xABCD, .len = 64 };
    enc.dispatchIndirect(ind_buf, 16);
    try std.testing.expect(Mock.push_before_dispatch);
    try std.testing.expectEqual(@as(u32, 1), Mock.push_count);
    try std.testing.expectEqual(@as(vk.VkPipelineLayout, 0x77), Mock.last_push_layout);
    try std.testing.expectEqual(vk.VK_SHADER_STAGE_COMPUTE_BIT, Mock.last_push_stage);
    try std.testing.expectEqual(@as(u32, @sizeOf(PushSlots)), Mock.last_push_size);
    try std.testing.expectEqual(@as(u64, 0x12345678), Mock.last_push_slot0);
    try std.testing.expectEqual(@as(u32, 1), Mock.dispatch_count);
    try std.testing.expectEqual(@as(vk.VkBuffer, 0xABCD), Mock.last_buf);
    try std.testing.expectEqual(@as(vk.VkDeviceSize, 16), Mock.last_off);
    try std.testing.expectEqual(@as(u32, 1), ctx.stats.dispatches);
    try std.testing.expect(!enc.slots_dirty);
    try std.testing.expect(enc.dirty);
    // Second dispatchIndirect with clean slots skips redundant push constants.
    enc.dispatchIndirect(ind_buf, 32);
    try std.testing.expectEqual(@as(u32, 1), Mock.push_count);
    try std.testing.expectEqual(@as(u32, 2), Mock.dispatch_count);
    try std.testing.expectEqual(@as(vk.VkDeviceSize, 32), Mock.last_off);
    try std.testing.expectEqual(@as(u32, 2), ctx.stats.dispatches);
    // Sync2 indirectBarrier emits matching VkMemoryBarrier2 flags and clears dirty.
    ctx.has_sync2 = true;
    enc.indirectBarrier();
    try std.testing.expectEqual(@as(u32, 1), Mock.b2_count);
    try std.testing.expectEqual(vk.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, Mock.b2_src_stage);
    try std.testing.expectEqual(vk.VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | vk.VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, Mock.b2_dst_stage);
    try std.testing.expectEqual(vk.VK_ACCESS_2_SHADER_WRITE_BIT, Mock.b2_src_access);
    try std.testing.expectEqual(vk.VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | vk.VK_ACCESS_2_SHADER_READ_BIT | vk.VK_ACCESS_2_SHADER_WRITE_BIT, Mock.b2_dst_access);
    try std.testing.expectEqual(@as(u32, 2), ctx.stats.barriers);
    try std.testing.expect(!enc.dirty);
}

test "primeCommandPool lifecycle and Encoder failed-state dispatch guard" {
    const Mock = struct {
        var reset_count: u32 = 0;
        var begin_count: u32 = 0;
        var end_count: u32 = 0;
        var submit2_count: u32 = 0;
        var wait_count: u32 = 0;
        var host_barrier_count: u32 = 0;
        var dispatch_count: u32 = 0;
        var push_count: u32 = 0;
        var bind_count: u32 = 0;
        var fail_begin: bool = false;
        fn initState() void {
            reset_count = 0;
            begin_count = 0;
            end_count = 0;
            submit2_count = 0;
            wait_count = 0;
            host_barrier_count = 0;
            dispatch_count = 0;
            push_count = 0;
            bind_count = 0;
            fail_begin = false;
        }
        fn resetPool(_: vk.VkDevice, _: vk.VkCommandPool, _: vk.VkFlags) callconv(vk.VKAPI_CALL) vk.VkResult {
            reset_count += 1;
            return vk.VK_SUCCESS;
        }
        fn beginCb(_: vk.VkCommandBuffer, _: *const vk.VkCommandBufferBeginInfo) callconv(vk.VKAPI_CALL) vk.VkResult {
            begin_count += 1;
            return if (fail_begin) vk.VK_ERROR_OUT_OF_HOST_MEMORY else vk.VK_SUCCESS;
        }
        fn endCb(_: vk.VkCommandBuffer) callconv(vk.VKAPI_CALL) vk.VkResult {
            end_count += 1;
            return vk.VK_SUCCESS;
        }
        fn submit2(_: vk.VkQueue, _: u32, _: [*]const vk.VkSubmitInfo2, _: vk.VkFence) callconv(vk.VKAPI_CALL) vk.VkResult {
            submit2_count += 1;
            return vk.VK_SUCCESS;
        }
        fn waitSem(_: vk.VkDevice, _: *const vk.VkSemaphoreWaitInfo, _: u64) callconv(vk.VKAPI_CALL) vk.VkResult {
            wait_count += 1;
            return vk.VK_SUCCESS;
        }
        fn barrier2(_: vk.VkCommandBuffer, dep: *const vk.VkDependencyInfo) callconv(vk.VKAPI_CALL) void {
            if (dep.memoryBarrierCount == 1) {
                const mb = dep.pMemoryBarriers.?[0];
                if ((mb.dstStageMask & vk.VK_PIPELINE_STAGE_2_HOST_BIT) != 0 and
                    (mb.dstAccessMask & vk.VK_ACCESS_2_HOST_READ_BIT) != 0)
                {
                    host_barrier_count += 1;
                }
            }
        }
        fn bindPipe(_: vk.VkCommandBuffer, _: i32, _: vk.VkPipeline) callconv(vk.VKAPI_CALL) void {
            bind_count += 1;
        }
        fn pushConst(_: vk.VkCommandBuffer, _: vk.VkPipelineLayout, _: vk.VkShaderStageFlags, _: u32, _: u32, _: *const anyopaque) callconv(vk.VKAPI_CALL) void {
            push_count += 1;
        }
        fn dispatch(_: vk.VkCommandBuffer, _: u32, _: u32, _: u32) callconv(vk.VKAPI_CALL) void {
            dispatch_count += 1;
        }
    };
    Mock.initState();
    var dummy_dev: u8 = 0;
    var dummy_q: u8 = 0;
    var dummy_cbs: [Context.max_cmd_buffers]u8 = @splat(0);
    var ctx: Context = undefined;
    ctx.device = @ptrCast(&dummy_dev);
    ctx.compute_queue = @ptrCast(&dummy_q);
    ctx.cmd_pool = 0x1111;
    for (0..Context.max_cmd_buffers) |i| ctx.cmd_buffers[i] = @ptrCast(&dummy_cbs[i]);
    ctx.cmd_used = 0;
    ctx.pipeline_layout = 0x2222;
    ctx.timeline_sem = 0x3333;
    ctx.tick = 0;
    ctx.waited_tick = 0;
    ctx.sparse_tick = 0;
    ctx.queries_dirty = false;
    ctx.queries_need_cmd_reset = false;
    ctx.has_sync2 = true;
    ctx.has_host_query_reset = true;
    ctx.constants_bump = 0;
    ctx.stats = .{};
    ctx.dev.resetCommandPool = &Mock.resetPool;
    ctx.dev.beginCommandBuffer = &Mock.beginCb;
    ctx.dev.endCommandBuffer = &Mock.endCb;
    ctx.dev.queueSubmit2 = &Mock.submit2;
    ctx.dev.cmdPipelineBarrier2 = &Mock.barrier2;
    ctx.dev.waitSemaphores = &Mock.waitSem;
    ctx.dev.cmdBindPipeline = &Mock.bindPipe;
    ctx.dev.cmdPushConstants = &Mock.pushConst;
    ctx.dev.cmdDispatch = &Mock.dispatch;
    try ctx.primeCommandPool();
    try std.testing.expectEqual(@as(u32, 2), Mock.reset_count);
    try std.testing.expectEqual(@as(u32, 1), Mock.begin_count);
    try std.testing.expectEqual(@as(u32, 1), Mock.end_count);
    try std.testing.expectEqual(@as(u32, 1), Mock.submit2_count);
    try std.testing.expectEqual(@as(u32, 1), Mock.wait_count);
    try std.testing.expectEqual(@as(u32, 1), Mock.host_barrier_count);
    try std.testing.expectEqual(@as(u64, 1), ctx.tick);
    try std.testing.expectEqual(@as(u64, 1), ctx.waited_tick);
    try std.testing.expectEqual(@as(usize, 0), ctx.cmd_used);
    try std.testing.expectEqual(@as(u32, 0), ctx.stats.command_buffers);
    // First beginCommandBuffer after prime does not redundantly reset an already-fresh pool.
    const cb1 = ctx.beginCommandBuffer();
    try std.testing.expect(!cb1.failed);
    try std.testing.expectEqual(@as(u32, 2), Mock.reset_count);
    var enc1 = cb1.beginCompute();
    enc1.setPipeline(.{ .handle = 0x4444 });
    enc1.dispatchGroups(1, 1, 1);
    try std.testing.expectEqual(@as(u32, 1), Mock.bind_count);
    try std.testing.expectEqual(@as(u32, 1), Mock.dispatch_count);
    try cb1.commit();
    try ctx.waitIdle();
    // Next beginCommandBuffer after a completed submit resets the pool cleanly.
    const cb2 = ctx.beginCommandBuffer();
    try std.testing.expect(!cb2.failed);
    try std.testing.expectEqual(@as(u32, 3), Mock.reset_count);
    var enc2 = cb2.beginCompute();
    enc2.setPipeline(.{ .handle = vk.VK_NULL_HANDLE });
    enc2.dispatchGroups(1, 1, 1);
    try std.testing.expect(enc2.failed);
    try std.testing.expectEqual(@as(u32, 1), Mock.dispatch_count);
    // Failed beginCommandBuffer prevents Encoder from invoking vkCmdDispatch.
    Mock.fail_begin = true;
    const cb3 = ctx.beginCommandBuffer();
    try std.testing.expect(cb3.failed);
    var enc3 = cb3.beginCompute();
    enc3.setPipeline(.{ .handle = 0x5555 });
    enc3.dispatchGroups(1, 1, 1);
    try std.testing.expectEqual(@as(u32, 1), Mock.dispatch_count);
}
