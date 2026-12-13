//! Command pool priming and the encoder failed-state guard, on a mock device.
const gpu = @import("gpu.zig");
const std = @import("std");
const vk = @import("vk.zig");
const Context = gpu.Context;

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
    ctx.a = std.testing.allocator;
    ctx.dma_buffers = .empty;
    ctx.uncertain_submission = false;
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
