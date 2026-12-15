//! Transfer operand lifetimes on a real gpu.Context without a device: frees wait for a confirmed tick.
const std = @import("std");
const gpu = @import("gpu.zig");
const vk = @import("vk.zig");
const dma = @import("gpu_dma_lifetime.zig");

var destroyed: [8]vk.VkBuffer = undefined;
var destroyed_len: usize = 0;
fn destroy(_: vk.VkDevice, buffer: vk.VkBuffer, _: ?*const anyopaque) callconv(vk.VKAPI_CALL) void {
    destroyed[destroyed_len] = buffer;
    destroyed_len += 1;
}

fn context() gpu.Context {
    var ctx: gpu.Context = undefined;
    ctx.a = std.testing.allocator;
    ctx.dma_buffers = .empty;
    ctx.tick = 0;
    ctx.waited_tick = 0;
    ctx.uncertain_submission = false;
    ctx.device_bytes_allocated = 0;
    ctx.dev.destroyBuffer = destroy;
    destroyed_len = 0;
    return ctx;
}

test "DMA lifetime: collect drops every confirmed record, including the one each swapRemove moves into place" {
    var ctx = context();
    defer ctx.dma_buffers.deinit(ctx.a);
    const bufs = [_]gpu.Buffer{ .{ .handle = 1 }, .{ .handle = 2 }, .{ .handle = 3 }, .{ .handle = 4 } };
    try dma.reserve(&ctx, &bufs);
    ctx.tick = 1;
    dma.submitted(&ctx, bufs[0..3]);
    ctx.tick = 2;
    dma.submitted(&ctx, bufs[3..]);
    ctx.waited_tick = 1;
    dma.collect(&ctx);
    try std.testing.expectEqual(@as(usize, 1), ctx.dma_buffers.items.len);
    try std.testing.expectEqual(@as(vk.VkBuffer, 4), ctx.dma_buffers.items[0].buffer.handle);
}

test "DMA lifetime: a buffer freed while its copy may still run is destroyed only after a confirmed wait" {
    var ctx = context();
    defer ctx.dma_buffers.deinit(ctx.a);
    const bufs = [_]gpu.Buffer{ .{ .handle = 7 }, .{ .handle = 8 } };
    try ctx.reserveTransfer(&bufs);
    ctx.tick = 1;
    ctx.transferSubmitted(&bufs);
    ctx.freeBuffer(bufs[0]);
    try std.testing.expectEqual(@as(usize, 0), destroyed_len);
    try std.testing.expectError(error.SubmitFailed, ctx.reserveTransfer(bufs[0..1]));
    ctx.waited_tick = 1;
    dma.collect(&ctx);
    try std.testing.expectEqual(@as(usize, 1), destroyed_len);
    try std.testing.expectEqual(@as(vk.VkBuffer, 7), destroyed[0]);
    try std.testing.expectEqual(@as(usize, 0), ctx.dma_buffers.items.len);
    ctx.freeBuffer(bufs[1]);
    try std.testing.expectEqual(@as(usize, 2), destroyed_len);
}
