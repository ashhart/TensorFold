//! Host unit tests for exact vulkan_tf encoder deduplication, GPU fill clears, and ping-pong staging.
const std = @import("std");
const gpu = @import("gpu.zig");
const vk = @import("vk.zig");
const model_util = @import("model_util.zig");
const kops = @import("kernels_ops.zig");

const Buffer = gpu.Buffer;
const Context = gpu.Context;
const Encoder = gpu.Encoder;
const PushSlots = gpu.PushSlots;

test "encoder skips redundant pushConstants and deduplicates uniform constants" {
    const Mock = struct {
        var push_count: u32 = 0;
        var dispatch_count: u32 = 0;
        var flush_count: u32 = 0;
        var last_slots: PushSlots = .{};

        fn reset() void {
            push_count = 0;
            dispatch_count = 0;
            flush_count = 0;
            last_slots = .{};
        }

        fn pushConstants(_: vk.VkCommandBuffer, _: vk.VkPipelineLayout, _: vk.VkShaderStageFlags, _: u32, _: u32, data: *const anyopaque) callconv(vk.VKAPI_CALL) void {
            push_count += 1;
            const src: *const PushSlots = @ptrCast(@alignCast(data));
            last_slots = src.*;
        }

        fn dispatch(_: vk.VkCommandBuffer, _: u32, _: u32, _: u32) callconv(vk.VKAPI_CALL) void {
            dispatch_count += 1;
        }

        fn flushMapped(_: vk.VkDevice, _: u32, _: [*]const vk.VkMappedMemoryRange) callconv(vk.VKAPI_CALL) vk.VkResult {
            flush_count += 1;
            return vk.VK_SUCCESS;
        }
    };

    Mock.reset();
    var cbuf_mem: [512]u8 align(64) = @splat(0);
    var dummy_dev: u8 = 0;
    var dummy_cmd: u8 = 0;

    var ctx: Context = undefined;
    ctx.a = std.testing.allocator;
    ctx.dma_buffers = .empty;
    ctx.uncertain_submission = false;
    defer ctx.dma_buffers.deinit(std.testing.allocator);
    ctx.device = @ptrCast(&dummy_dev);
    ctx.pipeline_layout = 0x11;
    ctx.stats = .{};
    ctx.non_coherent_atom_size = 64;
    ctx.constants_bump = 0;
    ctx.constants_buf = .{
        .handle = 0x22,
        .memory = 0x33,
        .gpu_addr = 0x1000_0000,
        .ptr = &cbuf_mem,
        .len = cbuf_mem.len,
        .host_visible = true,
        .coherent = false,
    };
    ctx.dev.cmdPushConstants = &Mock.pushConstants;
    ctx.dev.cmdDispatch = &Mock.dispatch;
    ctx.dev.flushMappedMemoryRanges = &Mock.flushMapped;

    var enc = Encoder{
        .ctx = &ctx,
        .cmd = @ptrCast(&dummy_cmd),
    };

    const rp_a = kops.RopeParams{
        .n_heads = 32,
        .n_kv_heads = 8,
        .head_dim = 128,
        .rope_dims = 128,
        .pos = 16,
        .seq_len = 1,
        .max_seq = 8192,
        .flags = 0,
        .rope_theta = 1000000.0,
        .eps = 1e-6,
        .norm_dtype = 2,
        .rope_mscale = 1.0,
    };
    var rp_b = rp_a;
    rp_b.pos = 17;

    // First dispatch pushes full PushSlots and allocates one 64B uniform slot.
    enc.setU64(0xAAA, 0);
    enc.setValue(rp_a, 7);
    enc.dispatchGroups(1, 1, 1);
    try std.testing.expectEqual(@as(u32, 1), Mock.push_count);
    try std.testing.expectEqual(@as(u32, 1), Mock.flush_count);
    try std.testing.expectEqual(@as(usize, 64), ctx.constants_bump);
    try std.testing.expectEqual(@as(u64, 0x1000_0000), Mock.last_slots.addrs[7]);

    // Repeating the exact same slot and uniform struct 63 times skips both bump and pushConstants.
    for (0..63) |_| {
        enc.setU64(0xAAA, 0);
        enc.setValue(rp_a, 7);
        enc.dispatchGroups(1, 1, 1);
    }
    try std.testing.expectEqual(@as(u32, 1), Mock.push_count);
    try std.testing.expectEqual(@as(u32, 1), Mock.flush_count);
    try std.testing.expectEqual(@as(usize, 64), ctx.constants_bump);
    try std.testing.expectEqual(@as(u32, 64), Mock.dispatch_count);

    // A 1-field change allocates a distinct 64B slot with exact payload bytes and triggers pushConstants.
    enc.setValue(rp_b, 7);
    enc.dispatchGroups(1, 1, 1);
    try std.testing.expectEqual(@as(u32, 2), Mock.push_count);
    try std.testing.expectEqual(@as(u32, 2), Mock.flush_count);
    try std.testing.expectEqual(@as(usize, 128), ctx.constants_bump);
    try std.testing.expectEqual(@as(u64, 0x1000_0040), Mock.last_slots.addrs[7]);
    try std.testing.expectEqualSlices(u8, std.mem.asBytes(&rp_b), cbuf_mem[64..][0..@sizeOf(kops.RopeParams)]);

    // Wraparound invalidates cached offsets so overwritten ring entries are never aliased.
    for (0..8) |i| {
        var rp_tmp = rp_a;
        rp_tmp.pos = @intCast(100 + i);
        enc.setValue(rp_tmp, 7);
    }
    const pre_bump = ctx.constants_bump;
    enc.setValue(rp_a, 7);
    try std.testing.expect(ctx.constants_bump != pre_bump);
}

test "zeroBuffers batches device-local clears into one vkCmdFillBuffer submission with fallback" {
    const State = struct {
        var fill_calls: u32 = 0;
        var submit_calls: u32 = 0;
        var wait_calls: u32 = 0;
        var copy_calls: u32 = 0;
        var bufs: [5][]u8 = undefined;

        fn reset() void {
            fill_calls = 0;
            submit_calls = 0;
            wait_calls = 0;
            copy_calls = 0;
        }

        fn resetPool(_: vk.VkDevice, _: vk.VkCommandPool, _: vk.VkFlags) callconv(vk.VKAPI_CALL) vk.VkResult {
            return vk.VK_SUCCESS;
        }
        fn beginCb(_: vk.VkCommandBuffer, _: *const vk.VkCommandBufferBeginInfo) callconv(vk.VKAPI_CALL) vk.VkResult {
            return vk.VK_SUCCESS;
        }
        fn endCb(_: vk.VkCommandBuffer) callconv(vk.VKAPI_CALL) vk.VkResult {
            return vk.VK_SUCCESS;
        }
        fn barrier2(_: vk.VkCommandBuffer, _: *const vk.VkDependencyInfo) callconv(vk.VKAPI_CALL) void {}
        fn submit2(_: vk.VkQueue, _: u32, _: [*]const vk.VkSubmitInfo2, _: vk.VkFence) callconv(vk.VKAPI_CALL) vk.VkResult {
            submit_calls += 1;
            return vk.VK_SUCCESS;
        }
        fn waitSem(_: vk.VkDevice, _: *const vk.VkSemaphoreWaitInfo, _: u64) callconv(vk.VKAPI_CALL) vk.VkResult {
            wait_calls += 1;
            return vk.VK_SUCCESS;
        }
        fn fillBuffer(_: vk.VkCommandBuffer, dst: vk.VkBuffer, off: vk.VkDeviceSize, size: vk.VkDeviceSize, data: u32) callconv(vk.VKAPI_CALL) void {
            fill_calls += 1;
            const idx: usize = @intCast(dst - 1);
            const slice = bufs[idx][@intCast(off)..][0..@intCast(size)];
            const word = std.mem.asBytes(&data);
            var i: usize = 0;
            while (i < slice.len) : (i += 4) {
                @memcpy(slice[i..][0..4], word);
            }
        }
        fn copyBuffer(_: vk.VkCommandBuffer, src: vk.VkBuffer, dst: vk.VkBuffer, count: u32, regions: [*]const vk.VkBufferCopy) callconv(vk.VKAPI_CALL) void {
            copy_calls += 1;
            _ = src;
            const idx: usize = @intCast(dst - 1);
            for (regions[0..count]) |reg| {
                const dst_off: usize = @intCast(reg.dstOffset);
                const len: usize = @intCast(reg.size);
                @memset(bufs[idx][dst_off..][0..len], 0);
            }
        }
    };

    const a = std.testing.allocator;
    State.reset();

    var mem0: [256]u8 = @splat(0xA5);
    var mem1: [1024]u8 = @splat(0x5A);
    var mem2: [512]u8 = @splat(0xCC);
    var mem3: [128]u8 = @splat(0x33);
    var mem4: [130]u8 = @splat(0xEE);
    var stg_mem: [1024]u8 = @splat(0xFF);
    State.bufs = .{ &mem0, &mem1, &mem2, &mem3, &mem4 };

    var dummy_dev: u8 = 0;
    var dummy_q: u8 = 0;
    var dummy_cbs: [Context.max_cmd_buffers]u8 = @splat(0);

    var ctx: Context = undefined;
    ctx.a = std.testing.allocator;
    ctx.dma_buffers = .empty;
    ctx.uncertain_submission = false;
    defer ctx.dma_buffers.deinit(std.testing.allocator);
    ctx.device = @ptrCast(&dummy_dev);
    ctx.compute_queue = @ptrCast(&dummy_q);
    ctx.cmd_pool = 0x10;
    for (0..Context.max_cmd_buffers) |i| ctx.cmd_buffers[i] = @ptrCast(&dummy_cbs[i]);
    ctx.cmd_used = 0;
    ctx.timeline_sem = 0x20;
    ctx.tick = 0;
    ctx.waited_tick = 0;
    ctx.sparse_tick = 0;
    ctx.queries_dirty = false;
    ctx.queries_need_cmd_reset = false;
    ctx.has_sync2 = true;
    ctx.has_host_query_reset = true;
    ctx.constants_bump = 0;
    ctx.stats = .{};
    ctx.staging_buf = .{ .handle = 99, .ptr = &stg_mem, .len = stg_mem.len, .host_visible = true, .coherent = true };
    ctx.dev.resetCommandPool = &State.resetPool;
    ctx.dev.beginCommandBuffer = &State.beginCb;
    ctx.dev.endCommandBuffer = &State.endCb;
    ctx.dev.cmdPipelineBarrier2 = &State.barrier2;
    ctx.dev.queueSubmit2 = &State.submit2;
    ctx.dev.waitSemaphores = &State.waitSem;
    ctx.dev.cmdFillBuffer = &State.fillBuffer;
    ctx.dev.cmdCopyBuffer = &State.copyBuffer;

    const dev_bufs = [_]Buffer{
        .{ .handle = 1, .len = mem0.len, .device_local = true },
        .{ .handle = 2, .len = mem1.len, .device_local = true },
        .{ .handle = 3, .len = mem2.len, .device_local = true },
        .{ .handle = 4, .ptr = &mem3, .len = mem3.len, .host_visible = true, .coherent = true },
    };

    try model_util.zeroBuffers(a, &ctx, &dev_bufs);
    try std.testing.expectEqual(@as(u32, 3), State.fill_calls);
    try std.testing.expectEqual(@as(u32, 1), State.submit_calls);
    try std.testing.expectEqual(@as(u32, 1), State.wait_calls);
    try std.testing.expectEqual(@as(u32, 0), State.copy_calls);
    for (mem0) |b| try std.testing.expectEqual(@as(u8, 0), b);
    for (mem1) |b| try std.testing.expectEqual(@as(u8, 0), b);
    for (mem2) |b| try std.testing.expectEqual(@as(u8, 0), b);
    for (mem3) |b| try std.testing.expectEqual(@as(u8, 0), b);

    // Non-4-byte length falls back to upload cleanly and zeroes every byte.
    const odd_buf = Buffer{ .handle = 5, .len = mem4.len, .device_local = true };
    try model_util.zeroBuffer(a, &ctx, odd_buf);
    try std.testing.expectEqual(@as(u32, 1), State.copy_calls);
    for (mem4) |b| try std.testing.expectEqual(@as(u8, 0), b);
}

test "ping-pong staging upload and download are bit-exact and overlap two staging halves" {
    const Mock = struct {
        const H_DEV: vk.VkBuffer = 10;
        const H_STG: vk.VkBuffer = 20;
        const PendingCopy = struct {
            tick: u64,
            to_dev: bool,
            src_off: usize,
            dst_off: usize,
            len: usize,
        };

        var dev_mem: []u8 = &.{};
        var stg_mem: []u8 = &.{};
        var pending: [16]PendingCopy = undefined;
        var pending_len: usize = 0;
        var cur_tick: u64 = 0;
        var max_in_flight: usize = 0;
        var seen_half0: bool = false;
        var seen_half1: bool = false;
        var staging_half: usize = 8192;

        fn reset(dev: []u8, stg: []u8) void {
            dev_mem = dev;
            stg_mem = stg;
            pending_len = 0;
            cur_tick = 0;
            max_in_flight = 0;
            seen_half0 = false;
            seen_half1 = false;
        }

        fn resetPool(_: vk.VkDevice, _: vk.VkCommandPool, _: vk.VkFlags) callconv(vk.VKAPI_CALL) vk.VkResult {
            return vk.VK_SUCCESS;
        }
        fn beginCb(_: vk.VkCommandBuffer, _: *const vk.VkCommandBufferBeginInfo) callconv(vk.VKAPI_CALL) vk.VkResult {
            return vk.VK_SUCCESS;
        }
        fn endCb(_: vk.VkCommandBuffer) callconv(vk.VKAPI_CALL) vk.VkResult {
            return vk.VK_SUCCESS;
        }
        fn barrier2(_: vk.VkCommandBuffer, _: *const vk.VkDependencyInfo) callconv(vk.VKAPI_CALL) void {}
        fn copyBuffer(_: vk.VkCommandBuffer, src: vk.VkBuffer, dst: vk.VkBuffer, count: u32, regions: [*]const vk.VkBufferCopy) callconv(vk.VKAPI_CALL) void {
            for (regions[0..count]) |reg| {
                const to_dev = (dst == H_DEV and src == H_STG);
                const stg_off: usize = @intCast(if (to_dev) reg.srcOffset else reg.dstOffset);
                if (stg_off == 0) seen_half0 = true;
                if (stg_off == staging_half) seen_half1 = true;
                pending[pending_len] = .{
                    .tick = cur_tick + 1,
                    .to_dev = to_dev,
                    .src_off = @intCast(reg.srcOffset),
                    .dst_off = @intCast(reg.dstOffset),
                    .len = @intCast(reg.size),
                };
                pending_len += 1;
            }
        }
        fn submit2(_: vk.VkQueue, _: u32, _: [*]const vk.VkSubmitInfo2, _: vk.VkFence) callconv(vk.VKAPI_CALL) vk.VkResult {
            cur_tick += 1;
            if (pending_len > max_in_flight) max_in_flight = pending_len;
            return vk.VK_SUCCESS;
        }
        fn waitSem(_: vk.VkDevice, info: *const vk.VkSemaphoreWaitInfo, _: u64) callconv(vk.VKAPI_CALL) vk.VkResult {
            const target = info.pValues[0];
            var kept: usize = 0;
            for (pending[0..pending_len]) |p| {
                if (p.tick <= target) {
                    if (p.to_dev) {
                        @memcpy(dev_mem[p.dst_off..][0..p.len], stg_mem[p.src_off..][0..p.len]);
                    } else {
                        @memcpy(stg_mem[p.dst_off..][0..p.len], dev_mem[p.src_off..][0..p.len]);
                    }
                } else {
                    pending[kept] = p;
                    kept += 1;
                }
            }
            pending_len = kept;
            return vk.VK_SUCCESS;
        }
    };

    const a = std.testing.allocator;
    const total_len: usize = 3 * 8192 + 371;
    const src_data = try a.alloc(u8, total_len);
    defer a.free(src_data);
    const dev_backing = try a.alloc(u8, total_len + 64);
    defer a.free(dev_backing);
    const dst_data = try a.alloc(u8, total_len);
    defer a.free(dst_data);
    const stg_backing = try a.alloc(u8, 16384);
    defer a.free(stg_backing);

    for (src_data, 0..) |*b, i| b.* = @truncate((i *% 131) ^ (i >> 5) ^ 0x5D);
    @memset(dev_backing, 0xCC);
    @memset(dst_data, 0x00);

    var dummy_dev: u8 = 0;
    var dummy_q: u8 = 0;
    var dummy_cbs: [Context.max_cmd_buffers]u8 = @splat(0);

    var ctx: Context = undefined;
    ctx.a = std.testing.allocator;
    ctx.dma_buffers = .empty;
    ctx.uncertain_submission = false;
    defer ctx.dma_buffers.deinit(std.testing.allocator);
    ctx.device = @ptrCast(&dummy_dev);
    ctx.compute_queue = @ptrCast(&dummy_q);
    ctx.cmd_pool = 0x10;
    for (0..Context.max_cmd_buffers) |i| ctx.cmd_buffers[i] = @ptrCast(&dummy_cbs[i]);
    ctx.cmd_used = 0;
    ctx.timeline_sem = 0x20;
    ctx.tick = 0;
    ctx.waited_tick = 0;
    ctx.sparse_tick = 0;
    ctx.queries_dirty = false;
    ctx.queries_need_cmd_reset = false;
    ctx.has_sync2 = true;
    ctx.has_host_query_reset = true;
    ctx.constants_bump = 0;
    ctx.stats = .{};
    ctx.staging_buf = .{
        .handle = Mock.H_STG,
        .ptr = stg_backing.ptr,
        .len = stg_backing.len,
        .host_visible = true,
        .coherent = true,
    };
    ctx.dev.resetCommandPool = &Mock.resetPool;
    ctx.dev.beginCommandBuffer = &Mock.beginCb;
    ctx.dev.endCommandBuffer = &Mock.endCb;
    ctx.dev.cmdPipelineBarrier2 = &Mock.barrier2;
    ctx.dev.cmdCopyBuffer = &Mock.copyBuffer;
    ctx.dev.queueSubmit2 = &Mock.submit2;
    ctx.dev.waitSemaphores = &Mock.waitSem;

    const dev_buf = Buffer{ .handle = Mock.H_DEV, .len = dev_backing.len, .device_local = true };

    Mock.reset(dev_backing, stg_backing);
    try ctx.upload(dev_buf, 17, src_data);
    try std.testing.expect(Mock.seen_half0 and Mock.seen_half1);
    try std.testing.expect(Mock.max_in_flight >= 2);
    try std.testing.expectEqualSlices(u8, src_data, dev_backing[17..][0..total_len]);

    Mock.reset(dev_backing, stg_backing);
    Mock.cur_tick = ctx.tick;
    try ctx.download(dev_buf, 17, dst_data);
    try std.testing.expect(Mock.seen_half0 and Mock.seen_half1);
    try std.testing.expect(Mock.max_in_flight >= 2);
    try std.testing.expectEqualSlices(u8, src_data, dst_data);
}

test "reset fill: failed begin, pool reset and submit cannot report a successful Model.reset" {
    const Mock = @import("exact_accel_faults.zig").Mock;
    const Model = @import("model.zig").Model;
    var bytes: [64]u8 = @splat(0xA5);
    for (0..3) |mode| {
        var ctx = Mock.init(std.testing.allocator, &bytes);
        defer Mock.cleanup(&ctx) catch unreachable;
        Mock.begin_fails = mode == 0;
        Mock.reset_fails = mode == 1;
        Mock.submit_fails = mode == 2;
        if (mode == 1) ctx.cmd_used = 1;
        var m: Model = undefined;
        m.a = std.testing.allocator;
        m.ctx = &ctx;
        m.pos = 9;
        m.gdn_conv_buf = .{ .handle = 1, .len = bytes.len };
        m.gdn_state_buf = .{};
        m.mamba_conv_state_buf = .{};
        m.mamba_ssm_state_buf = .{};
        m.short_conv_state_buf = .{};
        try std.testing.expectError(error.SubmitFailed, m.reset());
        try std.testing.expectEqual(@as(u32, 9), m.pos);
        try std.testing.expectEqual(@as(usize, 0), Mock.submits);
        for (bytes) |b| try std.testing.expectEqual(@as(u8, 0xA5), b);
        if (mode == 1) try std.testing.expectError(error.SubmitFailed, m.reset());
    }
}

test {
    _ = @import("exact_accel_lifetime_test.zig");
}

test "reset fill: a failed pending drain cannot modify coherent state or advance position" {
    const Mock = @import("exact_accel_faults.zig").Mock;
    const Model = @import("model.zig").Model;
    var bytes: [64]u8 = @splat(0xA5);
    var ctx = Mock.init(std.testing.allocator, &bytes);
    defer Mock.cleanup(&ctx) catch unreachable;
    ctx.tick = 1;
    Mock.wait_fails = true;
    Mock.outstanding = true;
    var m: Model = undefined;
    m.a = std.testing.allocator;
    m.ctx = &ctx;
    m.pos = 9;
    m.gdn_conv_buf = .{ .handle = 1, .len = bytes.len, .ptr = &bytes, .coherent = true };
    m.gdn_state_buf = .{};
    m.mamba_conv_state_buf = .{};
    m.mamba_ssm_state_buf = .{};
    m.short_conv_state_buf = .{};
    try std.testing.expectError(error.GpuTimeout, m.reset());
    try std.testing.expectEqual(@as(u32, 9), m.pos);
    for (bytes) |b| try std.testing.expectEqual(@as(u8, 0xA5), b);
}
