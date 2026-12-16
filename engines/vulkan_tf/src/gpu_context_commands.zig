//! gpu: beginCommandBuffer, waitIdle, recordTimestamp, convertTicksToNs, readTimestampNs, dmaCopyBenchNs in their own module.
const owner_mod = @import("gpu.zig");
const Buffer = owner_mod.Buffer;
const CommandBuffer = owner_mod.CommandBuffer;
const Context = owner_mod.Context;
const Error = owner_mod.Error;
const os = owner_mod.os;
const vk = owner_mod.vk;
const max_cmd_buffers = owner_mod.Context.max_cmd_buffers;
const max_timestamp_queries = owner_mod.Context.max_timestamp_queries;

/// Ticks times a fractional period in whole ns, saturating where a float-to-int cast would trap.
fn scaledTicksNs(ticks: u64, period: f64) u64 {
    const ns = @as(f64, @floatFromInt(ticks)) * period;
    if (!(ns < 18446744073709551616.0)) return if (ns > 0.0) ~@as(u64, 0) else 0;
    return if (ns > 0.0) @intFromFloat(ns) else 0;
}

pub const Methods = struct {
    pub fn beginCommandBuffer(self: *Context) CommandBuffer {
        self.stats.command_buffers += 1;
        if (self.uncertain_submission) self.waitIdle() catch return .{ .ctx = self, .handle = self.cmd_buffers[0], .failed = true };
        if (self.cmd_used >= max_cmd_buffers and self.waited_tick != self.tick) {
            self.waitIdle() catch return .{ .ctx = self, .handle = self.cmd_buffers[0], .failed = true };
        }
        var need_cmd_qreset = self.queries_need_cmd_reset;
        var reset_ok = true;
        if (self.waited_tick == self.tick) {
            if (self.cmd_used > 0) {
                reset_ok = self.dev.resetCommandPool(self.device, self.cmd_pool, 0) == vk.VK_SUCCESS;
            }
            if (!reset_ok) return .{ .ctx = self, .handle = self.cmd_buffers[0], .failed = true };
            self.cmd_used = 0;
            self.constants_bump = 0;
            if (self.queries_dirty) {
                if (self.has_host_query_reset) {
                    self.dev.resetQueryPool.?(self.device, self.query_pool, 0, max_timestamp_queries);
                    self.queries_dirty = false;
                } else {
                    need_cmd_qreset = true;
                }
            }
        }
        if (!reset_ok or self.cmd_used >= max_cmd_buffers) {
            return .{ .ctx = self, .handle = self.cmd_buffers[0], .failed = true };
        }
        const cb = self.cmd_buffers[self.cmd_used];
        self.cmd_used += 1;

        const begin_info = vk.VkCommandBufferBeginInfo{
            .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        const ok = self.dev.beginCommandBuffer(cb, &begin_info) == vk.VK_SUCCESS;
        if (ok and need_cmd_qreset) {
            self.dev.cmdResetQueryPool(cb, self.query_pool, 0, max_timestamp_queries);
            self.queries_need_cmd_reset = false;
            self.queries_dirty = false;
        }
        return .{ .ctx = self, .handle = cb, .failed = !ok };
    }

    // Prime and reset the compute command pool during init so driver-internal pool/channel
    // state is initialized before Model.init and the first vkCmdDispatch.
    pub fn primeCommandPool(self: *Context) Error!void {
        if (self.dev.resetCommandPool(self.device, self.cmd_pool, 0) != vk.VK_SUCCESS) {
            return error.InitFailed;
        }
        const cb = self.cmd_buffers[0];
        const begin_info = vk.VkCommandBufferBeginInfo{
            .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        if (self.dev.beginCommandBuffer(cb, &begin_info) != vk.VK_SUCCESS) {
            return error.InitFailed;
        }
        const cmd_buf = CommandBuffer{ .ctx = self, .handle = cb, .failed = false };
        cmd_buf.commit() catch return error.InitFailed;
        self.waitIdle() catch return error.InitFailed;
        if (self.dev.resetCommandPool(self.device, self.cmd_pool, 0) != vk.VK_SUCCESS) {
            return error.InitFailed;
        }
        self.cmd_used = 0;
        self.constants_bump = 0;
    }

    pub fn waitTick(self: *Context, target_tick: u64) Error!void {
        if (self.uncertain_submission) {
            const drained = self.dev.deviceWaitIdle(self.device);
            if (drained == vk.VK_TIMEOUT) return error.GpuTimeout;
            if (drained != vk.VK_SUCCESS) return error.SubmitFailed;
            self.uncertain_submission = false;
            self.waited_tick = self.tick;
            @import("gpu_dma_lifetime.zig").collect(self);
        }
        if (self.waited_tick >= target_tick) return;
        const sems = [1]vk.VkSemaphore{self.timeline_sem};
        const vals = [1]u64{target_tick};
        const wait_info = vk.VkSemaphoreWaitInfo{
            .semaphoreCount = 1,
            .pSemaphores = &sems,
            .pValues = &vals,
        };
        const res = self.dev.waitSemaphores(self.device, &wait_info, 30_000_000_000);
        if (res == vk.VK_TIMEOUT) return error.GpuTimeout;
        if (res != vk.VK_SUCCESS) return error.SubmitFailed;
        if (target_tick > self.waited_tick) self.waited_tick = target_tick;
        @import("gpu_dma_lifetime.zig").collect(self);
    }

    pub fn waitIdle(self: *Context) Error!void {
        return self.waitTick(self.tick);
    }

    pub fn recordTimestamp(self: *Context, cmd: vk.VkCommandBuffer, query_index: u32) void {
        if (query_index >= max_timestamp_queries) return;
        self.queries_dirty = true;
        if (self.has_sync2) {
            if (self.dev.cmdWriteTimestamp2) |write_ts2| {
                write_ts2(cmd, vk.VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, self.query_pool, query_index);
                return;
            }
        }
        self.dev.cmdWriteTimestamp(cmd, vk.VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, self.query_pool, query_index);
    }

    pub fn convertTicksToNs(self: *const Context, raw: []const u64, out_ns: []u64) void {
        if (raw.len == 0) return;
        const period: f64 = @floatCast(self.caps.timestamp_period_ns);
        const period_floor = @floor(period);
        const is_exact_int = (period == period_floor) and (period >= 1.0) and (period <= 1_000_000.0);
        if (is_exact_int) {
            const mul: u64 = @intFromFloat(period_floor);
            for (raw, 0..) |t, i| out_ns[i] = t *% mul;
        } else {
            const base = raw[0];
            const base_ns = scaledTicksNs(base, period);
            for (raw, 0..) |t, i| {
                const later = t >= base;
                const step = scaledTicksNs(if (later) t - base else base - t, period);
                out_ns[i] = if (later) base_ns +| step else base_ns -| step;
            }
        }
    }

    pub fn readTimestampNs(self: *Context, first: u32, count: u32, out_ns: []u64) Error!void {
        if (count == 0) return;
        if (count > out_ns.len or first > max_timestamp_queries or count > max_timestamp_queries - first)
            return error.Unsupported;

        var raw: [max_timestamp_queries]u64 = @splat(0);
        const res = self.dev.getQueryPoolResults(
            self.device,
            self.query_pool,
            first,
            count,
            count * @sizeOf(u64),
            @ptrCast(&raw),
            @sizeOf(u64),
            vk.VK_QUERY_RESULT_64_BIT | vk.VK_QUERY_RESULT_WAIT_BIT,
        );
        if (res != vk.VK_SUCCESS) return error.SubmitFailed;
        self.convertTicksToNs(raw[0..count], out_ns[0..count]);
    }

    pub fn dmaCopyBenchNs(self: *Context, dst: Buffer, src: Buffer, size: u64, iters: u32) Error!f64 {
        if (iters == 0 or size == 0) return 0.0;
        if (size > dst.len or size > src.len) return error.Unsupported;

        try self.waitIdle();

        // Use dedicated SDMA transfer queue when available, else fall back to compute queue.
        if (self.transfer_queue != null and self.transfer_cmd != null) {
            const tq = self.transfer_queue.?;
            const tcb = self.transfer_cmd.?;
            const region = vk.VkBufferCopy{ .srcOffset = 0, .dstOffset = 0, .size = size };

            // Warmup copy before timing.
            _ = self.dev.resetCommandPool(self.device, self.transfer_pool, 0);
            const begin_ci = vk.VkCommandBufferBeginInfo{ .flags = vk.VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
            if (self.dev.beginCommandBuffer(tcb, &begin_ci) != vk.VK_SUCCESS) return error.SubmitFailed;
            self.dev.cmdCopyBuffer(tcb, src.handle, dst.handle, 1, @ptrCast(&region));
            if (self.dev.endCommandBuffer(tcb) != vk.VK_SUCCESS) return error.SubmitFailed;
            const warm_si = vk.VkSubmitInfo{
                .commandBufferCount = 1,
                .pCommandBuffers = @ptrCast(&tcb),
            };
            if (self.dev.queueSubmit(tq, 1, @ptrCast(&warm_si), vk.VK_NULL_HANDLE) != vk.VK_SUCCESS) return error.SubmitFailed;
            if (self.dev.queueWaitIdle(tq) != vk.VK_SUCCESS) return error.SubmitFailed;

            _ = self.dev.resetCommandPool(self.device, self.transfer_pool, 0);
            if (self.dev.beginCommandBuffer(tcb, &begin_ci) != vk.VK_SUCCESS) return error.SubmitFailed;

            const use_gpu_ts = self.transfer_query_pool != vk.VK_NULL_HANDLE;
            if (use_gpu_ts) {
                self.dev.cmdResetQueryPool(tcb, self.transfer_query_pool, 0, 2);
                self.dev.cmdWriteTimestamp(tcb, vk.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, self.transfer_query_pool, 0);
            }
            for (0..iters) |_| {
                self.dev.cmdCopyBuffer(tcb, src.handle, dst.handle, 1, @ptrCast(&region));
            }
            if (use_gpu_ts) {
                self.dev.cmdWriteTimestamp(tcb, vk.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, self.transfer_query_pool, 1);
            }
            if (self.dev.endCommandBuffer(tcb) != vk.VK_SUCCESS) return error.SubmitFailed;

            const t0_cpu = os.nowNs();
            const run_si = vk.VkSubmitInfo{
                .commandBufferCount = 1,
                .pCommandBuffers = @ptrCast(&tcb),
            };
            if (self.dev.queueSubmit(tq, 1, @ptrCast(&run_si), vk.VK_NULL_HANDLE) != vk.VK_SUCCESS) return error.SubmitFailed;
            if (self.dev.queueWaitIdle(tq) != vk.VK_SUCCESS) return error.SubmitFailed;
            const t1_cpu = os.nowNs();

            if (use_gpu_ts) {
                var raw: [2]u64 = .{ 0, 0 };
                if (self.dev.getQueryPoolResults(
                    self.device,
                    self.transfer_query_pool,
                    0,
                    2,
                    @sizeOf([2]u64),
                    @ptrCast(&raw),
                    @sizeOf(u64),
                    vk.VK_QUERY_RESULT_64_BIT | vk.VK_QUERY_RESULT_WAIT_BIT,
                ) == vk.VK_SUCCESS and raw[1] > raw[0]) {
                    var ns: [2]u64 = .{ 0, 0 };
                    self.convertTicksToNs(&raw, &ns);
                    return @as(f64, @floatFromInt(ns[1] - ns[0])) / @as(f64, @floatFromInt(iters));
                }
            }
            return @as(f64, @floatFromInt(t1_cpu -| t0_cpu)) / @as(f64, @floatFromInt(iters));
        }

        const warm_cb = self.beginCommandBuffer();
        warm_cb.copyBuffer(dst, 0, src, 0, size);
        try warm_cb.commit();
        try self.waitIdle();

        const cb = self.beginCommandBuffer();
        cb.writeTimestamp(0);
        for (0..iters) |_| {
            cb.copyBuffer(dst, 0, src, 0, size);
        }
        cb.writeTimestamp(1);
        try cb.commit();
        try self.waitIdle();

        var ns: [2]u64 = .{ 0, 0 };
        try self.readTimestampNs(0, 2, &ns);
        return @as(f64, @floatFromInt(ns[1] -| ns[0])) / @as(f64, @floatFromInt(iters));
    }
};

test "timestamp query ranges past the pool refuse without overflow or dispatch" {
    const std = @import("std");
    const t = std.testing;
    const Fake = struct {
        var calls: usize = 0;
        fn query(
            _: vk.VkDevice,
            _: vk.VkQueryPool,
            first: u32,
            count: u32,
            size: usize,
            data: *anyopaque,
            stride: vk.VkDeviceSize,
            _: vk.VkQueryResultFlags,
        ) callconv(vk.VKAPI_CALL) vk.VkResult {
            calls += 1;
            if (first != max_timestamp_queries - 1 or count != 1 or size != 8 or stride != 8) return vk.VK_TIMEOUT;
            const out: *u64 = @ptrCast(@alignCast(data));
            out.* = 42;
            return vk.VK_SUCCESS;
        }
    };
    Fake.calls = 0;
    var dummy_dev: u8 = 0;
    var ctx: Context = undefined;
    ctx.device = @ptrCast(&dummy_dev);
    ctx.query_pool = 1;
    ctx.dev.getQueryPoolResults = Fake.query;
    ctx.caps = .{ .timestamp_period_ns = 1.0 };
    var out = [_]u64{ 55, 66 };
    try t.expectError(error.Unsupported, Methods.readTimestampNs(&ctx, std.math.maxInt(u32), 1, &out));
    try t.expectError(error.Unsupported, Methods.readTimestampNs(&ctx, max_timestamp_queries, 1, &out));
    try t.expectError(error.Unsupported, Methods.readTimestampNs(&ctx, max_timestamp_queries - 1, 2, &out));
    try t.expectError(error.Unsupported, Methods.readTimestampNs(&ctx, 0, 3, &out));
    try t.expectEqual(@as(usize, 0), Fake.calls);
    try t.expectEqualSlices(u64, &.{ 55, 66 }, &out);
    try Methods.readTimestampNs(&ctx, std.math.maxInt(u32), 0, &out);
    try t.expectEqual(@as(usize, 0), Fake.calls);
    try Methods.readTimestampNs(&ctx, max_timestamp_queries - 1, 1, out[0..1]);
    try t.expectEqual(@as(usize, 1), Fake.calls);
    try t.expectEqualSlices(u64, &.{ 42, 66 }, &out);
}

test "fractional timestamp periods convert ticks below the first one without trapping" {
    const t = @import("std").testing;
    var ctx: Context = undefined;
    var out: [3]u64 = undefined;
    ctx.caps = .{ .timestamp_period_ns = 1.5 };
    Methods.convertTicksToNs(&ctx, &.{ 10, 4, 12 }, &out);
    try t.expectEqualSlices(u64, &.{ 15, 6, 18 }, &out);
    ctx.caps = .{ .timestamp_period_ns = 0.5 };
    Methods.convertTicksToNs(&ctx, &.{ 10, 4, 12 }, &out);
    try t.expectEqualSlices(u64, &.{ 5, 2, 6 }, &out);
    ctx.caps = .{ .timestamp_period_ns = 52.5 };
    Methods.convertTicksToNs(&ctx, &.{ 1 << 62, 0, (1 << 62) + 2 }, &out);
    try t.expectEqualSlices(u64, &.{ ~@as(u64, 0), 0, ~@as(u64, 0) }, &out);
    ctx.caps = .{ .timestamp_period_ns = 4.0 };
    Methods.convertTicksToNs(&ctx, &.{ 10, 4 }, out[0..2]);
    try t.expectEqualSlices(u64, &.{ 40, 16 }, out[0..2]);
}
