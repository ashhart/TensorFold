//! gpu implementation.
const os = @import("os.zig");
const vk = @import("vk.zig");
const module_owner = @import("gpu.zig");
const Buffer = module_owner.Buffer;
const CommandBuffer = module_owner.CommandBuffer;
const Context = module_owner.Context;
const Error = module_owner.Error;
const max_cmd_buffers = module_owner.Context.max_cmd_buffers;
const max_timestamp_queries = module_owner.Context.max_timestamp_queries;
pub fn upload(self: *Context, dst: Buffer, dst_offset: usize, data: []const u8) Error!void {
    if (data.len == 0) return;
    if (dst_offset + data.len > dst.len) return error.AllocFailed;
    if (dst.ptr) |p| {
        @memcpy(p[dst_offset..][0..data.len], data);
        self.flushMapped(dst, dst_offset, data.len);
        return;
    }
    var temp_staging: ?Buffer = null;
    defer if (temp_staging) |tb| self.freeBuffer(tb);
    const staging = self.staging_buf orelse blk: {
        const tb = try self.allocHostBuffer(@min(data.len, 8 * 1024 * 1024));
        temp_staging = tb;
        break :blk tb;
    };
    var off: usize = 0;
    while (off < data.len) {
        const chunk = @min(data.len - off, staging.len);
        @memcpy(staging.ptr.?[0..chunk], data[off..][0..chunk]);
        self.flushMapped(staging, 0, chunk);
        const cb = self.beginCommandBuffer();
        cb.copyBuffer(dst, dst_offset + off, staging, 0, chunk);
        try cb.commit();
        try self.waitIdle();
        off += chunk;
    }
}

pub fn copyFromHostStaging(self: *Context, dst: Buffer, dst_offset: usize, staging: Buffer, len: usize) Error!void {
    if (len == 0) return;
    if (dst_offset + len > dst.len or len > staging.len) return error.AllocFailed;
    self.flushMapped(staging, 0, len);
    const cb = self.beginCommandBuffer();
    cb.copyBuffer(dst, dst_offset, staging, 0, len);
    try cb.commit();
    try self.waitIdle();
}

pub fn download(self: *Context, src: Buffer, src_offset: usize, out: []u8) Error!void {
    if (out.len == 0) return;
    if (src_offset + out.len > src.len) return error.AllocFailed;
    if (src.ptr) |p| {
        if (src.host_cached or out.len <= 4096) {
            self.invalidateMapped(src, src_offset, out.len);
            @memcpy(out, p[src_offset..][0..out.len]);
            return;
        }
    }
    var temp_staging: ?Buffer = null;
    defer if (temp_staging) |tb| self.freeBuffer(tb);
    const staging = self.staging_buf orelse blk: {
        const tb = try self.allocHostBuffer(@min(out.len, 8 * 1024 * 1024));
        temp_staging = tb;
        break :blk tb;
    };
    var off: usize = 0;
    while (off < out.len) {
        const chunk = @min(out.len - off, staging.len);
        const cb = self.beginCommandBuffer();
        cb.copyBuffer(staging, 0, src, src_offset + off, chunk);
        try cb.commit();
        try self.waitIdle();
        self.invalidateMapped(staging, 0, chunk);
        @memcpy(out[off..][0..chunk], staging.ptr.?[0..chunk]);
        off += chunk;
    }
}

pub fn freeBuffer(self: *Context, buf: Buffer) void {
    if (buf.handle != vk.VK_NULL_HANDLE) {
        self.dev.destroyBuffer(self.device, buf.handle, null);
    }
    if (buf.memory != vk.VK_NULL_HANDLE) {
        if (buf.ptr != null and !buf.external_host) {
            self.dev.unmapMemory(self.device, buf.memory);
        }
        self.dev.freeMemory(self.device, buf.memory, null);
    }
}

pub fn beginCommandBuffer(self: *Context) CommandBuffer {
    self.stats.command_buffers += 1;
    if (self.cmd_used >= max_cmd_buffers and self.waited_tick != self.tick) {
        self.waitIdle() catch {};
    }
    var need_cmd_qreset = self.queries_need_cmd_reset;
    var reset_ok = true;
    if (self.waited_tick == self.tick) {
        if (self.cmd_used > 0) {
            reset_ok = self.dev.resetCommandPool(self.device, self.cmd_pool, 0) == vk.VK_SUCCESS;
        }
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

pub fn waitIdle(self: *Context) Error!void {
    if (self.waited_tick == self.tick) return;
    const sems = [1]vk.VkSemaphore{self.timeline_sem};
    const vals = [1]u64{self.tick};
    const wait_info = vk.VkSemaphoreWaitInfo{
        .semaphoreCount = 1,
        .pSemaphores = &sems,
        .pValues = &vals,
    };
    const res = self.dev.waitSemaphores(self.device, &wait_info, 30_000_000_000);
    if (res == vk.VK_TIMEOUT) return error.GpuTimeout;
    if (res != vk.VK_SUCCESS) return error.SubmitFailed;
    self.waited_tick = self.tick;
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
        const base_ns: u64 = @intFromFloat(@as(f64, @floatFromInt(base)) * period);
        for (raw, 0..) |t, i| {
            const delta = t -% base;
            out_ns[i] = base_ns +% @as(u64, @intFromFloat(@as(f64, @floatFromInt(delta)) * period));
        }
    }
}

pub fn readTimestampNs(self: *Context, first: u32, count: u32, out_ns: []u64) Error!void {
    if (count == 0) return;
    if (count > out_ns.len or first + count > max_timestamp_queries) return error.Unsupported;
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
