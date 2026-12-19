//! Reusable CUDA device/pinned-host buffer pool and race-free async DMA staging for EXL3 quantization.
const std = @import("std");
const cuda = @import("cuda");
const blas_metrics = @import("blas_metrics.zig");

/// Owns dual pinned host staging buffers, DMA completion events, and reusable device scratch allocations.
pub const StagingPool = struct {
    driver: *const cuda.Driver,
    compute_stream: cuda.Stream,
    transfer_stream: cuda.Stream,
    xfer_done: cuda.Event,
    stage_a_evt: cuda.Event,
    stage_b_evt: cuda.Event,
    stage_a_busy: bool = false,
    stage_b_busy: bool = false,
    host_stage_a: ?cuda.HostBuffer = null,
    host_stage_b: ?cuda.HostBuffer = null,
    cost_a_buf: ?cuda.DeviceBuffer = null,
    cost_b_buf: ?cuda.DeviceBuffer = null,
    pred_buf: ?cuda.DeviceBuffer = null,
    suh_buf: ?cuda.DeviceBuffer = null,
    svh_buf: ?cuda.DeviceBuffer = null,
    w_rot_buf: ?cuda.DeviceBuffer = null,
    w_hat_buf: ?cuda.DeviceBuffer = null,
    trellis_buf: ?cuda.DeviceBuffer = null,
    t_buf: ?cuda.DeviceBuffer = null,
    u_buf: ?cuda.DeviceBuffer = null,
    h_f32_buf: ?cuda.DeviceBuffer = null,
    h_rot_f32_buf: ?cuda.DeviceBuffer = null,
    hw_buf: ?cuda.DeviceBuffer = null,
    solver_work_buf: ?cuda.DeviceBuffer = null,
    solver_info_buf: ?cuda.DeviceBuffer = null,
    x_outer_buf: ?cuda.DeviceBuffer = null,

    pub fn init(driver: *const cuda.Driver) !StagingPool {
        var compute_stream = try cuda.Stream.init(driver, true);
        errdefer compute_stream.deinit();
        var transfer_stream = try cuda.Stream.init(driver, true);
        errdefer transfer_stream.deinit();
        var xfer_done = try cuda.Event.init(driver, false);
        errdefer xfer_done.deinit();
        var stage_a_evt = try cuda.Event.init(driver, false);
        errdefer stage_a_evt.deinit();
        var stage_b_evt = try cuda.Event.init(driver, false);
        errdefer stage_b_evt.deinit();
        return .{
            .driver = driver,
            .compute_stream = compute_stream,
            .transfer_stream = transfer_stream,
            .xfer_done = xfer_done,
            .stage_a_evt = stage_a_evt,
            .stage_b_evt = stage_b_evt,
        };
    }

    pub fn deinit(self: *StagingPool) void {
        self.compute_stream.synchronize() catch {};
        self.transfer_stream.synchronize() catch {};
        const slots = [_]*?cuda.DeviceBuffer{
            &self.cost_a_buf, &self.cost_b_buf,      &self.pred_buf,        &self.suh_buf,
            &self.svh_buf,    &self.w_rot_buf,       &self.w_hat_buf,       &self.trellis_buf,
            &self.t_buf,      &self.u_buf,           &self.h_f32_buf,       &self.h_rot_f32_buf,
            &self.hw_buf,     &self.solver_work_buf, &self.solver_info_buf, &self.x_outer_buf,
        };
        for (slots) |slot| if (slot.*) |*b| {
            b.free();
            slot.* = null;
        };
        if (self.host_stage_a) |*h| h.free();
        if (self.host_stage_b) |*h| h.free();
        self.stage_b_evt.deinit();
        self.stage_a_evt.deinit();
        self.xfer_done.deinit();
        self.transfer_stream.deinit();
        self.compute_stream.deinit();
        self.* = undefined;
    }

    pub fn ensureDev(self: *StagingPool, slot: *?cuda.DeviceBuffer, bytes: usize) !cuda.DeviceBuffer {
        if (slot.*) |b| if (b.len >= bytes) return b;
        if (slot.*) |*b| {
            b.free();
            slot.* = null;
        }
        const b = try cuda.DeviceBuffer.alloc(self.driver, bytes);
        slot.* = b;
        return b;
    }

    fn ensurePinned(self: *StagingPool, slot: *?cuda.HostBuffer, bytes: usize) !cuda.HostBuffer {
        if (slot.*) |h| if (h.bytes.len >= bytes) return h;
        if (slot.*) |*h| {
            h.free();
            slot.* = null;
        }
        const h = try cuda.HostBuffer.alloc(self.driver, @max(bytes, 4096));
        slot.* = h;
        return h;
    }

    pub fn uploadF32Async(self: *StagingPool, dst: cuda.DeviceBuffer, src: []const f32, stream: cuda.Stream, use_b: bool) !void {
        const bytes = src.len * @sizeOf(f32);
        const slot = if (use_b) &self.host_stage_b else &self.host_stage_a;
        const evt = if (use_b) self.stage_b_evt else self.stage_a_evt;
        const busy = if (use_b) &self.stage_b_busy else &self.stage_a_busy;
        if (busy.*) {
            try evt.synchronize();
            busy.* = false;
        }
        const h = try self.ensurePinned(slot, bytes);
        const dst_f32: []f32 = @as([*]f32, @ptrCast(@alignCast(h.bytes.ptr)))[0..src.len];
        blas_metrics.memcpyF32Parallel(dst_f32, src);
        try self.driver.check(self.driver.api.cuMemcpyHtoDAsync_v2(dst.ptr, h.bytes.ptr, bytes, stream.handle), "cuMemcpyHtoDAsync");
        try evt.record(stream);
        busy.* = true;
    }

    pub fn downloadF32Sync(self: *StagingPool, src: cuda.DeviceBuffer, dst: []f32, use_b: bool) !void {
        const bytes = dst.len * @sizeOf(f32);
        const slot = if (use_b) &self.host_stage_b else &self.host_stage_a;
        const evt = if (use_b) self.stage_b_evt else self.stage_a_evt;
        const busy = if (use_b) &self.stage_b_busy else &self.stage_a_busy;
        if (busy.*) {
            try evt.synchronize();
            busy.* = false;
        }
        const h = try self.ensurePinned(slot, bytes);
        try self.driver.check(self.driver.api.cuMemcpyDtoHAsync_v2(h.bytes.ptr, src.ptr, bytes, self.compute_stream.handle), "cuMemcpyDtoHAsync");
        try self.compute_stream.synchronize();
        const src_f32: []const f32 = @as([*]const f32, @ptrCast(@alignCast(h.bytes.ptr)))[0..dst.len];
        blas_metrics.memcpyF32Parallel(dst, src_f32);
    }

    pub fn downloadI16Sync(self: *StagingPool, src: cuda.DeviceBuffer, dst: []i16, use_b: bool) !void {
        const bytes = dst.len * @sizeOf(i16);
        const slot = if (use_b) &self.host_stage_b else &self.host_stage_a;
        const evt = if (use_b) self.stage_b_evt else self.stage_a_evt;
        const busy = if (use_b) &self.stage_b_busy else &self.stage_a_busy;
        if (busy.*) {
            try evt.synchronize();
            busy.* = false;
        }
        const h = try self.ensurePinned(slot, bytes);
        try self.driver.check(self.driver.api.cuMemcpyDtoHAsync_v2(h.bytes.ptr, src.ptr, bytes, self.compute_stream.handle), "cuMemcpyDtoHAsync");
        try self.compute_stream.synchronize();
        const src_i16: []const i16 = @as([*]const i16, @ptrCast(@alignCast(h.bytes.ptr)))[0..dst.len];
        @memcpy(dst, src_i16);
    }

    pub fn syncTransferToCompute(self: *StagingPool) !void {
        try self.xfer_done.record(self.transfer_stream);
        try self.compute_stream.wait(self.xfer_done);
    }
};
