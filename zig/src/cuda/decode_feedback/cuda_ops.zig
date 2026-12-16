//! Real CUDA driver adapter for Ring(CudaOps) using libcuda async copies, pinned memory, and events.
const std = @import("std");
const cuda = @import("cuda");
const abi = cuda.abi;
const Driver = cuda.Driver;
const memory = cuda.memory;

pub const CudaOps = struct {
    driver: *const Driver,

    pub const DeviceBuf = struct { ptr: abi.DevicePtr, len: usize };
    pub const PinnedBuf = struct { bytes: []align(16) u8 };
    pub const Stream = abi.Stream;
    pub const Event = abi.Event;

    pub fn allocDevice(self: *CudaOps, bytes: usize) !DeviceBuf {
        var ptr: abi.DevicePtr = 0;
        try self.driver.check(self.driver.api.cuMemAlloc_v2(&ptr, bytes), "cuMemAlloc_v2");
        return .{ .ptr = ptr, .len = bytes };
    }

    pub fn freeDevice(self: *CudaOps, buf: DeviceBuf) void {
        if (buf.ptr != 0) _ = self.driver.api.cuMemFree_v2(buf.ptr);
    }

    pub fn allocPinned(self: *CudaOps, bytes: usize) !PinnedBuf {
        var p: ?*anyopaque = null;
        try self.driver.check(self.driver.api.cuMemHostAlloc(&p, bytes, abi.host_alloc_portable), "cuMemHostAlloc");
        const base: [*]align(16) u8 = @ptrCast(@alignCast(p.?));
        memory.retainHost(bytes);
        return .{ .bytes = base[0..bytes] };
    }

    pub fn freePinned(self: *CudaOps, buf: PinnedBuf) void {
        _ = self.driver.api.cuMemFreeHost(buf.bytes.ptr);
        memory.releaseRetainedHost(buf.bytes.len);
    }

    pub fn pinnedSlice(_: *const CudaOps, buf: PinnedBuf) []u8 {
        return buf.bytes;
    }

    pub fn deviceAddr(_: *const CudaOps, buf: DeviceBuf) u64 {
        return buf.ptr;
    }

    pub fn createEvent(self: *CudaOps) !Event {
        var ev: abi.Event = null;
        try self.driver.check(self.driver.api.cuEventCreate(&ev, abi.event_disable_timing), "cuEventCreate");
        return ev;
    }

    pub fn destroyEvent(self: *CudaOps, ev: Event) void {
        if (ev != null) _ = self.driver.api.cuEventDestroy_v2(ev);
    }

    pub fn recordEvent(self: *CudaOps, ev: Event, stream: Stream) !void {
        try self.driver.check(self.driver.api.cuEventRecord(ev, stream), "cuEventRecord");
    }

    pub fn waitEvent(self: *CudaOps, stream: Stream, ev: Event) !void {
        try self.driver.check(self.driver.api.cuStreamWaitEvent(stream, ev, 0), "cuStreamWaitEvent");
    }

    pub fn syncEvent(self: *CudaOps, ev: Event) !void {
        try self.driver.check(self.driver.api.cuEventSynchronize(ev), "cuEventSynchronize");
    }

    pub fn memcpyH2DAsync(self: *CudaOps, dst: DeviceBuf, src: PinnedBuf, bytes: usize, stream: Stream) !void {
        try self.driver.check(self.driver.api.cuMemcpyHtoDAsync_v2(dst.ptr, src.bytes.ptr, bytes, stream), "cuMemcpyHtoDAsync_v2");
    }

    pub fn memcpyD2HAsync(self: *CudaOps, dst: PinnedBuf, src: DeviceBuf, bytes: usize, stream: Stream) !void {
        try self.driver.check(self.driver.api.cuMemcpyDtoHAsync_v2(dst.bytes.ptr, src.ptr, bytes, stream), "cuMemcpyDtoHAsync_v2");
    }

    pub fn syncStream(self: *CudaOps, stream: Stream) !void {
        try self.driver.check(self.driver.api.cuStreamSynchronize(stream), "cuStreamSynchronize");
    }
};
