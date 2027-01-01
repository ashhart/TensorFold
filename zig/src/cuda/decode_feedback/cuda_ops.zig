//! Real CUDA driver adapter for Ring(CudaOps) using libcuda async copies, pinned memory, and events.
const std = @import("std");
const cuda = @import("cuda");
const abi = cuda.abi;
const Driver = cuda.Driver;
const memory = cuda.memory;

pub const CudaOps = struct {
    driver: *const Driver,
    waiter: cuda.host_wait.Waiter = .{},

    pub const DeviceBuf = struct { ptr: abi.DevicePtr, len: usize };
    pub const PinnedBuf = struct { bytes: []align(16) u8 };
    pub const Stream = abi.Stream;
    pub const Event = abi.Event;

    /// Drains any pending Grace WFE marker strictly before caller stream teardown.
    pub fn deinit(self: *CudaOps) void {
        self.waiter.deinit();
    }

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
        try self.waiter.synchronize(cuda.Stream.borrowed(self.driver, stream));
    }
};

fn stubApiFn(comptime FnPtr: type) FnPtr {
    const info = @typeInfo(@typeInfo(FnPtr).pointer.child).@"fn";
    const P = info.param_types;
    return switch (P.len) {
        0 => &struct {
            fn f() callconv(.c) abi.Result {
                return abi.error_not_found;
            }
        }.f,
        1 => &struct {
            fn f(_: P[0].?) callconv(.c) abi.Result {
                return abi.error_not_found;
            }
        }.f,
        2 => &struct {
            fn f(_: P[0].?, _: P[1].?) callconv(.c) abi.Result {
                return abi.error_not_found;
            }
        }.f,
        3 => &struct {
            fn f(_: P[0].?, _: P[1].?, _: P[2].?) callconv(.c) abi.Result {
                return abi.error_not_found;
            }
        }.f,
        4 => &struct {
            fn f(_: P[0].?, _: P[1].?, _: P[2].?, _: P[3].?) callconv(.c) abi.Result {
                return abi.error_not_found;
            }
        }.f,
        5 => &struct {
            fn f(_: P[0].?, _: P[1].?, _: P[2].?, _: P[3].?, _: P[4].?) callconv(.c) abi.Result {
                return abi.error_not_found;
            }
        }.f,
        11 => &struct {
            fn f(_: P[0].?, _: P[1].?, _: P[2].?, _: P[3].?, _: P[4].?, _: P[5].?, _: P[6].?, _: P[7].?, _: P[8].?, _: P[9].?, _: P[10].?) callconv(.c) abi.Result {
                return abi.error_not_found;
            }
        }.f,
        else => @compileError("unsupported cuda.abi.Api arity"),
    };
}

fn stubDriver() Driver {
    var api: abi.Api = undefined;
    const info = @typeInfo(abi.Api).@"struct";
    inline for (info.field_names, info.field_types) |name, T| @field(api, name) = stubApiFn(T);
    return .{ .lib = undefined, .api = api, .func_name = null, .write_value32 = null };
}

test "decode_feedback CudaOps: syncStream uses host_wait.Waiter and deinit drains before stream teardown" {
    const t = std.testing;
    const Fake = struct {
        var host_buf: ?[]align(16) u8 = null;
        var host_live: usize = 0;
        var sync_calls: usize = 0;
        var stream_destroyed: bool = false;
        var sync_after_destroy: usize = 0;
        var host_free_after_destroy: usize = 0;

        fn reset() void {
            host_buf = null;
            host_live = 0;
            sync_calls = 0;
            stream_destroyed = false;
            sync_after_destroy = 0;
            host_free_after_destroy = 0;
        }
        fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) abi.Result {
            const b = t.allocator.alignedAlloc(u8, .@"16", @max(len, 16)) catch return abi.error_not_ready;
            @memset(b, 0);
            host_buf = b;
            host_live += 1;
            out.* = b.ptr;
            return abi.success;
        }
        fn hostFree(_: ?*anyopaque) callconv(.c) abi.Result {
            if (stream_destroyed) host_free_after_destroy += 1;
            if (host_buf) |b| t.allocator.free(b);
            host_buf = null;
            host_live -= 1;
            return abi.success;
        }
        fn streamSync(_: abi.Stream) callconv(.c) abi.Result {
            if (stream_destroyed) sync_after_destroy += 1;
            sync_calls += 1;
            return abi.success;
        }
        fn streamDestroy(_: abi.Stream) callconv(.c) abi.Result {
            stream_destroyed = true;
            return abi.success;
        }
    };
    Fake.reset();
    var d = stubDriver();
    d.api.cuMemHostAlloc = Fake.hostAlloc;
    d.api.cuMemFreeHost = Fake.hostFree;
    d.api.cuStreamSynchronize = Fake.streamSync;
    d.api.cuStreamDestroy_v2 = Fake.streamDestroy;

    var stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x900) };
    var ops: CudaOps = .{ .driver = &d };
    try ops.syncStream(stream.handle);
    ops.waiter.buf = try cuda.HostBuffer.alloc(&d, 64);
    ops.waiter.pending = stream;
    ops.deinit();

    try t.expectEqual(@as(usize, 2), Fake.sync_calls);
    try t.expectEqual(@as(usize, 0), Fake.host_live);
    try t.expect(!Fake.stream_destroyed);
    stream.deinit();
    try t.expect(Fake.stream_destroyed);
    try t.expectEqual(@as(usize, 0), Fake.sync_after_destroy);
    try t.expectEqual(@as(usize, 0), Fake.host_free_after_destroy);
}
