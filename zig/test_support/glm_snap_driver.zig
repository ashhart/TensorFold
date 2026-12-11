//! Host-owned bytes behind the CUDA ABI for the actual GLM snapshot owner.
const std = @import("std");
const cuda = @import("cuda");
pub const Driver = struct {
    var blocks: [32]?[]align(256) u8 = @splat(null);
    pub var allocs: usize = 0;
    pub var copies: usize = 0;
    pub var syncs: usize = 0;
    pub var fail_copy: ?usize = null;
    pub var fail_alloc = false;

    pub fn init() cuda.Driver {
        allocs = 0;
        host_allocs = 0;
        copies = 0;
        syncs = 0;
        fail_copy = null;
        fail_alloc = false;
        var d: cuda.Driver = undefined;
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemsetD8_v2 = zero;
        d.api.cuMemsetD8Async = zeroAsync;
        d.api.cuMemcpyDtoDAsync_v2 = copy;
        d.api.cuMemcpyDtoH_v2 = dtoh;
        d.api.cuMemcpyHtoD_v2 = htod;
        d.api.cuCtxGetDevice = contextDevice;
        d.api.cuDeviceGetAttribute = deviceAttribute;
        d.api.cuMemHostAlloc = hostAlloc;
        d.api.cuMemHostGetDevicePointer_v2 = hostDevice;
        d.api.cuMemFreeHost = hostFree;
        d.api.cuMemsetD32Async = set;
        d.api.cuStreamSynchronize = sync;
        d.api.cuCtxSynchronize = contextSync;
        d.api.cuGetErrorName = errorName;
        d.api.cuGetErrorString = errorName;
        return d;
    }
    pub fn bytes(ptr: u64, len: usize) []u8 {
        const p: [*]u8 = @ptrFromInt(ptr);
        return p[0..len];
    }
    fn alloc(out: *u64, n: usize) callconv(.c) cuda.abi.Result {
        allocs += 1;
        if (fail_alloc) return cuda.abi.error_not_ready;
        for (&blocks) |*b| if (b.* == null) {
            b.* = std.testing.allocator.alignedAlloc(u8, std.mem.Alignment.fromByteUnits(256), n) catch return 2;
            out.* = @intFromPtr(b.*.?.ptr);
            return 0;
        };
        return 2;
    }
    fn free(ptr: u64) callconv(.c) cuda.abi.Result {
        for (&blocks) |*b| if (b.*) |s| {
            if (@intFromPtr(s.ptr) == ptr) {
                std.testing.allocator.free(s);
                b.* = null;
                return 0;
            }
        };
        return 1;
    }
    pub var host_allocs: usize = 0;
    // pinned host memory: the same recorded blocks, its device address the host address (as under UVA)
    fn hostAlloc(out: *?*anyopaque, n: usize, _: c_uint) callconv(.c) cuda.abi.Result {
        var p: u64 = 0;
        const r = alloc(&p, n);
        if (r != 0) return r;
        allocs -= 1;
        host_allocs += 1;
        out.* = @ptrFromInt(p);
        return 0;
    }
    fn hostDevice(out: *u64, p: ?*anyopaque, _: c_uint) callconv(.c) cuda.abi.Result {
        out.* = @intFromPtr(p);
        return 0;
    }
    fn hostFree(p: ?*anyopaque) callconv(.c) cuda.abi.Result {
        return free(@intFromPtr(p));
    }
    fn zero(ptr: u64, v: u8, n: usize) callconv(.c) cuda.abi.Result {
        @memset(bytes(ptr, n), v);
        return 0;
    }
    fn zeroAsync(ptr: u64, v: u8, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return zero(ptr, v, n);
    }
    fn copy(dst: u64, src: u64, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        copies += 1;
        if (fail_copy == copies) return cuda.abi.error_not_ready;
        std.mem.copyForwards(u8, bytes(dst, n), bytes(src, n));
        return 0;
    }
    fn dtoh(dst: ?*anyopaque, src: u64, n: usize) callconv(.c) cuda.abi.Result {
        @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], bytes(src, n));
        return 0;
    }
    fn htod(dst: u64, src: ?*const anyopaque, n: usize) callconv(.c) cuda.abi.Result {
        @memcpy(bytes(dst, n), @as([*]const u8, @ptrCast(src.?))[0..n]);
        return 0;
    }
    fn contextDevice(out: *c_int) callconv(.c) cuda.abi.Result {
        out.* = 0;
        return 0;
    }
    fn deviceAttribute(out: *c_int, _: cuda.abi.DeviceAttribute, _: c_int) callconv(.c) cuda.abi.Result {
        out.* = 0;
        return 0;
    }
    fn set(dst: u64, v: c_uint, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        const p: [*]u32 = @ptrFromInt(dst);
        @memset(p[0..n], v);
        return 0;
    }
    fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        syncs += 1;
        return 0;
    }
    fn contextSync() callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn errorName(_: cuda.abi.Result, out: *?[*:0]const u8) callconv(.c) cuda.abi.Result {
        out.* = "recorded failure";
        return 0;
    }
};
