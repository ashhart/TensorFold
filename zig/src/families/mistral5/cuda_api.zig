//! Minimal CUDA Driver API dynamic loader for Mistral 5 standalone & native engine.
const std = @import("std");

pub const CUresult = c_int;
pub const CUdevice = c_int;
pub const CUcontext = *anyopaque;
pub const CUmodule = *anyopaque;
pub const CUfunction = *anyopaque;
pub const CUstream = ?*anyopaque;
pub const CUgraph = *anyopaque;
pub const CUgraphExec = *anyopaque;
pub const CUdeviceptr = u64;

pub const Cuda = struct {
    lib: std.DynLib,
    ctx: CUcontext,
    cuInit: *const fn (c_uint) callconv(.c) CUresult,
    cuDeviceGet: *const fn (*CUdevice, c_int) callconv(.c) CUresult,
    cuDevicePrimaryCtxRetain: *const fn (*CUcontext, CUdevice) callconv(.c) CUresult,
    cuCtxSetCurrent: *const fn (CUcontext) callconv(.c) CUresult,
    cuCtxSynchronize: *const fn () callconv(.c) CUresult,
    cuModuleLoadData: *const fn (*CUmodule, *const anyopaque) callconv(.c) CUresult,
    cuModuleUnload: *const fn (CUmodule) callconv(.c) CUresult,
    cuModuleGetFunction: *const fn (*CUfunction, CUmodule, [*:0]const u8) callconv(.c) CUresult,
    cuMemAlloc_v2: *const fn (*CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemFree_v2: *const fn (CUdeviceptr) callconv(.c) CUresult,
    cuMemsetD8_v2: *const fn (CUdeviceptr, u8, usize) callconv(.c) CUresult,
    cuMemcpyHtoD_v2: *const fn (CUdeviceptr, *const anyopaque, usize) callconv(.c) CUresult,
    cuMemcpyDtoH_v2: *const fn (*anyopaque, CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemcpyHtoDAsync_v2: *const fn (CUdeviceptr, *const anyopaque, usize, CUstream) callconv(.c) CUresult,
    cuMemcpyDtoHAsync_v2: *const fn (*anyopaque, CUdeviceptr, usize, CUstream) callconv(.c) CUresult,
    cuMemcpyDtoDAsync_v2: *const fn (CUdeviceptr, CUdeviceptr, usize, CUstream) callconv(.c) CUresult,
    cuStreamCreate: *const fn (*CUstream, c_uint) callconv(.c) CUresult,
    cuStreamDestroy_v2: *const fn (CUstream) callconv(.c) CUresult,
    cuStreamSynchronize: *const fn (CUstream) callconv(.c) CUresult,
    cuStreamBeginCapture_v2: *const fn (CUstream, c_int) callconv(.c) CUresult,
    cuStreamEndCapture: *const fn (CUstream, *CUgraph) callconv(.c) CUresult,
    cuGraphInstantiateWithFlags: *const fn (*CUgraphExec, CUgraph, u64) callconv(.c) CUresult,
    cuGraphLaunch: *const fn (CUgraphExec, CUstream) callconv(.c) CUresult,
    cuGraphExecDestroy: *const fn (CUgraphExec) callconv(.c) CUresult,
    cuGraphDestroy: *const fn (CUgraph) callconv(.c) CUresult,
    cuLaunchKernel: *const fn (
        CUfunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CUstream,
        ?[*]?*anyopaque,
        ?[*]?*anyopaque,
    ) callconv(.c) CUresult,

    pub fn init(device_ordinal: c_int) !Cuda {
        var lib = std.DynLib.open("libcuda.so.1") catch try std.DynLib.open("libcuda.so");
        errdefer lib.close();

        var c: Cuda = .{
            .lib = lib,
            .ctx = undefined,
            .cuInit = lib.lookup(@TypeOf(@as(Cuda, undefined).cuInit), "cuInit") orelse return error.MissingCudaSymbol,
            .cuDeviceGet = lib.lookup(@TypeOf(@as(Cuda, undefined).cuDeviceGet), "cuDeviceGet") orelse return error.MissingCudaSymbol,
            .cuDevicePrimaryCtxRetain = lib.lookup(@TypeOf(@as(Cuda, undefined).cuDevicePrimaryCtxRetain), "cuDevicePrimaryCtxRetain") orelse return error.MissingCudaSymbol,
            .cuCtxSetCurrent = lib.lookup(@TypeOf(@as(Cuda, undefined).cuCtxSetCurrent), "cuCtxSetCurrent") orelse return error.MissingCudaSymbol,
            .cuCtxSynchronize = lib.lookup(@TypeOf(@as(Cuda, undefined).cuCtxSynchronize), "cuCtxSynchronize") orelse return error.MissingCudaSymbol,
            .cuModuleLoadData = lib.lookup(@TypeOf(@as(Cuda, undefined).cuModuleLoadData), "cuModuleLoadData") orelse return error.MissingCudaSymbol,
            .cuModuleUnload = lib.lookup(@TypeOf(@as(Cuda, undefined).cuModuleUnload), "cuModuleUnload") orelse return error.MissingCudaSymbol,
            .cuModuleGetFunction = lib.lookup(@TypeOf(@as(Cuda, undefined).cuModuleGetFunction), "cuModuleGetFunction") orelse return error.MissingCudaSymbol,
            .cuMemAlloc_v2 = lib.lookup(@TypeOf(@as(Cuda, undefined).cuMemAlloc_v2), "cuMemAlloc_v2") orelse return error.MissingCudaSymbol,
            .cuMemFree_v2 = lib.lookup(@TypeOf(@as(Cuda, undefined).cuMemFree_v2), "cuMemFree_v2") orelse return error.MissingCudaSymbol,
            .cuMemsetD8_v2 = lib.lookup(@TypeOf(@as(Cuda, undefined).cuMemsetD8_v2), "cuMemsetD8_v2") orelse return error.MissingCudaSymbol,
            .cuMemcpyHtoD_v2 = lib.lookup(@TypeOf(@as(Cuda, undefined).cuMemcpyHtoD_v2), "cuMemcpyHtoD_v2") orelse return error.MissingCudaSymbol,
            .cuMemcpyDtoH_v2 = lib.lookup(@TypeOf(@as(Cuda, undefined).cuMemcpyDtoH_v2), "cuMemcpyDtoH_v2") orelse return error.MissingCudaSymbol,
            .cuMemcpyHtoDAsync_v2 = lib.lookup(@TypeOf(@as(Cuda, undefined).cuMemcpyHtoDAsync_v2), "cuMemcpyHtoDAsync_v2") orelse return error.MissingCudaSymbol,
            .cuMemcpyDtoHAsync_v2 = lib.lookup(@TypeOf(@as(Cuda, undefined).cuMemcpyDtoHAsync_v2), "cuMemcpyDtoHAsync_v2") orelse return error.MissingCudaSymbol,
            .cuMemcpyDtoDAsync_v2 = lib.lookup(@TypeOf(@as(Cuda, undefined).cuMemcpyDtoDAsync_v2), "cuMemcpyDtoDAsync_v2") orelse return error.MissingCudaSymbol,
            .cuStreamCreate = lib.lookup(@TypeOf(@as(Cuda, undefined).cuStreamCreate), "cuStreamCreate") orelse return error.MissingCudaSymbol,
            .cuStreamDestroy_v2 = lib.lookup(@TypeOf(@as(Cuda, undefined).cuStreamDestroy_v2), "cuStreamDestroy_v2") orelse return error.MissingCudaSymbol,
            .cuStreamSynchronize = lib.lookup(@TypeOf(@as(Cuda, undefined).cuStreamSynchronize), "cuStreamSynchronize") orelse return error.MissingCudaSymbol,
            .cuStreamBeginCapture_v2 = lib.lookup(@TypeOf(@as(Cuda, undefined).cuStreamBeginCapture_v2), "cuStreamBeginCapture_v2") orelse return error.MissingCudaSymbol,
            .cuStreamEndCapture = lib.lookup(@TypeOf(@as(Cuda, undefined).cuStreamEndCapture), "cuStreamEndCapture") orelse return error.MissingCudaSymbol,
            .cuGraphInstantiateWithFlags = lib.lookup(@TypeOf(@as(Cuda, undefined).cuGraphInstantiateWithFlags), "cuGraphInstantiateWithFlags") orelse return error.MissingCudaSymbol,
            .cuGraphLaunch = lib.lookup(@TypeOf(@as(Cuda, undefined).cuGraphLaunch), "cuGraphLaunch") orelse return error.MissingCudaSymbol,
            .cuGraphExecDestroy = lib.lookup(@TypeOf(@as(Cuda, undefined).cuGraphExecDestroy), "cuGraphExecDestroy") orelse return error.MissingCudaSymbol,
            .cuGraphDestroy = lib.lookup(@TypeOf(@as(Cuda, undefined).cuGraphDestroy), "cuGraphDestroy") orelse return error.MissingCudaSymbol,
            .cuLaunchKernel = lib.lookup(@TypeOf(@as(Cuda, undefined).cuLaunchKernel), "cuLaunchKernel") orelse return error.MissingCudaSymbol,
        };

        try check(c.cuInit(0));
        var dev: CUdevice = 0;
        try check(c.cuDeviceGet(&dev, device_ordinal));
        try check(c.cuDevicePrimaryCtxRetain(&c.ctx, dev));
        try check(c.cuCtxSetCurrent(c.ctx));
        return c;
    }

    pub fn deinit(self: *Cuda) void {
        self.lib.close();
        self.* = undefined;
    }

    pub fn alloc(self: *const Cuda, bytes: usize) !CUdeviceptr {
        var ptr: CUdeviceptr = 0;
        try check(self.cuMemAlloc_v2(&ptr, bytes));
        return ptr;
    }

    pub fn free(self: *const Cuda, ptr: CUdeviceptr) void {
        if (ptr != 0) _ = self.cuMemFree_v2(ptr);
    }

    pub fn zero(self: *const Cuda, ptr: CUdeviceptr, bytes: usize) !void {
        try check(self.cuMemsetD8_v2(ptr, 0, bytes));
    }

    pub fn htod(self: *const Cuda, dst: CUdeviceptr, src: []const u8) !void {
        try check(self.cuMemcpyHtoD_v2(dst, src.ptr, src.len));
    }

    pub fn dtoh(self: *const Cuda, dst: []u8, src: CUdeviceptr) !void {
        try check(self.cuMemcpyDtoH_v2(dst.ptr, src, dst.len));
    }

    pub fn sync(self: *const Cuda) !void {
        try check(self.cuCtxSynchronize());
    }

    pub fn loadModule(self: *const Cuda, cubin: []const u8) !CUmodule {
        var mod: CUmodule = undefined;
        try check(self.cuModuleLoadData(&mod, cubin.ptr));
        return mod;
    }

    pub fn getFn(self: *const Cuda, mod: CUmodule, name: [*:0]const u8) !CUfunction {
        var f: CUfunction = undefined;
        try check(self.cuModuleGetFunction(&f, mod, name));
        return f;
    }

    pub fn getOptionalFn(self: *const Cuda, mod: CUmodule, name: [*:0]const u8) ?CUfunction {
        var f: CUfunction = undefined;
        return if (self.cuModuleGetFunction(&f, mod, name) == 0) f else null;
    }

    pub fn createStream(self: *const Cuda) !CUstream {
        var s: CUstream = null;
        try check(self.cuStreamCreate(&s, 1));
        return s;
    }

    pub fn syncStream(self: *const Cuda, s: CUstream) !void {
        try check(self.cuStreamSynchronize(s));
    }

    pub fn htodAsync(self: *const Cuda, dst: CUdeviceptr, src: []const u8, s: CUstream) !void {
        try check(self.cuMemcpyHtoDAsync_v2(dst, src.ptr, src.len, s));
    }

    pub fn dtohAsync(self: *const Cuda, dst: []u8, src: CUdeviceptr, s: CUstream) !void {
        try check(self.cuMemcpyDtoHAsync_v2(dst.ptr, src, dst.len, s));
    }

    pub fn dtodAsync(self: *const Cuda, dst: CUdeviceptr, src: CUdeviceptr, bytes: usize, s: CUstream) !void {
        try check(self.cuMemcpyDtoDAsync_v2(dst, src, bytes, s));
    }

    pub fn launchOn(
        self: *const Cuda,
        s: CUstream,
        f: CUfunction,
        grid: [3]u32,
        block: [3]u32,
        smem: u32,
        params: []?*anyopaque,
    ) !void {
        try check(self.cuLaunchKernel(
            f,
            grid[0],
            grid[1],
            grid[2],
            block[0],
            block[1],
            block[2],
            smem,
            s,
            params.ptr,
            null,
        ));
    }

    pub fn launch(
        self: *const Cuda,
        f: CUfunction,
        grid: [3]u32,
        block: [3]u32,
        smem: u32,
        params: []?*anyopaque,
    ) !void {
        return self.launchOn(null, f, grid, block, smem, params);
    }
};

pub fn check(r: CUresult) !void {
    if (r != 0) {
        std.debug.print("CUDA error code: {d}\n", .{r});
        return error.CudaError;
    }
}
