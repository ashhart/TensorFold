//! Minimal HIP Runtime + optional RCCL dynamic loader for Mistral 5 gfx1201 TP1/TP2 engine.
const std = @import("std");

pub const HipResult = c_int;
pub const HipDevice = c_int;
pub const HipDevicePtr = ?*anyopaque;
pub const HipStream = ?*opaque {};
pub const HipEvent = ?*opaque {};
pub const HipModule = ?*opaque {};
pub const HipFunction = ?*opaque {};
pub const HipGraph = ?*opaque {};
pub const HipGraphExec = ?*opaque {};
pub const RcclComm = ?*opaque {};

pub const host_malloc_default: c_uint = 0;
pub const host_malloc_portable: c_uint = 1;
pub const host_malloc_mapped: c_uint = 2;
pub const host_malloc_coherent: c_uint = 0x40000000;

pub const CoherentBuf = struct {
    host: []u8 = &.{},
    dev: u64 = 0,
};

pub const stream_non_blocking: c_uint = 1;
pub const event_disable_timing: c_uint = 2;
pub const capture_mode_global: c_int = 0;
pub const capture_mode_relaxed: c_int = 2;

pub const rccl_dtype_u8: c_int = 1;
pub const rccl_dtype_bf16: c_int = 9;
pub const rccl_dtype_f32: c_int = 7;
pub const rccl_sum: c_int = 0;

pub const Hip = struct {
    lib: std.DynLib,
    hipInit: *const fn (c_uint) callconv(.c) HipResult,
    hipGetDeviceCount: *const fn (*c_int) callconv(.c) HipResult,
    hipSetDevice: *const fn (HipDevice) callconv(.c) HipResult,
    hipDeviceGetName: *const fn ([*]u8, c_int, HipDevice) callconv(.c) HipResult,
    hipDeviceSynchronize: *const fn () callconv(.c) HipResult,
    hipMemGetInfo: *const fn (*usize, *usize) callconv(.c) HipResult,
    hipMalloc: *const fn (*HipDevicePtr, usize) callconv(.c) HipResult,
    hipFree: *const fn (HipDevicePtr) callconv(.c) HipResult,
    hipHostMalloc: *const fn (*HipDevicePtr, usize, c_uint) callconv(.c) HipResult,
    hipHostFree: *const fn (HipDevicePtr) callconv(.c) HipResult,
    hipHostGetDevicePointer: *const fn (*HipDevicePtr, ?*anyopaque, c_uint) callconv(.c) HipResult,
    hipMemset: *const fn (HipDevicePtr, c_int, usize) callconv(.c) HipResult,
    hipMemsetAsync: *const fn (HipDevicePtr, c_int, usize, HipStream) callconv(.c) HipResult,
    hipMemcpyHtoD: *const fn (HipDevicePtr, *const anyopaque, usize) callconv(.c) HipResult,
    hipMemcpyDtoH: *const fn (*anyopaque, HipDevicePtr, usize) callconv(.c) HipResult,
    hipMemcpyHtoDAsync: *const fn (HipDevicePtr, *const anyopaque, usize, HipStream) callconv(.c) HipResult,
    hipMemcpyDtoHAsync: *const fn (*anyopaque, HipDevicePtr, usize, HipStream) callconv(.c) HipResult,
    hipMemcpyDtoDAsync: *const fn (HipDevicePtr, HipDevicePtr, usize, HipStream) callconv(.c) HipResult,
    hipDeviceCanAccessPeer: *const fn (*c_int, HipDevice, HipDevice) callconv(.c) HipResult,
    hipDeviceEnablePeerAccess: *const fn (HipDevice, c_uint) callconv(.c) HipResult,
    hipMemcpyPeerAsync: *const fn (HipDevicePtr, HipDevice, HipDevicePtr, HipDevice, usize, HipStream) callconv(.c) HipResult,
    hipStreamCreateWithFlags: *const fn (*HipStream, c_uint) callconv(.c) HipResult,
    hipStreamDestroy: *const fn (HipStream) callconv(.c) HipResult,
    hipStreamSynchronize: *const fn (HipStream) callconv(.c) HipResult,
    hipEventCreateWithFlags: *const fn (*HipEvent, c_uint) callconv(.c) HipResult,
    hipEventDestroy: *const fn (HipEvent) callconv(.c) HipResult,
    hipEventRecord: *const fn (HipEvent, HipStream) callconv(.c) HipResult,
    hipEventElapsedTime: *const fn (*f32, HipEvent, HipEvent) callconv(.c) HipResult,
    hipStreamWaitEvent: *const fn (HipStream, HipEvent, c_uint) callconv(.c) HipResult,
    hipModuleLoadData: *const fn (*HipModule, *const anyopaque) callconv(.c) HipResult,
    hipModuleUnload: *const fn (HipModule) callconv(.c) HipResult,
    hipModuleGetFunction: *const fn (*HipFunction, HipModule, [*:0]const u8) callconv(.c) HipResult,
    hipModuleLaunchKernel: *const fn (
        HipFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        HipStream,
        ?[*]?*anyopaque,
        ?[*]?*anyopaque,
    ) callconv(.c) HipResult,
    hipStreamBeginCapture: *const fn (HipStream, c_int) callconv(.c) HipResult,
    hipStreamEndCapture: *const fn (HipStream, *HipGraph) callconv(.c) HipResult,
    hipGraphInstantiate: *const fn (*HipGraphExec, HipGraph, ?*anyopaque, ?[*]u8, usize) callconv(.c) HipResult,
    hipGraphLaunch: *const fn (HipGraphExec, HipStream) callconv(.c) HipResult,
    hipGraphExecDestroy: *const fn (HipGraphExec) callconv(.c) HipResult,
    hipGraphDestroy: *const fn (HipGraph) callconv(.c) HipResult,

    pub fn open() !Hip {
        // Default ROCm CLR HW AQL queues to 2 (main + aux DAG stream) so all 16 slots hit 2-pipe overlap.
        const c_env = struct { extern "c" fn setenv([*:0]const u8, [*:0]const u8, c_int) c_int; };
        _ = c_env.setenv("GPU_MAX_HW_QUEUES", "2", 0);
        const candidates = [_][]const u8{
            "libamdhip64.so",
            "libamdhip64.so.7",
            "libamdhip64.so.6",
            "/opt/rocm/lib/libamdhip64.so",
            "/opt/rocm/lib/libamdhip64.so.7",
        };
        var maybe_lib: ?std.DynLib = null;
        for (candidates) |path| {
            if (std.DynLib.open(path)) |l| {
                maybe_lib = l;
                break;
            } else |_| {}
        }
        var lib = maybe_lib orelse return error.HipLibraryNotFound;
        errdefer lib.close();

        const h: Hip = .{
            .lib = lib,
            .hipInit = lib.lookup(@TypeOf(@as(Hip, undefined).hipInit), "hipInit") orelse return error.MissingHipSymbol,
            .hipGetDeviceCount = lib.lookup(@TypeOf(@as(Hip, undefined).hipGetDeviceCount), "hipGetDeviceCount") orelse return error.MissingHipSymbol,
            .hipSetDevice = lib.lookup(@TypeOf(@as(Hip, undefined).hipSetDevice), "hipSetDevice") orelse return error.MissingHipSymbol,
            .hipDeviceGetName = lib.lookup(@TypeOf(@as(Hip, undefined).hipDeviceGetName), "hipDeviceGetName") orelse return error.MissingHipSymbol,
            .hipDeviceSynchronize = lib.lookup(@TypeOf(@as(Hip, undefined).hipDeviceSynchronize), "hipDeviceSynchronize") orelse return error.MissingHipSymbol,
            .hipMemGetInfo = lib.lookup(@TypeOf(@as(Hip, undefined).hipMemGetInfo), "hipMemGetInfo") orelse return error.MissingHipSymbol,
            .hipMalloc = lib.lookup(@TypeOf(@as(Hip, undefined).hipMalloc), "hipMalloc") orelse return error.MissingHipSymbol,
            .hipFree = lib.lookup(@TypeOf(@as(Hip, undefined).hipFree), "hipFree") orelse return error.MissingHipSymbol,
            .hipHostMalloc = lib.lookup(@TypeOf(@as(Hip, undefined).hipHostMalloc), "hipHostMalloc") orelse return error.MissingHipSymbol,
            .hipHostFree = lib.lookup(@TypeOf(@as(Hip, undefined).hipHostFree), "hipHostFree") orelse return error.MissingHipSymbol,
            .hipHostGetDevicePointer = lib.lookup(@TypeOf(@as(Hip, undefined).hipHostGetDevicePointer), "hipHostGetDevicePointer") orelse return error.MissingHipSymbol,
            .hipMemset = lib.lookup(@TypeOf(@as(Hip, undefined).hipMemset), "hipMemset") orelse return error.MissingHipSymbol,
            .hipMemsetAsync = lib.lookup(@TypeOf(@as(Hip, undefined).hipMemsetAsync), "hipMemsetAsync") orelse return error.MissingHipSymbol,
            .hipMemcpyHtoD = lib.lookup(@TypeOf(@as(Hip, undefined).hipMemcpyHtoD), "hipMemcpyHtoD") orelse return error.MissingHipSymbol,
            .hipMemcpyDtoH = lib.lookup(@TypeOf(@as(Hip, undefined).hipMemcpyDtoH), "hipMemcpyDtoH") orelse return error.MissingHipSymbol,
            .hipMemcpyHtoDAsync = lib.lookup(@TypeOf(@as(Hip, undefined).hipMemcpyHtoDAsync), "hipMemcpyHtoDAsync") orelse return error.MissingHipSymbol,
            .hipMemcpyDtoHAsync = lib.lookup(@TypeOf(@as(Hip, undefined).hipMemcpyDtoHAsync), "hipMemcpyDtoHAsync") orelse return error.MissingHipSymbol,
            .hipMemcpyDtoDAsync = lib.lookup(@TypeOf(@as(Hip, undefined).hipMemcpyDtoDAsync), "hipMemcpyDtoDAsync") orelse return error.MissingHipSymbol,
            .hipDeviceCanAccessPeer = lib.lookup(@TypeOf(@as(Hip, undefined).hipDeviceCanAccessPeer), "hipDeviceCanAccessPeer") orelse return error.MissingHipSymbol,
            .hipDeviceEnablePeerAccess = lib.lookup(@TypeOf(@as(Hip, undefined).hipDeviceEnablePeerAccess), "hipDeviceEnablePeerAccess") orelse return error.MissingHipSymbol,
            .hipMemcpyPeerAsync = lib.lookup(@TypeOf(@as(Hip, undefined).hipMemcpyPeerAsync), "hipMemcpyPeerAsync") orelse return error.MissingHipSymbol,
            .hipStreamCreateWithFlags = lib.lookup(@TypeOf(@as(Hip, undefined).hipStreamCreateWithFlags), "hipStreamCreateWithFlags") orelse return error.MissingHipSymbol,
            .hipStreamDestroy = lib.lookup(@TypeOf(@as(Hip, undefined).hipStreamDestroy), "hipStreamDestroy") orelse return error.MissingHipSymbol,
            .hipStreamSynchronize = lib.lookup(@TypeOf(@as(Hip, undefined).hipStreamSynchronize), "hipStreamSynchronize") orelse return error.MissingHipSymbol,
            .hipEventCreateWithFlags = lib.lookup(@TypeOf(@as(Hip, undefined).hipEventCreateWithFlags), "hipEventCreateWithFlags") orelse return error.MissingHipSymbol,
            .hipEventDestroy = lib.lookup(@TypeOf(@as(Hip, undefined).hipEventDestroy), "hipEventDestroy") orelse return error.MissingHipSymbol,
            .hipEventRecord = lib.lookup(@TypeOf(@as(Hip, undefined).hipEventRecord), "hipEventRecord") orelse return error.MissingHipSymbol,
            .hipEventElapsedTime = lib.lookup(@TypeOf(@as(Hip, undefined).hipEventElapsedTime), "hipEventElapsedTime") orelse return error.MissingHipSymbol,
            .hipStreamWaitEvent = lib.lookup(@TypeOf(@as(Hip, undefined).hipStreamWaitEvent), "hipStreamWaitEvent") orelse return error.MissingHipSymbol,
            .hipModuleLoadData = lib.lookup(@TypeOf(@as(Hip, undefined).hipModuleLoadData), "hipModuleLoadData") orelse return error.MissingHipSymbol,
            .hipModuleUnload = lib.lookup(@TypeOf(@as(Hip, undefined).hipModuleUnload), "hipModuleUnload") orelse return error.MissingHipSymbol,
            .hipModuleGetFunction = lib.lookup(@TypeOf(@as(Hip, undefined).hipModuleGetFunction), "hipModuleGetFunction") orelse return error.MissingHipSymbol,
            .hipModuleLaunchKernel = lib.lookup(@TypeOf(@as(Hip, undefined).hipModuleLaunchKernel), "hipModuleLaunchKernel") orelse return error.MissingHipSymbol,
            .hipStreamBeginCapture = lib.lookup(@TypeOf(@as(Hip, undefined).hipStreamBeginCapture), "hipStreamBeginCapture") orelse return error.MissingHipSymbol,
            .hipStreamEndCapture = lib.lookup(@TypeOf(@as(Hip, undefined).hipStreamEndCapture), "hipStreamEndCapture") orelse return error.MissingHipSymbol,
            .hipGraphInstantiate = lib.lookup(@TypeOf(@as(Hip, undefined).hipGraphInstantiate), "hipGraphInstantiate") orelse return error.MissingHipSymbol,
            .hipGraphLaunch = lib.lookup(@TypeOf(@as(Hip, undefined).hipGraphLaunch), "hipGraphLaunch") orelse return error.MissingHipSymbol,
            .hipGraphExecDestroy = lib.lookup(@TypeOf(@as(Hip, undefined).hipGraphExecDestroy), "hipGraphExecDestroy") orelse return error.MissingHipSymbol,
            .hipGraphDestroy = lib.lookup(@TypeOf(@as(Hip, undefined).hipGraphDestroy), "hipGraphDestroy") orelse return error.MissingHipSymbol,
        };
        try check(h.hipInit(0));
        return h;
    }

    pub fn deinit(self: *Hip) void {
        self.lib.close();
        self.* = undefined;
    }

    pub fn deviceCount(self: *const Hip) !usize {
        var n: c_int = 0;
        try check(self.hipGetDeviceCount(&n));
        if (n < 0) return error.InvalidDeviceCount;
        return @intCast(n);
    }

    pub fn setDevice(self: *const Hip, dev: HipDevice) !void {
        try check(self.hipSetDevice(dev));
    }

    pub fn memInfo(self: *const Hip) !struct { free: usize, total: usize } {
        var free_b: usize = 0;
        var total_b: usize = 0;
        try check(self.hipMemGetInfo(&free_b, &total_b));
        return .{ .free = free_b, .total = total_b };
    }

    pub fn alloc(self: *const Hip, bytes: usize) !u64 {
        var ptr: HipDevicePtr = null;
        try check(self.hipMalloc(&ptr, @max(bytes, 16)));
        return ptrToU64(ptr);
    }

    pub fn free(self: *const Hip, addr: u64) void {
        if (addr != 0) _ = self.hipFree(u64ToPtr(addr));
    }

    pub fn hostAlloc(self: *const Hip, bytes: usize) ![]u8 {
        var ptr: HipDevicePtr = null;
        try check(self.hipHostMalloc(&ptr, @max(bytes, 16), host_malloc_portable));
        const raw: [*]u8 = @ptrCast(ptr orelse return error.HipOutOfHostMemory);
        return raw[0..bytes];
    }

    pub fn hostFree(self: *const Hip, slice: []u8) void {
        if (slice.len > 0) _ = self.hipHostFree(@ptrCast(slice.ptr));
    }

    pub fn hostAllocCoherent(self: *const Hip, bytes: usize) !CoherentBuf {
        var ptr: HipDevicePtr = null;
        const flags = host_malloc_portable | host_malloc_mapped | host_malloc_coherent;
        try check(self.hipHostMalloc(&ptr, @max(bytes, 16), flags));
        errdefer if (ptr != null) {
            _ = self.hipHostFree(ptr);
        };
        var dev_ptr: HipDevicePtr = null;
        try check(self.hipHostGetDevicePointer(&dev_ptr, ptr, 0));
        const raw: [*]u8 = @ptrCast(ptr orelse return error.HipOutOfHostMemory);
        const slice = raw[0..bytes];
        @memset(slice, 0);
        return .{ .host = slice, .dev = ptrToU64(dev_ptr) };
    }

    pub fn hostDevicePtr(self: *const Hip, host: []u8) !u64 {
        if (host.len == 0) return 0;
        var dev_ptr: HipDevicePtr = null;
        try check(self.hipHostGetDevicePointer(&dev_ptr, @ptrCast(host.ptr), 0));
        return ptrToU64(dev_ptr);
    }

    pub fn zero(self: *const Hip, addr: u64, bytes: usize) !void {
        if (bytes == 0) return;
        try check(self.hipMemset(u64ToPtr(addr), 0, bytes));
    }

    pub fn zeroAsync(self: *const Hip, addr: u64, bytes: usize, s: HipStream) !void {
        if (bytes == 0) return;
        try check(self.hipMemsetAsync(u64ToPtr(addr), 0, bytes, s));
    }

    pub fn htod(self: *const Hip, dst: u64, src: []const u8) !void {
        if (src.len == 0) return;
        try check(self.hipMemcpyHtoD(u64ToPtr(dst), src.ptr, src.len));
    }

    pub fn dtoh(self: *const Hip, dst: []u8, src: u64) !void {
        if (dst.len == 0) return;
        try check(self.hipMemcpyDtoH(dst.ptr, u64ToPtr(src), dst.len));
    }

    pub fn htodAsync(self: *const Hip, dst: u64, src: []const u8, s: HipStream) !void {
        if (src.len == 0) return;
        try check(self.hipMemcpyHtoDAsync(u64ToPtr(dst), src.ptr, src.len, s));
    }

    pub fn dtohAsync(self: *const Hip, dst: []u8, src: u64, s: HipStream) !void {
        if (dst.len == 0) return;
        try check(self.hipMemcpyDtoHAsync(dst.ptr, u64ToPtr(src), dst.len, s));
    }

    pub fn dtodAsync(self: *const Hip, dst: u64, src: u64, bytes: usize, s: HipStream) !void {
        if (bytes == 0) return;
        try check(self.hipMemcpyDtoDAsync(u64ToPtr(dst), u64ToPtr(src), bytes, s));
    }

    pub fn peerCopyAsync(self: *const Hip, dst: u64, dst_dev: HipDevice, src: u64, src_dev: HipDevice, bytes: usize, s: HipStream) !void {
        if (bytes == 0) return;
        try check(self.hipMemcpyPeerAsync(u64ToPtr(dst), dst_dev, u64ToPtr(src), src_dev, bytes, s));
    }

    pub fn tryEnablePeer(self: *const Hip, src_dev: HipDevice, peer_dev: HipDevice) bool {
        var can: c_int = 0;
        if (self.hipDeviceCanAccessPeer(&can, src_dev, peer_dev) != 0 or can == 0) return false;
        if (self.hipSetDevice(src_dev) != 0) return false;
        const r = self.hipDeviceEnablePeerAccess(peer_dev, 0);
        return r == 0 or r == 704;
    }

    pub fn syncDevice(self: *const Hip) !void {
        try check(self.hipDeviceSynchronize());
    }

    pub fn createStream(self: *const Hip) !HipStream {
        var s: HipStream = null;
        try check(self.hipStreamCreateWithFlags(&s, stream_non_blocking));
        return s;
    }

    pub fn destroyStream(self: *const Hip, s: HipStream) void {
        if (s != null) _ = self.hipStreamDestroy(s);
    }

    pub fn syncStream(self: *const Hip, s: HipStream) !void {
        try check(self.hipStreamSynchronize(s));
    }

    pub fn createEvent(self: *const Hip) !HipEvent {
        var ev: HipEvent = null;
        try check(self.hipEventCreateWithFlags(&ev, event_disable_timing));
        return ev;
    }

    pub fn createTimedEvent(self: *const Hip) !HipEvent {
        var ev: HipEvent = null;
        try check(self.hipEventCreateWithFlags(&ev, 0));
        return ev;
    }

    pub fn eventElapsedMs(self: *const Hip, start: HipEvent, stop: HipEvent) !f32 {
        var ms: f32 = 0.0;
        try check(self.hipEventElapsedTime(&ms, start, stop));
        return ms;
    }

    pub fn destroyEvent(self: *const Hip, ev: HipEvent) void {
        if (ev != null) _ = self.hipEventDestroy(ev);
    }

    pub fn recordEvent(self: *const Hip, ev: HipEvent, s: HipStream) !void {
        try check(self.hipEventRecord(ev, s));
    }

    pub fn streamWaitEvent(self: *const Hip, s: HipStream, ev: HipEvent) !void {
        try check(self.hipStreamWaitEvent(s, ev, 0));
    }

    pub fn loadModule(self: *const Hip, hsaco: []const u8) !HipModule {
        var mod: HipModule = null;
        try check(self.hipModuleLoadData(&mod, hsaco.ptr));
        return mod;
    }

    pub fn getFn(self: *const Hip, mod: HipModule, name: [*:0]const u8) !HipFunction {
        var f: HipFunction = null;
        try check(self.hipModuleGetFunction(&f, mod, name));
        return f;
    }

    pub fn getOptionalFn(self: *const Hip, mod: HipModule, name: [*:0]const u8) ?HipFunction {
        var f: HipFunction = null;
        return if (self.hipModuleGetFunction(&f, mod, name) == 0) f else null;
    }

    pub fn launchOn(
        self: *const Hip,
        s: HipStream,
        f: HipFunction,
        grid: [3]u32,
        block: [3]u32,
        smem: u32,
        params: []?*anyopaque,
    ) !void {
        try check(self.hipModuleLaunchKernel(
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

    pub fn launch(self: *const Hip, f: HipFunction, grid: [3]u32, block: [3]u32, smem: u32, params: []?*anyopaque) !void {
        return self.launchOn(null, f, grid, block, smem, params);
    }
};

pub const Rccl = struct {
    lib: std.DynLib,
    ncclCommInitAll: *const fn ([*]RcclComm, c_int, [*]const c_int) callconv(.c) c_int,
    ncclCommDestroy: *const fn (RcclComm) callconv(.c) c_int,
    ncclAllReduce: *const fn (?*const anyopaque, ?*anyopaque, usize, c_int, c_int, RcclComm, HipStream) callconv(.c) c_int,
    ncclSend: *const fn (?*const anyopaque, usize, c_int, c_int, RcclComm, HipStream) callconv(.c) c_int,
    ncclRecv: *const fn (?*anyopaque, usize, c_int, c_int, RcclComm, HipStream) callconv(.c) c_int,
    ncclGroupStart: *const fn () callconv(.c) c_int,
    ncclGroupEnd: *const fn () callconv(.c) c_int,

    pub fn tryOpen() ?Rccl {
        const candidates = [_][]const u8{
            "librccl.so.1",
            "librccl.so",
            "/opt/rocm/lib/librccl.so.1",
            "/opt/rocm/lib/librccl.so",
        };
        for (candidates) |path| {
            var lib = std.DynLib.open(path) catch continue;
            const init_all = lib.lookup(@TypeOf(@as(Rccl, undefined).ncclCommInitAll), "ncclCommInitAll") orelse {
                lib.close();
                continue;
            };
            const destroy = lib.lookup(@TypeOf(@as(Rccl, undefined).ncclCommDestroy), "ncclCommDestroy") orelse {
                lib.close();
                continue;
            };
            const reduce = lib.lookup(@TypeOf(@as(Rccl, undefined).ncclAllReduce), "ncclAllReduce") orelse {
                lib.close();
                continue;
            };
            const send_fn = lib.lookup(@TypeOf(@as(Rccl, undefined).ncclSend), "ncclSend") orelse {
                lib.close();
                continue;
            };
            const recv_fn = lib.lookup(@TypeOf(@as(Rccl, undefined).ncclRecv), "ncclRecv") orelse {
                lib.close();
                continue;
            };
            const gstart = lib.lookup(@TypeOf(@as(Rccl, undefined).ncclGroupStart), "ncclGroupStart") orelse {
                lib.close();
                continue;
            };
            const gend = lib.lookup(@TypeOf(@as(Rccl, undefined).ncclGroupEnd), "ncclGroupEnd") orelse {
                lib.close();
                continue;
            };
            return .{
                .lib = lib,
                .ncclCommInitAll = init_all,
                .ncclCommDestroy = destroy,
                .ncclAllReduce = reduce,
                .ncclSend = send_fn,
                .ncclRecv = recv_fn,
                .ncclGroupStart = gstart,
                .ncclGroupEnd = gend,
            };
        }
        return null;
    }

    pub fn deinit(self: *Rccl) void {
        self.lib.close();
        self.* = undefined;
    }
};

pub fn ptrToU64(p: HipDevicePtr) u64 {
    return if (p) |non_null| @intFromPtr(non_null) else 0;
}

pub fn u64ToPtr(addr: u64) HipDevicePtr {
    return if (addr != 0) @ptrFromInt(addr) else null;
}

pub fn check(r: HipResult) !void {
    if (r != 0) {
        std.debug.print("HIP error code: {d}\n", .{r});
        return error.HipError;
    }
}

test "hip_api: device pointer integer conversions round-trip cleanly" {
    try std.testing.expectEqual(@as(u64, 0), ptrToU64(null));
    try std.testing.expectEqual(@as(HipDevicePtr, null), u64ToPtr(0));
    const sample: u64 = 0x7f00_1234_0000;
    try std.testing.expectEqual(sample, ptrToU64(u64ToPtr(sample)));
}
