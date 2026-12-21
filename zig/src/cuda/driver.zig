//! The CUDA driver opened at run time: libcuda.so.1's versioned entry points in one table, and checked calls.

const std = @import("std");
const platform = @import("sys");
const abi = @import("abi.zig");

pub const Error = error{ CopySourceLimit, StageBusy, StageUnprepared, UnownedCaptureSource, OutOfMemory, DriverUnavailable, DriverTooOld, WrongGpu, MissingSymbol, CudaFailed, CudaContextLost, GraphNotPermitted, OutOfDeviceMemory, NotReady, NotFound, Invalid };

const kernels = @import("kernels.zig");

fn targetsVolta(built_sm: ?u32, sms: []const u32) bool {
    if (built_sm) |sm| return sm == 70;
    return std.mem.indexOfScalar(u32, sms, 70) != null;
}

/// The oldest CUDA version (cuDriverGetVersion) the kernels load on: CUDA 12.9 for sm_70 builds, CUDA 13.0 otherwise.
pub const min_version: c_int = if (targetsVolta(kernels.built_sm, kernels.target_sms)) 12090 else 13000;
/// The NVIDIA driver branch matching `min_version`.
pub const min_branch = if (targetsVolta(kernels.built_sm, kernels.target_sms)) "R575" else "R580";

pub const Driver = struct {
    lib: platform.DynLib,
    api: abi.Api,
    /// cuFuncGetName (CUDA 12.3+; optional: an older driver opens without it): a failed launch names its kernel
    func_name: ?FuncGetName = null,
    /// Optional, as cuFuncGetName: only TF_CUDA_HOST_WFE's stream waits use it.
    write_value32: ?WriteValue32 = null,
    /// Optional (CUDA 12.0+ Hopper/Blackwell TMA): cuTensorMapEncodeTiled for 2D TMA loads.
    tensor_map_encode_tiled: ?abi.TensorMapEncodeTiled = null,
    /// Optional (CUDA 11.2+ stream-ordered mempool): non-synchronizing pool allocations for prompt-cache snapshots.
    device_get_default_mem_pool: ?abi.DeviceGetDefaultMemPool = null,
    mem_pool_set_attribute: ?abi.MemPoolSetAttribute = null,
    mem_alloc_async: ?abi.MemAllocAsync = null,
    mem_free_async: ?abi.MemFreeAsync = null,

    pub const FuncGetName = *const fn (*?[*:0]const u8, abi.Function) callconv(.c) abi.Result;
    pub const WriteValue32 = *const fn (abi.Stream, abi.DevicePtr, u32, c_uint) callconv(.c) abi.Result;

    pub fn open() Error!Driver {
        return openPath(platform.cuda_driver);
    }

    /// Resolves every field of `abi.Api` by its exact name; a missing symbol refuses the whole driver.
    pub fn openPath(path: []const u8) Error!Driver {
        var lib = platform.DynLib.open(path) catch return error.DriverUnavailable;
        errdefer lib.close();
        var api: abi.Api = undefined;
        const info = @typeInfo(abi.Api).@"struct";
        inline for (info.field_names, info.field_types) |name, T| {
            @field(api, name) = lib.lookup(T, name) orelse {
                std.log.err("{s} has no {s}", .{ path, name });
                return error.MissingSymbol;
            };
        }
        const d: Driver = .{
            .lib = lib,
            .api = api,
            .func_name = lib.lookup(FuncGetName, "cuFuncGetName"),
            .write_value32 = lib.lookup(WriteValue32, "cuStreamWriteValue32_v2"),
            .tensor_map_encode_tiled = lib.lookup(abi.TensorMapEncodeTiled, "cuTensorMapEncodeTiled"),
            .device_get_default_mem_pool = lib.lookup(abi.DeviceGetDefaultMemPool, "cuDeviceGetDefaultMemPool"),
            .mem_pool_set_attribute = lib.lookup(abi.MemPoolSetAttribute, "cuMemPoolSetAttribute"),
            .mem_alloc_async = lib.lookup(abi.MemAllocAsync, "cuMemAllocAsync"),
            .mem_free_async = lib.lookup(abi.MemFreeAsync, "cuMemFreeAsync"),
        };
        try d.check(api.cuInit(0), "cuInit");
        var buf: [256]u8 = undefined;
        if (d.tooOld(&buf)) |why| {
            std.log.err("{s}", .{why});
            return error.DriverTooOld;
        }
        return d;
    }

    /// Why this driver cannot load the kernels, read before any image: an older one crashes inside cuModuleLoadData.
    pub fn tooOld(self: *const Driver, buf: []u8) ?[]const u8 {
        var v: c_int = 0;
        if (self.api.cuDriverGetVersion(&v) != abi.success) v = 0;
        return refusal(v, buf);
    }

    pub fn close(self: *Driver) void {
        if (@import("copy_source.zig").keepDriver(self)) return;
        @import("download_stage.zig").closeDriver(self);
        self.lib.close();
    }

    pub fn synchronize(self: *const Driver) Error!void {
        try @import("copy_source.zig").synchronizeContext(self);
    }
    /// Logs a failed call with the driver's own name and text for the code; NOT_READY is a state, not a failure.
    pub fn check(self: *const Driver, res: abi.Result, what: []const u8) Error!void {
        if (res == abi.success) return;
        if (res == abi.error_not_ready) return error.NotReady;
        _ = self.result(res) catch {}; // publish a sticky fault before logging or caller cleanup
        std.log.err("{s}: {s} ({d}) {s}{s}", .{ what, self.errorName(res), res, self.errorText(res), shutdownNote(res) });
        return errorOf(res);
    }

    /// Classifies a driver result and publishes sticky execution faults for the calling thread's context.
    pub fn result(self: *const Driver, res: abi.Result) Error!void {
        if (res == abi.success) return;
        @import("context_health.zig").observe(self, @import("copy_source.zig").current(), res);
        return errorOf(res);
    }

    /// The error a failed call returns (`check` without its log line, for callers that log more).
    pub fn errorOf(res: abi.Result) Error {
        if (@import("context_health.zig").sticky(res)) return error.CudaContextLost;
        return switch (res) {
            2 => error.OutOfDeviceMemory,
            abi.error_not_found => error.NotFound,
            abi.error_not_ready => error.NotReady,
            else => error.CudaFailed,
        };
    }

    /// The driver's name for the code, else knownName's: during the exit's teardown cuGetErrorName fails too.
    pub fn errorName(self: *const Driver, res: abi.Result) []const u8 {
        var s: ?[*:0]const u8 = null;
        if (self.api.cuGetErrorName(res, &s) == abi.success) if (s) |p| return std.mem.span(p);
        return knownName(res) orelse "CUDA_ERROR_UNKNOWN_CODE";
    }

    /// A kernel's symbol name (cuFuncGetName), or "?" when the driver cannot say.
    pub fn functionName(self: *const Driver, f: abi.Function) []const u8 {
        const get = self.func_name orelse return "?";
        var s: ?[*:0]const u8 = null;
        if (get(&s, f) != abi.success) return "?";
        return if (s) |p| std.mem.span(p) else "?";
    }

    pub fn errorText(self: *const Driver, res: abi.Result) []const u8 {
        var s: ?[*:0]const u8 = null;
        if (self.api.cuGetErrorString(res, &s) != abi.success) return "";
        return if (s) |p| std.mem.span(p) else "";
    }

    /// The driver's CUDA version as 1000 * major + 10 * minor.
    pub fn version(self: *const Driver) Error!c_int {
        var v: c_int = 0;
        try self.check(self.api.cuDriverGetVersion(&v), "cuDriverGetVersion");
        return v;
    }

    pub fn deviceCount(self: *const Driver) Error!c_int {
        var n: c_int = 0;
        try self.check(self.api.cuDeviceGetCount(&n), "cuDeviceGetCount");
        return n;
    }

    /// Device `ordinal`'s compute capability as 10 * major + minor, read without making a context.
    pub fn capability(self: *const Driver, ordinal: c_int) Error!u32 {
        var dev: abi.Device = 0;
        try self.check(self.api.cuDeviceGet(&dev, ordinal), "cuDeviceGet");
        var major: c_int = 0;
        var minor: c_int = 0;
        try self.check(self.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev), "cuDeviceGetAttribute");
        try self.check(self.api.cuDeviceGetAttribute(&minor, .compute_capability_minor, dev), "cuDeviceGetAttribute");
        return @intCast(10 * major + minor);
    }

    /// The current context's device's compute capability as 10 * major + minor.
    pub fn currentCapability(self: *const Driver) Error!u32 {
        var dev: abi.Device = 0;
        try self.check(self.api.cuCtxGetDevice(&dev), "cuCtxGetDevice");
        var major: c_int = 0;
        var minor: c_int = 0;
        try self.check(self.api.cuDeviceGetAttribute(&major, .compute_capability_major, dev), "cuDeviceGetAttribute");
        try self.check(self.api.cuDeviceGetAttribute(&minor, .compute_capability_minor, dev), "cuDeviceGetAttribute");
        return @intCast(10 * major + minor);
    }

    /// Device `ordinal`'s name ("NVIDIA GB10"), read without making a context.
    pub fn deviceName(self: *const Driver, ordinal: c_int, buf: []u8) Error![]const u8 {
        if (buf.len < 2) return error.Invalid;
        var dev: abi.Device = 0;
        try self.check(self.api.cuDeviceGet(&dev, ordinal), "cuDeviceGet");
        try self.check(self.api.cuDeviceGetName(buf.ptr, @intCast(buf.len), dev), "cuDeviceGetName");
        return std.mem.sliceTo(buf, 0);
    }

    /// Encodes a 2D UINT8 TMA tensor map for `ptr` ([rows, width_bytes], row-major) with box [box_h, box_w].
    pub fn encodeTensorMap2D(
        self: *const Driver,
        ptr: u64,
        width_bytes: u64,
        rows: u64,
        box_w: u32,
        box_h: u32,
        swizzle: c_uint,
    ) Error!abi.TensorMap {
        const f = self.tensor_map_encode_tiled orelse return error.MissingSymbol;
        var map: abi.TensorMap = .{};
        const gdim = [2]u64{ width_bytes, rows };
        const gstr = [1]u64{ width_bytes };
        const bdim = [2]u32{ box_w, box_h };
        const estr = [2]u32{ 1, 1 };
        try self.check(f(
            &map,
            0, // CU_TENSOR_MAP_DATA_TYPE_UINT8
            2,
            @ptrFromInt(ptr),
            &gdim,
            &gstr,
            &bdim,
            &estr,
            0, // CU_TENSOR_MAP_INTERLEAVE_NONE
            swizzle,
            2, // CU_TENSOR_MAP_L2_PROMOTION_L2_128B
            0, // CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE
        ), "cuTensorMapEncodeTiled");
        return map;
    }

    /// Configures the current device's default CUDA mempool to retain freed slabs up to `release_threshold` bytes.
    pub fn retainDefaultMemPool(self: *const Driver, release_threshold: u64) void {
        const get_pool = self.device_get_default_mem_pool orelse return;
        const set_attr = self.mem_pool_set_attribute orelse return;
        var dev: abi.Device = 0;
        if (self.api.cuCtxGetDevice(&dev) != abi.success) return;
        var pool: abi.MemPool = null;
        if (get_pool(&pool, dev) != abi.success or pool == null) return;
        var thr: u64 = release_threshold;
        _ = set_attr(pool, abi.mempool_attr_release_threshold, @ptrCast(&thr));
    }
};

/// CUresult names (cuda.h) for when cuGetErrorName cannot answer.
pub fn knownName(res: abi.Result) ?[]const u8 {
    return switch (res) {
        1 => "CUDA_ERROR_INVALID_VALUE",
        2 => "CUDA_ERROR_OUT_OF_MEMORY",
        3 => "CUDA_ERROR_NOT_INITIALIZED",
        4 => "CUDA_ERROR_DEINITIALIZED",
        101 => "CUDA_ERROR_INVALID_DEVICE",
        200 => "CUDA_ERROR_INVALID_IMAGE",
        201 => "CUDA_ERROR_INVALID_CONTEXT",
        209 => "CUDA_ERROR_NO_BINARY_FOR_GPU",
        400 => "CUDA_ERROR_INVALID_HANDLE",
        500 => "CUDA_ERROR_NOT_FOUND",
        600 => "CUDA_ERROR_NOT_READY",
        700 => "CUDA_ERROR_ILLEGAL_ADDRESS",
        701 => "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES",
        702 => "CUDA_ERROR_LAUNCH_TIMEOUT",
        709 => "CUDA_ERROR_CONTEXT_IS_DESTROYED",
        710 => "CUDA_ERROR_ASSERT",
        714 => "CUDA_ERROR_HARDWARE_STACK_ERROR",
        715 => "CUDA_ERROR_ILLEGAL_INSTRUCTION",
        716 => "CUDA_ERROR_MISALIGNED_ADDRESS",
        719 => "CUDA_ERROR_LAUNCH_FAILED",
        800 => "CUDA_ERROR_NOT_PERMITTED",
        999 => "CUDA_ERROR_UNKNOWN",
        else => null,
    };
}

/// CUDA_ERROR_DEINITIALIZED: the process is exiting (a stop signal, then exit) while a thread still calls the driver.
pub fn shutdownNote(res: abi.Result) []const u8 {
    return if (res == 4) " (the CUDA driver is shutting down: the process is exiting)" else "";
}

/// The refusal for a driver running CUDA `v` (0 when it reports none), naming the driver needed; null when it suffices.
pub fn refusal(v: c_int, buf: []u8) ?[]const u8 {
    return refusalFor(v, min_version, min_branch, buf);
}

fn refusalFor(v: c_int, floor: c_int, branch: []const u8, buf: []u8) ?[]const u8 {
    if (v >= floor) return null;
    const major = @divTrunc(floor, 1000);
    const minor = @divTrunc(@mod(floor, 1000), 10);
    if (v <= 0) return std.fmt.bufPrint(buf, "this NVIDIA driver reports no CUDA version, and TensorFold's GPU kernels need CUDA {d}.{d}: install NVIDIA driver {s} or newer", .{ major, minor, branch }) catch "NVIDIA driver too old";
    return std.fmt.bufPrint(buf, "this NVIDIA driver runs CUDA {d}.{d}, and TensorFold's GPU kernels need CUDA {d}.{d}: install NVIDIA driver {s} or newer", .{ @divTrunc(v, 1000), @divTrunc(@mod(v, 1000), 10), major, minor, branch }) catch "NVIDIA driver too old";
}

/// The refusal for CUDA device `ordinal` of `capability` when every image is for SM `built` (-Dgpu); null if it fits.
pub fn gpuRefusal(built: ?u32, capability: u32, ordinal: c_int, buf: []u8) ?[]const u8 {
    const sm = built orelse return null;
    if (sm == capability) return null;
    const head = "this server was built for sm_{d} (-Dgpu=sm_{d}), and CUDA device {d} is sm_{d}";
    const text = if (std.mem.indexOfScalar(u32, &@import("gpu_builds.zig").sms, capability) != null)
        std.fmt.bufPrint(buf, head ++ ": build it with -Dgpu=sm_{d}, or use the release server", .{ sm, sm, ordinal, capability, capability })
    else
        std.fmt.bufPrint(buf, head ++ ", which -Dgpu does not build a server for", .{ sm, sm, ordinal, capability });
    return text catch "this server was built for another GPU (-Dgpu)";
}

test "a -Dgpu server: a GPU of another SM is refused naming both SMs, and a -Dgpu only when it builds one" {
    var buf: [256]u8 = undefined;
    try std.testing.expectEqualStrings("this server was built for sm_120 (-Dgpu=sm_120), and CUDA device 0 is sm_121: build it with -Dgpu=sm_121, or use the release server", gpuRefusal(120, 121, 0, &buf).?);
    try std.testing.expectEqualStrings("this server was built for sm_121 (-Dgpu=sm_121), and CUDA device 2 is sm_86: build it with -Dgpu=sm_86, or use the release server", gpuRefusal(121, 86, 2, &buf).?);
    try std.testing.expectEqualStrings("this server was built for sm_70 (-Dgpu=sm_70), and CUDA device 0 is sm_86: build it with -Dgpu=sm_86, or use the release server", gpuRefusal(70, 86, 0, &buf).?);
    try std.testing.expect(gpuRefusal(70, 70, 0, &buf) == null);
    try std.testing.expectEqualStrings("this server was built for sm_120 (-Dgpu=sm_120), and CUDA device 0 is sm_90, which -Dgpu does not build a server for", gpuRefusal(120, 90, 0, &buf).?);
    try std.testing.expect(gpuRefusal(120, 120, 0, &buf) == null);
    try std.testing.expect(gpuRefusal(null, 121, 0, &buf) == null);
    var short: [8]u8 = undefined;
    try std.testing.expectEqualStrings("this server was built for another GPU (-Dgpu)", gpuRefusal(80, 86, 0, &short).?);
}

test "CUresult names without the driver: DEINITIALIZED is 4, unknown codes stay unknown" {
    try std.testing.expectEqualStrings("CUDA_ERROR_DEINITIALIZED", knownName(4).?);
    try std.testing.expectEqualStrings("CUDA_ERROR_ILLEGAL_ADDRESS", knownName(700).?);
    try std.testing.expect(knownName(12345) == null);
    try std.testing.expect(shutdownNote(4).len > 0 and shutdownNote(1).len == 0);
}

test "the driver floor: an older driver, or one reporting no version, is refused with the driver needed" {
    const Fake = struct {
        var cuda: c_int = 0;
        var reply: abi.Result = abi.success;
        fn version(v: *c_int) callconv(.c) abi.Result {
            v.* = cuda;
            return reply;
        }
    };
    var d: Driver = undefined;
    d.api.cuDriverGetVersion = Fake.version;
    var buf: [256]u8 = undefined;
    const need = ", and TensorFold's GPU kernels need CUDA 13.0: install NVIDIA driver R580 or newer";
    for ([_]struct { c_int, abi.Result, ?[]const u8 }{
        .{ 12040, abi.success, "this NVIDIA driver runs CUDA 12.4" ++ need },
        .{ 12090, abi.success, "this NVIDIA driver runs CUDA 12.9" ++ need },
        .{ 13000, abi.success, null },
        .{ 13020, abi.success, null },
        .{ 0, abi.success, "this NVIDIA driver reports no CUDA version" ++ need },
        .{ 13000, 3, "this NVIDIA driver reports no CUDA version" ++ need },
    }) |case| {
        Fake.cuda = case[0];
        Fake.reply = case[1];
        if (case[2]) |want| try std.testing.expectEqualStrings(want, d.tooOld(&buf) orelse "admitted") else try std.testing.expect(d.tooOld(&buf) == null);
    }
    try std.testing.expect(targetsVolta(70, &.{}));
    try std.testing.expect(targetsVolta(null, &.{70}));
    try std.testing.expect(!targetsVolta(86, &.{}));
    try std.testing.expect(!targetsVolta(null, &.{ 80, 86, 120, 121 }));
    try std.testing.expect(refusalFor(12090, 12090, "R575", &buf) == null);
    try std.testing.expectEqualStrings("this NVIDIA driver runs CUDA 12.8, and TensorFold's GPU kernels need CUDA 12.9: install NVIDIA driver R575 or newer", refusalFor(12080, 12090, "R575", &buf).?);
}
