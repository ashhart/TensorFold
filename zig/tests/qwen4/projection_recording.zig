//! CUDA ABI records only; this driver executes no projection arithmetic.
const std = @import("std");
const C = @import("cuda");
pub const Launch = struct { symbol: []const u8, grid: [3]u32, threads: u32, params: [96]u8 = @splat(0) };
pub const Trace = struct {
    pub var names: [512][]const u8 = undefined;
    pub var lookups: usize = 0;
    pub var modules: usize = 0;
    pub var allocated: usize = 0;
    pub var allocations: usize = 0;
    pub var freed: usize = 0;
    pub var copies: usize = 0;
    pub var uploads: usize = 0;
    pub var probes: usize = 0;
    pub var calls: [256]Launch = undefined;
    pub var launched: usize = 0;
    pub var missing: ?[]const u8 = null;
    pub var fail_alloc: ?usize = null;
    pub var fail_lookup: ?usize = null;
    pub var threads: c_int = 1024;
    pub var limit_symbol: ?[]const u8 = null;
    pub fn reset() void {
        lookups = 0;
        modules = 0;
        allocated = 0;
        allocations = 0;
        freed = 0;
        copies = 0;
        uploads = 0;
        probes = 0;
        launched = 0;
        missing = null;
        fail_alloc = null;
        fail_lookup = null;
        threads = 1024;
        limit_symbol = null;
    }
    fn load(out: *C.abi.Module, _: ?*const anyopaque) callconv(.c) c_int {
        modules += 1;
        out.* = @ptrFromInt(modules);
        return 0;
    }
    fn unload(_: C.abi.Module) callconv(.c) c_int {
        modules -= 1;
        return 0;
    }
    fn function(out: *C.abi.Function, _: C.abi.Module, raw: [*:0]const u8) callconv(.c) c_int {
        const name = std.mem.span(raw);
        names[lookups] = name;
        lookups += 1;
        if (fail_lookup == lookups) return 999;
        if (missing) |m| if (std.mem.eql(u8, m, name)) return C.abi.error_not_found;
        out.* = @ptrFromInt(lookups);
        return 0;
    }
    fn attribute(out: *c_int, _: C.abi.FunctionAttribute, f: C.abi.Function) callconv(.c) c_int {
        out.* = threads;
        if (limit_symbol) |symbol| if (std.mem.eql(u8, symbol, names[@intFromPtr(f) - 1])) {
            out.* = 128;
        };
        return 0;
    }
    fn setAttribute(_: C.abi.Function, _: C.abi.FunctionAttribute, _: c_int) callconv(.c) c_int {
        return 0;
    }
    fn device(out: *C.abi.Device) callconv(.c) c_int {
        probes += 1;
        out.* = 0;
        return 0;
    }
    fn deviceAttribute(out: *c_int, _: C.abi.DeviceAttribute, _: C.abi.Device) callconv(.c) c_int {
        probes += 1;
        out.* = 48;
        return 0;
    }
    fn occupancy(out: *c_int, _: C.abi.Function, _: c_int, _: usize) callconv(.c) c_int {
        probes += 1;
        out.* = 2;
        return 0;
    }
    fn current(_: C.abi.Context) callconv(.c) c_int {
        return 0;
    }
    fn sync(_: C.abi.Stream) callconv(.c) c_int {
        return 0;
    }
    fn alloc(out: *C.abi.DevicePtr, bytes: usize) callconv(.c) c_int {
        allocations += 1;
        if (fail_alloc == allocations) return 2;
        allocated += bytes;
        out.* = 0x100000000 + allocations * 0x10000000 + bytes;
        return 0;
    }
    fn free(ptr: C.abi.DevicePtr) callconv(.c) c_int {
        allocated -= @intCast(ptr & 0x0fffffff);
        freed += 1;
        return 0;
    }
    fn upload(_: C.abi.DevicePtr, _: ?*const anyopaque, _: usize) callconv(.c) c_int {
        uploads += 1;
        return 0;
    }
    fn copy(_: C.abi.DevicePtr, _: C.abi.DevicePtr, _: usize, _: C.abi.Stream) callconv(.c) c_int {
        copies += 1;
        return 0;
    }
    fn launch(f: C.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: C.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
        const symbol = names[@intFromPtr(f) - 1];
        var call: Launch = .{ .symbol = symbol, .grid = .{ gx, gy, gz }, .threads = bx };
        const meta = if (std.mem.eql(u8, symbol, "tf_qwen4_projection") or std.mem.startsWith(u8, symbol, "tf_qwen4_fast_")) @sizeOf(@import("core").weight_only.Params) else @as(usize, 0);
        if (meta > 0) {
            for (0..5) |i| std.mem.writeInt(u64, call.params[i * 8 ..][0..8], @as(*const u64, @ptrCast(@alignCast(args.?[i].?))).*, .little);
            @memcpy(call.params[40..][0..meta], @as([*]const u8, @ptrCast(args.?[5].?))[0..meta]);
        } else if (std.mem.eql(u8, symbol, "tf_qwen4_pack_columns")) {
            for (0..2) |i| std.mem.writeInt(u64, call.params[i * 8 ..][0..8], @as(*const u64, @ptrCast(@alignCast(args.?[i].?))).*, .little);
            for (0..3) |i| std.mem.writeInt(i32, call.params[16 + i * 4 ..][0..4], @as(*const i32, @ptrCast(@alignCast(args.?[i + 2].?))).*, .little);
        } else if (std.mem.eql(u8, symbol, "tf_qwen4_wide_permute") or std.mem.eql(u8, symbol, "tf_qwen4_split_finish")) {
            for (0..2) |i| std.mem.writeInt(u64, call.params[i * 8 ..][0..8], @as(*const u64, @ptrCast(@alignCast(args.?[i].?))).*, .little);
            for (0..2) |i| std.mem.writeInt(i32, call.params[16 + i * 4 ..][0..4], @as(*const i32, @ptrCast(@alignCast(args.?[i + 2].?))).*, .little);
        } else if (std.mem.startsWith(u8, symbol, "tf_qwen4_wide") or std.mem.startsWith(u8, symbol, "tf_qwen4_split_")) {
            for (0..3) |i| std.mem.writeInt(u64, call.params[i * 8 ..][0..8], @as(*const u64, @ptrCast(@alignCast(args.?[i].?))).*, .little);
            for (0..3) |i| std.mem.writeInt(i32, call.params[24 + i * 4 ..][0..4], @as(*const i32, @ptrCast(@alignCast(args.?[i + 3].?))).*, .little);
        }
        calls[launched] = call;
        launched += 1;
        return 0;
    }
    pub fn driver() C.Driver {
        var d: C.Driver = .{ .lib = undefined, .api = undefined };
        d.api.cuModuleLoadData = load;
        d.api.cuModuleUnload = unload;
        d.api.cuModuleGetFunction = function;
        d.api.cuFuncGetAttribute = attribute;
        d.api.cuFuncSetAttribute = setAttribute;
        d.api.cuCtxGetDevice = device;
        d.api.cuDeviceGetAttribute = deviceAttribute;
        d.api.cuOccupancyMaxActiveBlocksPerMultiprocessor = occupancy;
        d.api.cuCtxSetCurrent = current;
        d.api.cuStreamSynchronize = sync;
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemcpyHtoD_v2 = upload;
        d.api.cuMemcpyDtoDAsync_v2 = copy;
        d.api.cuLaunchKernel = launch;
        return d;
    }
};
pub fn buffer(d: *const C.Driver, ptr: u64, len: usize) C.DeviceBuffer {
    return .{ .d = d, .ptr = ptr, .len = len };
}
pub const Env = struct {
    const env = @import("sys").env;
    pub fn set(value: ?[:0]const u8) void {
        if (value) |v| std.debug.assert(env.setenv("TF_QWEN4_FAST_PROJ", v.ptr, 1) == 0) else std.debug.assert(env.unsetenv("TF_QWEN4_FAST_PROJ") == 0);
    }
};
