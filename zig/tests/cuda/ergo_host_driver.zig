//! Memory-backed CUDA ABI for host fixture preparation and recorded wrapper calls; it executes no device arithmetic.
const std = @import("std");
const cuda = @import("cuda");
const registry = @import("core").contract.registry;

/// The registry's Ergo kernels, in its order: one function handle each.
pub const ergo_kernels = blk: {
    @setEvalBranchQuota(100_000);
    var n: usize = 0;
    for (registry.all_cuda) |r| {
        if (std.mem.startsWith(u8, r.launch.name, "ergo ")) n += 1;
    }
    break :blk n;
};
const abi = cuda.abi;
const Params = ?[*]?*anyopaque;

pub const Record = struct { symbol: usize = 99, grid: [3]u32 = @splat(0), block: [3]u32 = @splat(0), shared: u32 = 0, args: [19]u64 = @splat(0) };
pub var last: Record = .{};
pub var launches: usize = 0;
pub var history: [128]Record = undefined;
pub var live: usize = 0;

pub fn driver() cuda.Driver {
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = alloc;
    d.api.cuMemFree_v2 = free;
    d.api.cuMemcpyHtoD_v2 = htod;
    d.api.cuMemcpyDtoH_v2 = dtoh;
    d.api.cuStreamSynchronize = sync;
    d.api.cuStreamCreate = create;
    d.api.cuStreamDestroy_v2 = sync;
    d.api.cuModuleLoadData = load;
    d.api.cuModuleUnload = unload;
    d.api.cuModuleGetFunction = function;
    d.api.cuLaunchKernel = launch;
    return d;
}
fn alloc(ptr: *abi.DevicePtr, len: usize) callconv(.c) abi.Result {
    const b = std.heap.page_allocator.alignedAlloc(u8, .@"16", len + 16) catch return 2;
    std.mem.writeInt(usize, b[0..@sizeOf(usize)], len, .little);
    ptr.* = @intFromPtr(b.ptr) + 16;
    live += 1;
    return 0;
}
fn free(ptr: abi.DevicePtr) callconv(.c) abi.Result {
    const p: [*]align(16) u8 = @ptrFromInt(ptr - 16);
    const len = std.mem.readInt(usize, p[0..@sizeOf(usize)], .little);
    std.heap.page_allocator.free(p[0 .. len + 16]);
    live -= 1;
    return 0;
}
fn htod(dst: abi.DevicePtr, src: ?*const anyopaque, len: usize) callconv(.c) abi.Result {
    const d: [*]u8 = @ptrFromInt(dst);
    const s: [*]const u8 = @ptrCast(src.?);
    @memcpy(d[0..len], s[0..len]);
    return 0;
}
fn dtoh(dst: ?*anyopaque, src: abi.DevicePtr, len: usize) callconv(.c) abi.Result {
    const d: [*]u8 = @ptrCast(dst.?);
    const s: [*]const u8 = @ptrFromInt(src);
    @memcpy(d[0..len], s[0..len]);
    return 0;
}
fn sync(_: abi.Stream) callconv(.c) abi.Result {
    return 0;
}
fn create(out: *abi.Stream, _: c_uint) callconv(.c) abi.Result {
    out.* = @ptrFromInt(16);
    return 0;
}
fn load(out: *abi.Module, _: ?*const anyopaque) callconv(.c) abi.Result {
    out.* = @ptrFromInt(32);
    return 0;
}
fn unload(_: abi.Module) callconv(.c) abi.Result {
    return 0;
}
fn function(out: *abi.Function, _: abi.Module, name: [*:0]const u8) callconv(.c) abi.Result {
    var i: usize = 0;
    for (registry.all_cuda) |r| {
        if (!std.mem.startsWith(u8, r.launch.name, "ergo ")) continue;
        if (std.mem.eql(u8, r.launch.symbol, std.mem.span(name))) {
            out.* = @ptrFromInt(i + 1);
            return 0;
        }
        i += 1;
    }
    out.* = @ptrFromInt(100);
    return 0;
}
fn launch(f: abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, _: abi.Stream, params: Params, _: Params) callconv(.c) abi.Result {
    const i = @intFromPtr(f) - 1;
    last = .{ .symbol = i, .grid = .{ gx, gy, gz }, .block = .{ bx, by, bz }, .shared = shared };
    if (i >= ergo_kernels) return 1;
    // each kernel's arguments and how many lead as pointers, in the registry's order (the global QK takes qk_scale)
    const counts = [_]usize{ 16, 13, 12, 10, 3, 14, 15, 19 };
    const pointers = [_]usize{ 9, 5, 4, 4, 3, 5, 8, 10 };
    comptime if (counts.len != ergo_kernels or pointers.len != ergo_kernels) @compileError("an Ergo kernel's argument layout is missing");
    for (0..counts[i]) |j| {
        const p: [*]const u8 = @ptrCast(params.?[j].?);
        last.args[j] = if (j < pointers[i]) std.mem.readInt(u64, p[0..8], .little) else std.mem.readInt(u32, p[0..4], .little);
    }
    if (launches < history.len) history[launches] = last;
    launches += 1;
    return 0;
}
