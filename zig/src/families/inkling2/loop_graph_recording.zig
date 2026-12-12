//! A recording CUDA driver: only host callbacks run; no CUDA library, allocations or device execution.
const std = @import("std");
const cuda = @import("cuda");
const abi = cuda.abi;
pub const Trace = struct {
    words: [8192][32]u8 = undefined,
    n: usize = 0,
    kernels: usize = 0,
    conv_args: [512]@import("ops.zig").ConvArgs = undefined,
    conv_grid_y: [512]c_uint = undefined,
    convs: usize = 0,
    pub fn append(t: *Trace, hash: [32]u8, is_kernel: bool) void {
        std.debug.assert(t.n < t.words.len);
        t.words[t.n] = hash;
        t.n += 1;
        t.kernels += @intFromBool(is_kernel);
    }
};
pub var conv: abi.Function = null;
pub var conv_v2: abi.Function = null;
/// The conv launches' arguments and grids since the test last cleared `convs`, outside capture.
pub var conv_args: [512]@import("ops.zig").ConvArgs = undefined;
pub var conv_grid_y: [512]c_uint = undefined;
pub var convs: usize = 0;
/// The last several-stream conv table staged (upload 5): int4 segs per slot, then u64 history addresses.
pub var conv_table: [16 * 24]u8 = undefined;
var recording = false;
pub var began: usize = 0;
pub var updates: usize = 0;
pub var launches: usize = 0;
pub var live: usize = 0;
pub var replace = false;
pub var refuse = false;
pub var stale = false;
pub var captured: Trace = .{};
pub var executed: Trace = .{};
/// Launched work no stream or context sync has waited for yet, and the frees made while it was.
pub var pending = false;
pub var unordered: usize = 0;
var images: [16]Trace = undefined;
var held: [16]bool = @splat(false);

pub fn reset() void {
    std.debug.assert(live == 0);
    recording = false;
    convs = 0;
    began = 0;
    updates = 0;
    launches = 0;
    replace = false;
    refuse = false;
    stale = false;
    captured = .{};
    executed = .{};
    held = @splat(false);
    pending = false;
    unordered = 0;
}
/// A free of something launched work may read: counted when no sync has waited for that work.
pub fn freeing() void {
    if (pending) unordered += 1;
}
fn emit(hash: [32]u8, is_kernel: bool) void {
    if (recording) return captured.append(hash, is_kernel);
    executed.append(hash, is_kernel);
    pending = true;
}
fn hashValue(h: *std.crypto.hash.sha2.Sha256, value: anytype) void {
    h.update(std.mem.asBytes(&value));
}
fn kernel(f: abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, _: abi.Stream, params: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) i32 {
    if (recording and refuse) return abi.error_not_ready;
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    hashValue(&h, @as(u8, 1));
    hashValue(&h, @intFromPtr(f));
    hashValue(&h, [7]u32{ gx, gy, gz, bx, by, bz, shared });
    // The real launch wrapper passes Args.ptrs; recover its host owner to copy exact declared argument bytes.
    const ptrs: *[cuda.Args.max_args]?*anyopaque = @ptrCast(params.?);
    const args: *const cuda.Args = @alignCast(@fieldParentPtr("ptrs", ptrs));
    hashValue(&h, args.count);
    for (args.sizes[0..args.count], args.offsets[0..args.count], 0..) |size, off, i| {
        hashValue(&h, size);
        if ((f == conv or f == conv_v2) and i == 0) {
            const T = @import("ops.zig").ConvArgs;
            std.debug.assert(size == @sizeOf(T));
            const trace = if (recording) &captured else &executed;
            std.debug.assert(trace.convs < trace.conv_args.len);
            trace.conv_args[trace.convs] = std.mem.bytesToValue(T, args.storage[off..][0..size]);
            trace.conv_grid_y[trace.convs] = gy;
            trace.convs += 1;
            if (!recording and convs < conv_args.len) {
                conv_args[convs] = std.mem.bytesToValue(T, args.storage[off..][0..size]);
                conv_grid_y[convs] = gy;
                convs += 1;
            }
            inline for (@typeInfo(T).@"struct".field_names, @typeInfo(T).@"struct".field_types) |name, FT| {
                h.update(args.storage[off + @offsetOf(T, name) ..][0..@sizeOf(FT)]);
            }
        } else h.update(args.storage[off..][0..size]);
    }
    emit(h.finalResult(), true);
    return 0;
}
fn kernelEx(c: *const abi.LaunchConfig, f: abi.Function, p: ?[*]?*anyopaque, e: ?[*]?*anyopaque) callconv(.c) i32 {
    std.debug.assert(c.num_attrs == 0);
    return kernel(f, c.grid_x, c.grid_y, c.grid_z, c.block_x, c.block_y, c.block_z, c.shared_bytes, c.stream, p, e);
}
fn copy(dst: u64, src: u64, bytes: usize, _: abi.Stream) callconv(.c) i32 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    hashValue(&h, @as(u8, 2));
    hashValue(&h, [3]u64{ dst, src, bytes });
    emit(h.finalResult(), false);
    return 0;
}
fn copy2(p: *const abi.Memcpy2D, _: abi.Stream) callconv(.c) i32 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    hashValue(&h, @as(u8, 3));
    h.update(std.mem.asBytes(p));
    emit(h.finalResult(), false);
    return 0;
}
fn begin(_: abi.Stream, _: abi.CaptureMode) callconv(.c) i32 {
    recording = true;
    captured = .{};
    began += 1;
    return 0;
}
fn end(_: abi.Stream, out: *abi.Graph) callconv(.c) i32 {
    recording = false;
    out.* = @ptrFromInt(1);
    return 0;
}
fn instantiate(out: *abi.GraphExec, _: abi.Graph, _: u64) callconv(.c) i32 {
    for (&held, 0..) |*on, i| if (!on.*) {
        on.* = true;
        images[i] = captured;
        live += 1;
        out.* = @ptrFromInt(i + 1);
        return 0;
    };
    unreachable;
}
fn update(exec: abi.GraphExec, _: abi.Graph, info: *abi.ExecUpdateResultInfo) callconv(.c) i32 {
    updates += 1;
    info.result = if (replace) .topology_changed else .success;
    replace = false;
    if (info.result == .success and !stale) images[@intFromPtr(exec) - 1] = captured;
    return 0;
}
fn destroy(_: abi.Graph) callconv(.c) i32 {
    return 0;
}
fn destroyExec(exec: abi.GraphExec) callconv(.c) i32 {
    const i = @intFromPtr(exec) - 1;
    std.debug.assert(held[i]);
    freeing();
    held[i] = false;
    live -= 1;
    return 0;
}
fn upload(_: abi.GraphExec, _: abi.Stream) callconv(.c) i32 {
    return 0;
}
fn replay(exec: abi.GraphExec, _: abi.Stream) callconv(.c) i32 {
    launches += 1;
    executed = images[@intFromPtr(exec) - 1];
    convs = executed.convs;
    @memcpy(conv_args[0..convs], executed.conv_args[0..convs]);
    @memcpy(conv_grid_y[0..convs], executed.conv_grid_y[0..convs]);
    pending = true;
    return 0;
}

var host: [8][32768]u8 align(16) = undefined;
var host_live: [8]bool = @splat(false);
pub var uploads: usize = 0;
pub var upload_words: [6][32]u8 = undefined;
var tile_counts: [16]usize = @splat(0);
var tile_groups: usize = 0;
fn allocateHost(out: *?*anyopaque, bytes: usize, _: c_uint) callconv(.c) i32 {
    std.debug.assert(bytes <= host[0].len);
    for (&host_live, 0..) |*on, i| if (!on.*) {
        on.* = true;
        out.* = &host[i];
        return 0;
    };
    unreachable;
}
fn freeHost(ptr: ?*anyopaque) callconv(.c) i32 {
    for (&host_live, 0..) |*on, i| if (ptr == @as(?*anyopaque, @ptrCast(&host[i]))) {
        std.debug.assert(on.*);
        on.* = false;
        return 0;
    };
    unreachable;
}
fn uploadHost(dst: u64, ptr: ?*const anyopaque, bytes: usize, _: abi.Stream) callconv(.c) i32 {
    std.debug.assert(!recording and uploads < 6);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    hashValue(&h, [2]u64{ dst, bytes });
    const raw: [*]const u8 = @ptrCast(ptr.?);
    if (uploads < 4 or uploads == 5) h.update(raw[0..bytes]); // 5: several streams' conv table
    if (uploads == 5) @memcpy(conv_table[0..bytes], raw[0..bytes]);
    if (uploads == 3) {
        const Seg = @import("kernels.zig").Seg;
        const segs: [*]align(1) const Seg = @ptrCast(ptr.?);
        tile_counts = @splat(0);
        tile_groups = 1;
        for (segs[0 .. bytes / @sizeOf(Seg)], 0..) |seg, i| {
            if (i != 0 and seg.row0 == 0) tile_groups += 1;
            tile_counts[tile_groups - 1] += (@as(usize, @intCast(seg.n)) * 3 + 63) / 64;
        }
    }
    // Mini has three query heads per key head; hash every live Tile, excluding only the unused tail storage.
    if (uploads == 4) for (0..tile_groups) |g| for (0..2) |kind| {
        const offset = (g * 2 + kind) * 128 * @sizeOf(@import("kernels.zig").Tile);
        h.update(raw[offset..][0 .. tile_counts[g] * @sizeOf(@import("kernels.zig").Tile)]);
    };
    upload_words[uploads] = h.finalResult();
    uploads += 1;
    return 0;
}
fn createEvent(out: *abi.Event, _: c_uint) callconv(.c) i32 {
    out.* = @ptrFromInt(9);
    return 0;
}
fn recordEvent(_: abi.Event, _: abi.Stream) callconv(.c) i32 {
    return 0;
}
fn eventDone(_: abi.Event) callconv(.c) i32 {
    return 0;
}
fn streamDone(_: abi.Stream) callconv(.c) i32 {
    pending = false;
    return 0;
}
fn contextDone() callconv(.c) i32 {
    pending = false;
    return 0;
}

pub fn driver() cuda.Driver {
    var d: cuda.Driver = undefined;
    d.api.cuMemHostAlloc = allocateHost;
    d.api.cuMemFreeHost = freeHost;
    d.api.cuMemcpyHtoDAsync_v2 = uploadHost;
    d.api.cuEventCreate = createEvent;
    d.api.cuEventRecord = recordEvent;
    d.api.cuEventQuery = eventDone;
    d.api.cuEventDestroy_v2 = eventDone;
    d.api.cuEventSynchronize = eventDone;
    d.api.cuStreamSynchronize = streamDone;
    d.api.cuCtxSynchronize = contextDone;
    d.api.cuLaunchKernel = kernel;
    d.api.cuLaunchKernelEx = kernelEx;
    d.api.cuMemcpyDtoDAsync_v2 = copy;
    d.api.cuMemcpy2DAsync_v2 = copy2;
    d.api.cuStreamBeginCapture_v2 = begin;
    d.api.cuStreamEndCapture = end;
    d.api.cuGraphInstantiateWithFlags = instantiate;
    d.api.cuGraphExecUpdate_v2 = update;
    d.api.cuGraphDestroy = destroy;
    d.api.cuGraphExecDestroy = destroyExec;
    d.api.cuGraphUpload = upload;
    d.api.cuGraphLaunch = replay;
    return d;
}
