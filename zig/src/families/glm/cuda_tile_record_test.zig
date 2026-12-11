//! A strict address-only CUDA driver for actual tiler allocation, enqueue and cleanup regressions.
const std = @import("std");
const cuda = @import("cuda");
pub const Failure = enum { none, counter_alloc, reset, launch, wait, download, later_launch, drain_wait };
pub const Event = struct { kind: enum { alloc, free }, ptr: u64, bytes: usize };
pub const Trace = struct { events: [16]Event = undefined, count: usize = 0, launches: usize = 0 };
pub const Call = struct {
    kind: enum { alloc, free, copy, reset, download, sync, context_sync, launch },
    ptr: u64 = 0,
    src: u64 = 0,
    host: usize = 0,
    bytes: usize = 0,
    value: u8 = 0,
    function: usize = 0,
    grid: [3]u32 = @splat(0),
    block: [3]u32 = @splat(0),
    shared: u32 = 0,
    stream: usize = 0,
    args: [8]u64 = @splat(0),
    extra_none: bool = true,
    result: c_int = 0,
};
pub const Snapshot = struct {
    calls: [128]Call,
    count: usize,
    live: usize,
    bad_frees: usize,
    unsafe_frees: usize,
    failure_hits: usize,
    packed_count: usize = 0,
    err: ?anyerror = null,
};
const Allocation = struct { ptr: u64, bytes: usize, live: bool };
pub const Record = struct {
    pub var trace: Trace = .{};
    var calls: [128]Call = undefined;
    var used: usize = 0;
    var allocations: [16]Allocation = undefined;
    var count: usize = 0;
    var next: u64 = 0x10000000;
    var failure: Failure = .none;
    var injected: bool = false;
    var secondary: bool = false;
    var pending: bool = false;
    var bad_frees: usize = 0;
    var unsafe_frees: usize = 0;
    var failure_hits: usize = 0;
    var selected_launches: usize = 0;

    pub fn begin(f: Failure) void {
        std.debug.assert(liveCount() == 0);
        trace = .{};
        used = 0;
        count = 0;
        next = 0x10000000;
        failure = f;
        injected = false;
        secondary = false;
        pending = false;
        bad_frees = 0;
        unsafe_frees = 0;
        failure_hits = 0;
        selected_launches = 0;
    }
    pub fn liveCount() usize {
        var n: usize = 0;
        for (allocations[0..count]) |a| n += @intFromBool(a.live);
        return n;
    }
    pub fn snapshot() Snapshot {
        return .{ .calls = calls, .count = used, .live = liveCount(), .bad_frees = bad_frees, .unsafe_frees = unsafe_frees, .failure_hits = failure_hits };
    }
    fn call(c: Call) void {
        calls[used] = c;
        used += 1;
    }
    fn event(c: Event) void {
        trace.events[trace.count] = c;
        trace.count += 1;
    }
    fn fail(f: Failure) c_int {
        if (failure != f or injected) return 0;
        injected = true;
        failure_hits += 1;
        return cuda.abi.error_not_ready;
    }
    pub fn alloc(out: *u64, bytes: usize) callconv(.c) c_int {
        const rc = if (bytes == 4) fail(.counter_alloc) else 0;
        if (rc != 0) {
            call(.{ .kind = .alloc, .bytes = bytes, .result = rc });
            return rc;
        }
        out.* = next;
        next += std.mem.alignForward(u64, bytes, 256) + 4096;
        allocations[count] = .{ .ptr = out.*, .bytes = bytes, .live = true };
        count += 1;
        call(.{ .kind = .alloc, .ptr = out.*, .bytes = bytes });
        event(.{ .kind = .alloc, .ptr = out.*, .bytes = bytes });
        return 0;
    }
    pub fn free(ptr: u64) callconv(.c) c_int {
        for (allocations[0..count]) |*a| if (a.ptr == ptr and a.live) {
            a.live = false;
            if (pending) unsafe_frees += 1;
            call(.{ .kind = .free, .ptr = ptr, .bytes = a.bytes });
            event(.{ .kind = .free, .ptr = ptr, .bytes = a.bytes });
            return 0;
        };
        bad_frees += 1;
        call(.{ .kind = .free, .ptr = ptr, .result = cuda.abi.error_not_ready });
        return cuda.abi.error_not_ready;
    }
    fn copy(dst: u64, src: u64, bytes: usize, s: cuda.abi.Stream) callconv(.c) c_int {
        pending = true;
        call(.{ .kind = .copy, .ptr = dst, .src = src, .bytes = bytes, .stream = streamId(s) });
        return 0;
    }
    fn fill(ptr: u64, value: u8, bytes: usize, s: cuda.abi.Stream) callconv(.c) c_int {
        pending = true;
        const rc = fail(.reset);
        call(.{ .kind = .reset, .ptr = ptr, .bytes = bytes, .value = value, .stream = streamId(s), .result = rc });
        return rc;
    }
    fn download(dst: ?*anyopaque, src: u64, bytes: usize) callconv(.c) c_int {
        const rc = fail(.download);
        call(.{ .kind = .download, .ptr = src, .host = if (dst) |p| @intFromPtr(p) else 0, .bytes = bytes, .result = rc });
        if (rc == 0) @memset(@as([*]u8, @ptrCast(dst.?))[0..bytes], 0);
        return rc;
    }
    fn device(out: *cuda.abi.Device) callconv(.c) c_int {
        out.* = 0;
        return 0;
    }
    fn attribute(out: *c_int, _: cuda.abi.DeviceAttribute, _: cuda.abi.Device) callconv(.c) c_int {
        out.* = 0;
        return 0;
    }
    fn sync(s: cuda.abi.Stream) callconv(.c) c_int {
        var rc = fail(.wait);
        if (failure == .drain_wait and injected and !secondary) {
            secondary = true;
            failure_hits += 1;
            rc = cuda.abi.error_not_ready;
        }
        call(.{ .kind = .sync, .stream = streamId(s), .result = rc });
        if (rc == 0) pending = false;
        return rc;
    }
    fn contextSync() callconv(.c) c_int {
        call(.{ .kind = .context_sync });
        pending = false;
        return 0;
    }
    fn streamId(s: cuda.abi.Stream) usize {
        return if (s) |p| @intFromPtr(p) else 0;
    }
    fn launch(f: cuda.abi.Function, gx: c_uint, gy: c_uint, gz: c_uint, bx: c_uint, by: c_uint, bz: c_uint, shared: c_uint, s: cuda.abi.Stream, args: ?[*]?*anyopaque, extra: ?[*]?*anyopaque) callconv(.c) c_int {
        const id = @intFromPtr(f);
        var c: Call = .{ .kind = .launch, .function = id, .grid = .{ gx, gy, gz }, .block = .{ bx, by, bz }, .shared = shared, .stream = streamId(s), .extra_none = extra == null };
        const wide: usize = if (id == 2) 5 else 2;
        const total: usize = if (id == 2) 8 else 4;
        for (0..total) |i| c.args[i] = if (i < wide) @as(*const u64, @ptrCast(@alignCast(args.?[i].?))).* else @as(*const u32, @ptrCast(@alignCast(args.?[i].?))).*;
        trace.launches += 1;
        pending = true;
        if (id == 2) {
            selected_launches += 1;
            c.result = if (selected_launches == 2 and failure == .later_launch) fail(.later_launch) else if (failure == .drain_wait) fail(.drain_wait) else fail(.launch);
        }
        call(c);
        return c.result;
    }
    pub fn driver() cuda.Driver {
        var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
        d.api.cuMemAlloc_v2 = alloc;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemcpyDtoDAsync_v2 = copy;
        d.api.cuMemsetD8Async = fill;
        d.api.cuMemcpyDtoH_v2 = download;
        d.api.cuStreamSynchronize = sync;
        d.api.cuCtxSynchronize = contextSync;
        d.api.cuLaunchKernel = launch;
        d.api.cuCtxGetDevice = device;
        d.api.cuDeviceGetAttribute = attribute;
        return d;
    }
    // Recover only a mutant's leaked test allocations, after the snapshot has exposed the failure.
    pub fn cleanup(d: *const cuda.Driver) void {
        if (liveCount() == 0) return;
        _ = sync(@ptrFromInt(0x55));
        if (pending) _ = contextSync();
        for (allocations[0..count]) |a| if (a.live) {
            var b: cuda.DeviceBuffer = .{ .d = d, .ptr = a.ptr, .len = a.bytes };
            b.free();
        };
    }
};
