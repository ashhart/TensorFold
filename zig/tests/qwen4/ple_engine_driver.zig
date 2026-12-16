//! Owned CUDA recording memory checks host uploads and launch arguments without executing device arithmetic.
const std = @import("std");
const C = @import("cuda");
const t = std.testing;
pub const Trace = struct {
    const Allocation = struct { pointer: u64 = 0, bytes: []u8 = &.{} };
    var allocations: [4096]Allocation = @splat(.{});
    pub var modules: usize = 0;
    pub var expected: []const []const u8 = &.{};
    pub var checked: usize = 0;
    pub var mismatch: bool = false;
    pub var gdn_rows: [16]usize = undefined;
    pub var gdn_stride: [16]u64 = undefined;
    pub var gdn_count: usize = 0;
    pub var ple_rows: [16]usize = undefined;
    pub var ple_count: usize = 0;
    pub var argmax: usize = 0;
    pub var stream: C.abi.Stream = @ptrFromInt(0x6558);
    const Symbol = enum(usize) { other = 1, gdn, ple, argmax };

    pub fn round(want: []const []const u8) void {
        expected = want;
        checked = 0;
        mismatch = false;
        gdn_count = 0;
        ple_count = 0;
        argmax = 0;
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
    fn function(out: *C.abi.Function, _: C.abi.Module, name: [*:0]const u8) callconv(.c) c_int {
        const s = std.mem.span(name);
        const symbol: Symbol = if (std.mem.eql(u8, s, "qwen4_gdn_chain")) .gdn else if (std.mem.eql(u8, s, "qwen4_ple_conv")) .ple else if (std.mem.eql(u8, s, "tf_qwen4_bf16_argmax_join")) .argmax else .other;
        out.* = @ptrFromInt(@backingInt(symbol));
        return 0;
    }
    fn attribute(out: *c_int, _: C.abi.FunctionAttribute, _: C.abi.Function) callconv(.c) c_int {
        out.* = 1024;
        return 0;
    }
    fn setAttribute(_: C.abi.Function, _: C.abi.FunctionAttribute, _: c_int) callconv(.c) c_int {
        return 0;
    }
    fn get(comptime V: type, args: ?[*]?*anyopaque, i: usize) V {
        return @as(*const V, @ptrCast(@alignCast(args.?[i].?))).*;
    }
    fn launch(f: C.abi.Function, gx: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, queue: C.abi.Stream, args: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) c_int {
        std.debug.assert(queue == stream);
        switch (@as(Symbol, @fromBackingInt(@intCast(@intFromPtr(f))))) {
            .gdn => {
                gdn_rows[gdn_count] = @intCast(get(c_int, args, 8));
                gdn_stride[gdn_count] = get(u64, args, 16);
                gdn_count += 1;
            },
            .ple => {
                ple_rows[ple_count] = gx;
                ple_count += 1;
            },
            .argmax => {
                const out: [*]u32 = @ptrFromInt(get(u64, args, 1));
                @memset(out[0..gx], 3);
                argmax += 1;
            },
            .other => {},
        }
        return 0;
    }
    fn allocate(out: *C.abi.DevicePtr, n: usize) callconv(.c) c_int {
        const bytes = std.heap.page_allocator.alloc(u8, n) catch return 2;
        for (&allocations) |*slot| if (slot.pointer == 0) {
            slot.* = .{ .pointer = @intFromPtr(bytes.ptr), .bytes = bytes };
            out.* = slot.pointer;
            return 0;
        };
        std.heap.page_allocator.free(bytes);
        return 2;
    }
    fn free(ptr: C.abi.DevicePtr) callconv(.c) c_int {
        for (&allocations) |*slot| if (slot.pointer == ptr) {
            std.heap.page_allocator.free(slot.bytes);
            slot.* = .{};
            return 0;
        };
        return 1;
    }
    fn pinned(out: *?*anyopaque, n: usize, _: c_uint) callconv(.c) c_int {
        const bytes = t.allocator.alignedAlloc(u8, .@"16", n + 16) catch return 2;
        std.mem.writeInt(usize, bytes[0..@sizeOf(usize)], bytes.len, .little);
        out.* = bytes.ptr + 16;
        return 0;
    }
    fn unpin(ptr: ?*anyopaque) callconv(.c) c_int {
        const begin: [*]align(16) u8 = @ptrFromInt(@intFromPtr(ptr) - 16);
        const len = std.mem.readInt(usize, begin[0..@sizeOf(usize)], .little);
        t.allocator.free(begin[0..len]);
        return 0;
    }
    fn upload(_: u64, _: ?*const anyopaque, _: usize) callconv(.c) c_int {
        return 0;
    }
    fn uploadAsync(_: u64, from: ?*const anyopaque, n: usize, queue: C.abi.Stream) callconv(.c) c_int {
        std.debug.assert(queue == stream);
        if (checked < expected.len and n == expected[checked].len) {
            const bytes = @as([*]const u8, @ptrCast(from.?))[0..n];
            mismatch = mismatch or !std.mem.eql(u8, expected[checked], bytes);
            checked += 1;
        }
        return 0;
    }
    fn copy(_: u64, _: u64, _: usize, queue: C.abi.Stream) callconv(.c) c_int {
        std.debug.assert(queue == stream);
        return 0;
    }
    fn zero(_: u64, _: u8, _: usize, queue: C.abi.Stream) callconv(.c) c_int {
        std.debug.assert(queue == stream);
        return 0;
    }
    fn download(to: ?*anyopaque, from: u64, n: usize) callconv(.c) c_int {
        @memcpy(@as([*]u8, @ptrCast(to.?))[0..n], @as([*]const u8, @ptrFromInt(from))[0..n]);
        return 0;
    }
    fn sync(_: C.abi.Stream) callconv(.c) c_int {
        return 0;
    }
    fn current(_: C.abi.Context) callconv(.c) c_int {
        return 0;
    }
    fn device(out: *C.abi.Device) callconv(.c) c_int {
        out.* = 0;
        return 0;
    }
    fn deviceAttribute(out: *c_int, _: C.abi.DeviceAttribute, _: C.abi.Device) callconv(.c) c_int {
        out.* = 0;
        return 0;
    }
    fn event(out: *C.abi.Event, _: c_uint) callconv(.c) c_int {
        out.* = @ptrFromInt(1);
        return 0;
    }
    fn record(_: C.abi.Event, queue: C.abi.Stream) callconv(.c) c_int {
        std.debug.assert(queue == stream);
        return 0;
    }
    fn eventDone(_: C.abi.Event) callconv(.c) c_int {
        return 0;
    }
    pub fn driver() C.Driver {
        var d: C.Driver = .{ .api = undefined, .lib = undefined };
        d.api.cuModuleLoadData = load;
        d.api.cuModuleUnload = unload;
        d.api.cuModuleGetFunction = function;
        d.api.cuFuncGetAttribute = attribute;
        d.api.cuFuncSetAttribute = setAttribute;
        d.api.cuLaunchKernel = launch;
        d.api.cuMemAlloc_v2 = allocate;
        d.api.cuMemFree_v2 = free;
        d.api.cuMemcpyHtoD_v2 = upload;
        d.api.cuMemcpyHtoDAsync_v2 = uploadAsync;
        d.api.cuMemcpyDtoDAsync_v2 = copy;
        d.api.cuMemcpyDtoH_v2 = download;
        d.api.cuMemsetD8Async = zero;
        d.api.cuMemHostAlloc = pinned;
        d.api.cuMemFreeHost = unpin;
        d.api.cuStreamSynchronize = sync;
        d.api.cuCtxSetCurrent = current;
        d.api.cuCtxGetDevice = device;
        d.api.cuDeviceGetAttribute = deviceAttribute;
        d.api.cuEventCreate = event;
        d.api.cuEventRecord = record;
        d.api.cuEventQuery = eventDone;
        d.api.cuEventSynchronize = eventDone;
        d.api.cuEventDestroy_v2 = eventDone;
        return d;
    }
    pub fn empty() !void {
        try t.expectEqual(@as(usize, 0), modules);
        for (allocations) |slot| try t.expectEqual(@as(u64, 0), slot.pointer);
        try t.expectEqual(@as(usize, 0), C.copy_source.retained());
    }
};
