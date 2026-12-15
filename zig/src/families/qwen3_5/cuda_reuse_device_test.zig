//! A kept state saved to device memory on an integrated GPU, with a mock driver: no pinned memory either way.
const std = @import("std");
const cuda = @import("cuda");
const reuse = @import("cuda_reuse.zig");
const engine = @import("cuda_engine.zig");

const Engine = engine.Engine;
const Cache = engine.Cache;
const Layout = reuse.Layout;
const saveCache = reuse.saveCache;
const restoreCache = reuse.restoreCache;
const dropCopy = reuse.dropCopy;
const testGeometry = reuse.testGeometry;

/// A driver that counts device and pinned allocations, frees, and copies by direction; every call succeeds.
const DeviceFake = struct {
    var allocs: usize = 0;
    var pinned: usize = 0;
    var frees: usize = 0;
    var dtod: usize = 0;
    var host_copies: usize = 0;

    fn alloc(p: *cuda.abi.DevicePtr, _: usize) callconv(.c) cuda.abi.Result {
        allocs += 1;
        p.* = 0x40000;
        return cuda.abi.success;
    }
    fn free(_: cuda.abi.DevicePtr) callconv(.c) cuda.abi.Result {
        frees += 1;
        return cuda.abi.success;
    }
    fn hostAlloc(_: *?*anyopaque, _: usize, _: c_uint) callconv(.c) cuda.abi.Result {
        pinned += 1;
        return cuda.abi.error_not_ready;
    }
    fn copy(_: cuda.abi.DevicePtr, _: cuda.abi.DevicePtr, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        dtod += 1;
        return cuda.abi.success;
    }
    fn htod(_: cuda.abi.DevicePtr, _: ?*const anyopaque, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        host_copies += 1;
        return cuda.abi.success;
    }
    fn dtoh(_: ?*anyopaque, _: cuda.abi.DevicePtr, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        host_copies += 1;
        return cuda.abi.success;
    }
    fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return cuda.abi.success;
    }
};

test "a device save pins nothing: it copies on the device both ways, and its drop frees the device buffer" {
    var api: cuda.abi.Api = undefined;
    api.cuMemAlloc_v2 = DeviceFake.alloc;
    api.cuMemFree_v2 = DeviceFake.free;
    api.cuMemHostAlloc = DeviceFake.hostAlloc;
    api.cuMemcpyDtoDAsync_v2 = DeviceFake.copy;
    api.cuMemcpyHtoDAsync_v2 = DeviceFake.htod;
    api.cuMemcpyDtoHAsync_v2 = DeviceFake.dtoh;
    api.cuStreamSynchronize = DeviceFake.sync;
    const d: cuda.Driver = .{ .lib = undefined, .api = api };
    var e: Engine = undefined;
    e.kit = null;
    e.gpa = std.testing.allocator;
    e.d = &d;
    e.g = testGeometry(8, 4, 4);
    e.stream = .{ .d = &d, .handle = null };
    if (comptime @hasField(Engine, "kv8")) e.kv8 = false;
    var cache: Cache = undefined;
    cache.cap = 64;
    cache.len = 10;
    cache.last = null;
    cache.pend = 0;
    cache.delta = 3;
    cache.paged = null;
    cache.kv = .{ .d = &d, .ptr = 0x10000, .len = 0 };
    cache.state = .{ .d = &d, .ptr = 0x20000, .len = 0 };
    cache.pieces = null; // one block: the walk reads it too
    const l: Layout = .{ .g = e.g, .format = .bf16, .cap = 64, .at = 10 };
    const copy = try saveCache(&e, &cache, 10, &.{}, true, null);
    try std.testing.expectEqual(@as(usize, 1), DeviceFake.allocs);
    try std.testing.expectEqual(@as(usize, l.count()), DeviceFake.dtod); // a copy a piece, contiguous
    try std.testing.expectEqual(@as(usize, l.total()), copy.room());
    try restoreCache(&e, &cache, copy, &.{});
    try std.testing.expectEqual(@as(usize, 2 * l.count()), DeviceFake.dtod);
    try std.testing.expectEqual(@as(i32, 3), cache.delta);
    dropCopy(&e, copy);
    try std.testing.expectEqual(@as(usize, 1), DeviceFake.frees);
    try std.testing.expectEqual(@as(usize, 0), DeviceFake.pinned + DeviceFake.host_copies);
}
