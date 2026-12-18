//! The production sampler upload owns its pinned input through completion and error unwind.
const std = @import("std");
const cuda = @import("cuda");
const Gpu = @import("sampling_dev.zig").Gpu;
const t = std.testing;
const abi = cuda.abi;
const Fake = struct {
    var pinned: ?[]align(16) u8 = null;
    var pending: ?[]const u8 = null;
    var complete = false;
    var fail_record = false;
    var early: usize = 0;
    var result: [16]u8 = undefined;

    fn alloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) abi.Result {
        pinned = t.allocator.alignedAlloc(u8, .@"16", len) catch return abi.error_not_ready;
        out.* = pinned.?.ptr;
        return 0;
    }
    fn free(_: ?*anyopaque) callconv(.c) abi.Result {
        if (pending != null) early += 1;
        t.allocator.free(pinned.?);
        pinned = null;
        return 0;
    }
    fn copy(_: u64, src: ?*const anyopaque, len: usize, _: abi.Stream) callconv(.c) abi.Result {
        pending = @as([*]const u8, @ptrCast(src.?))[0..len];
        return 0;
    }
    fn sync() callconv(.c) abi.Result {
        if (!complete) return abi.error_not_ready;
        if (pending) |bytes| @memcpy(&result, bytes);
        pending = null;
        return 0;
    }
    fn streamSync(_: abi.Stream) callconv(.c) abi.Result {
        return sync();
    }
    fn eventSync(_: abi.Event) callconv(.c) abi.Result {
        return sync();
    }
    fn create(out: *abi.Event, _: c_uint) callconv(.c) abi.Result {
        out.* = @ptrFromInt(1);
        return 0;
    }
    fn record(_: abi.Event, _: abi.Stream) callconv(.c) abi.Result {
        return if (fail_record) abi.error_not_ready else 0;
    }
    fn destroy(_: abi.Event) callconv(.c) abi.Result {
        return 0;
    }
    fn driver() cuda.Driver {
        var d: cuda.Driver = undefined;
        d.api.cuMemHostAlloc = alloc;
        d.api.cuMemFreeHost = free;
        d.api.cuMemcpyHtoDAsync_v2 = copy;
        d.api.cuStreamSynchronize = streamSync;
        d.api.cuCtxSynchronize = sync;
        d.api.cuEventCreate = create;
        d.api.cuEventRecord = record;
        d.api.cuEventQuery = eventSync;
        d.api.cuEventSynchronize = eventSync;
        d.api.cuEventDestroy_v2 = destroy;
        return d;
    }
};

test "sampling upload: caller resize and failed event recording retain independent pinned metadata" {
    const source = cuda.copy_source;
    const previous = source.current();
    const context: abi.Context = @ptrFromInt(0x5143);
    source.setCurrent(context);
    defer source.setCurrent(previous);
    for ([_]bool{ false, true }) |fail| {
        var d = Fake.driver();
        Fake.complete = false;
        Fake.fail_record = fail;
        Fake.early = 0;
        var gpu: Gpu = .{ .d = &d, .stream = .{ .d = &d, .handle = @ptrFromInt(5) }, .kernels = undefined, .fns = undefined, .split = false, .wide = false };
        const bytes = try t.allocator.alloc(u8, 16);
        @memset(bytes, 0x67);
        const result = Gpu.upload(&gpu, bytes, 256);
        if (fail) try t.expectError(error.NotReady, result) else try result;
        try t.expect(Fake.pending != null);
        try t.expect(@intFromPtr(Fake.pending.?.ptr) != @intFromPtr(bytes.ptr));
        @memset(bytes, 0x21);
        t.allocator.free(bytes);
        try t.expect(std.mem.allEqual(u8, Fake.pending.?, 0x67));
        try t.expectEqual(@as(usize, 0), Fake.early);
        try t.expectError(error.NotReady, source.synchronizeContext(&d));
        Fake.complete = true;
        try source.synchronizeContext(&d);
        source.dropSpares(&d, context);
        try t.expectEqual(@as(usize, 0), source.retained());
        try t.expect(std.mem.allEqual(u8, &Fake.result, 0x67));
        try t.expectEqual(@as(usize, 0), Fake.early);
    }
}

test "sampling proposals: invalid temperature and launch dimensions are refused before CUDA calls" {
    const Functions = @import("dsv41_kernels").sampling.Functions;
    const functions: Functions = .{ .module = undefined, .stats_fn = undefined, .pack_fn = undefined, .gumbel = .{ .chunk = undefined, .fin = undefined } };
    const stream: cuda.Stream = .{ .d = undefined, .handle = null };
    for ([_]f64{ 0, -1, std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) }) |temperature| {
        try t.expectError(error.Shape, functions.gumbelMax(stream, 0, 128, 1, 128, 0, 0, temperature, 0, 0));
    }
    try t.expectError(error.Shape, functions.gumbelMax(stream, 0, 128, 0, 128, 0, 0, 1, 0, 0));
    try t.expectError(error.Shape, functions.gumbelMax(stream, 0, 128, 65536, 128, 0, 0, 1, 0, 0));
    try t.expectError(error.Shape, functions.gumbelMax(stream, 0, 127, 1, 128, 0, 0, 1, 0, 0));
    try t.expectError(error.Shape, functions.gumbelMax(stream, 0, 129281, 1, 129281, 0, 0, 1, 0, 0));
    try t.expectError(error.Shape, functions.gumbelMax(stream, 0, 128, 1, 128, 129280, 0, 1, 0, 0));
}
