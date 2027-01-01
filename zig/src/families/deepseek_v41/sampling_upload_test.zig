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

test "sampling kernels: dependentLaunches detects sm_90+ and PDL launches pass programmatic stream serialization" {
    const Functions = @import("dsv41_kernels").sampling.Functions;
    const Mock = struct {
        var dev_res: abi.Result = abi.success;
        var attr_res: abi.Result = abi.success;
        var cc_major: c_int = 12;
        var plain_calls: usize = 0;
        var ex_calls: usize = 0;
        var pdl_calls: usize = 0;

        fn ctxGetDevice(out: *abi.Device) callconv(.c) abi.Result {
            out.* = 0;
            return dev_res;
        }
        fn deviceGetAttr(out: *c_int, attr: abi.DeviceAttribute, _: abi.Device) callconv(.c) abi.Result {
            out.* = if (attr == .compute_capability_major) cc_major else 0;
            return attr_res;
        }
        fn launchPlain(
            _: abi.Function,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: c_uint,
            _: abi.Stream,
            _: ?[*]?*anyopaque,
            _: ?[*]?*anyopaque,
        ) callconv(.c) abi.Result {
            plain_calls += 1;
            return abi.success;
        }
        fn launchEx(
            cfg: *const abi.LaunchConfig,
            _: abi.Function,
            _: ?[*]?*anyopaque,
            _: ?[*]?*anyopaque,
        ) callconv(.c) abi.Result {
            ex_calls += 1;
            if (cfg.attrs) |attrs| {
                for (attrs[0..cfg.num_attrs]) |at| {
                    if (at.id == .programmatic_stream_serialization and at.value.int == 1) pdl_calls += 1;
                }
            }
            return abi.success;
        }
    };

    var d: cuda.Driver = undefined;
    defer cuda.download_stage.forget();
    d.func_name = null;
    d.api.cuCtxGetDevice = Mock.ctxGetDevice;
    d.api.cuDeviceGetAttribute = Mock.deviceGetAttr;
    d.api.cuLaunchKernel = Mock.launchPlain;
    d.api.cuLaunchKernelEx = Mock.launchEx;

    Mock.dev_res = abi.success;
    Mock.attr_res = abi.success;
    Mock.cc_major = 8;
    try t.expect(!Functions.dependentLaunches(&d));
    Mock.cc_major = 9;
    try t.expect(Functions.dependentLaunches(&d));
    Mock.cc_major = 12;
    try t.expect(Functions.dependentLaunches(&d));
    Mock.dev_res = abi.error_not_ready;
    try t.expect(!Functions.dependentLaunches(&d));
    Mock.dev_res = abi.success;
    Mock.attr_res = abi.error_not_ready;
    try t.expect(!Functions.dependentLaunches(&d));

    const f_handle: cuda.Function = .{ .d = &d, .handle = @ptrFromInt(1) };
    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(2) };
    var fns: Functions = .{
        .module = undefined,
        .stats_fn = f_handle,
        .pack_fn = f_handle,
        .split = .{ .max = f_handle, .sum = f_handle, .fin = f_handle },
        .gumbel = .{ .chunk = f_handle, .fin = f_handle },
        .pdl = true,
    };

    Mock.plain_calls = 0;
    Mock.ex_calls = 0;
    Mock.pdl_calls = 0;
    try fns.statsSplit(stream, 0x100, 2048, 2, 2048, 0.7, 0x200, 0x300);
    try fns.gumbelMax(stream, 0x100, 2048, 2, 2048, 0, 0x180, 0.7, 0x200, 0x300);
    try fns.stats(stream, 0x100, 2048, 2, 2048, 0.7, 0x300);
    try fns.pack(stream, 0x100, 0x200, 2, 64, 0, 0x300);
    try t.expectEqual(@as(usize, 0), Mock.plain_calls);
    try t.expectEqual(@as(usize, 7), Mock.ex_calls);
    try t.expectEqual(@as(usize, 7), Mock.pdl_calls);

    fns.pdl = false;
    Mock.plain_calls = 0;
    Mock.ex_calls = 0;
    Mock.pdl_calls = 0;
    try fns.statsSplit(stream, 0x100, 2048, 2, 2048, 0.7, 0x200, 0x300);
    try fns.gumbelMax(stream, 0x100, 2048, 2, 2048, 0, 0x180, 0.7, 0x200, 0x300);
    try fns.stats(stream, 0x100, 2048, 2, 2048, 0.7, 0x300);
    try fns.pack(stream, 0x100, 0x200, 2, 64, 0, 0x300);
    try t.expectEqual(@as(usize, 7), Mock.plain_calls);
    try t.expectEqual(@as(usize, 0), Mock.ex_calls);
    try t.expectEqual(@as(usize, 0), Mock.pdl_calls);
}

test "sampling download: stages async D2H into reusable pinned buffer before sync and falls back cleanly" {
    const Dl = struct {
        var stage_buf: ?[]align(16) u8 = null;
        var alloc_calls: usize = 0;
        var free_calls: usize = 0;
        var fail_alloc: bool = false;
        var async_calls: usize = 0;
        var sync_copy_calls: usize = 0;
        var stream_syncs: usize = 0;
        var synced_after_async: usize = 0;
        var pending_async: bool = false;
        var unload_calls: usize = 0;

        fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) abi.Result {
            if (fail_alloc) return abi.error_not_ready;
            alloc_calls += 1;
            stage_buf = t.allocator.alignedAlloc(u8, .@"16", len) catch return abi.error_not_ready;
            out.* = stage_buf.?.ptr;
            return abi.success;
        }
        fn hostFree(_: ?*anyopaque) callconv(.c) abi.Result {
            free_calls += 1;
            if (stage_buf) |b| {
                t.allocator.free(b);
                stage_buf = null;
            }
            return abi.success;
        }
        fn copyAsync(dst: ?*anyopaque, src: abi.DevicePtr, len: usize, _: abi.Stream) callconv(.c) abi.Result {
            async_calls += 1;
            pending_async = true;
            const out = @as([*]u8, @ptrCast(dst.?))[0..len];
            for (out, 0..) |*b, i| b.* = @truncate(src +% i);
            return abi.success;
        }
        fn copySync(dst: ?*anyopaque, src: abi.DevicePtr, len: usize) callconv(.c) abi.Result {
            sync_copy_calls += 1;
            const out = @as([*]u8, @ptrCast(dst.?))[0..len];
            for (out, 0..) |*b, i| b.* = @truncate((src +% i) ^ 0x5a);
            return abi.success;
        }
        fn streamSync(_: abi.Stream) callconv(.c) abi.Result {
            stream_syncs += 1;
            if (pending_async) {
                synced_after_async += 1;
                pending_async = false;
            }
            return abi.success;
        }
        fn ctxGetDevice(out: *abi.Device) callconv(.c) abi.Result {
            out.* = 0;
            return abi.success;
        }
        fn deviceGetAttr(out: *c_int, _: abi.DeviceAttribute, _: abi.Device) callconv(.c) abi.Result {
            out.* = 0; // discrete GPU so fallback exercises direct cuMemcpyDtoH_v2
            return abi.success;
        }
        fn moduleUnload(_: abi.Module) callconv(.c) abi.Result {
            unload_calls += 1;
            return abi.success;
        }
    };

    var d: cuda.Driver = undefined;
    defer cuda.download_stage.forget();
    d.func_name = null;
    d.api.cuMemHostAlloc = Dl.hostAlloc;
    d.api.cuMemFreeHost = Dl.hostFree;
    d.api.cuMemcpyDtoHAsync_v2 = Dl.copyAsync;
    d.api.cuMemcpyDtoH_v2 = Dl.copySync;
    d.api.cuStreamSynchronize = Dl.streamSync;
    d.api.cuCtxGetDevice = Dl.ctxGetDevice;
    d.api.cuDeviceGetAttribute = Dl.deviceGetAttr;
    d.api.cuModuleUnload = Dl.moduleUnload;

    Dl.stage_buf = null;
    Dl.alloc_calls = 0;
    Dl.free_calls = 0;
    Dl.fail_alloc = false;
    Dl.async_calls = 0;
    Dl.sync_copy_calls = 0;
    Dl.stream_syncs = 0;
    Dl.synced_after_async = 0;
    Dl.pending_async = false;
    Dl.unload_calls = 0;

    var gpu: Gpu = .{
        .d = &d,
        .stream = .{ .d = &d, .handle = @ptrFromInt(9) },
        .kernels = undefined,
        .fns = .{ .module = .{ .d = &d, .handle = @ptrFromInt(3) }, .stats_fn = undefined, .pack_fn = undefined },
        .split = false,
        .wide = false,
    };
    defer {
        gpu.deinit();
        std.debug.assert(Dl.stage_buf == null);
    }

    // Zero-length download only synchronizes the stream without allocating pinned staging.
    var empty: [0]u8 = .{};
    try Gpu.download(&gpu, 0x10, &empty);
    try t.expectEqual(@as(usize, 0), Dl.alloc_calls);
    try t.expectEqual(@as(usize, 0), Dl.async_calls);
    try t.expectEqual(@as(usize, 1), Dl.stream_syncs);

    // Small downloads reuse one 4 KiB pinned buffer and issue cuMemcpyDtoHAsync_v2 before cuStreamSynchronize.
    var buf1: [32]u8 = undefined;
    try Gpu.download(&gpu, 0x20, &buf1);
    for (buf1, 0..) |b, i| try t.expectEqual(@as(u8, @truncate(0x20 + i)), b);
    var buf2: [64]u8 = undefined;
    try Gpu.download(&gpu, 0x40, &buf2);
    for (buf2, 0..) |b, i| try t.expectEqual(@as(u8, @truncate(0x40 + i)), b);
    try t.expectEqual(@as(usize, 1), Dl.alloc_calls);
    try t.expectEqual(@as(usize, 2), Dl.async_calls);
    try t.expectEqual(@as(usize, 2), Dl.synced_after_async);
    try t.expectEqual(@as(usize, 0), Dl.sync_copy_calls);

    // Growing past 4 KiB replaces the staging buffer without leaking the previous allocation.
    const big = try t.allocator.alloc(u8, 6000);
    defer t.allocator.free(big);
    try Gpu.download(&gpu, 0x80, big);
    try t.expectEqual(@as(u8, @truncate(0x80 + 5999)), big[5999]);
    try t.expectEqual(@as(usize, 2), Dl.alloc_calls);
    try t.expectEqual(@as(usize, 1), Dl.free_calls);
    try t.expectEqual(@as(usize, 3), Dl.synced_after_async);

    // If pinned growth fails, download falls back cleanly to sync + DeviceBuffer.download.
    Dl.fail_alloc = true;
    const huge = try t.allocator.alloc(u8, 8192);
    defer t.allocator.free(huge);
    try Gpu.download(&gpu, 0xa0, huge);
    try t.expectEqual(@as(u8, @truncate((0xa0 + 17) ^ 0x5a)), huge[17]);
    try t.expectEqual(@as(usize, 2), Dl.free_calls);
    try t.expectEqual(@as(usize, 1), Dl.sync_copy_calls);
    try t.expect(gpu.download_stage == null);
}

test "sampling download: failed wait quarantines in-flight pinned stage through larger retry and deinit until completion" {
    const Q = struct {
        const Slot = struct { buf: []align(16) u8, in_flight: bool };
        var slots: [8]?Slot = @splat(null);
        var alloc_calls: usize = 0;
        var free_calls: usize = 0;
        var early_frees: usize = 0;
        var sync_fail: bool = true;

        fn reset() void {
            slots = @splat(null);
            alloc_calls = 0;
            free_calls = 0;
            early_frees = 0;
            sync_fail = true;
        }
        fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) abi.Result {
            for (&slots) |*slot| if (slot.* == null) {
                const b = t.allocator.alignedAlloc(u8, .@"16", len) catch return abi.error_not_ready;
                slot.* = .{ .buf = b, .in_flight = false };
                alloc_calls += 1;
                out.* = b.ptr;
                return abi.success;
            };
            return abi.error_not_ready;
        }
        fn hostFree(ptr: ?*anyopaque) callconv(.c) abi.Result {
            free_calls += 1;
            const addr = @intFromPtr(ptr orelse return abi.success);
            for (&slots) |*slot| if (slot.*) |s| if (@intFromPtr(s.buf.ptr) == addr) {
                if (s.in_flight) early_frees += 1;
                t.allocator.free(s.buf);
                slot.* = null;
                return abi.success;
            };
            return abi.success;
        }
        fn copyAsync(dst: ?*anyopaque, src: abi.DevicePtr, len: usize, _: abi.Stream) callconv(.c) abi.Result {
            const addr = @intFromPtr(dst orelse return abi.error_not_ready);
            for (&slots) |*slot| if (slot.*) |*s| if (@intFromPtr(s.buf.ptr) == addr) {
                s.in_flight = true;
                for (s.buf[0..len], 0..) |*b, i| b.* = @truncate(src +% i);
                return abi.success;
            };
            return abi.error_not_ready;
        }
        fn completeAll() abi.Result {
            if (sync_fail) return abi.error_not_ready;
            for (&slots) |*slot| if (slot.*) |*s| {
                s.in_flight = false;
            };
            return abi.success;
        }
        fn streamSync(_: abi.Stream) callconv(.c) abi.Result {
            return completeAll();
        }
        fn ctxSync() callconv(.c) abi.Result {
            return completeAll();
        }
        fn moduleUnload(_: abi.Module) callconv(.c) abi.Result {
            return abi.success;
        }
        fn ctxGetDevice(out: *abi.Device) callconv(.c) abi.Result {
            out.* = 0;
            return abi.success;
        }
        fn deviceGetAttr(out: *c_int, _: abi.DeviceAttribute, _: abi.Device) callconv(.c) abi.Result {
            out.* = 0;
            return abi.success;
        }
    };

    const source = cuda.copy_source;
    const prev_ctx = source.current();
    const ctx: abi.Context = @ptrFromInt(0x5144);
    source.setCurrent(ctx);
    defer source.setCurrent(prev_ctx);

    Q.reset();
    var d: cuda.Driver = undefined;
    defer cuda.download_stage.forget();
    d.func_name = null;
    d.api.cuMemHostAlloc = Q.hostAlloc;
    d.api.cuMemFreeHost = Q.hostFree;
    d.api.cuMemcpyDtoHAsync_v2 = Q.copyAsync;
    d.api.cuStreamSynchronize = Q.streamSync;
    d.api.cuCtxSynchronize = Q.ctxSync;
    d.api.cuCtxGetDevice = Q.ctxGetDevice;
    d.api.cuDeviceGetAttribute = Q.deviceGetAttr;
    d.api.cuModuleUnload = Q.moduleUnload;

    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(11) };
    const host_before = cuda.memory.usage(false).host;
    const retained_before = source.retained();
    defer {
        Q.sync_fail = false;
        source.synchronizeContext(&d) catch {};
        source.dropSpares(&d, ctx);
    }

    var gpu: Gpu = .{
        .d = &d,
        .stream = stream,
        .kernels = undefined,
        .fns = .{ .module = .{ .d = &d, .handle = @ptrFromInt(4) }, .stats_fn = undefined, .pack_fn = undefined },
        .split = false,
        .wide = false,
    };

    var gpu_open = true;
    defer if (gpu_open) gpu.deinit();

    // Wait failure on 32 B readback quarantines the in-flight stage; larger retry and deinit must not free it early.
    var small: [32]u8 = undefined;
    const big = try t.allocator.alloc(u8, 6000);
    defer t.allocator.free(big);

    try t.expectError(error.NotReady, Gpu.download(&gpu, 0x20, &small));
    try t.expectEqual(@as(usize, 1), Q.alloc_calls);
    try t.expectEqual(@as(usize, 0), Q.free_calls);
    try t.expectEqual(@as(usize, 0), Q.early_frees);
    try t.expect(gpu.download_stage == null);
    try t.expectEqual(retained_before + 1, source.retained());

    try t.expectError(error.NotReady, Gpu.download(&gpu, 0x80, big));
    try t.expectEqual(@as(usize, 2), Q.alloc_calls);
    try t.expectEqual(@as(usize, 0), Q.free_calls);
    try t.expectEqual(@as(usize, 0), Q.early_frees);
    try t.expect(gpu.download_stage == null);
    try t.expectEqual(retained_before + 2, source.retained());

    gpu.deinit();
    gpu_open = false;
    try t.expectEqual(@as(usize, 0), Q.free_calls);
    try t.expectEqual(@as(usize, 0), Q.early_frees);
    try t.expectEqual(retained_before + 2, source.retained());

    // Once stream completion is established, quarantine releases both buffers cleanly with zero early frees.
    Q.sync_fail = false;
    try stream.synchronize();
    try t.expectEqual(@as(usize, 2), Q.free_calls);
    try t.expectEqual(@as(usize, 0), Q.early_frees);
    try t.expectEqual(retained_before, source.retained());
    try t.expectEqual(host_before, cuda.memory.usage(false).host);

    // Second scenario: a larger retry whose wait succeeds frees the prior quarantined stage only after sync completes.
    var gpu2: Gpu = .{
        .d = &d,
        .stream = stream,
        .kernels = undefined,
        .fns = .{ .module = .{ .d = &d, .handle = @ptrFromInt(5) }, .stats_fn = undefined, .pack_fn = undefined },
        .split = false,
        .wide = false,
    };
    var gpu2_open = true;
    defer if (gpu2_open) gpu2.deinit();
    Q.sync_fail = true;
    try t.expectError(error.NotReady, Gpu.download(&gpu2, 0x30, &small));
    try t.expectEqual(@as(usize, 3), Q.alloc_calls);
    try t.expectEqual(@as(usize, 2), Q.free_calls);
    try t.expectEqual(@as(usize, 0), Q.early_frees);
    try t.expectEqual(retained_before + 1, source.retained());

    Q.sync_fail = false;
    try Gpu.download(&gpu2, 0x90, big);
    try t.expectEqual(@as(u8, @truncate(0x90 + 5999)), big[5999]);
    try t.expectEqual(@as(usize, 4), Q.alloc_calls);
    try t.expectEqual(@as(usize, 3), Q.free_calls);
    try t.expectEqual(@as(usize, 0), Q.early_frees);
    try t.expectEqual(retained_before, source.retained());
    try t.expect(gpu2.download_stage != null);

    gpu2.deinit();
    gpu2_open = false;
    try t.expectEqual(@as(usize, 4), Q.free_calls);
    try t.expectEqual(@as(usize, 0), Q.early_frees);
    try t.expectEqual(host_before, cuda.memory.usage(false).host);
}
