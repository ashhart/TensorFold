//! Mock-driver host tests for async double-buffered HIP staging uploads and fence recovery.
const std = @import("std");
const quant = @import("core").quant;
const abi = @import("abi.zig");
const runtime = @import("runtime.zig");
const memory = @import("memory.zig");
const Upload = @import("upload.zig").Upload;

const AsyncMock = struct {
    var stage_mem: [16]u8 = @splat(0);
    var dev_mem: [2048]u8 = @splat(0);
    var dev_allocs: u32 = 0;
    var async_copies: u32 = 0;
    var sync_copies: u32 = 0;
    var syncs_before_copy: u32 = 0;
    var event_syncs: u32 = 0;
    var stream_syncs: u32 = 0;
    var stream_destroys: u32 = 0;
    var event_destroys: u32 = 0;
    var fail_event_record: bool = false;
    var fail_stream_sync: bool = false;
    var base_ptr: usize = 0;

    fn init(r: *runtime.Runtime) void {
        stage_mem = @splat(0);
        dev_mem = @splat(0);
        dev_allocs = 0;
        async_copies = 0;
        sync_copies = 0;
        syncs_before_copy = 0;
        event_syncs = 0;
        stream_syncs = 0;
        stream_destroys = 0;
        event_destroys = 0;
        fail_event_record = false;
        fail_stream_sync = false;
        base_ptr = @intFromPtr(&dev_mem[0]);
        r.api.hipHostMalloc = hostAlloc;
        r.api.hipHostFree = hostFree;
        r.api.hipMalloc = devAlloc;
        r.api.hipFree = devFree;
        r.api.hipStreamCreateWithFlags = streamCreate;
        r.api.hipStreamSynchronize = streamSync;
        r.api.hipStreamDestroy = streamDestroy;
        r.api.hipEventCreateWithFlags = eventCreate;
        r.api.hipEventRecord = eventRecord;
        r.api.hipEventSynchronize = eventSync;
        r.api.hipEventDestroy = eventDestroy;
        r.api.hipMemcpyHtoD = copySync;
        r.api.hipMemcpyHtoDAsync = copyAsync;
    }

    fn hostAlloc(out: *abi.DevicePtr, _: usize, _: c_uint) callconv(.c) abi.Result {
        out.* = stage_mem[0..].ptr;
        return 0;
    }
    fn hostFree(_: abi.DevicePtr) callconv(.c) abi.Result {
        return 0;
    }
    fn devAlloc(out: *abi.DevicePtr, n: usize) callconv(.c) abi.Result {
        dev_allocs += 1;
        out.* = @ptrFromInt(base_ptr);
        base_ptr += @min(n, 512);
        return 0;
    }
    fn devFree(_: abi.DevicePtr) callconv(.c) abi.Result {
        return 0;
    }
    fn streamCreate(out: *abi.Stream, _: c_uint) callconv(.c) abi.Result {
        out.* = @ptrFromInt(0x10);
        return 0;
    }
    fn streamSync(_: abi.Stream) callconv(.c) abi.Result {
        stream_syncs += 1;
        return if (fail_stream_sync) 1 else 0;
    }
    fn streamDestroy(_: abi.Stream) callconv(.c) abi.Result {
        stream_destroys += 1;
        return 0;
    }
    fn eventCreate(out: *abi.Event, _: c_uint) callconv(.c) abi.Result {
        out.* = @ptrFromInt(0x20);
        return 0;
    }
    fn eventRecord(_: abi.Event, _: abi.Stream) callconv(.c) abi.Result {
        return if (fail_event_record) 1 else 0;
    }
    fn eventSync(_: abi.Event) callconv(.c) abi.Result {
        event_syncs += 1;
        return 0;
    }
    fn eventDestroy(_: abi.Event) callconv(.c) abi.Result {
        event_destroys += 1;
        return 0;
    }
    fn copySync(dst: abi.DevicePtr, src: [*]const u8, n: usize) callconv(.c) abi.Result {
        sync_copies += 1;
        syncs_before_copy = stream_syncs;
        const d: [*]u8 = @ptrCast(dst.?);
        @memcpy(d[0..n], src[0..n]);
        return 0;
    }
    fn copyAsync(dst: abi.DevicePtr, src: [*]const u8, n: usize, _: abi.Stream) callconv(.c) abi.Result {
        async_copies += 1;
        const d: [*]u8 = @ptrCast(dst.?);
        @memcpy(d[0..n], src[0..n]);
        return 0;
    }
};

test "Upload async writer streams chunks across double-buffered stage and putBytes coalesces small tensors" {
    var r: runtime.Runtime = undefined;
    AsyncMock.init(&r);
    var bufs: std.ArrayList(memory.DeviceBuffer) = .empty;
    defer {
        for (bufs.items) |*b| b.free();
        bufs.deinit(std.testing.allocator);
    }
    var up = Upload.initWithStage(&r, &bufs, std.testing.allocator, AsyncMock.stage_mem.len);
    up.enableAsync();
    try std.testing.expect(up.stream != null);
    // Stream 20 bytes in 3 uneven chunks across two 8-byte pinned half-buffers (triggers slot reuse + event sync)
    var w = try up.begin(20);
    try w.append(&.{ 1, 2, 3, 4, 5 });
    try w.append(&.{ 6, 7, 8, 9, 10, 11, 12, 13, 14 });
    try w.append(&.{ 15, 16, 17, 18, 19, 20 });
    try std.testing.expectError(error.Invalid, w.append(&.{21}));
    const p0 = try w.done();
    try std.testing.expectEqual(@intFromPtr(&AsyncMock.dev_mem[0]), p0);
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 }, AsyncMock.dev_mem[0..20]);
    try std.testing.expectEqual(@as(u32, 3), AsyncMock.async_copies);
    try std.testing.expect(AsyncMock.event_syncs >= 1);
    // Two small putBytes calls share one 256-aligned device slab (only 1 additional hipMalloc)
    const s0 = try up.putBytes(&.{ 0xaa, 0xbb });
    const s1 = try up.putBytes(&.{ 0xcc, 0xdd, 0xee });
    try std.testing.expectEqual(s0 + Upload.slab_align, s1);
    try std.testing.expectEqual(@as(u32, 2), AsyncMock.dev_allocs);
    try up.finish();
    try std.testing.expectEqual(@as(u32, 1), AsyncMock.stream_syncs);
    up.deinit();
    try std.testing.expectEqual(@as(u32, 1), AsyncMock.stream_destroys);
    try std.testing.expectEqual(@as(u32, 2), AsyncMock.event_destroys);
}

test "Upload.bytes synchronizes in-flight async DMA before synchronous stage reuse" {
    var r: runtime.Runtime = undefined;
    AsyncMock.init(&r);
    var bufs: std.ArrayList(memory.DeviceBuffer) = .empty;
    defer {
        for (bufs.items) |*b| b.free();
        bufs.deinit(std.testing.allocator);
    }
    var up = Upload.initWithStage(&r, &bufs, std.testing.allocator, AsyncMock.stage_mem.len);
    defer up.deinit();
    up.enableAsync();
    _ = try up.putBytes(&.{ 1, 2, 3, 4 });
    try std.testing.expectEqual(@as(u32, 1), AsyncMock.async_copies);
    try std.testing.expectEqual(@as(u32, 0), AsyncMock.stream_syncs);
    const p1 = try up.bytes(&.{ 9, 8, 7 });
    try std.testing.expectEqual(@as(u32, 1), AsyncMock.sync_copies);
    try std.testing.expectEqual(@as(u32, 1), AsyncMock.syncs_before_copy);
    try std.testing.expectEqualSlices(u8, &.{ 9, 8, 7 }, @as([*]const u8, @ptrFromInt(p1))[0..3]);
    _ = try up.putBytes(&.{ 5, 6 });
    const t: quant.Tensor = .{ .dtype = .u8, .rank = 1, .shape = .{ 2, 1, 1, 1, 1 }, .bytes = &.{ 4, 3 } };
    const b = try up.uploader().tensor(t);
    try std.testing.expectEqual(@as(u32, 2), AsyncMock.sync_copies);
    try std.testing.expectEqual(@as(u32, 2), AsyncMock.syncs_before_copy);
    try std.testing.expectEqualSlices(u8, &.{ 4, 3 }, @as([*]const u8, @ptrFromInt(b.ptr))[0..2]);
    AsyncMock.fail_stream_sync = true;
    try std.testing.expectError(error.HipFailed, up.bytes(&.{1}));
    try std.testing.expectEqual(@as(u32, 2), AsyncMock.sync_copies);
    AsyncMock.fail_stream_sync = false;
}

test "Upload.submitSlot drains stream when event.record fails after async DMA" {
    var r: runtime.Runtime = undefined;
    AsyncMock.init(&r);
    var bufs: std.ArrayList(memory.DeviceBuffer) = .empty;
    defer {
        for (bufs.items) |*b| b.free();
        bufs.deinit(std.testing.allocator);
    }
    var up = Upload.initWithStage(&r, &bufs, std.testing.allocator, AsyncMock.stage_mem.len);
    defer up.deinit();
    up.enableAsync();
    AsyncMock.fail_event_record = true;
    try std.testing.expectError(error.HipFailed, up.putBytes(&.{ 0x11, 0x22, 0x33 }));
    try std.testing.expectEqual(@as(u32, 1), AsyncMock.async_copies);
    try std.testing.expectEqual(@as(u32, 1), AsyncMock.stream_syncs);
    try std.testing.expectEqual([2]Upload.SlotState{ .idle, .idle }, up.slots);
    AsyncMock.fail_event_record = false;
    const p = try up.putBytes(&.{ 0x44, 0x55 });
    try std.testing.expectEqualSlices(u8, &.{ 0x44, 0x55 }, @as([*]const u8, @ptrFromInt(p))[0..2]);
}

test "Upload keeps unfenced slot blocked on retry until stream synchronization succeeds" {
    var r: runtime.Runtime = undefined;
    AsyncMock.init(&r);
    var bufs: std.ArrayList(memory.DeviceBuffer) = .empty;
    defer {
        for (bufs.items) |*b| b.free();
        bufs.deinit(std.testing.allocator);
    }
    var up = Upload.initWithStage(&r, &bufs, std.testing.allocator, AsyncMock.stage_mem.len);
    defer up.deinit();
    up.enableAsync();
    // Seed both slots with prior recorded events so a stale event handle would succeed if awaited.
    _ = try up.putBytes(&.{ 0x01, 0x02 });
    _ = try up.putBytes(&.{ 0x03, 0x04 });
    try std.testing.expectEqual(@as(u32, 2), AsyncMock.async_copies);
    // Double failure on slot 0: HtoDAsync succeeds, event.record and fallback stream.synchronize both fail.
    AsyncMock.fail_event_record = true;
    AsyncMock.fail_stream_sync = true;
    try std.testing.expectError(error.HipFailed, up.putBytes(&.{ 0xaa, 0xbb, 0xcc }));
    try std.testing.expectEqual(@as(u32, 3), AsyncMock.async_copies);
    try std.testing.expectEqual(@as(u32, 1), AsyncMock.stream_syncs);
    try std.testing.expectEqual([2]Upload.SlotState{ .unfenced, .fenced }, up.slots);
    const event_syncs_before_retry = AsyncMock.event_syncs;
    // Retry while stream sync still fails must NOT wait on stale event or overwrite slot 0 / issue another copy.
    AsyncMock.fail_event_record = false;
    try std.testing.expectError(error.HipFailed, up.putBytes(&.{ 0xdd, 0xee }));
    try std.testing.expectEqual(@as(u32, 3), AsyncMock.async_copies);
    try std.testing.expectEqual(event_syncs_before_retry, AsyncMock.event_syncs);
    try std.testing.expectEqual(@as(u32, 2), AsyncMock.stream_syncs);
    try std.testing.expectEqual([2]Upload.SlotState{ .unfenced, .fenced }, up.slots);
    try std.testing.expectEqualSlices(u8, &.{ 0xaa, 0xbb, 0xcc }, AsyncMock.stage_mem[0..3]);
    // Failed finish and bytes must also leave the unfenced slot blocked.
    try std.testing.expectError(error.HipFailed, up.finish());
    try std.testing.expectError(error.HipFailed, up.bytes(&.{0xee}));
    try std.testing.expectEqual(@as(u32, 0), AsyncMock.sync_copies);
    try std.testing.expectError(error.HipFailed, up.putBytes(&.{0xff}));
    try std.testing.expectEqual(@as(u32, 3), AsyncMock.async_copies);
    try std.testing.expectEqual([2]Upload.SlotState{ .unfenced, .fenced }, up.slots);
    // Once stream synchronization recovers, retry drains the stream and reuses the slot safely.
    AsyncMock.fail_stream_sync = false;
    const p = try up.putBytes(&.{ 0x55, 0x66 });
    try std.testing.expectEqual(@as(u32, 4), AsyncMock.async_copies);
    try std.testing.expectEqual(event_syncs_before_retry, AsyncMock.event_syncs);
    try std.testing.expectEqual([2]Upload.SlotState{ .fenced, .idle }, up.slots);
    try std.testing.expectEqualSlices(u8, &.{ 0x55, 0x66 }, @as([*]const u8, @ptrFromInt(p))[0..2]);
    // Stream sync drained slot 1 too, so advancing to slot 1 needs no extra event sync.
    const p2 = try up.putBytes(&.{ 0x77, 0x88 });
    try std.testing.expectEqual(@as(u32, 5), AsyncMock.async_copies);
    try std.testing.expectEqual(event_syncs_before_retry, AsyncMock.event_syncs);
    try std.testing.expectEqual([2]Upload.SlotState{ .fenced, .fenced }, up.slots);
    try std.testing.expectEqualSlices(u8, &.{ 0x77, 0x88 }, @as([*]const u8, @ptrFromInt(p2))[0..2]);
    try up.finish();
    try std.testing.expectEqual([2]Upload.SlotState{ .idle, .idle }, up.slots);
    // Leaving a slot unfenced through deinit still attempts stream sync and destroys handles cleanly.
    AsyncMock.fail_event_record = true;
    AsyncMock.fail_stream_sync = true;
    try std.testing.expectError(error.HipFailed, up.putBytes(&.{0x99}));
    try std.testing.expectEqual(Upload.SlotState.unfenced, up.slots[up.slot]);
    const syncs_before_deinit = AsyncMock.stream_syncs;
    up.deinit();
    try std.testing.expectEqual(syncs_before_deinit + 1, AsyncMock.stream_syncs);
    try std.testing.expectEqual(@as(u32, 1), AsyncMock.stream_destroys);
    try std.testing.expectEqual(@as(u32, 2), AsyncMock.event_destroys);
}
