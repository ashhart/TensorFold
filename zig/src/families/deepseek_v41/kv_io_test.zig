const std = @import("std");
const cuda = @import("cuda");
const kv = @import("kv");
const mock = @import("load_mock.zig");
const env = @import("sys").env;
const t = std.testing;
var source: ?[*]const u8 = null;
fn current(_: cuda.abi.Context) callconv(.c) cuda.abi.Result {
    return 0;
}
fn upload(_: cuda.abi.DevicePtr, src: ?*const anyopaque, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
    source = @ptrCast(src.?);
    mock.pending = true;
    mock.fail_sync = true;
    return cuda.abi.error_not_ready;
}
fn download(dst: ?*anyopaque, _: cuda.abi.DevicePtr, n: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
    @memset(@as([*]u8, @ptrCast(dst.?))[0..n], 99);
    mock.pending = true;
    mock.fail_sync = true;
    return cuda.abi.error_not_ready;
}
test "Snapshot state: failed page I/O keeps private transfer storage and never borrows the caller's bytes" {
    var d = mock.init();
    d.api.cuCtxSetCurrent = current;
    d.api.cuMemcpyHtoDAsync_v2 = upload;
    d.api.cuMemcpyDtoHAsync_v2 = download;
    const ctx: cuda.Context = .{ .d = &d, .device = 0, .handle = null };
    const fams = [_]kv.sessions.Family{.{ .name = "comp", .ratio = 1, .row_bytes = 2 }};
    var pool = try kv.sessions.Pool.init(t.allocator, .{ .families = &fams, .page = 4 }, 16, 1, 0);
    defer pool.deinit();
    var tensors = [_]cuda.DeviceBuffer{.{ .d = &d, .ptr = 256, .len = 64 }};
    var p: kv.DevicePool = undefined;
    p.pool = &pool;
    p.d = &d;
    p.ctx = &ctx;
    p.tensors = &tensors;
    p.staging = null;
    p.h2d_staging2 = null;
    p.h2d_cursor = 0;
    p.read_staging = null;
    p.read_io = null;
    p.write_mu = .unlocked;
    p.read_mu = .unlocked;
    p.io = .{ .d = &d, .handle = null };
    defer {
        mock.fail_sync = false;
        p.io.synchronize() catch unreachable;
        if (p.staging) |*h| h.free();
        if (p.h2d_staging2) |*h| h.free();
        if (p.read_staging) |*h| h.free();
    }
    var bytes: [8]u8 = @splat(7);
    try t.expectError(error.NotReady, p.store().write(0, &.{0}, &bytes));
    @memset(&bytes, 1);
    try t.expect(std.mem.allEqual(u8, source.?[0..8], 7));
    try t.expectError(error.NotReady, p.store().write(0, &.{0}, &bytes));
    try t.expect(std.mem.allEqual(u8, source.?[0..8], 7));
    mock.fail_sync = false;
    try t.expectError(error.NotReady, p.store().read(0, &.{0}, &bytes));
    try t.expect(std.mem.allEqual(u8, &bytes, 1));
    try t.expectEqual(@as(usize, 0), mock.early_free);
}
test "Snapshot state: failed page table publication restores the dirty range for retry" {
    var d = mock.init();
    const fams = [_]kv.sessions.Family{.{ .name = "comp", .ratio = 1, .row_bytes = 2 }};
    var pool = try kv.sessions.Pool.init(t.allocator, .{ .families = &fams, .page = 4 }, 16, 1, 0);
    defer pool.deinit();
    const slot = try pool.newSlot(8);
    try slot.ensure(4);
    var ht = [_]i32{ 0, 0 };
    var hl = [_]i32{ 0, 0 };
    var p: kv.DevicePool = undefined;
    p.pool = &pool;
    p.d = &d;
    p.pts = 2;
    p.slots = 1;
    p.host_table = &ht;
    p.host_local = &hl;
    p.compute = .{ .d = &d, .handle = null };
    p.skip_clean_sync = false;
    p.table = try cuda.DeviceBuffer.alloc(&d, 8);
    p.local = try cuda.DeviceBuffer.alloc(&d, 8);
    defer {
        _ = env.unsetenv("TF_DSV41_KV_SKIP_CLEAN_SYNC");
        mock.fail_sync = false;
        mock.fail_copy = false;
        p.compute.synchronize() catch unreachable;
        p.table.free();
        p.local.free();
    }
    _ = env.unsetenv("TF_DSV41_KV_SKIP_CLEAN_SYNC");
    p.skip_clean_sync = try kv.device.skipCleanSyncOn();
    try t.expect(p.skip_clean_sync);
    mock.fail_copy = true;
    try t.expectError(error.NotReady, p.syncTables());
    try t.expectEqual(@as(u32, 0), slot.dirty_lo);
    try t.expectEqual(@as(u32, 1), slot.dirty_hi);
    mock.fail_copy = false;
    try p.syncTables();
    try t.expect(slot.takeDirty() == null);
    try t.expectEqual(@as(i32, @intCast(slot.tableAt(0))), ht[0]);
    // Default (unset) skips clean syncs; explicit 0 keeps synchronizing even when every slot is clean.
    mock.fail_sync = true;
    try p.syncTables();
    _ = env.setenv("TF_DSV41_KV_SKIP_CLEAN_SYNC", "0", 1);
    p.skip_clean_sync = try kv.device.skipCleanSyncOn();
    try t.expect(!p.skip_clean_sync);
    try t.expectError(error.NotReady, p.syncTables());
    // Explicit =1 also skips clean syncs, keeps slot bounds checks, and preserves/drains dirty retries.
    _ = env.setenv("TF_DSV41_KV_SKIP_CLEAN_SYNC", "1", 1);
    p.skip_clean_sync = try kv.device.skipCleanSyncOn();
    try t.expect(p.skip_clean_sync);
    try p.syncTables();
    p.slots = 0;
    try t.expectError(error.TooManySlots, p.syncTables());
    p.slots = 1;
    try slot.ensure(8);
    try t.expectError(error.NotReady, p.syncTables());
    try t.expectEqual(@as(u32, 1), slot.dirty_lo);
    try t.expectEqual(@as(u32, 2), slot.dirty_hi);
    mock.fail_sync = false;
    mock.fail_copy = true;
    try t.expectError(error.NotReady, p.syncTables());
    try t.expectEqual(@as(u32, 1), slot.dirty_lo);
    try t.expectEqual(@as(u32, 2), slot.dirty_hi);
    mock.fail_copy = false;
    try p.syncTables();
    try t.expect(slot.takeDirty() == null);
    try t.expectEqual(@as(i32, @intCast(slot.tableAt(1))), ht[1]);
    mock.fail_sync = true;
    try p.syncTables();
    mock.fail_sync = false;
}

const AsyncTrace = struct {
    var next_stream: usize = 0;
    var h2d_streams: [8]cuda.abi.Stream = @splat(null);
    var h2d_srcs: [8]?[*]const u8 = @splat(null);
    var h2d_count: usize = 0;
    var d2h_stream: cuda.abi.Stream = null;
    var d2h_count: usize = 0;
    var stream_syncs: [8]usize = @splat(0);
    var event_syncs: usize = 0;

    fn reset() void {
        next_stream = 0;
        h2d_streams = @splat(null);
        h2d_srcs = @splat(null);
        h2d_count = 0;
        d2h_stream = null;
        d2h_count = 0;
        stream_syncs = @splat(0);
        event_syncs = 0;
    }

    fn streamCreate(out: *cuda.abi.Stream, _: c_uint) callconv(.c) cuda.abi.Result {
        next_stream += 1;
        out.* = @ptrFromInt(next_stream);
        return 0;
    }
    fn streamDestroy(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn fill8Async(_: cuda.abi.DevicePtr, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn fill32Async(_: cuda.abi.DevicePtr, _: u32, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn h2dAsync(dst: cuda.abi.DevicePtr, src: ?*const anyopaque, n: usize, s: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        if (h2d_count < h2d_srcs.len) {
            h2d_srcs[h2d_count] = @ptrCast(src.?);
            h2d_streams[h2d_count] = s;
        }
        h2d_count += 1;
        const idx = dst / 256;
        const off = dst % 256;
        if (idx < mock.memory.len and off + n <= mock.memory[idx].len) {
            @memcpy(mock.memory[idx][off .. off + n], @as([*]const u8, @ptrCast(src.?))[0..n]);
        }
        return 0;
    }
    fn d2hAsync(dst: ?*anyopaque, src: cuda.abi.DevicePtr, n: usize, s: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        d2h_stream = s;
        d2h_count += 1;
        const idx = src / 256;
        const off = src % 256;
        if (idx < mock.memory.len and off + n <= mock.memory[idx].len) {
            @memcpy(@as([*]u8, @ptrCast(dst.?))[0..n], mock.memory[idx][off .. off + n]);
        }
        return 0;
    }
    fn streamSync(s: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        const id: usize = if (s) |p| @intFromPtr(p) else 0;
        if (id < stream_syncs.len) stream_syncs[id] += 1;
        return 0;
    }
    fn eventSync(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
        event_syncs += 1;
        return 0;
    }

    fn driver() cuda.Driver {
        reset();
        var d = mock.init();
        d.api.cuCtxSetCurrent = current;
        d.api.cuStreamCreate = streamCreate;
        d.api.cuStreamDestroy_v2 = streamDestroy;
        d.api.cuMemsetD8Async = fill8Async;
        d.api.cuMemsetD32Async = fill32Async;
        d.api.cuMemcpyHtoDAsync_v2 = h2dAsync;
        d.api.cuMemcpyDtoHAsync_v2 = d2hAsync;
        d.api.cuStreamSynchronize = streamSync;
        d.api.cuEventSynchronize = eventSync;
        return d;
    }
};

test "Snapshot state: DevicePool write pipelines double-buffered H2D without per-chunk stream sync until publish" {
    var d = AsyncTrace.driver();
    const ctx: cuda.Context = .{ .d = &d, .device = 0, .handle = null };
    const fams = [_]kv.sessions.Family{.{ .name = "comp", .ratio = 1, .row_bytes = 2 }};
    var pool = try kv.sessions.Pool.init(t.allocator, .{ .families = &fams, .page = 4 }, 32, 1, 0);
    defer pool.deinit();
    const compute: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(7) };
    var p = try kv.DevicePool.init(t.allocator, &d, &ctx, &pool, compute, 1, 8, null);
    defer p.close() catch unreachable;
    const io_id = @intFromPtr(p.io.handle.?);
    AsyncTrace.stream_syncs = @splat(0);
    AsyncTrace.event_syncs = 0;

    const b0: [8]u8 = @splat(11);
    const b1: [8]u8 = @splat(22);
    const b2: [8]u8 = @splat(33);
    try p.store().write(0, &.{0}, &b0);
    try p.store().write(0, &.{1}, &b1);
    try p.store().write(0, &.{2}, &b2);

    try t.expectEqual(@as(usize, 0), AsyncTrace.stream_syncs[io_id]);
    try t.expectEqual(@as(usize, 3), AsyncTrace.h2d_count);
    try t.expect(AsyncTrace.h2d_srcs[0] != null and AsyncTrace.h2d_srcs[1] != null);
    try t.expect(AsyncTrace.h2d_srcs[0] != AsyncTrace.h2d_srcs[1]);
    try t.expectEqual(AsyncTrace.h2d_srcs[0], AsyncTrace.h2d_srcs[2]);
    try t.expect(AsyncTrace.event_syncs >= 1);

    try p.store().publish();
    try t.expectEqual(@as(usize, 1), AsyncTrace.stream_syncs[io_id]);

    var out: [24]u8 = undefined;
    try p.store().read(0, &.{ 0, 1, 2 }, &out);
    try t.expectEqualSlices(u8, &b0, out[0..8]);
    try t.expectEqualSlices(u8, &b1, out[8..16]);
    try t.expectEqualSlices(u8, &b2, out[16..24]);
}

test "Snapshot state: DevicePool read runs on dedicated D2H stream independent of H2D io stream" {
    var d = AsyncTrace.driver();
    const ctx: cuda.Context = .{ .d = &d, .device = 0, .handle = null };
    const fams = [_]kv.sessions.Family{.{ .name = "comp", .ratio = 1, .row_bytes = 2 }};
    var pool = try kv.sessions.Pool.init(t.allocator, .{ .families = &fams, .page = 4 }, 32, 1, 0);
    defer pool.deinit();
    const compute: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(7) };
    var p = try kv.DevicePool.init(t.allocator, &d, &ctx, &pool, compute, 1, 8, null);
    defer p.close() catch unreachable;

    const src: [8]u8 = .{ 1, 2, 3, 4, 5, 6, 7, 8 };
    try p.store().write(0, &.{0}, &src);
    try p.store().publish();
    var dst: [8]u8 = @splat(0);
    try p.store().read(0, &.{0}, &dst);
    try t.expectEqualSlices(u8, &src, &dst);
    try t.expect(AsyncTrace.h2d_streams[0] != null and AsyncTrace.d2h_stream != null);
    try t.expect(AsyncTrace.h2d_streams[0] != AsyncTrace.d2h_stream);
}

test "Snapshot state: DevicePool waitFence falls back to compute synchronize after fence ring wraps" {
    var d = AsyncTrace.driver();
    const ctx: cuda.Context = .{ .d = &d, .device = 0, .handle = null };
    const fams = [_]kv.sessions.Family{.{ .name = "comp", .ratio = 1, .row_bytes = 2 }};
    var pool = try kv.sessions.Pool.init(t.allocator, .{ .families = &fams, .page = 4 }, 32, 1, 0);
    defer pool.deinit();
    const compute: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(7) };
    var p = try kv.DevicePool.init(t.allocator, &d, &ctx, &pool, compute, 1, 8, null);
    defer p.close() catch unreachable;
    AsyncTrace.stream_syncs = @splat(0);
    AsyncTrace.event_syncs = 0;

    const t0 = try p.store().fence();
    var last = t0;
    for (0..70) |_| last = try p.store().fence();

    try p.store().waitFence(last);
    try t.expectEqual(@as(usize, 0), AsyncTrace.stream_syncs[7]);
    try t.expectEqual(@as(usize, 1), AsyncTrace.event_syncs);

    try p.store().waitFence(t0);
    try t.expectEqual(@as(usize, 1), AsyncTrace.stream_syncs[7]);
}
