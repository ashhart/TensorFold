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
    p.waiter = .{};
    p.io_waiter = .{};
    defer {
        mock.fail_sync = false;
        p.waiter.deinit();
        p.io_waiter.deinit();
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
    p.waiter = .{};
    p.io_waiter = .{};
    p.skip_clean_sync = false;
    p.table = try cuda.DeviceBuffer.alloc(&d, 8);
    p.local = try cuda.DeviceBuffer.alloc(&d, 8);
    defer {
        _ = env.unsetenv("TF_DSV41_KV_SKIP_CLEAN_SYNC");
        mock.fail_sync = false;
        mock.fail_copy = false;
        p.waiter.deinit();
        p.io_waiter.deinit();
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
    const PendingH2D = struct {
        dst: cuda.abi.DevicePtr,
        src: [*]const u8,
        n: usize,
        stream: cuda.abi.Stream,
        seq: usize,
        done: bool = false,
    };
    var mu: std.atomic.Mutex = .unlocked;
    var next_stream: usize = 0;
    var next_event: usize = 0;
    var h2d_streams: [16]cuda.abi.Stream = @splat(null);
    var h2d_srcs: [16]?[*]const u8 = @splat(null);
    var h2d_count: usize = 0;
    var d2h_stream: cuda.abi.Stream = null;
    var d2h_count: usize = 0;
    var stream_syncs: [16]usize = @splat(0);
    var event_syncs: usize = 0;
    var event_stream: [128]cuda.abi.Stream = @splat(null);
    var event_seq: [128]usize = @splat(0);
    var pending_h2d: [32]PendingH2D = undefined;
    var pending_h2d_len: usize = 0;
    var next_h2d_seq: usize = 0;
    var fail_h2d_at: usize = 0;
    var fail_stream_sync: cuda.abi.Stream = null;
    var watch_pool: ?*kv.sessions.Pool = null;
    var watch_page: u32 = 0;
    var saw_sync_before_release: bool = false;
    var saw_pending_at_sync: usize = 0;

    fn lock() void {
        while (!mu.tryLock()) std.Thread.yield() catch {};
    }

    fn reset() void {
        mu = .unlocked;
        next_stream = 0;
        next_event = 0;
        h2d_streams = @splat(null);
        h2d_srcs = @splat(null);
        h2d_count = 0;
        d2h_stream = null;
        d2h_count = 0;
        stream_syncs = @splat(0);
        event_syncs = 0;
        event_stream = @splat(null);
        event_seq = @splat(0);
        pending_h2d_len = 0;
        next_h2d_seq = 0;
        fail_h2d_at = 0;
        fail_stream_sync = null;
        watch_pool = null;
        watch_page = 0;
        saw_sync_before_release = false;
        saw_pending_at_sync = 0;
    }

    fn pendingCount() usize {
        lock();
        defer mu.unlock();
        var n: usize = 0;
        for (pending_h2d[0..pending_h2d_len]) |op| if (!op.done) {
            n += 1;
        };
        return n;
    }

    fn flushStreamLocked(s: cuda.abi.Stream, max_seq: usize) void {
        for (pending_h2d[0..pending_h2d_len]) |*op| {
            if (op.done or op.stream != s or op.seq > max_seq) continue;
            const idx = op.dst / 256;
            const off = op.dst % 256;
            if (idx < mock.memory.len and off + op.n <= mock.memory[idx].len) {
                @memcpy(mock.memory[idx][off .. off + op.n], op.src[0..op.n]);
            }
            op.done = true;
        }
    }

    fn streamCreate(out: *cuda.abi.Stream, _: c_uint) callconv(.c) cuda.abi.Result {
        lock();
        defer mu.unlock();
        next_stream += 1;
        out.* = @ptrFromInt(next_stream);
        return 0;
    }
    fn streamDestroy(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn eventCreate(out: *cuda.abi.Event, _: c_uint) callconv(.c) cuda.abi.Result {
        lock();
        defer mu.unlock();
        next_event += 1;
        out.* = @ptrFromInt(next_event);
        return 0;
    }
    fn eventRecord(ev: cuda.abi.Event, s: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        lock();
        defer mu.unlock();
        const id: usize = if (ev) |p| @intFromPtr(p) else 0;
        if (id < event_stream.len) {
            event_stream[id] = s;
            event_seq[id] = next_h2d_seq;
        }
        return 0;
    }
    fn fill8Async(_: cuda.abi.DevicePtr, _: u8, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn fill32Async(_: cuda.abi.DevicePtr, _: u32, _: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        return 0;
    }
    fn h2dAsync(dst: cuda.abi.DevicePtr, src: ?*const anyopaque, n: usize, s: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        lock();
        defer mu.unlock();
        if (h2d_count < h2d_srcs.len) {
            h2d_srcs[h2d_count] = @ptrCast(src.?);
            h2d_streams[h2d_count] = s;
        }
        h2d_count += 1;
        if (fail_h2d_at != 0 and h2d_count == fail_h2d_at) return cuda.abi.error_not_ready;
        if (pending_h2d_len < pending_h2d.len) {
            next_h2d_seq += 1;
            pending_h2d[pending_h2d_len] = .{ .dst = dst, .src = @ptrCast(src.?), .n = n, .stream = s, .seq = next_h2d_seq };
            pending_h2d_len += 1;
        }
        return 0;
    }
    fn d2hAsync(dst: ?*anyopaque, src: cuda.abi.DevicePtr, n: usize, s: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
        lock();
        defer mu.unlock();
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
        lock();
        defer mu.unlock();
        const id: usize = if (s) |p| @intFromPtr(p) else 0;
        if (id < stream_syncs.len) stream_syncs[id] += 1;
        if (fail_stream_sync != null and s == fail_stream_sync) return cuda.abi.error_not_ready;
        if (watch_pool) |wp| {
            var active: usize = 0;
            for (pending_h2d[0..pending_h2d_len]) |op| if (!op.done and op.stream == s) {
                active += 1;
            };
            if (active > 0) {
                saw_pending_at_sync = active;
                saw_sync_before_release = wp.holders(watch_page) > 0;
            }
        }
        flushStreamLocked(s, std.math.maxInt(usize));
        return 0;
    }
    fn eventSync(ev: cuda.abi.Event) callconv(.c) cuda.abi.Result {
        lock();
        defer mu.unlock();
        event_syncs += 1;
        const id: usize = if (ev) |p| @intFromPtr(p) else 0;
        if (id < event_stream.len and event_stream[id] != null) {
            flushStreamLocked(event_stream[id], event_seq[id]);
        }
        return 0;
    }

    fn driver() cuda.Driver {
        reset();
        var d = mock.init();
        d.api.cuCtxSetCurrent = current;
        d.api.cuStreamCreate = streamCreate;
        d.api.cuStreamDestroy_v2 = streamDestroy;
        d.api.cuEventCreate = eventCreate;
        d.api.cuEventRecord = eventRecord;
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
    try t.expectEqual(@as(usize, 2), AsyncTrace.pendingCount());
    try t.expect(AsyncTrace.h2d_srcs[0] != null and AsyncTrace.h2d_srcs[1] != null);
    try t.expect(AsyncTrace.h2d_srcs[0] != AsyncTrace.h2d_srcs[1]);
    try t.expectEqual(AsyncTrace.h2d_srcs[0], AsyncTrace.h2d_srcs[2]);
    try t.expect(AsyncTrace.event_syncs >= 1);

    try p.store().publish();
    try t.expectEqual(@as(usize, 1), AsyncTrace.stream_syncs[io_id]);
    try t.expectEqual(@as(usize, 0), AsyncTrace.pendingCount());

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

const EmptyBounded = struct {
    fn nbytes(_: *anyopaque) u64 {
        return 8;
    }
    fn blobs(_: *anyopaque, gpa: std.mem.Allocator) anyerror![]kv.sessions.disk.Blob {
        return gpa.alloc(kv.sessions.disk.Blob, 0);
    }
    fn release(_: *anyopaque) void {}
    fn bounded(b: *@This()) kv.sessions.store.Bounded {
        return .{ .ptr = b, .vtable = &.{ .nbytes = nbytes, .blobs = blobs, .release = release } };
    }
};

fn runDeferredRestoreFailure(mode: enum { checksum, h2d_enqueue, drain_fail }) !void {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(t.io, ".", t.allocator);
    defer t.allocator.free(root);

    var d = AsyncTrace.driver();
    const ctx: cuda.Context = .{ .d = &d, .device = 0, .handle = null };
    const fams = [_]kv.sessions.Family{.{ .name = "comp", .ratio = 1, .row_bytes = 2 }};
    var pool = try kv.sessions.Pool.init(t.allocator, .{ .families = &fams, .page = 4 }, 32, 1, 0);
    defer pool.deinit();
    const compute: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(7) };
    var dev = try kv.DevicePool.init(t.allocator, &d, &ctx, &pool, compute, 2, 8, null);
    defer {
        AsyncTrace.fail_stream_sync = null;
        AsyncTrace.fail_h2d_at = 0;
        AsyncTrace.watch_pool = null;
        dev.close() catch unreachable;
    }
    const disk = try kv.sessions.Disk.open(t.allocator, t.io, .{ .root = root, .compat = @splat(0x42), .min_tokens = 4, .direct = false, .staging = 2, .chunk = 8, .lanes = 1 });
    defer disk.close();
    var store = try kv.sessions.Store.init(t.allocator, t.io, &pool, dev.store(), disk, .{ .async_io = true });
    defer store.deinit();

    const s0 = try pool.newSlot(32);
    const s1 = try pool.newSlot(32);
    const ids = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    try s0.ensure(ids.len);
    const p0_bytes: [8]u8 = @splat(0x11);
    const p1_bytes: [8]u8 = @splat(0x22);
    try dev.store().write(0, &.{s0.mapped()[0]}, &p0_bytes);
    try dev.store().write(0, &.{s0.mapped()[1]}, &p1_bytes);
    try dev.store().publish();
    var bnd: EmptyBounded = .{};
    const entry_id = (try store.save(s0, bnd.bounded(), &ids, 1, 0)).?;
    _ = try s0.releaseAll();
    const park_job = (try store.beginPark(entry_id)).?;
    _ = try store.settle(park_job);

    if (mode == .checksum) {
        const key = store.entry(entry_id).key;
        var nb: [48]u8 = undefined;
        const name = std.fmt.bufPrint(&nb, "{x}.tfs", .{&key}) catch unreachable;
        const file = try disk.dir.openFile(t.io, name, .{ .mode = .read_write });
        defer file.close(t.io);
        var lay = try disk.readHead(file.handle);
        defer lay.deinit(t.allocator);
        const c1 = lay.segs[1].chunkAt(1);
        var byte: [1]u8 = undefined;
        _ = std.os.linux.pread(file.handle, &byte, 1, @intCast(c1.off));
        byte[0] ^= 0xff;
        _ = std.os.linux.pwrite(file.handle, &byte, 1, @intCast(c1.off));
    }

    const io_id = @intFromPtr(dev.io.handle.?);
    const tensor_idx = dev.tensors[0].ptr / 256;
    @memset(mock.memory[tensor_idx][0..72], 0);
    AsyncTrace.h2d_count = 0;
    AsyncTrace.pending_h2d_len = 0;
    AsyncTrace.stream_syncs = @splat(0);
    AsyncTrace.watch_pool = &pool;
    AsyncTrace.watch_page = 0;
    AsyncTrace.saw_sync_before_release = false;
    AsyncTrace.saw_pending_at_sync = 0;
    if (mode == .h2d_enqueue or mode == .drain_fail) AsyncTrace.fail_h2d_at = 2;
    if (mode == .drain_fail) AsyncTrace.fail_stream_sync = dev.io.handle;

    const job = try store.beginRestore(entry_id, s0);
    const dest0 = s0.mapped()[0];
    const dest1 = s0.mapped()[1];
    try t.expectEqual(@as(u32, 0), dest0);
    const err = store.settle(job);
    if (mode == .checksum) {
        try t.expectError(error.ChecksumMismatch, err);
    } else {
        try t.expectError(error.NotReady, err);
    }
    try t.expectEqual(@as(u32, 0), s0.len);
    try t.expect(AsyncTrace.stream_syncs[io_id] >= 1);

    if (mode == .drain_fail) {
        try t.expectEqual(@as(usize, 1), AsyncTrace.pendingCount());
        try t.expectEqual(@as(u32, 2), pool.quarantined);
        try t.expectEqual(@as(u32, 6), pool.freePages());
        try s1.ensure(ids.len);
        for (s1.mapped()) |pg| try t.expect(pg != dest0 and pg != dest1);
        const fresh: [8]u8 = @splat(0xbb);
        @memcpy(mock.memory[tensor_idx][s1.mapped()[0] * 8 ..][0..8], &fresh);
        AsyncTrace.fail_stream_sync = null;
        try dev.store().publish();
        try t.expectEqual(@as(usize, 0), AsyncTrace.pendingCount());
        try t.expectEqualSlices(u8, &fresh, mock.memory[tensor_idx][s1.mapped()[0] * 8 ..][0..8]);
        try t.expectEqualSlices(u8, &p0_bytes, mock.memory[tensor_idx][dest0 * 8 ..][0..8]);
    } else {
        try t.expectEqual(@as(usize, 0), AsyncTrace.pendingCount());
        try t.expectEqual(@as(usize, 1), AsyncTrace.saw_pending_at_sync);
        try t.expect(AsyncTrace.saw_sync_before_release);
        try t.expectEqual(@as(u32, 0), pool.quarantined);
        try t.expectEqual(@as(u32, 8), pool.freePages());
        try s1.ensure(ids.len);
        try t.expectEqual(dest0, s1.mapped()[0]);
        const fresh: [8]u8 = @splat(0xaa);
        @memcpy(mock.memory[tensor_idx][dest0 * 8 ..][0..8], &fresh);
        try dev.store().publish();
        try t.expectEqualSlices(u8, &fresh, mock.memory[tensor_idx][dest0 * 8 ..][0..8]);
    }
    _ = try s1.releaseAll();
}

test "Snapshot state: failed restore drains queued H2D writes before releasing destination pages on checksum mismatch" {
    try runDeferredRestoreFailure(.checksum);
}

test "Snapshot state: failed restore drains queued H2D writes before releasing destination pages on H2D enqueue failure" {
    try runDeferredRestoreFailure(.h2d_enqueue);
}

test "Snapshot state: failed restore quarantines destination pages when H2D drain cannot be established" {
    try runDeferredRestoreFailure(.drain_fail);
}
