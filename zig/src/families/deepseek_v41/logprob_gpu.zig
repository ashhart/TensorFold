//! Opt-in raw-logit snapshots on the forward's stream; no additional kernels or work on unscored requests.
const std = @import("std");
const cuda = @import("cuda");
const pipe = @import("logprob_pipe.zig");
const Forward = @import("forward.zig").Forward;
const Row = @import("lanes").logprob.Row;

pub const op: i64 = 68;

pub const State = struct {
    captured: pipe.Capture = .{},
    buffers: [2]?cuda.DeviceBuffer = @splat(null),
    d: ?*const cuda.Driver = null,
    stream: ?cuda.Stream = null,
    /// Reusable pinned host stage; only holds a proven-idle buffer (unconfirmed copies go to copy_source.retainPinned).
    download_stage: ?cuda.HostBuffer = null,

    const download_stage_min: usize = 4096;
    const download_stage_cap: usize = 16 << 20;

    pub fn deinit(s: *State, a: std.mem.Allocator) void {
        if (s.download_stage) |*b| {
            b.free();
            s.download_stage = null;
        }
        s.captured.deinit(a);
        for (&s.buffers) |*b| if (b.*) |*v| v.free();
    }

    fn scratch(p: *anyopaque, slot: u32, bytes: usize) anyerror!u64 {
        const s: *State = @ptrCast(@alignCast(p));
        const b = &s.buffers[slot];
        if (b.* == null or b.*.?.len < bytes) {
            if (b.*) |*v| v.free();
            b.* = null;
            b.* = try cuda.DeviceBuffer.alloc(s.d.?, bytes);
        }
        return b.*.?.ptr;
    }

    fn pad(p: *anyopaque, src: u64, cols: usize, stride: usize, dst: u64) anyerror!void {
        const s: *State = @ptrCast(@alignCast(p));
        try s.d.?.check(s.d.?.api.cuMemsetD32Async(dst, @bitCast(-std.math.inf(f32)), stride, s.stream.?.handle), "cuMemsetD32Async");
        try s.d.?.check(s.d.?.api.cuMemcpyDtoDAsync_v2(dst, src, 4 * cols, s.stream.?.handle), "cuMemcpyDtoDAsync");
    }

    fn ensureDownloadStage(s: *State, bytes: usize) ?*cuda.HostBuffer {
        if (bytes > download_stage_cap) return null;
        if (s.download_stage == null or s.download_stage.?.bytes.len < bytes) {
            if (s.download_stage) |*b| {
                b.free();
                s.download_stage = null;
            }
            const cap = @min(download_stage_cap, @max(bytes, download_stage_min));
            s.download_stage = cuda.HostBuffer.alloc(s.d.?, cap) catch return null;
        }
        return &s.download_stage.?;
    }

    pub fn download(p: *anyopaque, src: u64, dst: []u8) anyerror!void {
        const s: *State = @ptrCast(@alignCast(p));
        const stream = s.stream.?;
        const d = s.d.?;
        if (dst.len == 0) {
            try stream.synchronize();
            return;
        }
        if (s.ensureDownloadStage(dst.len)) |stage| {
            try d.check(d.api.cuMemcpyDtoHAsync_v2(stage.bytes.ptr, src, dst.len, stream.handle), "cuMemcpyDtoHAsync");
            stream.synchronize() catch |e| {
                const pinned = s.download_stage.?;
                s.download_stage = null;
                cuda.copy_source.retainPinned(d, pinned, stream);
                return e;
            };
            @memcpy(dst, stage.bytes[0..dst.len]);
            return;
        }
        try stream.synchronize();
        try cuda.DeviceBuffer.download(.{ .d = d, .ptr = src, .len = dst.len }, 0, dst);
    }

    fn streamOf(p: *anyopaque) cuda.abi.Stream {
        const s: *State = @ptrCast(@alignCast(p));
        return s.stream.?.handle;
    }
};

pub fn capture(f: *Forward, row0: u32, n: usize) !void {
    const bound = @max(f.last_rows, f.runner.rows);
    if (n == 0 or row0 > bound or n > bound - row0) return error.LogprobRow;
    if (f.leads()) try f.link.?.send(&.{ op, row0, @intCast(n) });
    const s = &f.logprobs;
    s.d = f.runner.d;
    s.stream = f.runner.stream;
    const own = try @import("partition.zig").share(f.cfg.vocab, f.comm.rank(), f.comm.world());
    const ptr = (f.runner.addressOf("w.logits") orelse return error.Unbound) + 4 * @as(u64, own.len) * row0;
    try s.captured.gather(f.gpa, f.comm, .{ .ptr = s, .vtable = &.{ .scratch = State.scratch, .pad = State.pad, .download = State.download, .stream = State.streamOf } }, ptr, n, f.cfg.vocab);
}

pub fn rows(f: *const Forward, start: usize, picks: []const u32, k: u8, out: []Row) !void {
    if (out.len != picks.len) return error.LogprobRow;
    for (picks, out, start..) |pick, *row, r| row.* = try f.logprobs.captured.row(r, pick, k);
}

test "logprob download: stages async D2H into reusable pinned buffer before sync and falls back cleanly" {
    const t = std.testing;
    const abi = cuda.abi;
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

        fn reset() void {
            stage_buf = null;
            alloc_calls = 0;
            free_calls = 0;
            fail_alloc = false;
            async_calls = 0;
            sync_copy_calls = 0;
            stream_syncs = 0;
            synced_after_async = 0;
            pending_async = false;
        }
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
            out.* = 0;
            return abi.success;
        }
    };

    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    defer cuda.download_stage.forget();
    d.api.cuMemHostAlloc = Dl.hostAlloc;
    d.api.cuMemFreeHost = Dl.hostFree;
    d.api.cuMemcpyDtoHAsync_v2 = Dl.copyAsync;
    d.api.cuMemcpyDtoH_v2 = Dl.copySync;
    d.api.cuStreamSynchronize = Dl.streamSync;
    d.api.cuCtxGetDevice = Dl.ctxGetDevice;
    d.api.cuDeviceGetAttribute = Dl.deviceGetAttr;

    Dl.reset();
    const host_before = cuda.memory.usage(false).host;
    var st: State = .{ .d = &d, .stream = .{ .d = &d, .handle = @ptrFromInt(13) } };
    defer st.deinit(t.allocator);

    var empty: [0]u8 = .{};
    try State.download(&st, 0x10, &empty);
    try t.expectEqual(@as(usize, 0), Dl.alloc_calls);
    try t.expectEqual(@as(usize, 0), Dl.async_calls);
    try t.expectEqual(@as(usize, 1), Dl.stream_syncs);

    var buf1: [32]u8 = undefined;
    try State.download(&st, 0x20, &buf1);
    for (buf1, 0..) |b, i| try t.expectEqual(@as(u8, @truncate(0x20 + i)), b);
    var buf2: [64]u8 = undefined;
    try State.download(&st, 0x40, &buf2);
    for (buf2, 0..) |b, i| try t.expectEqual(@as(u8, @truncate(0x40 + i)), b);
    try t.expectEqual(@as(usize, 1), Dl.alloc_calls);
    try t.expectEqual(@as(usize, 2), Dl.async_calls);
    try t.expectEqual(@as(usize, 2), Dl.synced_after_async);
    try t.expectEqual(@as(usize, 0), Dl.sync_copy_calls);

    const big = try t.allocator.alloc(u8, 6000);
    defer t.allocator.free(big);
    try State.download(&st, 0x80, big);
    try t.expectEqual(@as(u8, @truncate(0x80 + 5999)), big[5999]);
    try t.expectEqual(@as(usize, 2), Dl.alloc_calls);
    try t.expectEqual(@as(usize, 1), Dl.free_calls);
    try t.expectEqual(@as(usize, 3), Dl.synced_after_async);

    Dl.fail_alloc = true;
    const huge = try t.allocator.alloc(u8, 8192);
    defer t.allocator.free(huge);
    try State.download(&st, 0xa0, huge);
    try t.expectEqual(@as(u8, @truncate((0xa0 + 17) ^ 0x5a)), huge[17]);
    try t.expectEqual(@as(usize, 2), Dl.free_calls);
    try t.expectEqual(@as(usize, 1), Dl.sync_copy_calls);
    try t.expect(st.download_stage == null);
    try t.expectEqual(host_before, cuda.memory.usage(false).host);
}

test "logprob download: failed wait quarantines in-flight pinned stage through larger retry and deinit until completion" {
    const t = std.testing;
    const abi = cuda.abi;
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
    const ctx: abi.Context = @ptrFromInt(0x5145);
    source.setCurrent(ctx);
    defer source.setCurrent(prev_ctx);

    Q.reset();
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    defer cuda.download_stage.forget();
    d.api.cuMemHostAlloc = Q.hostAlloc;
    d.api.cuMemFreeHost = Q.hostFree;
    d.api.cuMemcpyDtoHAsync_v2 = Q.copyAsync;
    d.api.cuStreamSynchronize = Q.streamSync;
    d.api.cuCtxSynchronize = Q.ctxSync;
    d.api.cuCtxGetDevice = Q.ctxGetDevice;
    d.api.cuDeviceGetAttribute = Q.deviceGetAttr;

    const stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(14) };
    const host_before = cuda.memory.usage(false).host;
    const retained_before = source.retained();
    defer {
        Q.sync_fail = false;
        source.synchronizeContext(&d) catch {};
        source.dropSpares(&d, ctx);
    }

    var st: State = .{ .d = &d, .stream = stream };
    var st_open = true;
    defer if (st_open) st.deinit(t.allocator);

    var small: [32]u8 = undefined;
    const big = try t.allocator.alloc(u8, 6000);
    defer t.allocator.free(big);

    try t.expectError(error.NotReady, State.download(&st, 0x20, &small));
    try t.expectEqual(@as(usize, 1), Q.alloc_calls);
    try t.expectEqual(@as(usize, 0), Q.free_calls);
    try t.expectEqual(@as(usize, 0), Q.early_frees);
    try t.expect(st.download_stage == null);
    try t.expectEqual(retained_before + 1, source.retained());

    try t.expectError(error.NotReady, State.download(&st, 0x80, big));
    try t.expectEqual(@as(usize, 2), Q.alloc_calls);
    try t.expectEqual(@as(usize, 0), Q.free_calls);
    try t.expectEqual(@as(usize, 0), Q.early_frees);
    try t.expect(st.download_stage == null);
    try t.expectEqual(retained_before + 2, source.retained());

    st.deinit(t.allocator);
    st_open = false;
    try t.expectEqual(@as(usize, 0), Q.free_calls);
    try t.expectEqual(@as(usize, 0), Q.early_frees);
    try t.expectEqual(retained_before + 2, source.retained());

    Q.sync_fail = false;
    try stream.synchronize();
    try t.expectEqual(@as(usize, 2), Q.free_calls);
    try t.expectEqual(@as(usize, 0), Q.early_frees);
    try t.expectEqual(retained_before, source.retained());
    try t.expectEqual(host_before, cuda.memory.usage(false).host);

    var st2: State = .{ .d = &d, .stream = stream };
    var st2_open = true;
    defer if (st2_open) st2.deinit(t.allocator);
    Q.sync_fail = true;
    try t.expectError(error.NotReady, State.download(&st2, 0x30, &small));
    try t.expectEqual(@as(usize, 3), Q.alloc_calls);
    try t.expectEqual(@as(usize, 2), Q.free_calls);
    try t.expectEqual(@as(usize, 0), Q.early_frees);
    try t.expectEqual(retained_before + 1, source.retained());

    Q.sync_fail = false;
    try State.download(&st2, 0x90, big);
    try t.expectEqual(@as(u8, @truncate(0x90 + 5999)), big[5999]);
    try t.expectEqual(@as(usize, 4), Q.alloc_calls);
    try t.expectEqual(@as(usize, 3), Q.free_calls);
    try t.expectEqual(@as(usize, 0), Q.early_frees);
    try t.expectEqual(retained_before, source.retained());
    try t.expect(st2.download_stage != null);

    st2.deinit(t.allocator);
    st2_open = false;
    try t.expectEqual(@as(usize, 4), Q.free_calls);
    try t.expectEqual(@as(usize, 0), Q.early_frees);
    try t.expectEqual(host_before, cuda.memory.usage(false).host);
}
