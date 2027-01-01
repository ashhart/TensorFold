//! CUDA upload and application of core's shared per-row presence and frequency entries.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const most_path = @import("cuda_round.zig").most_verify;

pub const Rows = struct {
    entries: lanes.penalty_rows.Entries = .{},
    host: ?cuda.copy_source.Buffer = null,
    dev: ?cuda.DeviceBuffer = null,
    waiter: cuda.host_wait.Waiter = .{},

    pub fn deinit(self: *Rows, gpa: std.mem.Allocator) void {
        self.waiter.deinit();
        self.entries.deinit(gpa);
        if (self.host) |*h| h.free();
        if (self.dev) |*d| d.free();
        self.host = null;
        self.dev = null;
    }

    pub fn len(self: *const Rows) usize {
        return self.entries.len();
    }

    pub fn window(self: *Rows, gpa: std.mem.Allocator, stream: *const lanes.Stream, cache_len: usize, next: u32) !void {
        self.entries.window(gpa, stream, cache_len, next) catch |err| return switch (err) {
            error.PenaltyPositionOutOfStep => error.InvalidQwenPosition,
            else => err,
        };
    }

    pub fn row(self: *Rows, gpa: std.mem.Allocator, at: u32, p: lanes.Penalties, path: []const u32) !void {
        return self.entries.row(gpa, at, p, path);
    }

    /// The staged entries taken from `logits` (rows of `vocab` bf16 words) on `stream`; none staged: nothing runs.
    pub fn apply(self: *Rows, d: *const cuda.Driver, draws: *const cuda.sample.Draws, stream: cuda.Stream, logits: u64, vocab: usize) !void {
        const n = self.len();
        if (n == 0) return;
        defer self.clear();
        const bytes = n * 12;
        if (self.host == null or self.host.?.bytes.len < bytes) {
            var next_host = try cuda.copy_source.Buffer.alloc(d, 2 * bytes);
            errdefer next_host.free();
            if (self.host) |*old| old.free();
            self.host = next_host;
        }
        if (self.dev == null or self.dev.?.len < bytes) {
            var next_dev = try cuda.DeviceBuffer.alloc(d, 2 * bytes);
            errdefer next_dev.free();
            if (self.dev) |*old| {
                // Drain in-flight penalty reads before replacing the device staging buffer.
                try self.waiter.synchronize(stream);
                old.free();
            }
            self.dev = next_dev;
        }
        const host = &self.host.?;
        try host.wait();
        const h = host.bytes;
        @memcpy(h[0 .. n * 4], std.mem.sliceAsBytes(self.entries.rows.items));
        @memcpy(h[n * 4 .. n * 8], std.mem.sliceAsBytes(self.entries.toks.items));
        @memcpy(h[n * 8 .. n * 12], std.mem.sliceAsBytes(self.entries.subs.items));
        // Copy straight from the persistent pinned buffer instead of re-staging through copy_source.enqueue.
        try host.copyTo(self.dev.?, 0, h[0..bytes], stream);
        try draws.penalize(stream, logits, vocab, self.dev.?.ptr, n);
    }

    pub fn stageWindow(self: *Rows, gpa: std.mem.Allocator, w: anytype, cache_len: usize, first: usize) !void {
        try self.window(gpa, w.stream, cache_len, w.pending);
        var buf: [most_path]u32 = undefined;
        if (w.rows() > most_path + 1) return error.UnsupportedQwenWindow;
        for (0..w.rows()) |r| try self.row(gpa, @intCast(first + r), w.stream.penalties, lanes.penalty_rows.pathOf(&buf, w.tokens, w.parents, r));
    }

    pub fn clear(self: *Rows) void {
        self.entries.clear();
    }
};

test "Qwen penalties: single pinned upload, synced growth, OOM retention, and pre-stream waiter teardown" {
    const t = std.testing;
    const gpa = t.allocator;
    const Fake = struct {
        var dev_allocs: [8]?[]align(16) u8 = @splat(null);
        var host_allocs: [8]?[]align(16) u8 = @splat(null);
        var dev_live: usize = 0;
        var host_live: usize = 0;
        var h2d_calls: usize = 0;
        var launches: usize = 0;
        var sync_calls: usize = 0;
        var synced_before_free: bool = false;
        var dev_frees_before_sync: usize = 0;
        var fail_dev_alloc: bool = false;
        var stream_destroyed: bool = false;
        var sync_after_destroy: usize = 0;

        fn reset() void {
            dev_allocs = @splat(null);
            host_allocs = @splat(null);
            dev_live = 0;
            host_live = 0;
            h2d_calls = 0;
            launches = 0;
            sync_calls = 0;
            synced_before_free = false;
            dev_frees_before_sync = 0;
            fail_dev_alloc = false;
            stream_destroyed = false;
            sync_after_destroy = 0;
        }
        fn memAlloc(out: *u64, len: usize) callconv(.c) cuda.abi.Result {
            if (fail_dev_alloc) return cuda.abi.error_not_ready;
            const b = gpa.alignedAlloc(u8, .@"16", @max(len, 16)) catch return cuda.abi.error_not_ready;
            for (&dev_allocs) |*slot| if (slot.* == null) {
                slot.* = b;
                dev_live += 1;
                out.* = @intFromPtr(b.ptr);
                return 0;
            };
            gpa.free(b);
            return cuda.abi.error_not_ready;
        }
        fn memFree(ptr: u64) callconv(.c) cuda.abi.Result {
            if (!synced_before_free) dev_frees_before_sync += 1;
            for (&dev_allocs) |*slot| if (slot.*) |b| if (@intFromPtr(b.ptr) == ptr) {
                gpa.free(b);
                slot.* = null;
                dev_live -= 1;
                return 0;
            };
            return 1;
        }
        fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) cuda.abi.Result {
            const b = gpa.alignedAlloc(u8, .@"16", @max(len, 16)) catch return cuda.abi.error_not_ready;
            for (&host_allocs) |*slot| if (slot.* == null) {
                slot.* = b;
                host_live += 1;
                out.* = b.ptr;
                return 0;
            };
            gpa.free(b);
            return cuda.abi.error_not_ready;
        }
        fn hostFree(ptr: ?*anyopaque) callconv(.c) cuda.abi.Result {
            const addr = @intFromPtr(ptr);
            for (&host_allocs) |*slot| if (slot.*) |b| if (@intFromPtr(b.ptr) == addr) {
                gpa.free(b);
                slot.* = null;
                host_live -= 1;
                return 0;
            };
            return 1;
        }
        fn h2d(dst: u64, src: ?*const anyopaque, len: usize, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            h2d_calls += 1;
            synced_before_free = false;
            @memcpy(@as([*]u8, @ptrFromInt(dst))[0..len], @as([*]const u8, @ptrCast(src.?))[0..len]);
            return 0;
        }
        fn launch(_: cuda.abi.Function, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: c_uint, _: cuda.abi.Stream, _: ?[*]?*anyopaque, _: ?[*]?*anyopaque) callconv(.c) cuda.abi.Result {
            launches += 1;
            return 0;
        }
        fn sync(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            if (stream_destroyed) sync_after_destroy += 1;
            sync_calls += 1;
            synced_before_free = true;
            return 0;
        }
        fn evCreate(out: *cuda.abi.Event, _: c_uint) callconv(.c) cuda.abi.Result {
            out.* = @ptrFromInt(0x400);
            return 0;
        }
        fn evRecord(_: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn evSync(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
            return 0;
        }
        fn evDestroy(_: cuda.abi.Event) callconv(.c) cuda.abi.Result {
            if (stream_destroyed) sync_after_destroy += 1;
            return 0;
        }
        fn streamDestroy(_: cuda.abi.Stream) callconv(.c) cuda.abi.Result {
            stream_destroyed = true;
            return 0;
        }
    };
    Fake.reset();
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuMemAlloc_v2 = Fake.memAlloc;
    d.api.cuMemFree_v2 = Fake.memFree;
    d.api.cuMemHostAlloc = Fake.hostAlloc;
    d.api.cuMemFreeHost = Fake.hostFree;
    d.api.cuMemcpyHtoDAsync_v2 = Fake.h2d;
    d.api.cuLaunchKernel = Fake.launch;
    d.api.cuStreamSynchronize = Fake.sync;
    d.api.cuEventCreate = Fake.evCreate;
    d.api.cuEventRecord = Fake.evRecord;
    d.api.cuEventSynchronize = Fake.evSync;
    d.api.cuEventDestroy_v2 = Fake.evDestroy;
    d.api.cuStreamDestroy_v2 = Fake.streamDestroy;

    const prev_ctx = cuda.copy_source.current();
    cuda.copy_source.setCurrent(@ptrFromInt(0x55));
    defer cuda.copy_source.setCurrent(prev_ctx);

    var stream: cuda.Stream = .{ .d = &d, .handle = @ptrFromInt(0x10) };
    var draws: cuda.sample.Draws = undefined;
    draws.penalize_fn = .{ .d = &d, .handle = @ptrFromInt(0x20) };

    var rows: Rows = .{};
    const pen: lanes.Penalties = .{ .presence = 0.5, .frequency = 0.25 };
    try rows.row(gpa, 0, pen, &.{ 1, 2 });
    try rows.apply(&d, &draws, stream, 0x9000, 16);
    try t.expectEqual(@as(usize, 1), Fake.h2d_calls);
    try t.expectEqual(@as(usize, 1), Fake.launches);
    try t.expectEqual(@as(usize, 1), Fake.host_live);
    try t.expectEqual(@as(usize, 1), Fake.dev_live);

    // Second apply within capacity reuses the single persistent pinned buffer (no extra host alloc).
    try rows.row(gpa, 0, pen, &.{ 3, 4 });
    try rows.apply(&d, &draws, stream, 0x9000, 16);
    try t.expectEqual(@as(usize, 2), Fake.h2d_calls);
    try t.expectEqual(@as(usize, 1), Fake.host_live);

    // OOM on device buffer growth leaves the previous device buffer live and intact.
    const prev_dev_ptr = rows.dev.?.ptr;
    Fake.fail_dev_alloc = true;
    try rows.row(gpa, 0, pen, &.{ 1, 2, 3, 4, 5, 6 });
    try t.expectError(error.NotReady, rows.apply(&d, &draws, stream, 0x9000, 16));
    try t.expectEqual(prev_dev_ptr, rows.dev.?.ptr);
    try t.expectEqual(@as(usize, 1), Fake.dev_live);

    // Successful growth drains the stream before freeing the old device buffer.
    Fake.fail_dev_alloc = false;
    Fake.dev_frees_before_sync = 0;
    try rows.row(gpa, 0, pen, &.{ 1, 2, 3, 4, 5, 6 });
    try rows.apply(&d, &draws, stream, 0x9000, 16);
    try t.expectEqual(@as(usize, 0), Fake.dev_frees_before_sync);
    try t.expectEqual(@as(usize, 1), Fake.sync_calls);
    try t.expect(rows.dev.?.ptr != prev_dev_ptr);

    rows.waiter.buf = try cuda.HostBuffer.alloc(&d, 64);
    rows.waiter.pending = stream;
    Fake.synced_before_free = true;
    rows.deinit(gpa);
    try t.expectEqual(@as(usize, 2), Fake.sync_calls);
    stream.deinit();
    try t.expectEqual(@as(usize, 0), Fake.sync_after_destroy);
    try t.expectEqual(@as(usize, 0), Fake.dev_live);
    try t.expectEqual(@as(usize, 0), Fake.host_live);
}
