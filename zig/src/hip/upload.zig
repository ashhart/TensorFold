//! The HIP backend's side of a format's `load`: host tensors onto the device, kept for the model to free.

const std = @import("std");
const quant = @import("core").quant;
const abi = @import("abi.zig");
const runtime = @import("runtime.zig");
const memory = @import("memory.zig");
const stream_mod = @import("stream.zig");

/// Device memory of one model: every buffer a format uploads is kept in `buffers`, which the model frees.
pub const Upload = struct {
    r: *const runtime.Runtime,
    buffers: *std.ArrayList(memory.DeviceBuffer),
    gpa: std.mem.Allocator,
    /// Reusable pinned staging buffer; when set, uploads copy through it instead of pinning pageable memory.
    stage: ?memory.HostBuffer = null,
    /// Optional async DMA stream and double-buffered half-stage events (enabled via `enableAsync`).
    stream: ?stream_mod.Stream = null,
    events: [2]?stream_mod.Event = .{ null, null },
    slot: u1 = 0,
    slots: [2]SlotState = .{ .idle, .idle },
    /// Active device slab for coalescing small tensor allocations (owned by `buffers`).
    slab: ?memory.DeviceBuffer = null,
    slab_used: usize = 0,

    pub const SlotState = enum { idle, fenced, unfenced };

    /// Default pinned staging window (64 MiB), matching DeviceBuffer.upload's blit window.
    pub const default_stage_bytes: usize = 64 << 20;
    /// Default device slab size (16 MiB) and upper size for slab-coalesced small tensors (2 MiB).
    pub const default_slab_bytes: usize = 16 << 20;
    pub const max_slab_item: usize = 2 << 20;
    pub const slab_align: usize = 256;

    /// Initializes an uploader with a 64 MiB pinned staging buffer, falling back to unbuffered if pinning fails.
    pub fn init(r: *const runtime.Runtime, buffers: *std.ArrayList(memory.DeviceBuffer), gpa: std.mem.Allocator) Upload {
        return initWithStage(r, buffers, gpa, default_stage_bytes);
    }

    /// Initializes an uploader with a `stage_bytes` pinned staging buffer (0 disables staging).
    pub fn initWithStage(r: *const runtime.Runtime, buffers: *std.ArrayList(memory.DeviceBuffer), gpa: std.mem.Allocator, stage_bytes: usize) Upload {
        const stage = if (stage_bytes == 0) null else memory.HostBuffer.alloc(r, stage_bytes) catch null;
        return .{ .r = r, .buffers = buffers, .gpa = gpa, .stage = stage };
    }

    /// Enables double-buffered async HtoD DMA over `stage`; falls back silently to sync when unavailable.
    pub fn enableAsync(u: *Upload) void {
        if (u.stream != null) return;
        const s = u.stage orelse return;
        if (s.bytes.len < 2) return;
        var st = stream_mod.Stream.init(u.r) catch return;
        var e0 = stream_mod.Event.init(u.r, false) catch {
            st.deinit();
            return;
        };
        const e1 = stream_mod.Event.init(u.r, false) catch {
            e0.deinit();
            st.deinit();
            return;
        };
        u.stream = st;
        u.events = .{ e0, e1 };
        u.slot = 0;
        u.slots = .{ .idle, .idle };
    }

    /// Waits for all queued async uploads to land in device memory before compute streams read them.
    pub fn finish(u: *Upload) runtime.Error!void {
        if (u.stream) |st| {
            try st.synchronize();
            u.slots = .{ .idle, .idle };
        }
    }

    /// Releases the pinned staging buffer and async stream; uploaded device buffers remain owned by `buffers`.
    pub fn deinit(u: *Upload) void {
        if (u.stream) |*st| {
            st.synchronize() catch {};
            for (&u.events) |*ev| {
                if (ev.*) |*e| {
                    e.deinit();
                    ev.* = null;
                }
            }
            st.deinit();
            u.stream = null;
            u.slots = .{ .idle, .idle };
        }
        u.slab = null;
        u.slab_used = 0;
        if (u.stage) |*s| {
            s.free();
            u.stage = null;
        }
    }

    /// Uploads raw bytes into a new device buffer tracked in `buffers` and returns its device address.
    pub fn bytes(u: *const Upload, raw: []const u8) anyerror!u64 {
        if (u.stream) |st| try st.synchronize();
        var b = if (u.stage) |s|
            try memory.DeviceBuffer.fromHostStaged(u.r, raw, s)
        else
            try memory.DeviceBuffer.fromHost(u.r, raw);
        errdefer b.free();
        try u.buffers.append(u.gpa, b);
        return b.base();
    }

    /// Uploads raw bytes, coalescing small tensors into a device slab and overlapping async DMA when enabled.
    pub fn putBytes(u: *Upload, raw: []const u8) anyerror!u64 {
        if (raw.len == 0) return u.bytes(raw);
        if (u.stream != null and raw.len <= max_slab_item) {
            const dst = try u.allocSlab(raw.len);
            try u.copyTo(dst.buf, dst.off, raw);
            return dst.buf.base() + dst.off;
        }
        var w = try u.begin(raw.len);
        try w.append(raw);
        return w.done();
    }

    /// Streaming writer into one contiguous device buffer, staging directly through `stage` without extra copies.
    pub const Writer = struct {
        u: *Upload,
        buf: memory.DeviceBuffer,
        total: usize,
        written: usize = 0,
        staged: usize = 0,
        cur: []u8 = &.{},

        /// Appends `chunk` into the device buffer, flushing full pinned stage halves as they fill.
        pub fn append(w: *Writer, chunk: []const u8) anyerror!void {
            if (chunk.len == 0) return;
            const end = std.math.add(usize, w.written + w.staged, chunk.len) catch return error.Invalid;
            if (end > w.total) return error.Invalid;
            if (w.u.stage == null) {
                const dst = try devSpan(w.buf, w.written, chunk.len);
                try runtime.check(w.u.r.api.hipMemcpyHtoD(dst, chunk.ptr, chunk.len));
                w.written += chunk.len;
                return;
            }
            var off: usize = 0;
            while (off < chunk.len) {
                if (w.staged == 0) w.cur = try w.u.acquireSlot();
                const take = @min(w.cur.len - w.staged, chunk.len - off);
                @memcpy(w.cur[w.staged..][0..take], chunk[off..][0..take]);
                w.staged += take;
                off += take;
                if (w.staged == w.cur.len) {
                    const dst = try devSpan(w.buf, w.written, w.staged);
                    try w.u.submitSlot(dst, w.cur.ptr, w.staged);
                    w.written += w.staged;
                    w.staged = 0;
                }
            }
        }

        /// Flushes any trailing staged bytes and returns the device buffer base address.
        pub fn done(w: *Writer) anyerror!u64 {
            if (w.written + w.staged != w.total) return error.Invalid;
            if (w.staged != 0) {
                const dst = try devSpan(w.buf, w.written, w.staged);
                try w.u.submitSlot(dst, w.cur.ptr, w.staged);
                w.written += w.staged;
                w.staged = 0;
            }
            return w.buf.base();
        }
    };

    /// Allocates one tracked device buffer of `total` bytes and returns a streaming writer for it.
    pub fn begin(u: *Upload, total: usize) anyerror!Writer {
        var b = try memory.DeviceBuffer.alloc(u.r, total);
        errdefer b.free();
        try u.buffers.append(u.gpa, b);
        return .{ .u = u, .buf = b, .total = total };
    }

    fn allocSlab(u: *Upload, len: usize) anyerror!struct { buf: memory.DeviceBuffer, off: usize } {
        const aligned = std.mem.alignForward(usize, u.slab_used, slab_align);
        if (u.slab) |sb| {
            if (aligned + len <= sb.len) {
                u.slab_used = aligned + len;
                return .{ .buf = sb, .off = aligned };
            }
        }
        const cap = @max(default_slab_bytes, len);
        var b = try memory.DeviceBuffer.alloc(u.r, cap);
        errdefer b.free();
        try u.buffers.append(u.gpa, b);
        u.slab = b;
        u.slab_used = len;
        return .{ .buf = b, .off = 0 };
    }

    fn copyTo(u: *Upload, buf: memory.DeviceBuffer, offset: usize, raw: []const u8) runtime.Error!void {
        if (raw.len == 0) return;
        if (u.stage == null) {
            const dst = try devSpan(buf, offset, raw.len);
            return runtime.check(u.r.api.hipMemcpyHtoD(dst, raw.ptr, raw.len));
        }
        var at: usize = 0;
        while (at < raw.len) {
            const slot_buf = try u.acquireSlot();
            const n = @min(slot_buf.len, raw.len - at);
            @memcpy(slot_buf[0..n], raw[at..][0..n]);
            const dst = try devSpan(buf, offset + at, n);
            try u.submitSlot(dst, slot_buf.ptr, n);
            at += n;
        }
    }

    fn devSpan(buf: memory.DeviceBuffer, offset: usize, len: usize) runtime.Error!abi.DevicePtr {
        if (offset > buf.len or len > buf.len - offset) return error.Invalid;
        return @ptrFromInt(buf.base() + offset);
    }

    fn acquireSlot(u: *Upload) runtime.Error![]u8 {
        const s = u.stage.?;
        if (u.stream == null) return s.bytes;
        const half = s.bytes.len / 2;
        switch (u.slots[u.slot]) {
            .idle => {},
            .fenced => {
                try u.events[u.slot].?.synchronize();
                u.slots[u.slot] = .idle;
            },
            .unfenced => {
                try u.stream.?.synchronize();
                u.slots = .{ .idle, .idle };
            },
        }
        const base = @as(usize, u.slot) * half;
        return s.bytes[base .. base + half];
    }

    fn submitSlot(u: *Upload, dst: abi.DevicePtr, src: [*]const u8, n: usize) runtime.Error!void {
        if (u.stream) |st| {
            try runtime.check(u.r.api.hipMemcpyHtoDAsync(dst, src, n, st.handle));
            u.events[u.slot].?.record(st) catch |err| {
                if (st.synchronize()) |_| u.slots = .{ .idle, .idle } else |_| u.slots[u.slot] = .unfenced;
                return err;
            };
            u.slots[u.slot] = .fenced;
            u.slot ^= 1;
        } else {
            try runtime.check(u.r.api.hipMemcpyHtoD(dst, src, n));
        }
    }

    /// What a format's `upload` takes.
    pub fn uploader(u: *const Upload) quant.Uploader {
        return .{ .ctx = @ptrCast(@constCast(u)), .put = put };
    }

    fn put(ctx: *anyopaque, t: quant.Tensor) anyerror!quant.Buf {
        const u: *const Upload = @ptrCast(@alignCast(ctx));
        const ptr = try u.bytes(t.bytes);
        return .{ .ptr = ptr, .len = t.bytes.len, .dtype = t.dtype, .rank = t.rank, .shape = t.shape };
    }
};

test "Upload.init stages uploads through its pinned buffer and deinit frees only the stage" {
    const Mock = struct {
        var stage_mem: [16]u8 = @splat(0);
        var host_alloc_len: usize = 0;
        var host_frees: u32 = 0;
        var dev_allocs: u32 = 0;
        var dev_frees: u32 = 0;
        var last_src: ?[*]const u8 = null;
        fn hostAlloc(out: *abi.DevicePtr, n: usize, _: c_uint) callconv(.c) abi.Result {
            host_alloc_len = n;
            out.* = stage_mem[0..].ptr;
            return 0;
        }
        fn hostFree(_: abi.DevicePtr) callconv(.c) abi.Result {
            host_frees += 1;
            return 0;
        }
        fn devAlloc(out: *abi.DevicePtr, _: usize) callconv(.c) abi.Result {
            dev_allocs += 1;
            out.* = @ptrFromInt(0x1000 * @as(usize, dev_allocs));
            return 0;
        }
        fn devFree(_: abi.DevicePtr) callconv(.c) abi.Result {
            dev_frees += 1;
            return 0;
        }
        fn copy(_: abi.DevicePtr, src: [*]const u8, _: usize) callconv(.c) abi.Result {
            last_src = src;
            return 0;
        }
    };
    var r: runtime.Runtime = undefined;
    r.api.hipHostMalloc = Mock.hostAlloc;
    r.api.hipHostFree = Mock.hostFree;
    r.api.hipMalloc = Mock.devAlloc;
    r.api.hipFree = Mock.devFree;
    r.api.hipMemcpyHtoD = Mock.copy;
    Mock.host_alloc_len = 0;
    Mock.host_frees = 0;
    Mock.dev_allocs = 0;
    Mock.dev_frees = 0;
    Mock.last_src = null;
    var bufs: std.ArrayList(memory.DeviceBuffer) = .empty;
    defer {
        for (bufs.items) |*b| b.free();
        bufs.deinit(std.testing.allocator);
    }
    const host_before = memory.usage(false).host;
    var up = Upload.initWithStage(&r, &bufs, std.testing.allocator, Mock.stage_mem.len);
    try std.testing.expectEqual(Mock.stage_mem.len, Mock.host_alloc_len);
    const data = [_]u8{ 1, 2, 3, 4, 5 };
    const t: quant.Tensor = .{ .dtype = .u8, .rank = 1, .shape = .{ data.len, 1, 1, 1, 1 }, .bytes = &data };
    const uploaded = try up.uploader().tensor(t);
    try std.testing.expectEqual(@as(u64, 0x1000), uploaded.ptr);
    try std.testing.expectEqual(@as(?[*]const u8, Mock.stage_mem[0..].ptr), Mock.last_src);
    try std.testing.expectEqualSlices(u8, &data, Mock.stage_mem[0..data.len]);
    up.deinit();
    up.deinit();
    try std.testing.expectEqual(@as(u32, 1), Mock.host_frees);
    try std.testing.expectEqual(@as(u32, 0), Mock.dev_frees);
    try std.testing.expectEqual(@as(usize, 1), bufs.items.len);
    try std.testing.expectEqual(host_before, memory.usage(false).host);
    var def_up = Upload.init(&r, &bufs, std.testing.allocator);
    try std.testing.expectEqual(Upload.default_stage_bytes, Mock.host_alloc_len);
    def_up.deinit();
    try std.testing.expectEqual(host_before, memory.usage(false).host);
}

test "Upload.init falls back to unbuffered uploads when host pinning fails" {
    const Mock = struct {
        var last_src: ?[*]const u8 = null;
        fn hostAlloc(_: *abi.DevicePtr, _: usize, _: c_uint) callconv(.c) abi.Result {
            return 1;
        }
        fn devAlloc(out: *abi.DevicePtr, _: usize) callconv(.c) abi.Result {
            out.* = @ptrFromInt(0x2000);
            return 0;
        }
        fn devFree(_: abi.DevicePtr) callconv(.c) abi.Result {
            return 0;
        }
        fn copy(_: abi.DevicePtr, src: [*]const u8, _: usize) callconv(.c) abi.Result {
            last_src = src;
            return 0;
        }
    };
    var r: runtime.Runtime = undefined;
    r.api.hipHostMalloc = Mock.hostAlloc;
    r.api.hipMalloc = Mock.devAlloc;
    r.api.hipFree = Mock.devFree;
    r.api.hipMemcpyHtoD = Mock.copy;
    Mock.last_src = null;
    var bufs: std.ArrayList(memory.DeviceBuffer) = .empty;
    defer {
        for (bufs.items) |*b| b.free();
        bufs.deinit(std.testing.allocator);
    }
    var up = Upload.init(&r, &bufs, std.testing.allocator);
    defer up.deinit();
    try std.testing.expect(up.stage == null);
    const data = [_]u8{ 9, 8, 7 };
    const ptr = try up.bytes(&data);
    try std.testing.expectEqual(@as(u64, 0x2000), ptr);
    try std.testing.expectEqual(@as(?[*]const u8, data[0..].ptr), Mock.last_src);
}

test "Upload.bytes frees the device buffer when tracking append fails" {
    const Mock = struct {
        var dev_frees: u32 = 0;
        fn devAlloc(out: *abi.DevicePtr, _: usize) callconv(.c) abi.Result {
            out.* = @ptrFromInt(0x3000);
            return 0;
        }
        fn devFree(_: abi.DevicePtr) callconv(.c) abi.Result {
            dev_frees += 1;
            return 0;
        }
        fn copy(_: abi.DevicePtr, _: [*]const u8, _: usize) callconv(.c) abi.Result {
            return 0;
        }
    };
    var r: runtime.Runtime = undefined;
    r.api.hipMalloc = Mock.devAlloc;
    r.api.hipFree = Mock.devFree;
    r.api.hipMemcpyHtoD = Mock.copy;
    Mock.dev_frees = 0;
    var empty_mem: [0]u8 = .{};
    var fba = std.heap.FixedBufferAllocator.init(&empty_mem);
    var bufs: std.ArrayList(memory.DeviceBuffer) = .empty;
    const up: Upload = .{ .r = &r, .buffers = &bufs, .gpa = fba.allocator() };
    try std.testing.expectError(error.OutOfMemory, up.bytes(&.{ 1, 2 }));
    try std.testing.expectEqual(@as(u32, 1), Mock.dev_frees);
}
