//! Owned HIP device bytes; sync copies/fills check ranges and use the null stream: sync before mixing streams.
const abi = @import("abi.zig");
const runtime = @import("runtime.zig");
const std = @import("std");

/// Bytes this process holds in DeviceBuffers and HostBuffers, and the device peak since the last reset.
pub const Usage = struct { device: u64, host: u64, peak: u64 };

var counts_lock: std.atomic.Mutex = .unlocked;
var device_bytes: u64 = 0;
var host_bytes: u64 = 0;
var peak_bytes: u64 = 0;

/// The counts now; `reset_peak` starts a new peak at the current device bytes. Safe from any thread.
pub fn usage(reset_peak: bool) Usage {
    lock();
    defer counts_lock.unlock();
    if (reset_peak) peak_bytes = device_bytes;
    return .{ .device = device_bytes, .host = host_bytes, .peak = peak_bytes };
}

/// Device bytes held or freed outside DeviceBuffer (virtual memory's physical pages), in the same counts.
pub fn account(held: usize, freed: usize) void {
    count(true, held, freed);
}

/// Host bytes held or freed outside HostBuffer (registered host mappings), in the same counts.
pub fn accountHost(held: usize, freed: usize) void {
    count(false, held, freed);
}

fn count(device: bool, held: usize, freed: usize) void {
    lock();
    defer counts_lock.unlock();
    if (device) {
        device_bytes = device_bytes + held - freed;
        peak_bytes = @max(peak_bytes, device_bytes);
    } else host_bytes = host_bytes + held - freed;
}

fn lock() void {
    while (!counts_lock.tryLock()) std.Thread.yield() catch {};
}

pub const DeviceBuffer = struct {
    r: *const runtime.Runtime,
    ptr: abi.DevicePtr,
    len: usize,

    pub fn alloc(r: *const runtime.Runtime, len: usize) runtime.Error!DeviceBuffer {
        var ptr: abi.DevicePtr = null;
        if (len != 0) {
            try runtime.check(r.api.hipMalloc(&ptr, len));
            if (ptr == null) return error.Invalid;
        }
        count(true, len, 0);
        return .{ .r = r, .ptr = ptr, .len = len };
    }

    /// Allocates and fills from host bytes in one call.
    pub fn fromHost(r: *const runtime.Runtime, bytes: []const u8) runtime.Error!DeviceBuffer {
        var b = try alloc(r, bytes.len);
        errdefer b.free();
        try b.upload(0, bytes);
        return b;
    }

    /// Allocates and fills from host bytes through a reusable pinned staging buffer.
    pub fn fromHostStaged(r: *const runtime.Runtime, bytes: []const u8, stage: HostBuffer) runtime.Error!DeviceBuffer {
        var b = try alloc(r, bytes.len);
        errdefer b.free();
        try b.uploadStaged(0, bytes, stage);
        return b;
    }

    pub fn free(self: *DeviceBuffer) void {
        if (self.ptr != null) _ = self.r.api.hipFree(self.ptr);
        count(true, 0, self.len);
        self.* = undefined;
    }

    /// Keep the buffer and accounting intact when the driver cannot confirm its release.
    pub fn freeChecked(self: *DeviceBuffer) runtime.Error!void {
        if (self.ptr != null) try runtime.check(self.r.api.hipFree(self.ptr));
        count(true, 0, self.len);
        self.ptr = null;
        self.len = 0;
    }

    /// The device address of the first byte, as kernel arguments take it.
    pub fn base(self: DeviceBuffer) u64 {
        return @intFromPtr(self.ptr);
    }

    /// The device address `offset` bytes in, as kernel arguments and device copies take it; past the end is refused.
    pub fn address(self: DeviceBuffer, offset: usize) runtime.Error!u64 {
        if (offset > self.len) return error.Invalid;
        return @intFromPtr(self.ptr) + offset;
    }

    fn span(self: DeviceBuffer, offset: usize, len: usize) runtime.Error!abi.DevicePtr {
        if (offset > self.len or len > self.len - offset) return error.Invalid;
        if (self.ptr) |p| return @ptrFromInt(@intFromPtr(p) + offset);
        return null;
    }

    pub fn upload(self: DeviceBuffer, offset: usize, bytes: []const u8) runtime.Error!void {
        const dst = try self.span(offset, bytes.len);
        // A synchronous copy pins its source until the blit completes: bound the pin by copying in windows.
        const window: usize = 64 << 20;
        var at: usize = 0;
        while (at < bytes.len) {
            const n = @min(window, bytes.len - at);
            try runtime.check(self.r.api.hipMemcpyHtoD(@ptrFromInt(@intFromPtr(dst) + at), bytes.ptr + at, n));
            at += n;
        }
    }

    /// Uploads `bytes` at `offset` through a reusable pinned `stage` buffer, avoiding per-call host pinning.
    pub fn uploadStaged(self: DeviceBuffer, offset: usize, bytes: []const u8, stage: HostBuffer) runtime.Error!void {
        if (self.r != stage.r or stage.bytes.len == 0) return error.Invalid;
        const dst = try self.span(offset, bytes.len);
        var at: usize = 0;
        while (at < bytes.len) {
            const n = @min(stage.bytes.len, bytes.len - at);
            @memcpy(stage.bytes[0..n], bytes[at..][0..n]);
            try runtime.check(self.r.api.hipMemcpyHtoD(@ptrFromInt(@intFromPtr(dst) + at), stage.bytes.ptr, n));
            at += n;
        }
    }

    pub fn download(self: DeviceBuffer, offset: usize, bytes: []u8) runtime.Error!void {
        const src = try self.span(offset, bytes.len);
        if (bytes.len != 0) try runtime.check(self.r.api.hipMemcpyDtoH(bytes.ptr, src, bytes.len));
    }

    /// Blocks until the null-stream fill completes; later streams can read it.
    pub fn fill8(self: DeviceBuffer, value: u8) runtime.Error!void {
        if (self.len != 0) {
            try runtime.check(self.r.api.hipMemset(self.ptr, value, self.len));
            try runtime.check(self.r.api.hipStreamSynchronize(null));
        }
    }

    /// The buffer must remain alive until the supplied stream completes.
    pub fn fill8Async(self: DeviceBuffer, value: u8, stream: @import("stream.zig").Stream) runtime.Error!void {
        if (self.r != stream.r) return error.Invalid;
        if (self.len != 0) try runtime.check(self.r.api.hipMemsetAsync(self.ptr, value, self.len, stream.handle));
    }

    /// Host storage must stay alive and unmodified until the stream completes.
    pub fn uploadAsync(self: DeviceBuffer, offset: usize, host: HostBuffer, stream: @import("stream.zig").Stream) runtime.Error!void {
        if (self.r != host.r or self.r != stream.r) return error.Invalid;
        const dst = try self.span(offset, host.bytes.len);
        if (host.bytes.len != 0) try runtime.check(self.r.api.hipMemcpyHtoDAsync(dst, host.bytes.ptr, host.bytes.len, stream.handle));
    }

    pub fn downloadAsync(self: DeviceBuffer, offset: usize, host: HostBuffer, stream: @import("stream.zig").Stream) runtime.Error!void {
        if (self.r != host.r or self.r != stream.r) return error.Invalid;
        const src = try self.span(offset, host.bytes.len);
        if (host.bytes.len != 0) try runtime.check(self.r.api.hipMemcpyDtoHAsync(host.bytes.ptr, src, host.bytes.len, stream.handle));
    }

    /// Blocks until the device-to-device copy from `src` (a device address) completes.
    pub fn copyFrom(self: DeviceBuffer, offset: usize, src: u64, n: usize) runtime.Error!void {
        const dst = try self.span(offset, n);
        if (n == 0) return;
        try runtime.check(self.r.api.hipMemcpyDtoD(dst, @ptrFromInt(src), n));
        try runtime.check(self.r.api.hipStreamSynchronize(null));
    }

    /// `src` must stay allocated until the stream completes.
    pub fn copyFromAsync(self: DeviceBuffer, offset: usize, src: u64, n: usize, stream: @import("stream.zig").Stream) runtime.Error!void {
        if (self.r != stream.r) return error.Invalid;
        const dst = try self.span(offset, n);
        if (n != 0) try runtime.check(self.r.api.hipMemcpyDtoDAsync(dst, @ptrFromInt(src), n, stream.handle));
    }

    /// Fills whole 32-bit words and blocks until done; the length must be a multiple of four.
    pub fn fill32(self: DeviceBuffer, value: u32) runtime.Error!void {
        if (self.len % 4 != 0) return error.Invalid;
        if (self.len != 0) {
            try runtime.check(self.r.api.hipMemsetD32(self.ptr, @bitCast(value), self.len / 4));
            try runtime.check(self.r.api.hipStreamSynchronize(null));
        }
    }

    pub fn fill32Async(self: DeviceBuffer, value: u32, stream: @import("stream.zig").Stream) runtime.Error!void {
        if (self.r != stream.r or self.len % 4 != 0) return error.Invalid;
        if (self.len != 0) try runtime.check(self.r.api.hipMemsetD32Async(self.ptr, @bitCast(value), self.len / 4, stream.handle));
    }
};

pub const HostBuffer = struct {
    r: *const runtime.Runtime,
    bytes: []u8,

    pub fn alloc(r: *const runtime.Runtime, len: usize) runtime.Error!HostBuffer {
        return allocFlags(r, len, 0, false);
    }

    /// Pinned bytes mapped for GPU reads/writes, validated by a bounded roundtrip before return.
    pub fn allocMapped(r: *const runtime.Runtime, len: usize) runtime.Error!HostBuffer {
        var host = try allocFlags(r, len, abi.host_malloc_portable | abi.host_malloc_mapped, true);
        errdefer host.freeOrExit();
        @import("mapped_host.zig").probe(host) catch |err| {
            std.debug.print("[tensorfold] {s} ({s})\n", .{ @import("mapped_host.zig").refusal, @errorName(err) });
            return error.MappedHostProbeFailed;
        };
        return host;
    }

    fn allocFlags(r: *const runtime.Runtime, len: usize, flags: c_uint, mapped: bool) runtime.Error!HostBuffer {
        if (len == 0) return error.Invalid;
        var ptr: abi.DevicePtr = null;
        const status = r.api.hipHostMalloc(&ptr, len, flags);
        if (mapped) try checkHostMapping(r, status) else try runtime.check(status);
        if (ptr == null) return error.Invalid;
        const bytes: [*]u8 = @ptrCast(ptr.?);
        count(false, len, 0);
        return .{ .r = r, .bytes = bytes[0..len] };
    }

    /// The device address of a mapped buffer.
    pub fn device(self: HostBuffer) runtime.Error!u64 {
        var ptr: abi.DevicePtr = null;
        try checkHostMapping(self.r, self.r.api.hipHostGetDevicePointer(&ptr, self.bytes.ptr, 0));
        if (ptr == null) return error.Invalid;
        return @intFromPtr(ptr);
    }

    /// Bytes `from..to` of this buffer, still pinned, for an async copy of part of it.
    pub fn view(self: HostBuffer, from: usize, to: usize) HostBuffer {
        return .{ .r = self.r, .bytes = self.bytes[from..to] };
    }

    /// The bytes as `T`s, the tail that does not fill one left out.
    pub fn slice(self: HostBuffer, comptime T: type) []T {
        const whole = self.bytes[0 .. self.bytes.len / @sizeOf(T) * @sizeOf(T)];
        return @alignCast(std.mem.bytesAsSlice(T, @as([]align(@alignOf(T)) u8, @alignCast(whole))));
    }

    /// Release for non-fallible teardown paths; fail-stop rather than let an owner disappear on failure.
    pub fn free(self: *HostBuffer) void {
        self.freeOrExit();
    }

    /// A failed release preserves ownership, but HIP state is uncertain; do not retry blindly.
    pub fn freeChecked(self: *HostBuffer) runtime.Error!void {
        const status = self.r.api.hipHostFree(self.bytes.ptr);
        if (status != 0) return error.HipFailed;
        count(false, 0, self.bytes.len);
        self.* = undefined;
    }

    /// Fail-stop cleanup for owners that cannot retain or report a failed release.
    pub fn freeOrExit(self: *HostBuffer) void {
        self.freeChecked() catch |err| {
            std.log.err("HIP pinned-host cleanup failed ({t}); terminating before ownership is lost", .{err});
            std.c._exit(1);
        };
    }
};

test "failed pinned-host release preserves ownership and accounting for retry" {
    const Mock = struct {
        var fail_free = true;

        fn hostMalloc(ptr: *abi.DevicePtr, len: usize, _: c_uint) callconv(.c) abi.Result {
            ptr.* = std.c.malloc(len) orelse return 1;
            return 0;
        }

        fn hostFree(ptr: abi.DevicePtr) callconv(.c) abi.Result {
            if (fail_free) return 1;
            std.c.free(ptr);
            return 0;
        }

        fn errorName(_: abi.Result) callconv(.c) ?[*:0]const u8 {
            return "hipErrorInvalidValue";
        }
    };
    var r: runtime.Runtime = undefined;
    r.api.hipHostMalloc = Mock.hostMalloc;
    r.api.hipHostFree = Mock.hostFree;
    r.api.hipGetErrorName = Mock.errorName;
    Mock.fail_free = true;
    const before = usage(false).host;
    var host = try HostBuffer.alloc(&r, 37);
    var released = false;
    defer if (!released) {
        Mock.fail_free = false;
        host.freeChecked() catch unreachable;
    };
    const ptr = host.bytes.ptr;
    try std.testing.expectEqual(before + 37, usage(false).host);
    try std.testing.expectError(error.HipFailed, host.freeChecked());
    try std.testing.expectEqual(ptr, host.bytes.ptr);
    try std.testing.expectEqual(@as(usize, 37), host.bytes.len);
    try std.testing.expectEqual(before + 37, usage(false).host);
    host.bytes[0] = 0xd4;
    try std.testing.expectEqual(@as(u8, 0xd4), host.bytes[0]);

    // A failed release must leave the allocation live so the allocator cannot hand its address out again.
    var other = try HostBuffer.alloc(&r, 37);
    var other_released = false;
    defer if (!other_released) {
        Mock.fail_free = false;
        other.freeChecked() catch unreachable;
    };
    try std.testing.expect(other.bytes.ptr != ptr);

    Mock.fail_free = false;
    other.free();
    other_released = true;
    try host.freeChecked();
    released = true;
    try std.testing.expectEqual(before, usage(false).host);
}

/// Treat only unsupported mapping and host allocation exhaustion as optional failures.
fn checkHostMapping(r: *const runtime.Runtime, status: abi.Result) runtime.Error!void {
    return classifyHostMapping(status, if (status == 0) "" else r.errorName(status));
}

fn classifyHostMapping(status: abi.Result, name: []const u8) runtime.Error!void {
    if (status == 0) return;
    if (std.mem.eql(u8, name, "hipErrorNotSupported")) return error.HostMappingUnsupported;
    if (std.mem.eql(u8, name, "hipErrorOutOfMemory") or std.mem.eql(u8, name, "hipErrorMemoryAllocation")) {
        return error.HostMemoryExhausted;
    }
    return error.HipFailed;
}

test "mapped host status names classify only unsupported and host exhaustion" {
    try classifyHostMapping(0, "");
    try std.testing.expectError(error.HostMappingUnsupported, classifyHostMapping(1, "hipErrorNotSupported"));
    try std.testing.expectError(error.HostMemoryExhausted, classifyHostMapping(2, "hipErrorOutOfMemory"));
    try std.testing.expectError(error.HostMemoryExhausted, classifyHostMapping(2, "hipErrorMemoryAllocation"));
    try std.testing.expectError(error.HipFailed, classifyHostMapping(3, "hipErrorInvalidValue"));
}

test "fills synchronize only the synchronous path and propagate errors" {
    const Mock = struct {
        var calls: u32 = 0;
        var fail_fill: bool = false;
        var fail_sync: bool = false;
        var seen_stream: abi.Stream = null;
        fn fill(_: abi.DevicePtr, _: c_int, _: usize) callconv(.c) abi.Result {
            calls = calls * 10 + 1;
            return if (fail_fill) 1 else 0;
        }
        fn sync(s: abi.Stream) callconv(.c) abi.Result {
            seen_stream = s;
            calls = calls * 10 + 2;
            return if (fail_sync) 1 else 0;
        }
        fn asyncFill(_: abi.DevicePtr, _: c_int, _: usize, s: abi.Stream) callconv(.c) abi.Result {
            seen_stream = s;
            calls = calls * 10 + 3;
            return if (fail_fill) 1 else 0;
        }
    };
    var r: runtime.Runtime = undefined;
    r.api.hipMemset = Mock.fill;
    r.api.hipStreamSynchronize = Mock.sync;
    r.api.hipMemsetAsync = Mock.asyncFill;
    const b: DeviceBuffer = .{ .r = &r, .ptr = @ptrFromInt(16), .len = 8 };
    Mock.calls = 0;
    Mock.fail_fill = false;
    Mock.fail_sync = false;
    try b.fill8(7);
    try std.testing.expectEqual(@as(u32, 12), Mock.calls);
    try std.testing.expect(Mock.seen_stream == null);
    Mock.calls = 0;
    const s: abi.Stream = @ptrFromInt(32);
    try b.fill8Async(7, .{ .r = &r, .handle = s });
    try std.testing.expectEqual(@as(u32, 3), Mock.calls);
    try std.testing.expectEqual(s, Mock.seen_stream);
    Mock.calls = 0;
    Mock.fail_fill = true;
    try std.testing.expectError(error.HipFailed, b.fill8(7));
    try std.testing.expectEqual(@as(u32, 1), Mock.calls);
    try std.testing.expectError(error.HipFailed, b.fill8Async(7, .{ .r = &r, .handle = s }));
    Mock.fail_fill = false;
    Mock.fail_sync = true;
    try std.testing.expectError(error.HipFailed, b.fill8(7));
}

test "empty buffers and rejected spans do not call HIP" {
    const r: runtime.Runtime = undefined;
    var b = try DeviceBuffer.alloc(&r, 0);
    defer b.free();
    try b.upload(0, &.{});
    var empty: [0]u8 = .{};
    try b.download(0, &empty);
    try b.fill8(7);
    try b.fill8Async(7, .{ .r = &r, .handle = null });
    try std.testing.expectError(error.Invalid, b.upload(1, &.{}));
    try std.testing.expectError(error.Invalid, b.upload(0, &.{1}));
    try std.testing.expectError(error.Invalid, HostBuffer.alloc(&r, 0));
}

test "async copies reject foreign owners and out-of-range bytes before HIP" {
    const r: runtime.Runtime = undefined;
    var bytes = [_]u8{1};
    const b = DeviceBuffer{ .r = &r, .ptr = @ptrFromInt(16), .len = 1 };
    const host = HostBuffer{ .r = &r, .bytes = &bytes };
    const foreign = HostBuffer{ .r = @ptrFromInt(32), .bytes = &bytes };
    const stream = @import("stream.zig").Stream{ .r = &r, .handle = null };
    try std.testing.expectError(error.Invalid, b.fill8Async(7, .{ .r = foreign.r, .handle = null }));
    try std.testing.expectError(error.Invalid, b.uploadAsync(0, foreign, stream));
    try std.testing.expectError(error.Invalid, b.downloadAsync(0, foreign, stream));
    try std.testing.expectError(error.Invalid, b.uploadAsync(1, host, stream));
    try std.testing.expectError(error.Invalid, b.downloadAsync(1, host, stream));
}

test "word fills refuse partial words and synchronize only the blocking path" {
    const Mock = struct {
        var calls: u32 = 0;
        var words: usize = 0;
        fn fill(_: abi.DevicePtr, value: c_int, n: usize) callconv(.c) abi.Result {
            calls = calls * 10 + 1;
            words = n;
            return if (value == -559038737) 0 else 1;
        }
        fn asyncFill(_: abi.DevicePtr, _: c_int, n: usize, _: abi.Stream) callconv(.c) abi.Result {
            calls = calls * 10 + 3;
            words = n;
            return 0;
        }
        fn sync(_: abi.Stream) callconv(.c) abi.Result {
            calls = calls * 10 + 2;
            return 0;
        }
    };
    var r: runtime.Runtime = undefined;
    r.api.hipMemsetD32 = Mock.fill;
    r.api.hipMemsetD32Async = Mock.asyncFill;
    r.api.hipStreamSynchronize = Mock.sync;
    const b: DeviceBuffer = .{ .r = &r, .ptr = @ptrFromInt(16), .len = 32 };
    try b.fill32(0xdeadbeef);
    try std.testing.expectEqual(@as(u32, 12), Mock.calls);
    try std.testing.expectEqual(@as(usize, 8), Mock.words);
    Mock.calls = 0;
    try b.fill32Async(0, .{ .r = &r, .handle = @ptrFromInt(32) });
    try std.testing.expectEqual(@as(u32, 3), Mock.calls);
    Mock.calls = 0;
    const odd: DeviceBuffer = .{ .r = &r, .ptr = @ptrFromInt(16), .len = 30 };
    try std.testing.expectError(error.Invalid, odd.fill32(0));
    try std.testing.expectError(error.Invalid, odd.fill32Async(0, .{ .r = &r, .handle = null }));
    try std.testing.expectEqual(@as(u32, 0), Mock.calls);
}

test "addresses and device copies stay inside the buffer" {
    const Mock = struct {
        var calls: u32 = 0;
        fn copy(_: abi.DevicePtr, _: abi.DevicePtr, _: usize) callconv(.c) abi.Result {
            calls += 1;
            return 0;
        }
        fn sync(_: abi.Stream) callconv(.c) abi.Result {
            return 0;
        }
    };
    var r: runtime.Runtime = undefined;
    r.api.hipMemcpyDtoD = Mock.copy;
    r.api.hipStreamSynchronize = Mock.sync;
    const b: DeviceBuffer = .{ .r = &r, .ptr = @ptrFromInt(4096), .len = 64 };
    try std.testing.expectEqual(@as(u64, 4096 + 64), try b.address(64));
    try std.testing.expectError(error.Invalid, b.address(65));
    try std.testing.expectError(error.Invalid, b.copyFrom(32, 8192, 33));
    try std.testing.expectEqual(@as(u32, 0), Mock.calls);
    try b.copyFrom(32, 8192, 32);
    try std.testing.expectEqual(@as(u32, 1), Mock.calls);
}

test "usage counts held bytes and the device peak" {
    const before = usage(true);
    count(true, 100, 0);
    count(false, 7, 0);
    count(true, 0, 60);
    const now = usage(false);
    try std.testing.expectEqual(before.device + 40, now.device);
    try std.testing.expectEqual(before.host + 7, now.host);
    try std.testing.expectEqual(before.device + 100, now.peak);
    count(true, 0, 40);
    count(false, 0, 7);
    try std.testing.expectEqual(before.device, usage(true).peak);
}

test "large discrete buffers preserve allocation copy length and offsets above32 bits" {
    const Mock = struct {
        var allocation: usize = 0;
        var copied: usize = 0;
        var destination: usize = 0;
        fn alloc(out: *abi.DevicePtr, n: usize) callconv(.c) abi.Result {
            allocation = n;
            out.* = @ptrFromInt(4096);
            return 0;
        }
        fn sync(_: abi.Stream) callconv(.c) abi.Result {
            return 0;
        }
        fn free(_: abi.DevicePtr) callconv(.c) abi.Result {
            return 0;
        }
        fn copy(dst: abi.DevicePtr, _: abi.DevicePtr, n: usize) callconv(.c) abi.Result {
            destination = @intFromPtr(dst);
            copied = n;
            return 0;
        }
    };
    var r: runtime.Runtime = undefined;
    r.api.hipMalloc = Mock.alloc;
    r.api.hipFree = Mock.free;
    r.api.hipMemcpyDtoD = Mock.copy;
    r.api.hipStreamSynchronize = Mock.sync;
    const g: usize = 1 << 30;
    var buffer = try DeviceBuffer.alloc(&r, 192 * g);
    defer buffer.free();
    try std.testing.expectEqual(192 * g, Mock.allocation);
    try buffer.copyFrom(5 * g, 8192, 6 * g + 17);
    try std.testing.expectEqual(4096 + 5 * g, Mock.destination);
    try std.testing.expectEqual(6 * g + 17, Mock.copied);
    try std.testing.expectEqual(@as(u64, 4096 + 191 * g), try buffer.address(191 * g));
}

test "staged uploads copy through the pinned stage in windows and reject foreign or invalid spans" {
    const Mock = struct {
        var calls: u32 = 0;
        var expected_src: [*]const u8 = undefined;
        var dst_base: usize = 0;
        var received: [16]u8 = @splat(0);
        fn copy(dst: abi.DevicePtr, src: [*]const u8, n: usize) callconv(.c) abi.Result {
            if (src != expected_src) return 1;
            const off = @intFromPtr(dst) - dst_base;
            @memcpy(received[off..][0..n], src[0..n]);
            calls += 1;
            return 0;
        }
    };
    var r: runtime.Runtime = undefined;
    r.api.hipMemcpyHtoD = Mock.copy;
    var stage_mem: [4]u8 = @splat(0);
    const stage: HostBuffer = .{ .r = &r, .bytes = &stage_mem };
    const b: DeviceBuffer = .{ .r = &r, .ptr = @ptrFromInt(4096), .len = 16 };
    Mock.calls = 0;
    Mock.expected_src = stage_mem[0..].ptr;
    Mock.dst_base = 4096;
    Mock.received = @splat(0);
    const payload = [_]u8{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 };
    try b.uploadStaged(3, &payload, stage);
    try std.testing.expectEqual(@as(u32, 3), Mock.calls);
    try std.testing.expectEqualSlices(u8, &payload, Mock.received[3..13]);
    Mock.calls = 0;
    try b.uploadStaged(16, &.{}, stage);
    try std.testing.expectEqual(@as(u32, 0), Mock.calls);
    const foreign: HostBuffer = .{ .r = @ptrFromInt(64), .bytes = &stage_mem };
    const empty_stage: HostBuffer = .{ .r = &r, .bytes = &.{} };
    try std.testing.expectError(error.Invalid, b.uploadStaged(0, &payload, foreign));
    try std.testing.expectError(error.Invalid, b.uploadStaged(0, &payload, empty_stage));
    try std.testing.expectError(error.Invalid, b.uploadStaged(8, &payload, stage));
    try std.testing.expectEqual(@as(u32, 0), Mock.calls);
}

test "fromHostStaged frees the device buffer when a staged upload fails" {
    const Mock = struct {
        var allocs: u32 = 0;
        var frees: u32 = 0;
        fn alloc(out: *abi.DevicePtr, _: usize) callconv(.c) abi.Result {
            allocs += 1;
            out.* = @ptrFromInt(8192);
            return 0;
        }
        fn free(_: abi.DevicePtr) callconv(.c) abi.Result {
            frees += 1;
            return 0;
        }
        fn copy(_: abi.DevicePtr, _: [*]const u8, _: usize) callconv(.c) abi.Result {
            return 1;
        }
    };
    var r: runtime.Runtime = undefined;
    r.api.hipMalloc = Mock.alloc;
    r.api.hipFree = Mock.free;
    r.api.hipMemcpyHtoD = Mock.copy;
    var stage_mem: [4]u8 = @splat(0);
    const stage: HostBuffer = .{ .r = &r, .bytes = &stage_mem };
    Mock.allocs = 0;
    Mock.frees = 0;
    const before = usage(false).device;
    try std.testing.expectError(error.HipFailed, DeviceBuffer.fromHostStaged(&r, &.{ 1, 2, 3 }, stage));
    try std.testing.expectEqual(@as(u32, 1), Mock.allocs);
    try std.testing.expectEqual(@as(u32, 1), Mock.frees);
    try std.testing.expectEqual(before, usage(false).device);
}
