//! The HIP backend's side of a format's `load`: host tensors onto the device, kept for the model to free.

const std = @import("std");
const quant = @import("core").quant;
const abi = @import("abi.zig");
const runtime = @import("runtime.zig");
const memory = @import("memory.zig");

/// Device memory of one model: every buffer a format uploads is kept in `buffers`, which the model frees.
pub const Upload = struct {
    r: *const runtime.Runtime,
    buffers: *std.ArrayList(memory.DeviceBuffer),
    gpa: std.mem.Allocator,
    /// Reusable pinned staging buffer; when set, uploads copy through it instead of pinning pageable memory.
    stage: ?memory.HostBuffer = null,

    /// Default pinned staging window (64 MiB), matching DeviceBuffer.upload's blit window.
    pub const default_stage_bytes: usize = 64 << 20;

    /// Initializes an uploader with a 64 MiB pinned staging buffer, falling back to unbuffered if pinning fails.
    pub fn init(r: *const runtime.Runtime, buffers: *std.ArrayList(memory.DeviceBuffer), gpa: std.mem.Allocator) Upload {
        return initWithStage(r, buffers, gpa, default_stage_bytes);
    }

    /// Initializes an uploader with a `stage_bytes` pinned staging buffer (0 disables staging).
    pub fn initWithStage(r: *const runtime.Runtime, buffers: *std.ArrayList(memory.DeviceBuffer), gpa: std.mem.Allocator, stage_bytes: usize) Upload {
        const stage = if (stage_bytes == 0) null else memory.HostBuffer.alloc(r, stage_bytes) catch null;
        return .{ .r = r, .buffers = buffers, .gpa = gpa, .stage = stage };
    }

    /// Releases the pinned staging buffer when owned; uploaded device buffers remain owned by `buffers`.
    pub fn deinit(u: *Upload) void {
        if (u.stage) |*s| {
            s.free();
            u.stage = null;
        }
    }

    /// Uploads raw bytes into a new device buffer tracked in `buffers` and returns its device address.
    pub fn bytes(u: *const Upload, raw: []const u8) anyerror!u64 {
        var b = if (u.stage) |s|
            try memory.DeviceBuffer.fromHostStaged(u.r, raw, s)
        else
            try memory.DeviceBuffer.fromHost(u.r, raw);
        errdefer b.free();
        try u.buffers.append(u.gpa, b);
        return b.base();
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
