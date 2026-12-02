//! Mapped allocation admission with distinct host/device aliases and allocator-backed driver callbacks.
const std = @import("std");
const abi = @import("abi.zig");
const runtime = @import("runtime.zig");
const memory = @import("memory.zig");
const mapped_host = @import("mapped_host.zig");
const Launcher = @import("launches.zig").Launcher;
const Stream = @import("stream.zig").Stream;

fn mockErrorName(_: abi.Result) callconv(.c) ?[*:0]const u8 {
    return "hipErrorInvalidValue";
}

const Mock = struct {
    const alias: usize = 4096;
    const Fault = enum { none, host_alloc, null_host, mapping, null_mapping, device_alloc, null_device, read, write, sync, sync_write, download, upload, mismatch_read, mismatch_write, noop_write };
    var fault: Fault = .none;
    var host: []u8 = &.{};
    var device: []u8 = &.{};
    var flags: c_uint = 0;
    var reads: usize = 0;
    var writes: usize = 0;
    var mappings: usize = 0;
    var syncs: usize = 0;

    fn reset(f: Fault) runtime.Runtime {
        std.debug.assert(host.len == 0 and device.len == 0);
        fault = f;
        flags = 0;
        reads = 0;
        writes = 0;
        mappings = 0;
        syncs = 0;
        var r: runtime.Runtime = undefined;
        r.api.hipGetErrorName = mockErrorName;
        r.api.hipHostMalloc = hostAlloc;
        r.api.hipHostFree = hostFree;
        r.api.hipHostGetDevicePointer = mapping;
        r.api.hipMalloc = deviceAlloc;
        r.api.hipFree = deviceFree;
        r.api.hipMemcpyDtoD = copy;
        r.api.hipMemcpyDtoH = download;
        r.api.hipMemcpyHtoD = upload;
        r.api.hipStreamSynchronize = sync;
        return r;
    }

    fn hostAlloc(out: *abi.DevicePtr, n: usize, f: c_uint) callconv(.c) abi.Result {
        flags = f;
        if (fault == .host_alloc) return 2;
        if (fault == .null_host) {
            out.* = null;
            return 0;
        }
        host = std.testing.allocator.alloc(u8, n) catch return 2;
        @memset(host, 0x35);
        out.* = host.ptr;
        return 0;
    }

    fn hostFree(p: abi.DevicePtr) callconv(.c) abi.Result {
        std.debug.assert(@intFromPtr(p) == @intFromPtr(host.ptr));
        std.testing.allocator.free(host);
        host = &.{};
        return 0;
    }

    fn mapping(out: *abi.DevicePtr, p: abi.DevicePtr, f: c_uint) callconv(.c) abi.Result {
        std.debug.assert(@intFromPtr(p) == @intFromPtr(host.ptr) and f == 0);
        mappings += 1;
        if (fault == .mapping) return 700;
        out.* = if (fault == .null_mapping) null else @ptrFromInt(alias);
        return 0;
    }

    fn deviceAlloc(out: *abi.DevicePtr, n: usize) callconv(.c) abi.Result {
        if (fault == .device_alloc) return 2;
        if (fault == .null_device) {
            out.* = null;
            return 0;
        }
        device = std.testing.allocator.alloc(u8, n) catch return 2;
        @memset(device, 0);
        out.* = device.ptr;
        return 0;
    }

    fn deviceFree(p: abi.DevicePtr) callconv(.c) abi.Result {
        std.debug.assert(@intFromPtr(p) == @intFromPtr(device.ptr));
        std.testing.allocator.free(device);
        device = &.{};
        return 0;
    }

    fn copy(dst: abi.DevicePtr, src: abi.DevicePtr, n: usize) callconv(.c) abi.Result {
        std.debug.assert(n > 0 and n <= 64 and n <= host.len and n <= device.len);
        if (@intFromPtr(src) == alias) {
            std.debug.assert(@intFromPtr(dst) == @intFromPtr(device.ptr));
            reads += 1;
            if (fault == .read) return 700;
            @memcpy(device[0..n], host[0..n]);
            if (fault == .mismatch_read) device[n - 1] ^= 1;
        } else if (@intFromPtr(dst) == alias) {
            std.debug.assert(@intFromPtr(src) == @intFromPtr(device.ptr));
            writes += 1;
            if (fault == .write) return 700;
            if (fault == .noop_write) return 0;
            @memcpy(host[0..n], device[0..n]);
            if (fault == .mismatch_write) host[n - 1] ^= 1;
        } else return 700;
        return 0;
    }

    fn sync(s: abi.Stream) callconv(.c) abi.Result {
        std.debug.assert(s == null);
        syncs += 1;
        return if (fault == .sync or (fault == .sync_write and syncs == 2)) 700 else 0;
    }

    fn download(dst: [*]u8, src: abi.DevicePtr, n: usize) callconv(.c) abi.Result {
        std.debug.assert(@intFromPtr(src) == @intFromPtr(device.ptr) and syncs > 0);
        if (fault == .download) return 700;
        @memcpy(dst[0..n], device[0..n]);
        return 0;
    }

    fn upload(dst: abi.DevicePtr, src: [*]const u8, n: usize) callconv(.c) abi.Result {
        std.debug.assert(@intFromPtr(dst) == @intFromPtr(device.ptr));
        if (fault == .upload) return 700;
        @memcpy(device[0..n], src[0..n]);
        return 0;
    }
};

fn unchanged(before: memory.Usage) !void {
    try std.testing.expectEqual(@as(usize, 0), Mock.host.len);
    try std.testing.expectEqual(@as(usize, 0), Mock.device.len);
    const after = memory.usage(false);
    try std.testing.expectEqual(before.device, after.device);
    try std.testing.expectEqual(before.host, after.host);
}

test "mapped host admission: distinct device alias roundtrips before allocation escapes" {
    for ([_]usize{ 1, 7, 64, 4096 }) |len| {
        const before = memory.usage(false);
        var r = Mock.reset(.none);
        var host = try memory.HostBuffer.allocMapped(&r, len);
        {
            defer host.free();
            try std.testing.expectEqual(abi.host_malloc_portable | abi.host_malloc_mapped, Mock.flags);
            try std.testing.expectEqual(@as(usize, 1), Mock.mappings);
            try std.testing.expectEqual(@as(usize, 1), Mock.reads);
            try std.testing.expectEqual(@as(usize, 1), Mock.writes);
            try std.testing.expectEqual(@as(usize, 2), Mock.syncs);
            try std.testing.expectEqual(@as(usize, 0), Mock.device.len);
            try std.testing.expectEqual(before.host + len, memory.usage(false).host);
            for (host.bytes[@min(len, 64)..]) |v| try std.testing.expectEqual(@as(u8, 0x35), v);
        }
        try unchanged(before);
    }
}

test "mapped host admission: mapping faults and null aliases release host allocation" {
    for ([_]Mock.Fault{ .mapping, .null_mapping }) |fault| {
        const before = memory.usage(false);
        var r = Mock.reset(fault);
        var unexpected = memory.HostBuffer.allocMapped(&r, 64) catch |err| {
            try std.testing.expectEqual(error.MappedHostProbeFailed, err);
            try unchanged(before);
            continue;
        };
        unexpected.free();
        return error.TestExpectedError;
    }
}

test "mapped host admission: memory faults and sentinel mismatches refuse without leaks" {
    for ([_]Mock.Fault{ .device_alloc, .null_device, .read, .write, .sync, .sync_write, .download, .upload, .mismatch_read, .mismatch_write, .noop_write }) |fault| {
        const before = memory.usage(false);
        var r = Mock.reset(fault);
        var unexpected = memory.HostBuffer.allocMapped(&r, 64) catch |err| {
            try std.testing.expectEqual(error.MappedHostProbeFailed, err);
            try unchanged(before);
            continue;
        };
        unexpected.free();
        return error.TestExpectedError;
    }
}

test "mapped host admission: allocation errors and empty buffers do not probe or leak" {
    const before = memory.usage(false);
    var r = Mock.reset(.host_alloc);
    try std.testing.expectError(error.HipFailed, memory.HostBuffer.allocMapped(&r, 64));
    r = Mock.reset(.null_host);
    try std.testing.expectError(error.Invalid, memory.HostBuffer.allocMapped(&r, 64));
    r = Mock.reset(.none);
    try std.testing.expectError(error.Invalid, memory.HostBuffer.allocMapped(&r, 0));
    try std.testing.expectEqual(@as(usize, 0), Mock.mappings);
    try unchanged(before);
}

test "mapped host admission: diagnostic explains refusal and HIP mapping setup" {
    const message = @import("mapped_host.zig").refusal;
    try std.testing.expect(std.mem.indexOf(u8, message, "GPU read/write probe failed") != null);
    try std.testing.expect(std.mem.indexOf(u8, message, "refusing initialization") != null);
    try std.testing.expect(std.mem.indexOf(u8, message, "Check the HIP driver") != null);
    try std.testing.expect(std.mem.indexOf(u8, message, "platform host-memory mapping setup") != null);
    try std.testing.expect(std.mem.indexOf(u8, message, "--policy") == null);
}

test "mapped host admission: ordinary pinned allocations keep their existing behavior" {
    const before = memory.usage(false);
    var r = Mock.reset(.mapping);
    var host = try memory.HostBuffer.alloc(&r, 64);
    host.free();
    try std.testing.expectEqual(@as(c_uint, 0), Mock.flags);
    try std.testing.expectEqual(@as(usize, 0), Mock.mappings);
    try unchanged(before);
}

const KernelMock = struct {
    const alias: u64 = 0x1000_0000;
    const cast_fn: abi.Function = @ptrFromInt(0x2000);
    const stream_handle: abi.Stream = @ptrFromInt(0x3000);
    const Fault = enum {
        none,
        mapping,
        null_mapping,
        misaligned_mapping,
        read_launch,
        write_launch,
        read_sync,
        write_sync,
        tail_read_sync,
        tail_write_sync,
        noop_read,
        noop_write,
        corrupt_read,
        corrupt_write,
    };
    var fault: Fault = .none;
    var host: []u8 = &.{};
    var device: []u8 = &.{};
    var kernel_reads: usize = 0;
    var kernel_writes: usize = 0;
    var stream_syncs: usize = 0;
    var seen_offsets: [8]usize = @splat(0);
    var seen_count: usize = 0;
    var pending_sync_err: bool = false;

    fn reset(f: Fault) runtime.Runtime {
        std.debug.assert(host.len == 0 and device.len == 0);
        fault = f;
        kernel_reads = 0;
        kernel_writes = 0;
        stream_syncs = 0;
        seen_offsets = @splat(0);
        seen_count = 0;
        pending_sync_err = false;
        var r: runtime.Runtime = undefined;
        r.api.hipGetErrorName = mockErrorName;
        r.api.hipHostMalloc = hostAlloc;
        r.api.hipHostFree = hostFree;
        r.api.hipHostGetDevicePointer = mapping;
        r.api.hipMalloc = deviceAlloc;
        r.api.hipFree = deviceFree;
        r.api.hipMemcpyDtoD = copy;
        r.api.hipMemcpyDtoH = download;
        r.api.hipMemcpyHtoD = upload;
        r.api.hipStreamSynchronize = sync;
        r.api.hipModuleLaunchKernel = launchKernel;
        return r;
    }

    fn launcherOf(r: *const runtime.Runtime) Launcher {
        var l: Launcher = undefined;
        l.r = r;
        l.op.cast = .{ .r = r, .handle = cast_fn };
        return l;
    }

    fn hostAlloc(out: *abi.DevicePtr, n: usize, _: c_uint) callconv(.c) abi.Result {
        host = std.testing.allocator.alloc(u8, n) catch return 2;
        @memset(host, 0x5c);
        out.* = host.ptr;
        return 0;
    }

    fn hostFree(p: abi.DevicePtr) callconv(.c) abi.Result {
        std.debug.assert(@intFromPtr(p) == @intFromPtr(host.ptr));
        std.testing.allocator.free(host);
        host = &.{};
        return 0;
    }

    fn mapping(out: *abi.DevicePtr, p: abi.DevicePtr, f: c_uint) callconv(.c) abi.Result {
        std.debug.assert(@intFromPtr(p) == @intFromPtr(host.ptr) and f == 0);
        if (fault == .mapping) return 700;
        if (fault == .null_mapping) {
            out.* = null;
            return 0;
        }
        out.* = @ptrFromInt(if (fault == .misaligned_mapping) alias + 2 else alias);
        return 0;
    }

    fn deviceAlloc(out: *abi.DevicePtr, n: usize) callconv(.c) abi.Result {
        device = std.testing.allocator.alloc(u8, n) catch return 2;
        @memset(device, 0);
        out.* = device.ptr;
        return 0;
    }

    fn deviceFree(p: abi.DevicePtr) callconv(.c) abi.Result {
        std.debug.assert(@intFromPtr(p) == @intFromPtr(device.ptr));
        std.testing.allocator.free(device);
        device = &.{};
        return 0;
    }

    fn copy(dst: abi.DevicePtr, src: abi.DevicePtr, n: usize) callconv(.c) abi.Result {
        if (@intFromPtr(src) == alias) {
            @memcpy(device[0..n], host[0..n]);
        } else if (@intFromPtr(dst) == alias) {
            @memcpy(host[0..n], device[0..n]);
        } else return 700;
        return 0;
    }

    fn download(dst: [*]u8, src: abi.DevicePtr, n: usize) callconv(.c) abi.Result {
        std.debug.assert(@intFromPtr(src) == @intFromPtr(device.ptr));
        @memcpy(dst[0..n], device[0..n]);
        return 0;
    }

    fn upload(dst: abi.DevicePtr, src: [*]const u8, n: usize) callconv(.c) abi.Result {
        std.debug.assert(@intFromPtr(dst) == @intFromPtr(device.ptr));
        @memcpy(device[0..n], src[0..n]);
        return 0;
    }

    fn sync(s: abi.Stream) callconv(.c) abi.Result {
        if (s != null) {
            std.debug.assert(s == stream_handle);
            stream_syncs += 1;
            if (pending_sync_err) {
                pending_sync_err = false;
                return 700;
            }
        }
        return 0;
    }

    fn launchKernel(
        func: abi.Function,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        _: c_uint,
        stream: abi.Stream,
        params: ?[*]?*anyopaque,
        _: ?[*]?*anyopaque,
    ) callconv(.c) abi.Result {
        std.debug.assert(func == cast_fn and stream == stream_handle);
        const args = params orelse return 1;
        const src = @as(*align(1) const u64, @ptrCast(args[0].?)).*;
        const skind = @as(*align(1) const c_int, @ptrCast(args[1].?)).*;
        const dst = @as(*align(1) const u64, @ptrCast(args[2].?)).*;
        const dkind = @as(*align(1) const c_int, @ptrCast(args[3].?)).*;
        const words: usize = @intCast(@as(*align(1) const c_longlong, @ptrCast(args[4].?)).*);
        if (skind != 0 or dkind != 0 or words == 0) return 1;
        const nbytes = words * @sizeOf(f32);
        const dev_addr: u64 = @intFromPtr(device.ptr);
        const end = alias + host.len;
        if (src >= alias and src + nbytes <= end and dst == dev_addr) {
            const off: usize = @intCast(src - alias);
            if (seen_count < seen_offsets.len) {
                seen_offsets[seen_count] = off;
                seen_count += 1;
            }
            kernel_reads += 1;
            if (fault == .read_launch) return 700;
            if (fault == .read_sync or (fault == .tail_read_sync and off > 0)) {
                pending_sync_err = true;
                return 0;
            }
            if (fault == .noop_read) return 0;
            @memcpy(device[0..nbytes], host[off..][0..nbytes]);
            if (fault == .corrupt_read) device[nbytes - 1] ^= 1;
            return 0;
        }
        if (src == dev_addr and dst >= alias and dst + nbytes <= end) {
            const off: usize = @intCast(dst - alias);
            kernel_writes += 1;
            if (fault == .write_launch) return 700;
            if (fault == .write_sync or (fault == .tail_write_sync and off > 0)) {
                pending_sync_err = true;
                return 0;
            }
            if (fault == .noop_write) return 0;
            @memcpy(host[off..][0..nbytes], device[0..nbytes]);
            if (fault == .corrupt_write) host[off + nbytes - 1] ^= 1;
            return 0;
        }
        return 700;
    }
};

test "mapped host kernel probe: exercises translated device alias at head and tail and restores bytes" {
    for ([_]usize{ 16, 64, 4096 }) |len| {
        const before = memory.usage(false);
        var r = KernelMock.reset(.none);
        const l = KernelMock.launcherOf(&r);
        const stream: Stream = .{ .r = &r, .handle = KernelMock.stream_handle };
        var host = try memory.HostBuffer.allocMapped(&r, len);
        defer host.free();
        for (host.bytes, 0..) |*b, i| b.* = @truncate(i *% 29 +% 7);
        const snap = try std.testing.allocator.dupe(u8, host.bytes);
        defer std.testing.allocator.free(snap);
        try mapped_host.probeKernel(host, &l, stream);
        const expect_windows: usize = if (len > 64) 2 else 1;
        try std.testing.expectEqual(expect_windows, KernelMock.kernel_reads);
        try std.testing.expectEqual(expect_windows, KernelMock.kernel_writes);
        try std.testing.expectEqual(2 * expect_windows, KernelMock.stream_syncs);
        try std.testing.expectEqual(@as(usize, 0), KernelMock.seen_offsets[0]);
        if (len > 64) try std.testing.expectEqual(len - 64, KernelMock.seen_offsets[1]);
        try std.testing.expectEqualSlices(u8, snap, host.bytes);
        try std.testing.expectEqual(@as(usize, 0), KernelMock.device.len);
        try std.testing.expectEqual(before.device, memory.usage(false).device);
    }
    try std.testing.expectEqual(@as(usize, 0), KernelMock.host.len);
}

test "mapped host kernel probe: catches compute-queue faults and coherency mismatches without leaks" {
    const faults = [_]KernelMock.Fault{
        .mapping,    .null_mapping, .misaligned_mapping, .read_launch,     .write_launch,
        .read_sync,  .write_sync,   .tail_read_sync,     .tail_write_sync, .noop_read,
        .noop_write, .corrupt_read, .corrupt_write,
    };
    for (faults) |f| {
        const before = memory.usage(false);
        var r = KernelMock.reset(.none);
        const l = KernelMock.launcherOf(&r);
        const stream: Stream = .{ .r = &r, .handle = KernelMock.stream_handle };
        var host = try memory.HostBuffer.allocMapped(&r, 4096);
        KernelMock.fault = f;
        const result = mapped_host.probeKernel(host, &l, stream);
        host.free();
        try std.testing.expect(std.meta.isError(result));
        try std.testing.expectEqual(@as(usize, 0), KernelMock.host.len);
        try std.testing.expectEqual(@as(usize, 0), KernelMock.device.len);
        try std.testing.expectEqual(before.device, memory.usage(false).device);
        try std.testing.expectEqual(before.host, memory.usage(false).host);
    }
}

test "mapped host kernel probe: rejects counting stream, foreign owner, tiny buffer, and names kv=device" {
    var r = KernelMock.reset(.none);
    const l = KernelMock.launcherOf(&r);
    var host = try memory.HostBuffer.allocMapped(&r, 64);
    defer host.free();
    const counting = @import("launches/util.zig").counting;
    try std.testing.expectError(error.Invalid, mapped_host.probeKernel(host, &l, .{ .r = &r, .handle = counting }));
    try std.testing.expectError(error.Invalid, mapped_host.probeKernel(host, &l, .{ .r = @ptrFromInt(0x40), .handle = KernelMock.stream_handle }));
    const tiny: memory.HostBuffer = .{ .r = &r, .bytes = host.bytes[0..3] };
    try std.testing.expectError(error.Invalid, mapped_host.probeKernel(tiny, &l, .{ .r = &r, .handle = KernelMock.stream_handle }));
    try std.testing.expect(std.mem.indexOf(u8, mapped_host.kv_host_refusal, "kv=host") != null);
    try std.testing.expect(std.mem.indexOf(u8, mapped_host.kv_host_refusal, "kv=device") != null);
    try std.testing.expect(std.mem.indexOf(u8, mapped_host.kv_host_refusal, "kernel read/write probe failed") != null);
}

test "probeRegistered verifies read-only GPU visibility of a registered host mapping" {
    const RegMock = struct {
        var host_data: [64]u8 align(64) = @splat(0);
        var dev_buf: [64]u8 align(64) = @splat(0);
        var fail_copy: bool = false;
        var corrupt: bool = false;
        const alias: usize = 0x40000;
        fn devAlloc(out: *abi.DevicePtr, _: usize) callconv(.c) abi.Result {
            out.* = &dev_buf;
            return 0;
        }
        fn devFree(_: abi.DevicePtr) callconv(.c) abi.Result {
            return 0;
        }
        fn dtoD(dst: abi.DevicePtr, src: abi.DevicePtr, n: usize) callconv(.c) abi.Result {
            if (fail_copy or @intFromPtr(src) != alias or @intFromPtr(dst) != @intFromPtr(&dev_buf)) return 700;
            @memcpy(dev_buf[0..n], host_data[0..n]);
            return 0;
        }
        fn dtoH(dst: [*]u8, src: abi.DevicePtr, n: usize) callconv(.c) abi.Result {
            if (@intFromPtr(src) != @intFromPtr(&dev_buf)) return 700;
            @memcpy(dst[0..n], dev_buf[0..n]);
            if (corrupt) dst[n - 1] ^= 1;
            return 0;
        }
        fn sync(_: abi.Stream) callconv(.c) abi.Result {
            return 0;
        }
    };
    for (&RegMock.host_data, 0..) |*b, i| b.* = @truncate(i *% 17 +% 3);
    var r: runtime.Runtime = undefined;
    r.api.hipMalloc = RegMock.devAlloc;
    r.api.hipFree = RegMock.devFree;
    r.api.hipMemcpyDtoD = RegMock.dtoD;
    r.api.hipMemcpyDtoH = RegMock.dtoH;
    r.api.hipStreamSynchronize = RegMock.sync;
    const reg: @import("registered_host.zig").RegisteredHost = .{
        .r = &r,
        .host_ptr = &RegMock.host_data,
        .len = RegMock.host_data.len,
        .dev_base = RegMock.alias,
    };
    RegMock.fail_copy = false;
    RegMock.corrupt = false;
    try mapped_host.probeRegistered(reg);
    RegMock.corrupt = true;
    try std.testing.expectError(error.Invalid, mapped_host.probeRegistered(reg));
    RegMock.corrupt = false;
    RegMock.fail_copy = true;
    try std.testing.expectError(error.HipFailed, mapped_host.probeRegistered(reg));
}
