//! Mapped allocation admission with distinct host/device aliases and allocator-backed driver callbacks.
const std = @import("std");
const abi = @import("abi.zig");
const runtime = @import("runtime.zig");
const memory = @import("memory.zig");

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
