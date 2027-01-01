//! Fault-injected CUDA release accounting tests.
const std = @import("std");
const abi = @import("abi.zig");
const Driver = @import("driver.zig").Driver;
const memory = @import("memory.zig");

const Fake = struct {
    var next_device: abi.DevicePtr = 0x10_0000;
    var host_allocations: usize = 0;
    var host_result: abi.Result = abi.success;
    var device_result: abi.Result = abi.success;
    var mapped_address: abi.DevicePtr = 0;
    var mapped_result: abi.Result = abi.success;
    var host_storage: [4][64]u8 align(16) = undefined;

    fn allocDevice(out: *abi.DevicePtr, len: usize) callconv(.c) abi.Result {
        out.* = next_device;
        next_device += len;
        return abi.success;
    }

    fn freeDevice(_: abi.DevicePtr) callconv(.c) abi.Result {
        return device_result;
    }

    fn allocHost(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) abi.Result {
        if (len > host_storage[0].len or host_allocations >= host_storage.len) return 2;
        out.* = @ptrCast(&host_storage[host_allocations]);
        host_allocations += 1;
        return abi.success;
    }

    fn freeHost(_: ?*anyopaque) callconv(.c) abi.Result {
        return host_result;
    }

    fn mapHost(out: *abi.DevicePtr, _: ?*anyopaque, _: c_uint) callconv(.c) abi.Result {
        out.* = mapped_address;
        return mapped_result;
    }

    fn driver() Driver {
        var d: Driver = .{ .lib = undefined, .api = undefined };
        d.api.cuMemAlloc_v2 = allocDevice;
        d.api.cuMemFree_v2 = freeDevice;
        d.api.cuMemHostAlloc = allocHost;
        d.api.cuMemFreeHost = freeHost;
        d.api.cuMemHostGetDevicePointer_v2 = mapHost;
        return d;
    }
};

test "freeing a borrowed span leaves the driver and the counts alone" {
    const before = memory.usage(false);
    defer memory.test_support.restoreUsage(before);
    var b: memory.DeviceBuffer = .{ .d = undefined, .ptr = 0x1000, .len = 4096, .borrowed = true };
    b.free();
    const after = memory.usage(false);
    try std.testing.expectEqual(before.device, after.device);
    try std.testing.expectEqual(before.allocs, after.allocs);
}

test "a buffer the hook owns is freed by the hook, never by the driver" {
    const Owner = struct {
        var frees: u32 = 0;
        fn alloc(_: *anyopaque, _: usize) ?abi.DevicePtr {
            return 0x2000;
        }
        fn free(_: *anyopaque, p: abi.DevicePtr) bool {
            frees += 1;
            return p == 0x2000;
        }
    };
    const before = memory.usage(false);
    defer memory.test_support.restoreUsage(before);
    var ctx: u8 = 0;
    memory.setHook(.{ .ctx = &ctx, .alloc = Owner.alloc, .free = Owner.free });
    defer memory.setHook(null);
    var b = try memory.DeviceBuffer.alloc(undefined, 4096);
    b.free();
    var c: memory.DeviceBuffer = .{ .d = undefined, .ptr = 0x3000, .len = 64, .borrowed = true };
    c.free();
    try std.testing.expectEqual(@as(u32, 1), Owner.frees);
    const after = memory.usage(false);
    try std.testing.expectEqual(before.device, after.device);
    try std.testing.expectEqual(before.allocs, after.allocs);
}

test "a buffer keeps its allocation hook when the installed hook changes" {
    const Owner = struct {
        freed: usize = 0,
        fn alloc(_: *anyopaque, _: usize) ?abi.DevicePtr {
            return 0x2000;
        }
        fn free(ctx: *anyopaque, _: abi.DevicePtr) bool {
            const owner: *@This() = @ptrCast(@alignCast(ctx));
            owner.freed += 1;
            return true;
        }
        fn hook(owner: *@This()) memory.Hook {
            return .{ .ctx = owner, .alloc = alloc, .free = free };
        }
    };
    const before = memory.usage(false);
    defer memory.test_support.restoreUsage(before);
    var first: Owner = .{};
    var second: Owner = .{};
    memory.setHook(first.hook());
    defer memory.setHook(null);
    var b = try memory.DeviceBuffer.alloc(undefined, 64);
    memory.setHook(second.hook());
    b.free();
    try std.testing.expectEqual(@as(usize, 1), first.freed);
    try std.testing.expectEqual(@as(usize, 0), second.freed);
    const after = memory.usage(false);
    try std.testing.expectEqual(before.device, after.device);
    try std.testing.expectEqual(before.allocs, after.allocs);
}

test "CUDA free results control pinned and device allocation accounting" {
    var d = Fake.driver();
    Fake.host_allocations = 0;
    Fake.host_result = abi.success;
    Fake.device_result = abi.success;
    const len = 64;
    const before = memory.usage(false);
    const host_before = before.host;
    const host_success_failures = memory.releaseFailureCount();
    defer memory.test_support.restoreUsage(before);

    var host_success = try memory.HostBuffer.alloc(&d, len);
    Fake.host_result = abi.success;
    host_success.free();
    try std.testing.expectEqual(host_before, memory.usage(false).host);
    try std.testing.expectEqual(host_success_failures, memory.releaseFailureCount());

    const host_failures = memory.releaseFailureCount();
    const host_failure_base = memory.usage(false).host;
    var host_failure = try memory.HostBuffer.alloc(&d, len);
    Fake.host_result = abi.error_not_ready;
    host_failure.free();
    try std.testing.expectEqual(host_failure_base + len, memory.usage(false).host);
    try std.testing.expectEqual(host_failures + 1, memory.releaseFailureCount());

    const device_before = memory.usage(false);
    const device_success_failures = memory.releaseFailureCount();
    var device_success = try memory.DeviceBuffer.alloc(&d, len);
    Fake.device_result = abi.success;
    device_success.free();
    const after_success = memory.usage(false);
    try std.testing.expectEqual(device_before.device, after_success.device);
    try std.testing.expectEqual(device_before.allocs, after_success.allocs);
    try std.testing.expectEqual(device_success_failures, memory.releaseFailureCount());

    const device_failures = memory.releaseFailureCount();
    const device_failure_base = memory.usage(false);
    var device_failure = try memory.DeviceBuffer.alloc(&d, len);
    Fake.device_result = abi.error_not_ready;
    device_failure.free();
    const after_failure = memory.usage(false);
    try std.testing.expectEqual(device_failure_base.device + len, after_failure.device);
    try std.testing.expectEqual(device_failure_base.allocs + 1, after_failure.allocs);
    try std.testing.expectEqual(device_failures + 1, memory.releaseFailureCount());
}

test "mapped host pointer rejects a successful null address" {
    var d = Fake.driver();
    const buffer: memory.HostBuffer = .{ .d = &d, .bytes = Fake.host_storage[0][0..] };

    Fake.mapped_result = abi.success;
    Fake.mapped_address = 0;
    try std.testing.expectError(error.Invalid, buffer.device());
    Fake.mapped_address = 0x1234;
    try std.testing.expectEqual(@as(abi.DevicePtr, 0x1234), try buffer.device());
    Fake.mapped_result = abi.error_not_ready;
    try std.testing.expectError(error.NotReady, buffer.device());
}

test "allocator hook release failure retains device bytes and records the failure" {
    const Owner = struct {
        calls: usize = 0,

        fn alloc(_: *anyopaque, _: usize) ?abi.DevicePtr {
            return 0x9000;
        }

        fn free(ctx: *anyopaque, _: abi.DevicePtr) bool {
            const owner: *@This() = @ptrCast(@alignCast(ctx));
            owner.calls += 1;
            return false;
        }
    };
    var d = Fake.driver();
    var owner: Owner = .{};
    memory.setHook(.{ .ctx = &owner, .alloc = Owner.alloc, .free = Owner.free });
    defer memory.setHook(null);
    const before = memory.usage(false);
    defer memory.test_support.restoreUsage(before);
    const failures = memory.releaseFailureCount();
    var buffer = try memory.DeviceBuffer.alloc(&d, 64);
    buffer.free();

    try std.testing.expectEqual(@as(usize, 1), owner.calls);
    try std.testing.expectEqual(before.device + 64, memory.usage(false).device);
    try std.testing.expectEqual(before.allocs, memory.usage(false).allocs);
    try std.testing.expectEqual(failures + 1, memory.releaseFailureCount());
}
