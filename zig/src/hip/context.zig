//! A retained HIP primary context; release dependent resources before deinit.
const abi = @import("abi.zig");
const runtime = @import("runtime.zig");
const std = @import("std");

pub const Context = struct {
    r: *const runtime.Runtime,
    device: abi.Device,
    handle: abi.Context,

    pub fn init(r: *const runtime.Runtime, ordinal: c_int) runtime.Error!Context {
        if (ordinal < 0) return error.Invalid;
        var device: abi.Device = 0;
        try runtime.check(r.api.hipDeviceGet(&device, ordinal));
        var handle: abi.Context = null;
        try runtime.check(r.api.hipDevicePrimaryCtxRetain(&handle, device));
        errdefer _ = r.api.hipDevicePrimaryCtxRelease(device);
        if (handle == null) return error.Invalid;
        try runtime.check(r.api.hipSetDevice(device));
        return .{ .r = r, .device = device, .handle = handle };
    }

    /// Raw HIP status of binding the calling thread to this context's device (0 on success).
    pub fn setCurrent(self: Context) abi.Result {
        return self.r.api.hipSetDevice(self.device);
    }

    pub fn makeCurrent(self: Context) runtime.Error!void {
        try runtime.check(self.setCurrent());
    }

    pub fn synchronize(self: Context) runtime.Error!void {
        try runtime.check(self.r.api.hipDeviceSynchronize());
    }

    pub fn attribute(self: Context, a: abi.DeviceAttribute) runtime.Error!c_int {
        var v: c_int = 0;
        try runtime.check(self.r.api.hipDeviceGetAttribute(&v, a, self.device));
        return v;
    }

    /// The device's marketing name ("AMD Radeon PRO W7800" ...).
    pub fn name(self: Context, buf: []u8) runtime.Error![]const u8 {
        if (buf.len < 2) return error.Invalid;
        try runtime.check(self.r.api.hipDeviceGetName(buf.ptr, @intCast(buf.len), self.device));
        return std.mem.sliceTo(buf, 0);
    }

    pub const MemInfo = struct { free: usize, total: usize };

    /// Free and total bytes on the current device, as the driver reports them.
    pub fn memInfo(self: Context) runtime.Error!MemInfo {
        var m: MemInfo = .{ .free = 0, .total = 0 };
        try runtime.check(self.r.api.hipMemGetInfo(&m.free, &m.total));
        if (m.total == 0 or m.free > m.total) return error.Invalid;
        return m;
    }

    pub fn deinit(self: *Context) void {
        _ = self.r.api.hipDeviceSynchronize();
        _ = self.r.api.hipDevicePrimaryCtxRelease(self.device);
        self.* = undefined;
    }
};

test "context synchronization uses the device API and propagates errors" {
    const Mock = struct {
        var calls: usize = 0;
        var result: c_int = 0;
        fn synchronize() callconv(.c) c_int {
            calls += 1;
            return result;
        }
    };
    var r: runtime.Runtime = undefined;
    r.api.hipDeviceSynchronize = Mock.synchronize;
    const ctx = Context{ .r = &r, .device = 0, .handle = null };
    Mock.calls = 0;
    Mock.result = 0;
    try ctx.synchronize();
    Mock.result = 801;
    try std.testing.expectError(error.HipFailed, ctx.synchronize());
    try std.testing.expectEqual(@as(usize, 2), Mock.calls);
}

test "failed context selection releases the primary-context retain" {
    const Mock = struct {
        var released: usize = 0;
        var seen_device: abi.Device = -1;
        fn device(out: *abi.Device, ordinal: c_int) callconv(.c) c_int {
            out.* = ordinal;
            return 0;
        }
        fn retain(out: *abi.Context, _: abi.Device) callconv(.c) c_int {
            out.* = @ptrFromInt(16);
            return 0;
        }
        fn release(_: abi.Device) callconv(.c) c_int {
            released += 1;
            return 0;
        }
        fn setDevice(dev: abi.Device) callconv(.c) c_int {
            seen_device = dev;
            return 1;
        }
    };
    var r: runtime.Runtime = undefined;
    r.api.hipDeviceGet = Mock.device;
    r.api.hipDevicePrimaryCtxRetain = Mock.retain;
    r.api.hipDevicePrimaryCtxRelease = Mock.release;
    r.api.hipSetDevice = Mock.setDevice;
    Mock.released = 0;
    Mock.seen_device = -1;
    try std.testing.expectError(error.Invalid, Context.init(&r, -1));
    try std.testing.expectError(error.HipFailed, Context.init(&r, 2));
    try std.testing.expectEqual(@as(abi.Device, 2), Mock.seen_device);
    try std.testing.expectEqual(@as(usize, 1), Mock.released);
}

test "setCurrent and makeCurrent bind the retained device ordinal via hipSetDevice" {
    const Mock = struct {
        var seen_device: abi.Device = -1;
        var result: abi.Result = 0;
        fn setDevice(dev: abi.Device) callconv(.c) abi.Result {
            seen_device = dev;
            return result;
        }
    };
    var r: runtime.Runtime = undefined;
    r.api.hipSetDevice = Mock.setDevice;
    const ctx = Context{ .r = &r, .device = 3, .handle = null };
    Mock.seen_device = -1;
    Mock.result = 0;
    try std.testing.expectEqual(@as(abi.Result, 0), ctx.setCurrent());
    try std.testing.expectEqual(@as(abi.Device, 3), Mock.seen_device);
    try ctx.makeCurrent();
    Mock.result = 700;
    try std.testing.expectEqual(@as(abi.Result, 700), ctx.setCurrent());
    try std.testing.expectError(error.HipFailed, ctx.makeCurrent());
}

test "memory info passes driver counts through and refuses impossible ones" {
    const Mock = struct {
        var free: usize = 0;
        var total: usize = 0;
        var result: c_int = 0;
        fn info(f: *usize, t: *usize) callconv(.c) c_int {
            f.* = free;
            t.* = total;
            return result;
        }
    };
    var r: runtime.Runtime = undefined;
    r.api.hipMemGetInfo = Mock.info;
    const ctx = Context{ .r = &r, .device = 0, .handle = null };
    Mock.free = 3 << 20;
    Mock.total = 32 << 30;
    const m = try ctx.memInfo();
    try std.testing.expectEqual(@as(usize, 3 << 20), m.free);
    try std.testing.expectEqual(@as(usize, 32 << 30), m.total);
    Mock.free = Mock.total + 1;
    try std.testing.expectError(error.Invalid, ctx.memInfo());
    Mock.total = 0;
    Mock.free = 0;
    try std.testing.expectError(error.Invalid, ctx.memInfo());
    Mock.total = 1;
    Mock.result = 1;
    try std.testing.expectError(error.HipFailed, ctx.memInfo());
}
