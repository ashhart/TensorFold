//! Host memory mappings registered into the GPU address space via hipHostRegisterMapped for zero-copy reads.
const std = @import("std");
const abi = @import("abi.zig");
const runtime = @import("runtime.zig");
const memory = @import("memory.zig");

/// An existing host memory slice registered with the HIP driver and mapped to a device alias.
pub const RegisteredHost = struct {
    r: *const runtime.Runtime,
    host_ptr: [*]const u8,
    len: usize,
    dev_base: u64,

    /// Registers `host` for mapped GPU reads, falling back from READONLY|MAPPED to MAPPED if unsupported.
    pub fn register(r: *const runtime.Runtime, host: []const u8, prefer_read_only: bool) runtime.Error!RegisteredHost {
        if (host.len == 0) return error.Invalid;
        const mut_ptr: ?*anyopaque = @ptrCast(@constCast(host.ptr));
        const ro_flags: c_uint = abi.host_register_mapped | abi.host_register_read_only;
        const res = if (prefer_read_only)
            r.api.hipHostRegister(mut_ptr, host.len, ro_flags)
        else
            r.api.hipHostRegister(mut_ptr, host.len, abi.host_register_mapped);
        if (res != 0 and prefer_read_only) {
            try runtime.check(r.api.hipHostRegister(mut_ptr, host.len, abi.host_register_mapped));
        } else {
            try runtime.check(res);
        }
        errdefer _ = r.api.hipHostUnregister(mut_ptr);
        var dp: abi.DevicePtr = null;
        try runtime.check(r.api.hipHostGetDevicePointer(&dp, mut_ptr, 0));
        if (dp == null) return error.Invalid;
        memory.accountHost(host.len, 0);
        return .{ .r = r, .host_ptr = host.ptr, .len = host.len, .dev_base = @intFromPtr(dp) };
    }

    /// Returns the GPU device address for `bytes` if it lies completely within this registered mapping.
    pub fn deviceAddress(self: RegisteredHost, bytes: []const u8) ?u64 {
        const base_addr = @intFromPtr(self.host_ptr);
        const s_addr = @intFromPtr(bytes.ptr);
        if (s_addr < base_addr) return null;
        const off = s_addr - base_addr;
        if (off > self.len or bytes.len > self.len - off) return null;
        return self.dev_base + off;
    }

    /// All streams reading this mapping must have completed before unregistering.
    pub fn free(self: *RegisteredHost) void {
        if (self.len != 0) {
            _ = self.r.api.hipHostUnregister(@ptrCast(@constCast(self.host_ptr)));
            memory.accountHost(0, self.len);
        }
        self.* = undefined;
    }

    /// Unregisters while keeping state and accounting intact if the driver reports an error.
    pub fn freeChecked(self: *RegisteredHost) runtime.Error!void {
        if (self.len != 0) {
            try runtime.check(self.r.api.hipHostUnregister(@ptrCast(@constCast(self.host_ptr))));
            memory.accountHost(0, self.len);
            self.len = 0;
        }
    }
};

test "RegisteredHost falls back from READONLY|MAPPED to MAPPED, tracks bounds, and unregisters on error" {
    const Mock = struct {
        var calls: u32 = 0;
        var unregs: u32 = 0;
        var last_flags: c_uint = 0;
        var fail_ro: bool = false;
        var fail_ptr: bool = false;
        var fail_unreg: bool = false;
        const alias: usize = 0x20000;
        fn reg(_: ?*anyopaque, _: usize, f: c_uint) callconv(.c) abi.Result {
            calls += 1;
            last_flags = f;
            if (fail_ro and (f & abi.host_register_read_only) != 0) return 1;
            return 0;
        }
        fn unreg(_: ?*anyopaque) callconv(.c) abi.Result {
            unregs += 1;
            return if (fail_unreg) 1 else 0;
        }
        fn getPtr(out: *abi.DevicePtr, _: ?*anyopaque, _: c_uint) callconv(.c) abi.Result {
            if (fail_ptr) return 700;
            out.* = @ptrFromInt(alias);
            return 0;
        }
    };
    var data: [128]u8 align(64) = @splat(0x3C);
    var r: runtime.Runtime = undefined;
    r.api.hipHostRegister = Mock.reg;
    r.api.hipHostUnregister = Mock.unreg;
    r.api.hipHostGetDevicePointer = Mock.getPtr;
    const before = memory.usage(false).host;

    Mock.calls = 0;
    Mock.unregs = 0;
    Mock.fail_ro = true;
    Mock.fail_ptr = false;
    Mock.fail_unreg = false;
    var rh = try RegisteredHost.register(&r, &data, true);
    try std.testing.expectEqual(@as(u32, 2), Mock.calls);
    try std.testing.expectEqual(abi.host_register_mapped, Mock.last_flags);
    try std.testing.expectEqual(before + data.len, memory.usage(false).host);
    try std.testing.expectEqual(@as(?u64, Mock.alias + 16), rh.deviceAddress(data[16..48]));
    var other: [4]u8 = @splat(0);
    try std.testing.expectEqual(@as(?u64, null), rh.deviceAddress(&other));
    const over = data[120..].ptr[0..16];
    try std.testing.expectEqual(@as(?u64, null), rh.deviceAddress(over));
    Mock.fail_unreg = true;
    try std.testing.expectError(error.HipFailed, rh.freeChecked());
    try std.testing.expectEqual(before + data.len, memory.usage(false).host);
    Mock.fail_unreg = false;
    rh.free();
    try std.testing.expectEqual(before, memory.usage(false).host);

    Mock.unregs = 0;
    Mock.fail_ro = false;
    Mock.fail_ptr = true;
    try std.testing.expectError(error.HipFailed, RegisteredHost.register(&r, &data, true));
    try std.testing.expectEqual(@as(u32, 1), Mock.unregs);
    try std.testing.expectEqual(before, memory.usage(false).host);
    try std.testing.expectError(error.Invalid, RegisteredHost.register(&r, &.{}, true));
}
