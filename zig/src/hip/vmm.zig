//! HIP virtual memory: reserved address ranges whose pages map device allocations made apart (hipMemCreate).
const std = @import("std");
const abi = @import("abi.zig");
const runtime = @import("runtime.zig");
const memory = @import("memory.zig");

/// hipMemGenericAllocationHandle_t: one physical allocation.
pub const Handle = ?*opaque {};

/// hipMemAllocationProp: pinned device memory on `id` (32 bytes, as hip_runtime_api.h lays it out).
pub const Prop = extern struct {
    kind: c_int = 1,
    handle_kind: c_int = 0,
    where: c_int = 1,
    id: c_int,
    win32: ?*anyopaque = null,
    compression: u8 = 0,
    rdma: u8 = 0,
    usage: u16 = 0,
    pad: u32 = 0,
};

/// hipMemAccessDesc: read-write access for device `id` (12 bytes).
pub const Access = extern struct { where: c_int = 1, id: c_int, flags: c_int = 3 };

pub const Api = struct {
    hipMemAddressReserve: *const fn (*abi.DevicePtr, usize, usize, ?*anyopaque, c_ulonglong) callconv(.c) abi.Result,
    hipMemAddressFree: *const fn (abi.DevicePtr, usize) callconv(.c) abi.Result,
    hipMemCreate: *const fn (*Handle, usize, *const Prop, c_ulonglong) callconv(.c) abi.Result,
    hipMemRelease: *const fn (Handle) callconv(.c) abi.Result,
    hipMemMap: *const fn (abi.DevicePtr, usize, usize, Handle, c_ulonglong) callconv(.c) abi.Result,
    hipMemUnmap: *const fn (abi.DevicePtr, usize) callconv(.c) abi.Result,
    hipMemSetAccess: *const fn (abi.DevicePtr, usize, *const Access, usize) callconv(.c) abi.Result,
    hipMemGetAllocationGranularity: *const fn (*usize, *const Prop, c_int) callconv(.c) abi.Result,
};

/// The smallest page a pool maps: one recommended granule on RDNA (2 MiB), never below it.
pub const page_bytes: usize = 2 << 20;

/// One device's virtual memory calls: null when the runtime lacks them or the device does not support them.
pub const Vmm = struct {
    api: Api,
    device: c_int,
    page: usize,

    pub fn open(r: *const runtime.Runtime, device: c_int) ?Vmm {
        var on: c_int = 0;
        if (r.api.hipDeviceGetAttribute(&on, .virtual_memory, device) != 0 or on == 0) return null;
        var lib = r.lib;
        const api = @import("symbols.zig").resolve(Api, &lib) catch return null;
        var gran: usize = 0;
        const prop: Prop = .{ .id = device };
        if (api.hipMemGetAllocationGranularity(&gran, &prop, 1) != 0 or gran == 0) return null;
        return .{ .api = api, .device = device, .page = std.mem.alignForward(usize, @max(gran, page_bytes), gran) };
    }

    /// `out.len` physical pages of `page` bytes, counted as the process's device bytes; a failure frees those made.
    pub fn create(v: Vmm, out: []Handle) runtime.Error!void {
        const prop: Prop = .{ .id = v.device };
        @memset(out, null);
        for (out, 0..) |*h, i| {
            runtime.check(v.api.hipMemCreate(h, v.page, &prop, 0)) catch |err| {
                h.* = null;
                v.release(out[0..i]) catch @panic("HIP physical page cleanup failed");
                return err;
            };
            memory.account(v.page, 0);
        }
    }

    pub fn release(v: Vmm, hs: []Handle) runtime.Error!void {
        for (hs) |*h| if (h.* != null) {
            try runtime.check(v.api.hipMemRelease(h.*));
            h.* = null;
            memory.account(0, v.page);
        };
    }

    /// `len` bytes of address space (a multiple of the page), no memory behind them yet.
    pub fn reserve(v: Vmm, len: usize) runtime.Error!u64 {
        var ptr: abi.DevicePtr = null;
        try runtime.check(v.api.hipMemAddressReserve(&ptr, len, v.page, null, 0));
        return @intFromPtr(ptr orelse return error.Invalid);
    }

    pub fn free(v: Vmm, base: u64, len: usize) runtime.Error!void {
        try runtime.check(v.api.hipMemAddressFree(@ptrFromInt(base), len));
    }

    /// Page `h` behind the page at `at`, read-write for the device.
    pub fn map(v: Vmm, at: u64, h: Handle) (runtime.Error || error{MapRetained})!void {
        try runtime.check(v.api.hipMemMap(@ptrFromInt(at), v.page, 0, h, 0));
        const access: Access = .{ .id = v.device };
        runtime.check(v.api.hipMemSetAccess(@ptrFromInt(at), v.page, &access, 1)) catch |err| {
            v.unmap(at) catch return error.MapRetained;
            return err;
        };
    }

    /// The page at `at` unmapped; the device must be done with it.
    pub fn unmap(v: Vmm, at: u64) runtime.Error!void {
        try runtime.check(v.api.hipMemUnmap(@ptrFromInt(at), v.page));
    }
};

test "VMM records keep hip_runtime_api.h's layouts" {
    try std.testing.expectEqual(32, @sizeOf(Prop));
    try std.testing.expectEqual(8, @offsetOf(Prop, "where"));
    try std.testing.expectEqual(16, @offsetOf(Prop, "win32"));
    try std.testing.expectEqual(24, @offsetOf(Prop, "compression"));
    try std.testing.expectEqual(12, @sizeOf(Access));
    try std.testing.expectEqual(8, @offsetOf(Access, "flags"));
}
