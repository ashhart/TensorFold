//! The CUDA driver behind a sleep/wake Region: cuMem* virtual memory calls on the calling thread's current context.
const std = @import("std");
const sys = @import("sys");
const vmm = @import("cuda_vmm_sleep.zig");

const Result = c_int;
const success: Result = 0;

/// CUmemAllocationProp for pinned device memory on `loc_id`.
pub const Prop = extern struct {
    type: c_int = 1,
    handle_types: c_int = 0,
    loc_type: c_int = 1,
    loc_id: c_int = 0,
    win32: ?*anyopaque = null,
    compression: u8 = 0,
    rdma: u8 = 0,
    usage: u16 = 0,
    reserved: [4]u8 = .{ 0, 0, 0, 0 },
};
const AccessDesc = extern struct { loc_type: c_int = 1, loc_id: c_int, flags: c_int = 3 };

comptime {
    std.debug.assert(@sizeOf(Prop) == 32 and @offsetOf(Prop, "compression") == 24 and @sizeOf(AccessDesc) == 12);
}

const Api = struct {
    cuMemAddressReserve: *const fn (*u64, usize, usize, u64, c_ulonglong) callconv(.c) Result,
    cuMemAddressFree: *const fn (u64, usize) callconv(.c) Result,
    cuMemCreate: *const fn (*u64, usize, *const Prop, c_ulonglong) callconv(.c) Result,
    cuMemRelease: *const fn (u64) callconv(.c) Result,
    cuMemMap: *const fn (u64, usize, usize, u64, c_ulonglong) callconv(.c) Result,
    cuMemUnmap: *const fn (u64, usize) callconv(.c) Result,
    cuMemSetAccess: *const fn (u64, usize, *const AccessDesc, usize) callconv(.c) Result,
    cuMemGetAllocationGranularity: *const fn (*usize, *const Prop, c_int) callconv(.c) Result,
    cuMemcpyHtoD_v2: *const fn (u64, *const anyopaque, usize) callconv(.c) Result,
    cuMemcpyDtoH_v2: *const fn (*anyopaque, u64, usize) callconv(.c) Result,
};

pub const Cuda = struct {
    lib: sys.DynLib, // std.DynLib has no Windows loader in Zig 0.17; sys.DynLib uses LoadLibraryW there
    api: Api,
    prop: Prop,
    granularity: usize,

    /// The driver's symbols and recommended granularity for device `ordinal` (never below 2 MiB).
    pub fn open(ordinal: c_int) !Cuda {
        var lib = sys.DynLib.open(sys.cuda_driver) catch return error.DriverUnavailable;
        errdefer lib.close();
        var api: Api = undefined;
        inline for (comptime std.meta.fieldNames(Api)) |name| {
            @field(api, name) = lib.lookup(@FieldType(Api, name), name) orelse return error.MissingSymbol;
        }
        const prop: Prop = .{ .loc_id = ordinal };
        var g: usize = 0;
        if (api.cuMemGetAllocationGranularity(&g, &prop, 1) != success or g == 0) return error.Unsupported;
        return .{ .lib = lib, .api = api, .prop = prop, .granularity = @max(g, 2 << 20) };
    }

    pub fn close(c: *Cuda) void {
        c.lib.close();
    }

    pub fn driver(c: *Cuda) vmm.Driver {
        return .{ .ctx = c, .vt = &vt };
    }

    const vt: vmm.Driver.VTable = .{
        .reserve = reserve,
        .free_va = freeVa,
        .create = create,
        .release = release,
        .map = map,
        .set_access = setAccess,
        .unmap = unmap,
        .write = write,
        .read = read,
    };

    fn self(ctx: *anyopaque) *Cuda {
        return @ptrCast(@alignCast(ctx));
    }
    fn reserve(ctx: *anyopaque, len: usize, alignment: usize) ?u64 {
        var va: u64 = 0;
        return if (self(ctx).api.cuMemAddressReserve(&va, len, alignment, 0, 0) == success) va else null;
    }
    fn freeVa(ctx: *anyopaque, va: u64, len: usize) bool {
        return self(ctx).api.cuMemAddressFree(va, len) == success;
    }
    fn create(ctx: *anyopaque, len: usize) ?u64 {
        var h: u64 = 0;
        return if (self(ctx).api.cuMemCreate(&h, len, &self(ctx).prop, 0) == success) h else null;
    }
    fn release(ctx: *anyopaque, handle: u64) bool {
        return self(ctx).api.cuMemRelease(handle) == success;
    }
    fn map(ctx: *anyopaque, va: u64, len: usize, handle: u64) bool {
        return self(ctx).api.cuMemMap(va, len, 0, handle, 0) == success;
    }
    fn setAccess(ctx: *anyopaque, va: u64, len: usize) bool {
        const desc: AccessDesc = .{ .loc_id = self(ctx).prop.loc_id };
        return self(ctx).api.cuMemSetAccess(va, len, &desc, 1) == success;
    }
    fn unmap(ctx: *anyopaque, va: u64, len: usize) bool {
        return self(ctx).api.cuMemUnmap(va, len) == success;
    }
    fn write(ctx: *anyopaque, va: u64, bytes: []const u8) bool {
        return self(ctx).api.cuMemcpyHtoD_v2(va, bytes.ptr, bytes.len) == success;
    }
    fn read(ctx: *anyopaque, va: u64, out: []u8) bool {
        return self(ctx).api.cuMemcpyDtoH_v2(out.ptr, va, out.len) == success;
    }
};
