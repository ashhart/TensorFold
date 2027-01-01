//! CUDA IPC operations that abi.Api does not carry, looked up apart so an older table stays whole.
const abi = @import("abi.zig");
const sys = @import("sys");

pub const Handle = extern struct { reserved: [64]u8 };

/// CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS
pub const lazy_enable_peer_access: c_uint = 1;

pub const Ipc = struct {
    lib: sys.DynLib,
    get: *const fn (*Handle, abi.DevicePtr) callconv(.c) abi.Result,
    open: *const fn (*abi.DevicePtr, Handle, c_uint) callconv(.c) abi.Result,
    close: *const fn (abi.DevicePtr) callconv(.c) abi.Result,
    range: *const fn (*abi.DevicePtr, *usize, abi.DevicePtr) callconv(.c) abi.Result,

    pub fn load() !Ipc {
        var lib = sys.DynLib.open(sys.cuda_driver) catch return error.DriverUnavailable;
        errdefer lib.close();
        return .{
            .get = lib.lookup(@FieldType(Ipc, "get"), "cuIpcGetMemHandle") orelse return error.MissingSymbol,
            .open = lib.lookup(@FieldType(Ipc, "open"), "cuIpcOpenMemHandle_v2") orelse return error.MissingSymbol,
            .close = lib.lookup(@FieldType(Ipc, "close"), "cuIpcCloseMemHandle") orelse return error.MissingSymbol,
            .range = lib.lookup(@FieldType(Ipc, "range"), "cuMemGetAddressRange_v2") orelse return error.MissingSymbol,
            .lib = lib,
        };
    }
};
