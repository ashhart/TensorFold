//! Property ABI comes from the installed HIP headers through a small C adapter.
const std = @import("std");
const abi = @import("abi.zig");
const runtime = @import("runtime.zig");
extern fn tf_hip_device_arch(abi.DeviceProperties, c_int, [*]u8, usize) c_int;

pub fn query(r: *runtime.Runtime, ordinal: c_int, out: *[256]u8) runtime.Error![]const u8 {
    if (ordinal < 0) return error.Invalid;
    const properties = r.lib.lookup(abi.DeviceProperties, abi.device_properties_symbol) orelse return error.MissingSymbol;
    try runtime.check(tf_hip_device_arch(properties, ordinal, out, out.len));
    const len = std.mem.indexOfScalar(u8, out, 0) orelse return error.Invalid;
    if (len == 0) return error.Invalid;
    return out[0..len];
}
