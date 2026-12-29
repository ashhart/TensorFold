//! CPU-only exports for the runtime loader's shared library fixtures.
const std = @import("std");
const abi = @import("hip_abi");
const kind = @import("variant").kind;
const legacy = std.mem.eql(u8, kind, "legacy");
const incomplete = std.mem.eql(u8, kind, "incomplete");

export fn hipInit(flags: c_uint) callconv(.c) c_int {
    if (incomplete) @trap();
    return @intFromBool(flags != 0 or std.mem.eql(u8, kind, "failed"));
}

export fn hipGetDeviceCount(count: *c_int) callconv(.c) c_int {
    count.* = if (std.mem.eql(u8, kind, "v7")) 7 else if (legacy) 5 else 6;
    return 0;
}

fn unused() callconv(.c) void {
    @trap();
}

comptime {
    for (@typeInfo(abi.Api).@"struct".field_names) |name| {
        if (std.mem.eql(u8, name, "hipInit") or std.mem.eql(u8, name, "hipGetDeviceCount")) continue;
        if (incomplete and std.mem.eql(u8, name, "hipGraphUpload")) continue;
        @export(&unused, .{ .name = name });
    }
    @export(&unused, .{ .name = if (legacy) "hipGetDeviceProperties" else abi.device_properties_symbol });
}
