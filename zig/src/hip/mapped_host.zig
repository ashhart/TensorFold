//! Bounded admission check for a new mapped allocation, before any caller can submit work that uses it.
const std = @import("std");
const memory = @import("memory.zig");
const runtime = @import("runtime.zig");

pub const refusal = "HIP mapped-host GPU read/write probe failed; refusing initialization. " ++
    "Check the HIP driver and platform host-memory mapping setup.";

/// Checks GPU reads of host-written bytes and host visibility of GPU-written bytes via the translated alias.
pub fn probe(host: memory.HostBuffer) runtime.Error!void {
    const n = @min(host.bytes.len, 64);
    if (n == 0) return error.Invalid;
    const mapped = try host.device();
    var device = try memory.DeviceBuffer.alloc(host.r, n);
    defer device.free();
    var sentinel: [64]u8 = undefined;
    for (&sentinel, 0..) |*v, i| v.* = @as(u8, @intCast(i)) *% 37 +% 11;
    @memcpy(host.bytes[0..n], sentinel[0..n]);
    try device.copyFrom(0, mapped, n);
    var readback: [64]u8 = undefined;
    try device.download(0, readback[0..n]);
    if (!std.mem.eql(u8, sentinel[0..n], readback[0..n])) return error.Invalid;
    for (sentinel[0..n]) |*v| v.* ^= 0xff;
    try device.upload(0, sentinel[0..n]);
    try runtime.check(host.r.api.hipMemcpyDtoD(@ptrFromInt(mapped), device.ptr, n));
    try runtime.check(host.r.api.hipStreamSynchronize(null));
    if (!std.mem.eql(u8, sentinel[0..n], host.bytes[0..n])) return error.Invalid;
}
