//! Bounded admission checks for mapped host memory before any caller submits serving work against it.
const std = @import("std");
const memory = @import("memory.zig");
const runtime = @import("runtime.zig");
const Stream = @import("stream.zig").Stream;
const Launcher = @import("launches.zig").Launcher;
const counting = @import("launches/util.zig").counting;

pub const refusal = "HIP mapped-host GPU read/write probe failed; refusing initialization. " ++
    "Check the HIP driver and platform host-memory mapping setup.";

pub const kv_host_refusal = "HIP kv=host mapped-host kernel read/write probe failed; refusing kv=host startup. " ++
    "Serve with kv=device or check ROCm/KFD mapped host-memory support.";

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

/// Checks read-only GPU visibility of a registered host mapping via its translated device alias.
pub fn probeRegistered(reg: @import("registered_host.zig").RegisteredHost) runtime.Error!void {
    const n = @min(reg.len, 64);
    if (n == 0 or reg.dev_base == 0) return error.Invalid;
    var device = try memory.DeviceBuffer.alloc(reg.r, n);
    defer device.free();
    try device.copyFrom(0, reg.dev_base, n);
    var readback: [64]u8 = undefined;
    try device.download(0, readback[0..n]);
    if (!std.mem.eql(u8, reg.host_ptr[0..n], readback[0..n])) return error.Invalid;
}

/// Validates GPU compute-kernel loads and stores through the translated device alias at both ends of `host`.
pub fn probeKernel(host: memory.HostBuffer, l: *const Launcher, stream: Stream) runtime.Error!void {
    if (host.r != l.r or host.r != stream.r or stream.handle == counting) return error.Invalid;
    if (host.bytes.len < @sizeOf(f32)) return error.Invalid;
    const mapped = try host.device();
    if (mapped == 0 or mapped % @alignOf(f32) != 0) return error.Invalid;
    const words: usize = @min(host.bytes.len / @sizeOf(f32), 16);
    const bytes: usize = words * @sizeOf(f32);
    const tail: usize = if (host.bytes.len > bytes) ((host.bytes.len - bytes) / @sizeOf(f32)) * @sizeOf(f32) else 0;
    const offsets = [_]usize{ 0, tail };
    const count: usize = if (tail > 0) 2 else 1;
    var device = try memory.DeviceBuffer.alloc(host.r, bytes);
    defer device.free();
    const zeros: [64]u8 = @splat(0);
    for (offsets[0..count]) |off| {
        var saved: [64]u8 = undefined;
        @memcpy(saved[0..bytes], host.bytes[off..][0..bytes]);
        defer @memcpy(host.bytes[off..][0..bytes], saved[0..bytes]);
        var host_in: [16]f32 = undefined;
        var dev_in: [16]f32 = undefined;
        const scale: f32 = if (off == 0) 1.25 else 2.5;
        for (0..words) |i| {
            host_in[i] = @as(f32, @floatFromInt(i + 1)) * scale;
            dev_in[i] = -host_in[i];
        }
        const host_bytes = std.mem.sliceAsBytes(host_in[0..words]);
        const dev_bytes = std.mem.sliceAsBytes(dev_in[0..words]);
        @memcpy(host.bytes[off..][0..bytes], host_bytes);
        try device.upload(0, zeros[0..bytes]);
        try l.tf_cast(@ptrFromInt(mapped + off), 0, device.ptr, 0, @intCast(words), stream.handle);
        try stream.synchronize();
        var readback: [64]u8 = undefined;
        try device.download(0, readback[0..bytes]);
        if (!std.mem.eql(u8, host_bytes, readback[0..bytes])) return error.Invalid;
        try device.upload(0, dev_bytes);
        try l.tf_cast(device.ptr, 0, @ptrFromInt(mapped + off), 0, @intCast(words), stream.handle);
        try stream.synchronize();
        const visible: [*]const volatile u8 = host.bytes.ptr + off;
        for (readback[0..bytes], 0..) |*dst, j| dst.* = visible[j];
        if (!std.mem.eql(u8, dev_bytes, readback[0..bytes])) return error.Invalid;
    }
}
