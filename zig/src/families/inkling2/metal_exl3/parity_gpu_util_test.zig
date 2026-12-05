//! Shared Metal GPU helpers for Inkling 2 Mini EXL3 byte-equality parity tests and planted controls.
const std = @import("std");
const mtl = @import("metal");

pub fn f32ToBf16(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    if ((bits & 0x7fff_ffff) > 0x7f80_0000) return @truncate((bits >> 16) | 0x0040);
    const lsb = (bits >> 16) & 1;
    return @truncate((bits +% 0x7fff +% lsb) >> 16);
}

pub fn fillBf16(buf: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (buf) |*v| v.* = f32ToBf16((rng.float(f32) * 2.0 - 1.0) * scale);
}

pub fn fillF32(buf: []f32, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (buf) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * scale;
}

pub fn fillF16(buf: []u16, seed: u64, scale: f32) void {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    for (buf) |*v| v.* = @bitCast(@as(f16, @floatCast((rng.float(f32) * 2.0 - 1.0) * scale)));
}

pub fn makeShared(device: mtl.Device, bytes: usize) !mtl.Buffer {
    const buf = try device.buffer(@max(bytes, 16), mtl.ResourceOptions.shared);
    @memset(buf.contents()[0..@max(bytes, 16)], 0);
    return buf;
}

pub fn makePrivate(device: mtl.Device, bytes: usize) !mtl.Buffer {
    return device.buffer(@max(bytes, 16), mtl.ResourceOptions.private);
}

pub fn uploadSlice(device: mtl.Device, comptime T: type, items: []const T) !mtl.Buffer {
    const bytes = std.mem.sliceAsBytes(items);
    const buf = try device.buffer(@max(bytes.len, 16), mtl.ResourceOptions.shared);
    @memcpy(buf.contents()[0..bytes.len], bytes);
    return buf;
}

pub fn fillBufBf16(device: mtl.Device, count: usize, seed: u64, scale: f32) !mtl.Buffer {
    const buf = try makeShared(device, count * 2);
    fillBf16(buf.slice(u16, count), seed, scale);
    return buf;
}

pub fn fillBufF32(device: mtl.Device, count: usize, seed: u64, scale: f32) !mtl.Buffer {
    const buf = try makeShared(device, count * 4);
    fillF32(buf.slice(f32, count), seed, scale);
    return buf;
}

pub fn fillBufF16(device: mtl.Device, count: usize, seed: u64, scale: f32) !mtl.Buffer {
    const buf = try makeShared(device, count * 2);
    fillF16(buf.slice(u16, count), seed, scale);
    return buf;
}

pub fn commitAndWait(cb: mtl.CommandBuffer) !void {
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.log.err("metal parity test gpu failure: {s}", .{msg});
        return error.GpuFailed;
    }
}

pub fn bytesEqual(a: mtl.Buffer, b: mtl.Buffer, len: usize) bool {
    return std.mem.eql(u8, a.contents()[0..len], b.contents()[0..len]);
}

pub fn replaceOnce(gpa: std.mem.Allocator, text: []const u8, from: []const u8, to: []const u8) ![]u8 {
    if (std.mem.count(u8, text, from) != 1) return error.ControlNotUnique;
    return std.mem.replaceOwned(u8, gpa, text, from, to);
}
