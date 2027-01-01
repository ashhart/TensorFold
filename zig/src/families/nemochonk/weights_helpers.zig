//! Small pure helpers shared by the NemoChonk weight loader.
const std = @import("std");
const store = @import("store.zig");
const bf16BitsToF32 = @import("bf16_round").value;

pub fn fmt(buf: []u8, comptime f: []const u8, args: anytype) ![]const u8 {
    return std.fmt.bufPrint(buf, f, args);
}

pub fn roundToBf16F32(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7F80_0000) == 0x7F80_0000) return x;
    const lsb = (bits >> 16) & 1;
    return @bitCast((bits +% (0x7FFF + lsb)) & 0xFFFF_0000);
}

fn sigmoidF32(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

fn readBf16x3(t: store.Tensor) [3]f32 {
    const raw = t.ref.buf.contents();
    var out: [3]f32 = undefined;
    for (0..3) |i| {
        const b = std.mem.readInt(u16, raw[t.ref.off + i * 2 ..][0..2], .little);
        out[i] = bf16BitsToF32(b);
    }
    return out;
}

pub fn precomputeReadSc(t: store.Tensor) [3]f32 {
    const v = readBf16x3(t);
    return .{ roundToBf16F32(sigmoidF32(v[0])), roundToBf16F32(sigmoidF32(v[1])), roundToBf16F32(sigmoidF32(v[2])) };
}

pub fn precomputeWriteSc(t: store.Tensor) [3]f32 {
    const v = readBf16x3(t);
    return .{ roundToBf16F32(2.0 * sigmoidF32(v[0])), roundToBf16F32(2.0 * sigmoidF32(v[1])), roundToBf16F32(2.0 * sigmoidF32(v[2])) };
}

pub fn precomputeRetSc(t: store.Tensor, max_forget: f32) [3]f32 {
    const v = readBf16x3(t);
    return .{
        roundToBf16F32(1.0 - max_forget * sigmoidF32(-v[0])),
        roundToBf16F32(1.0 - max_forget * sigmoidF32(-v[1])),
        roundToBf16F32(1.0 - max_forget * sigmoidF32(-v[2])),
    };
}
