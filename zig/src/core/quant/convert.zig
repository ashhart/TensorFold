//! Host-side element conversions the Python loader does with torch: `.float()` and bf16 rounding.

const std = @import("std");
const builtin = @import("builtin");
const st = @import("../safetensors.zig");
const bf16_round = @import("bf16_round");

const Tensor = st.Tensor;
const DType = st.DType;

pub const Error = error{ UnexpectedTensor, UnsupportedQuantization } || std.mem.Allocator.Error;

/// One element as fp32 (bf16 and fp16 widen exactly).
pub fn load(dtype: DType, bytes: []const u8, i: usize) f32 {
    return switch (dtype) {
        .f32 => @bitCast(std.mem.readInt(u32, bytes[4 * i ..][0..4], .little)),
        .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, bytes[2 * i ..][0..2], .little)) << 16),
        .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[2 * i ..][0..2], .little)))),
        else => unreachable,
    };
}

pub fn isFloat(dtype: DType) bool {
    return switch (dtype) {
        .f16, .bf16, .f32, .f64 => true,
        else => false,
    };
}

/// The group-table dtypes the kernels read as stored.
pub fn tableDtype(dtype: DType) bool {
    return dtype == .f32 or dtype == .bf16 or dtype == .f16;
}

/// torch's fp32 -> bf16: round to nearest even, NaN stays a NaN.
pub const bf16 = bf16_round.bits;

/// Writes `src` as little-endian fp32 into `dst` (4 bytes an element).
pub fn widenInto(dst: []u8, src: Tensor) Error!void {
    const n = src.numel();
    if (dst.len != n * 4) return error.UnexpectedTensor;
    switch (src.dtype) {
        .bf16 => widenBf16(dst, src.bytes, n),
        .f32, .f16 => for (0..n) |i| std.mem.writeInt(u32, dst[4 * i ..][0..4], @bitCast(load(src.dtype, src.bytes, i)), .little),
        .f64 => for (0..n) |i| {
            const v: f64 = @bitCast(std.mem.readInt(u64, src.bytes[8 * i ..][0..8], .little));
            std.mem.writeInt(u32, dst[4 * i ..][0..4], @bitCast(@as(f32, @floatCast(v))), .little);
        },
        else => return error.UnexpectedTensor,
    }
}

fn widenBf16(dst: []u8, src: []const u8, n: usize) void {
    var i: usize = 0;
    const from = @intFromPtr(src.ptr);
    const to = @intFromPtr(dst.ptr);
    const disjoint = if (from <= to) to - from >= 2 * n else from - to >= dst.len;
    if (builtin.cpu.arch.endian() == .little and disjoint) {
        const words = std.mem.bytesAsSlice(u16, src[0 .. 2 * n]);
        const out = std.mem.bytesAsSlice(u32, dst);
        while (i + 8 <= n) : (i += 8) {
            const packed_words: @Vector(8, u16) = words[i..][0..8].*;
            const high: @Vector(8, u32) = @intCast(packed_words);
            out[i..][0..8].* = @bitCast(high << @splat(16));
        }
    }
    while (i < n) : (i += 1) {
        const bits = std.mem.readInt(u16, src[2 * i ..][0..2], .little);
        std.mem.writeInt(u32, dst[4 * i ..][0..4], @as(u32, bits) << 16, .little);
    }
}

/// `.float().contiguous()` of a floating tensor into memory of `a` (an fp32 tensor is shared, not copied).
pub fn float32(a: std.mem.Allocator, src: Tensor) Error!Tensor {
    if (src.dtype == .f32) return src;
    const out = try a.alloc(u8, src.numel() * 4);
    try widenInto(out, src);
    return .{ .dtype = .f32, .rank = src.rank, .shape = src.shape, .bytes = out };
}

test "BF16 widening preserves every encoding, unaligned input and output, and scalar tail" {
    const count = (1 << 16) + 7;
    const a = std.testing.allocator;
    const raw = try a.alignedAlloc(u8, .@"16", 2 * count + 1);
    defer a.free(raw);
    const widened = try a.alignedAlloc(u8, .@"16", 4 * count + 2);
    defer a.free(widened);
    const src = raw[1..];
    for (0..count) |i| std.mem.writeInt(u16, src[2 * i ..][0..2], @truncate(i), .little);
    @memset(widened, 0xa5);
    const tensor: Tensor = .{ .dtype = .bf16, .rank = 1, .shape = .{ count, 1, 1, 1, 1 }, .bytes = src };
    try widenInto(widened[1 .. widened.len - 1], tensor);
    for (0..count) |i| {
        const expected = @as(u32, @as(u16, @truncate(i))) << 16;
        try std.testing.expectEqual(expected, std.mem.readInt(u32, widened[1 + 4 * i ..][0..4], .little));
    }
    try std.testing.expectEqual(@as(u8, 0xa5), widened[0]);
    try std.testing.expectEqual(@as(u8, 0xa5), widened[widened.len - 1]);
}

test "BF16 widening preserves forward traversal when the buffers overlap" {
    var bytes: [32]u8 = @splat(0);
    std.mem.writeInt(u16, bytes[0..2], 0x3f80, .little);
    const src: Tensor = .{ .dtype = .bf16, .rank = 1, .shape = .{ 8, 1, 1, 1, 1 }, .bytes = bytes[0..16] };
    try widenInto(&bytes, src);
    for (0..8) |i| {
        const expected: u32 = if (i == 0 or i == 1 or i == 3 or i == 7) 0x3f80_0000 else 0;
        try std.testing.expectEqual(expected, std.mem.readInt(u32, bytes[4 * i ..][0..4], .little));
    }
}

test "bf16 rounds to nearest even" {
    try std.testing.expectEqual(@as(u16, 0x3F80), bf16(1.0));
    try std.testing.expectEqual(@as(u16, 0x3F80), bf16(@bitCast(@as(u32, 0x3F807FFF))));
    try std.testing.expectEqual(@as(u16, 0x3F82), bf16(@bitCast(@as(u32, 0x3F818000))));
    try std.testing.expectEqual(@as(u16, 0x3F80), bf16(@bitCast(@as(u32, 0x3F808000))));
    try std.testing.expect(std.math.isNan(@as(f32, @bitCast(@as(u32, bf16(std.math.nan(f32))) << 16))));
}

test "loader bf16: the old spelling's bits on every zero, subnormal, infinity, NaN and tie" {
    const old = struct {
        /// bf16 as it was spelled before it was core's bits(): the oracle for every input, NaN included.
        fn spelled(x: f32) u16 {
            const bits: u32 = @bitCast(x);
            if (std.math.isNan(x)) return @intCast((bits >> 16) | 0x40);
            return @intCast((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
        }

        fn kept(u: u32) !void {
            const v: f32 = @bitCast(u);
            const h = bf16(v);
            try std.testing.expectEqual(spelled(v), h);
            if (std.math.isNan(v)) try std.testing.expect(std.math.isNan(bf16_round.value(h)));
        }
    };
    for (0..1 << 25) |i| { // sign, exponent 0 or 255, every mantissa
        const top: u32 = if (i & 1 << 23 != 0) 0x7f80_0000 else 0;
        try old.kept(@as(u32, @intCast(i >> 24)) << 31 | top | @as(u32, @intCast(i & 0x7f_ffff)));
    }
    for (0..1 << 16) |hi| for ([_]u32{ 0, 1, 0x7fff, 0x8000, 0x8001, 0xffff }) |lo| try old.kept(@as(u32, @intCast(hi)) << 16 | lo);
    var prng = std.Random.DefaultPrng.init(1863);
    for (0..1 << 22) |_| try old.kept(prng.random().int(u32));
}
