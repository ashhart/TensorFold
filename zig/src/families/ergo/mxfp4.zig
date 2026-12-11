//! Shared OCP MXFP4 (E2M1 + E8M0 block-32) layout checks and exact reference for Ergo.
const std = @import("std");

pub const group_size: usize = 32;
pub const e2m1_lut = [8]f32{ 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0 };

pub const TensorDesc = struct {
    dtype: enum { u8, bf16, f16, f32 },
    shape: []const usize,
};

pub const LayoutError = error{
    BadMxfp4Dtype,
    BadMxfp4Rank,
    BadMxfp4Dimension,
    BadMxfp4ScaleShape,
    BadMxfp4ByteLength,
};

/// Decodes a single 4-bit E2M1 code (sign bit 3, magnitude bits 0..2).
pub inline fn decodeE2M1(code: u4) f32 {
    const mag = e2m1_lut[@as(usize, code & 7)];
    return if ((code & 8) != 0) -mag else mag;
}

/// Decodes an 8-bit E8M0 shared exponent (2^(e - 127); 0xff is NaN per OCP MX spec).
pub inline fn decodeE8M0(exp_byte: u8) f32 {
    if (exp_byte == 0xff) return std.math.nan(f32);
    if (exp_byte == 0) return @bitCast(@as(u32, 0x0040_0000)); // 2^-127
    return @bitCast(@as(u32, exp_byte) << 23);
}

/// Validates a packed MXFP4 [experts, rows, cols/2] blocks + [experts, rows, cols/32] scales pair.
pub fn validateExpertPair(
    blocks: TensorDesc,
    scales: TensorDesc,
    experts: usize,
    rows: usize,
    cols: usize,
) LayoutError!void {
    if (blocks.dtype != .u8 or scales.dtype != .u8) return error.BadMxfp4Dtype;
    if (blocks.shape.len != 3 or scales.shape.len != 3) return error.BadMxfp4Rank;
    if (experts == 0 or rows == 0 or cols == 0 or cols % group_size != 0) return error.BadMxfp4Dimension;
    if (blocks.shape[0] != experts or blocks.shape[1] != rows or blocks.shape[2] != cols / 2) return error.BadMxfp4Dimension;
    if (scales.shape[0] != experts or scales.shape[1] != rows or scales.shape[2] != cols / group_size) return error.BadMxfp4ScaleShape;
}

/// Exact FP32 block-32 MXFP4 dot product in ascending group order (prompt, verify, 1-row bit-identical).
pub fn matvecRow(
    x: []const f32,
    blocks: []const u8,
    scales: []const u8,
    rows: usize,
    cols: usize,
    out: []f32,
) LayoutError!void {
    if (cols == 0 or cols % group_size != 0) return error.BadMxfp4Dimension;
    const groups = cols / group_size;
    if (x.len != cols or out.len != rows) return error.BadMxfp4Dimension;
    if (blocks.len != rows * (cols / 2) or scales.len != rows * groups) return error.BadMxfp4ByteLength;
    for (0..rows) |r| {
        const rb = blocks[r * (cols / 2) ..][0 .. cols / 2];
        const rs = scales[r * groups ..][0..groups];
        var acc: f32 = 0.0;
        for (0..groups) |g| {
            const sc = decodeE8M0(rs[g]);
            var gsum: f32 = 0.0;
            const xbase = g * group_size;
            const bbase = g * (group_size / 2);
            for (0..group_size / 2) |b| {
                const packed_byte = rb[bbase + b];
                const lo = decodeE2M1(@truncate(packed_byte & 0x0f));
                const hi = decodeE2M1(@truncate(packed_byte >> 4));
                gsum += x[xbase + 2 * b] * lo;
                gsum += x[xbase + 2 * b + 1] * hi;
            }
            acc += gsum * sc;
        }
        out[r] = acc;
    }
}

/// Multi-row MXFP4 matmul: guarantees every row uses identical arithmetic to single-row decode.
pub fn matmulRows(
    x: []const f32,
    blocks: []const u8,
    scales: []const u8,
    m: usize,
    rows: usize,
    cols: usize,
    out: []f32,
) LayoutError!void {
    if (x.len != m * cols or out.len != m * rows) return error.BadMxfp4Dimension;
    for (0..m) |i| {
        try matvecRow(x[i * cols ..][0..cols], blocks, scales, rows, cols, out[i * rows ..][0..rows]);
    }
}

test "mxfp4 layout validation accepts valid E2M1/E8M0 pairs and rejects malformed shapes" {
    try validateExpertPair(
        .{ .dtype = .u8, .shape = &.{ 256, 4096, 4096 } },
        .{ .dtype = .u8, .shape = &.{ 256, 4096, 256 } },
        256,
        4096,
        8192,
    );
    try std.testing.expectError(error.BadMxfp4Dtype, validateExpertPair(
        .{ .dtype = .bf16, .shape = &.{ 256, 4096, 4096 } },
        .{ .dtype = .u8, .shape = &.{ 256, 4096, 256 } },
        256,
        4096,
        8192,
    ));
    try std.testing.expectError(error.BadMxfp4ScaleShape, validateExpertPair(
        .{ .dtype = .u8, .shape = &.{ 256, 4096, 4096 } },
        .{ .dtype = .u8, .shape = &.{ 256, 4096, 128 } },
        256,
        4096,
        8192,
    ));
    try std.testing.expectError(error.BadMxfp4Dimension, validateExpertPair(
        .{ .dtype = .u8, .shape = &.{ 256, 4096, 15 } },
        .{ .dtype = .u8, .shape = &.{ 256, 4096, 1 } },
        256,
        4096,
        30,
    ));
}

test "mxfp4 row arithmetic: prompt chunk, verify window, and 1-row step are bit-identical" {
    const rows = 4;
    const cols = 64;
    var blocks: [rows * (cols / 2)]u8 = undefined;
    var scales: [rows * (cols / group_size)]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(5951);
    for (&blocks) |*b| b.* = prng.random().int(u8);
    for (&scales) |*s| s.* = 125 + prng.random().uintLessThan(u8, 5);
    var x: [8 * cols]f32 = undefined;
    for (&x) |*v| v.* = (prng.random().float(f32) - 0.5) * 2.0;

    var prompt_out: [8 * rows]f32 = undefined;
    try matmulRows(&x, &blocks, &scales, 8, rows, cols, &prompt_out);
    var verify_out: [4 * rows]f32 = undefined;
    try matmulRows(x[2 * cols .. 6 * cols], &blocks, &scales, 4, rows, cols, &verify_out);
    for (0..8) |i| {
        var single: [rows]f32 = undefined;
        try matvecRow(x[i * cols ..][0..cols], &blocks, &scales, rows, cols, &single);
        for (0..rows) |r| {
            try std.testing.expectEqual(@as(u32, @bitCast(single[r])), @as(u32, @bitCast(prompt_out[i * rows + r])));
            if (i >= 2 and i < 6) {
                try std.testing.expectEqual(@as(u32, @bitCast(single[r])), @as(u32, @bitCast(verify_out[(i - 2) * rows + r])));
            }
        }
    }
}
